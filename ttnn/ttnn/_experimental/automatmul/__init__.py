# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""automatmul: one Blackhole matmul, out[M, N] = a[M, K] @ W[K, N], that picks its own execution per call.

    amm = ttnn.experimental.automatmul
    w = amm.prepare_weight(device, torch_w, dtype=ttnn.bfloat8_b, math_fidelity="LoFi")
    # on a mesh: prepare_weight(mesh_device, torch_w, ..., mesh_shard_dim=1) for column-parallel TP
    y = amm.matmul(a, w)                                   # a: [..., M, K] bf16, TILE layout, interleaved or L1 sharded
    y = amm.matmul(a, w, activation="silu")                # fused activation epilogue
    w_gu = amm.prepare_weight(device, (w_gate, w_up), swiglu=True)
    y = amm.matmul(a, w_gu, activation="swiglu")           # silu(a @ W_gate) * (a @ W_up)
    y = amm.matmul(a, w, dtype=ttnn.float32)               # the fp32 accumulator as output
    y = amm.matmul(a, w_ttnn)                              # a plain ttnn weight on device (DRAM-sharded or interleaved)
    wm = amm.prepare_mlp(device, w_gate, w_up, w_down); y = amm.mlp(a, wm)
    w = amm.prepare_ag_weight(mesh, [W_0, .., W_3]); y = amm.all_gather_matmul(x, w)
    w = amm.prepare_rs_weight(mesh, [W_0, .., W_3]); y = amm.matmul_reduce_scatter(x, w)

The op is C++ (ttnn/cpp/ttnn/operations/experimental/automatmul, bound as ttnn.experimental.automatmul_*): program
configs and factories for every mode, the planner and its cost models, the clock contour, the weight preparation, the
argument tables and the fused collectives. This package is the Python face of it: argument checks, the torch-side
weight split, and the weight objects. The Python implementation it replaces stays in _pyref as the parity reference
(cpp-op/parity: prices bit-exact, programs identical, outputs bit-identical). See README.md.
"""
import collections
import os
import types

import copy
import ttnn

from . import _debug


def _native():
    try:  # the op built into ttnn
        from ttnn._ttnn.operations import experimental as m

        if hasattr(m, "automatmul_matmul"):
            return m
    except ImportError:
        pass
    try:  # the out-of-tree module (cpp-op/oot/build.sh), for development against a stock ttnn
        import _amm_native as m

        return m
    except ImportError:
        return None


_N = _native()
_debug._NATIVE[0] = _N
if _N is not None and _debug._CUR:
    _debug._push()  # AMM_DEBUG hooks of this process

__all__ = ["prepare_weight", "matmul", "AutoMatmulWeight", "input_tile_height", "calibrate_clock", "prepare_mlp",
           "mlp", "MLPWeight", "prepare_ag_weight", "prepare_rs_weight", "all_gather_matmul", "matmul_reduce_scatter",
           "CollectiveWeight"]

KDIR = os.environ.get("AMM_KERNEL_DIR") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels")
_DTYPES = (ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b)
_FIDELITY = ("LoFi", "HiFi2", "HiFi4")


def _op():
    if _N is None:
        raise RuntimeError("automatmul: this ttnn has no automatmul op (ttnn._ttnn.operations.experimental."
                           "automatmul_matmul); build tt-metal with ttnn/cpp/ttnn/operations/experimental/automatmul")
    return _N


def _fid_name(f):
    if f is None:
        return "LoFi"
    if isinstance(f, str):
        if f not in _FIDELITY:
            raise ValueError(f"math_fidelity must be one of {sorted(_FIDELITY)}, got {f!r}")
        return f
    for name in _FIDELITY:
        if f == getattr(ttnn.MathFidelity, name):
            return name
    raise ValueError(f"unsupported math fidelity {f} (LoFi, HiFi2 or HiFi4)")


# ------------------------------------------------------------------------------------------------ activations
# the strings of ttnn's string_to_unary_with_param (unary_op_utils.cpp) that a matmul can fuse: (op, params)
ACT_STRINGS = {
    "relu": ("RELU", ()),
    "relu6": ("RELU6", ()),
    "gelu": ("GELU", (0.0,)),  # accurate (erf), as ttnn.linear(activation="gelu")
    "gelu_approx": ("GELU", (1.0,)),
    "gelu_tanh": ("GELU_TANH", ()),
    "silu": ("SILU", ()),
    "tanh": ("TANH", ()),
    "sigmoid": ("SIGMOID", (0.0, 0.0)),
    "sigmoid_approx": ("SIGMOID", (0.0, 1.0)),
    "hardsigmoid": ("HARDSIGMOID", ()),
    "hardtanh": ("HARDTANH", (-1.0, 1.0)),
    "swiglu": ("SWIGLU", ()),  # binary epilogue on a paired weight: silu(gate) * up, half the columns
}
_KACT = ("GELU", "GELU_TANH", "TANH", "SILU", "RELU6", "SIGMOID", "HARDSIGMOID", "HARDTANH")


def _f32_bits(x):
    import struct

    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _act_arg(activation):
    """None, an activation string, ttnn.UnaryOpType, ttnn.UnaryWithParam or a key tuple (op, p0, p1, p2) -> the C++
    op's activation argument: the name, or "KEY:op:p0:p1:p2" for a parameterised form (tt-metal's
    get_activation_params, as _hw.act_key)."""
    if activation is None:
        return None
    if isinstance(activation, str):
        if activation.lower() not in ACT_STRINGS:
            raise ValueError(f"activation {activation!r} not supported; one of {sorted(ACT_STRINGS)}")
        return activation.lower()
    if isinstance(activation, tuple) and len(activation) == 4 and activation[0] in ("RELU", "SWIGLU", *_KACT):
        return "KEY:%s:%d:%d:%d" % activation
    op_type = getattr(activation, "op_type", activation)
    params = tuple(float(p) for p in getattr(activation, "params", ()) or ())
    op = str(op_type).split(".")[-1].upper()
    if op in ("RELU", "SWIGLU"):
        return op.lower()
    if op not in _KACT:
        raise ValueError(f"activation {op} cannot be fused into automatmul (relu, {', '.join(k.lower() for k in _KACT)})")
    p = list(params) + [None, None]
    if op in ("GELU", "TANH", "HARDSIGMOID"):
        p0, p1 = int(p[0] or 0), 0
    elif op == "GELU_TANH":
        p0, p1 = int(bool(p[0])), 0
    elif op == "RELU6":
        p0, p1 = (_f32_bits(p[0]) if p[0] is not None else 0x40C00000), 0
    elif op == "SIGMOID":
        p0, p1 = int(p[0] or 0), int(p[1] or 0)
        if p0 > 4:
            raise ValueError(f"sigmoid vector mode {p0} invalid")
    elif op == "HARDTANH":
        p0 = _f32_bits(p[0]) if p[0] is not None else 0xBF800000
        p1 = _f32_bits(p[1]) if p[1] is not None else 0x3F800000
    else:  # SILU
        p0, p1 = 0, 0
    return f"KEY:{op}:{p0}:{p1}:0"


def _is_swiglu(act):
    return act == "swiglu" or (act is not None and act.startswith("KEY:SWIGLU:"))


def _odt(dtype):
    if dtype is None or dtype == ttnn.bfloat16:
        return None
    if dtype == ttnn.float32:
        return ttnn.float32
    raise ValueError(f"output dtype must be ttnn.bfloat16 or ttnn.float32, got {dtype}")


# ------------------------------------------------------------------------------------------------ weights
def _host(t):
    """torch [K, N] -> a host float32 ttnn tensor (the C++ prep's input)."""
    return ttnn.from_torch(t.float().contiguous(), dtype=ttnn.float32, layout=ttnn.ROW_MAJOR_LAYOUT)


def _num_devices(device):
    try:
        return int(device.get_num_devices())
    except AttributeError:
        return 1


class _Plan(types.SimpleNamespace):
    """A planner result: mode ("BANDS" | "2D" | "1D" | "ROWS"), t_us (the model's time), tile_h, P / cs / ks (BANDS)."""

    terms = None  # (the Python planner's price terms; the C++ planner reports mode and t_us)


class AutoMatmulWeight:
    """A weight in automatmul's layout: the device tensor (W) and its layout (AutomatmulWeightLayout: strips, die
    geometry). act / odt: the epilogue plan() prices (set per call by matmul; None / "bf16" by default)."""

    def __init__(self, device, W, layout, fidelity, wdtype, layout_kind="strips", pairs=False, n_half=None):
        self.device, self.W, self.layout, self.fidelity = device, W, layout, fidelity
        self.wdtype, self.layout_kind = wdtype, layout_kind
        self.pairs, self.n_half = pairs, n_half
        self.K, self.N, self.Kt, self.Nt = layout.K, layout.N, layout.Kt, layout.Nt
        self.out_perm = layout.out_perm
        self.num_devices = _num_devices(device)
        self.act, self.odt, self.cb_room = None, "bf16", None

    def out_N(self, activation=None):
        return self.n_half if _is_swiglu(_act_arg(activation)) else self.N

    @property
    def last_info(self):
        """What the last call on this weight ran (mode, P / cs / ks, wslot, the 1D config, ...), or None."""
        return _op().automatmul_last_info(self.layout)

    def plan(self, M, th=32, force=None, io="dram"):
        """-> (plan, candidates), priced by the C++ planner for this weight's act / odt. th: the input tile height
        (32; 8 / 16 for tiny tiles at M <= 16; None: free choice). force: None, "2D", "BANDS", "1D", "ROWS",
        "P<P>c<cs>k<ks>" or a band count P. io: "dram" | "l1" | (input in L1, output in L1). Raises ValueError where no
        config exists."""
        io = {"dram": (False, False), "l1": (True, True)}.get(io, io) if isinstance(io, str) else tuple(io)
        act = _act_arg(self.act)
        pick, cands = _op().automatmul_plan(self.layout, M, th=th, force=None if force is None else str(force),
                                            in_l1=bool(io[0]), out_l1=bool(io[1]), activation=act,
                                            fp32_out=self.odt == "fp32", cb_room=self.cb_room)
        return _Plan(**pick), [_Plan(**c) for c in cands]

    def tile_h_for(self, M):
        return _op().automatmul_input_tile_height(self.layout, M)

    def with_dst(self, dst_fp32):
        """ISR-7: this weight with the Dst accumulation format a caller's compute_kernel_config asks for (fp32_dest_acc_en):
        the same device tensor, a layout copy with its own plans (cached on the weight)."""
        if dst_fp32 == self.layout.dst_fp32:
            return self
        cache = self.__dict__.setdefault("_dst_copies", {})
        w = cache.get(dst_fp32)
        if w is None:
            w = copy.copy(self)
            w.layout = _op().automatmul_layout_dst(self.layout, bool(dst_fp32))
            w.__dict__.pop("_dst_copies", None)
            cache[dst_fp32] = w
        w.W = self.W
        return w


def _pair_parts(weight, nd, mesh_shard_dim):
    if isinstance(weight, list) and all(isinstance(p, (list, tuple)) and len(p) == 2 for p in weight):
        return [(g, u) for g, u in weight]
    if isinstance(weight, (list, tuple)) and len(weight) == 2:
        g, u = weight
        if g.dim() != 2 or g.shape != u.shape:
            raise ValueError(f"swiglu: gate and up must be [K, n] of one shape, got {tuple(g.shape)}, {tuple(u.shape)}")
        if mesh_shard_dim is None or nd == 1:
            return [(g, u)] * nd
        dim = mesh_shard_dim % 2
        if g.shape[dim] % nd:
            raise ValueError(f"dim {dim} of {tuple(g.shape)} does not split over {nd} devices")
        return list(zip(g.chunk(nd, dim=dim), u.chunk(nd, dim=dim)))
    raise ValueError("swiglu=True takes weight=(W_gate, W_up), torch [K, n] each (or a list of per-device pairs)")


def _pair_columns(g, u):
    """gate [K, n], up [K, n] -> [K, 2 n32] in gate / up tile pairs (the C++ prep pairs one replicated weight itself)."""
    import torch

    K, n = g.shape
    n32 = -(-n // 32) * 32
    gp, up = torch.zeros(K, n32), torch.zeros(K, n32)
    gp[:, :n], up[:, :n] = g.float(), u.float()
    return torch.stack([gp.reshape(K, n32 // 32, 32), up.reshape(K, n32 // 32, 32)], dim=2).reshape(K, 2 * n32)


def _wrap_checks(t):
    mc = t.memory_config()
    if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout not in (
            ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.TensorMemoryLayout.WIDTH_SHARDED):
        raise ValueError("a ttnn weight passed to automatmul must be DRAM interleaved or DRAM WIDTH_SHARDED "
                         "(tt-metal's DRAM-sharded weight); prepare other weights with prepare_weight")
    if t.dtype not in _DTYPES or t.layout != ttnn.TILE_LAYOUT or list(t.tile.tile_shape) != [32, 32]:
        raise ValueError("weight must be bfloat16 / bfloat8_b / bfloat4_b in TILE layout with 32x32 tiles")
    if any(d != 1 for d in list(t.shape)[:-2]):
        raise ValueError(f"weight must be [1, 1, K, N] or [K, N], got {list(t.shape)}")
    Nt = t.padded_shape[-1] // 32
    if mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED and Nt % 8:
        raise ValueError(
            f"a DRAM-interleaved weight is read in place only when its N tiles (ceil(N / 32)) are a multiple of 8 (N = "
            f"{t.shape[-1]}: {Nt} tiles): otherwise a column's tiles move between DRAM banks from one K row to the "
            "next and no strip read covers them. Convert it once with "
            "ttnn.experimental.automatmul.prepare_weight(device, w) (a copy in the strip layout, same bytes), or pad "
            "N to a multiple of 256.")
    return "interleaved" if mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED else "dram_sharded"


def prepare_weight(device, weight, *, dtype=ttnn.bfloat8_b, math_fidelity="LoFi", mesh_shard_dim=None, swiglu=False):
    """Convert a torch weight [K, N] (y = x @ W) to the automatmul layout on `device` (one die or a mesh).

    dtype: weight storage (bfloat8_b, bfloat16 or bfloat4_b). math_fidelity: "LoFi" | "HiFi2" | "HiFi4" or a
    ttnn.MathFidelity. Both are fixed per weight. On a mesh of D devices: mesh_shard_dim=None replicates W;
    1 (or -1) gives device d columns [d N / D, (d + 1) N / D) (column-parallel); 0 (or -2) rows [d K / D, (d + 1) K / D)
    (row-parallel, the caller reduces); or pass a list of D per-device [K', N'] tensors. Every per-device K must be a
    multiple of 32.
    weight may also be a ttnn weight tensor on the device, [1, 1, K, N] or [K, N] TILE (dtype taken from it):
    DRAM-sharded (WIDTH_SHARDED in DRAM) or DRAM-interleaved with N a multiple of 256: used in place, no copy;
    DRAM-interleaved otherwise: converted once through the host into the strip layout (single device).
    swiglu=True: weight = (W_gate, W_up), torch [K, n] each (or a list of per-device pairs): one paired weight for
    matmul(a, w, activation="swiglu") = silu(a @ W_gate) * (a @ W_up). Returns an AutoMatmulWeight."""
    N_ = _op()
    fid = _fid_name(math_fidelity)
    nd = _num_devices(device)
    if swiglu:
        pairs = _pair_parts(weight, nd, mesh_shard_dim)
        if dtype not in _DTYPES:
            raise ValueError(f"dtype must be bfloat16, bfloat8_b or bfloat4_b, got {dtype}")
        if len(pairs) != nd:
            raise ValueError(f"need {nd} (gate, up) pairs, got {len(pairs)}")
        n_half = pairs[0][0].shape[1]
        if pairs[0][0].shape[0] % 32:
            raise ValueError(f"per-device K = {pairs[0][0].shape[0]} must be a multiple of 32")
        if nd == 1 or all(p is pairs[0] for p in pairs):
            W, lay = N_.automatmul_prepare_swiglu_weight(device, _host(pairs[0][0]), _host(pairs[0][1]), dtype, fid)
        else:
            W, lay = N_.automatmul_prepare_weight_dies(device, [_host(_pair_columns(g, u)) for g, u in pairs], dtype,
                                                       fid, pairs=True, n_half=n_half)
        return AutoMatmulWeight(device, W, lay, fid, dtype, pairs=True, n_half=n_half)
    if isinstance(weight, ttnn.Tensor):
        mc = weight.memory_config()
        if mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED and mc.buffer_type == ttnn.BufferType.DRAM \
                and (weight.padded_shape[-1] // 32) % 8:
            if nd > 1:
                raise ValueError("converting an interleaved device weight with N % 256 != 0 is single-device only; "
                                 "pass the torch weight with mesh_shard_dim instead")
            if weight.dtype not in _DTYPES:
                raise ValueError(f"weight dtype must be bfloat16, bfloat8_b or bfloat4_b, got {weight.dtype}")
            if any(d != 1 for d in list(weight.shape)[:-2]):
                raise ValueError(f"weight must be [1, 1, K, N] or [K, N], got {list(weight.shape)}")
            host = ttnn.to_torch(weight).reshape(weight.shape[-2], weight.shape[-1])
            return prepare_weight(device, host, dtype=weight.dtype, math_fidelity=math_fidelity)
        kind = _wrap_checks(weight)
        return AutoMatmulWeight(device, weight, N_.automatmul_wrap_weight(weight, fid), fid, weight.dtype, kind)
    if dtype not in _DTYPES:
        raise ValueError(f"dtype must be bfloat16, bfloat8_b or bfloat4_b, got {dtype}")
    if isinstance(weight, (list, tuple)):
        parts = [t.float() for t in weight]
    elif weight.dim() != 2:
        raise ValueError(f"weight must be [K, N], got {tuple(weight.shape)}")
    elif mesh_shard_dim is None or nd == 1:
        parts = None
    else:
        dim = mesh_shard_dim % 2
        if weight.shape[dim] % nd:
            raise ValueError(f"dim {dim} of {tuple(weight.shape)} does not split over {nd} devices")
        parts = [t.contiguous().float() for t in weight.chunk(nd, dim=dim)]
    k = (parts[0] if parts is not None else weight).shape[0]
    if k % 32:
        raise ValueError(f"per-device K = {k} must be a multiple of 32")
    if parts is None:
        W, lay = N_.automatmul_prepare_weight(device, _host(weight), dtype, fid)
    else:
        if len(parts) != nd:
            raise ValueError(f"need {nd} per-device weights, got {len(parts)}")
        W, lay = N_.automatmul_prepare_weight_dies(device, [_host(t) for t in parts], dtype, fid)
    return AutoMatmulWeight(device, W, lay, fid, dtype)


def input_tile_height(w, M):
    """Tile height (8, 16 or 32) the planner prefers for the input at this M. Inputs in standard 32x32 tiles always
    work; tiny tiles (M <= 16) save activation bytes at decode."""
    return w.tile_h_for(M)


# Raw ttnn weights passed to matmul: wrapped once (in place) and cached per tensor buffer. The key is what the wrapper's
# programs depend on: device, buffer address, shape, dtype, memory layout and fidelity. Another tensor later allocated
# at the same address with the same shape and dtype reuses the entry, which is correct: the weight is read in place
# from that address on every call. The entry does not keep the tensor alive between calls.
_RAW = collections.OrderedDict()
_RAW_MAX = 1024
RAW_DEFAULT_FIDELITY = "HiFi2"  # ttnn.linear's default for a bf16 activation without a program config


def _raw_weight(t, fidelity):
    mc = t.memory_config()
    ss = mc.shard_spec
    fid = _fid_name(fidelity if fidelity is not None else RAW_DEFAULT_FIDELITY)
    dev = t.device()
    key = (id(dev), t.buffer_address(), tuple(t.padded_shape), tuple(t.shape), t.dtype, mc.memory_layout,
           mc.buffer_type, tuple(ss.shape) if ss is not None else None, fid)
    w = _RAW.get(key)
    if w is None:
        kind = _wrap_checks(t)
        w = AutoMatmulWeight(dev, t, _op().automatmul_wrap_weight(t, fid), fid, t.dtype, kind)
        _RAW[key] = w
        if len(_RAW) > _RAW_MAX:
            _RAW.popitem(last=False)
    else:
        _RAW.move_to_end(key)
    w.W = t
    return w


def matmul(a, w, *, memory_config=None, output_tensor=None, plan=None, activation=None, math_fidelity=None,
           dtype=None, compute_kernel_config=None):
    """y = act(a @ W).

    a: ttnn tensor [..., M, K] (leading dims 1), bfloat16, TILE layout (32x32 tiles, or 8/16-row tiles for M <= 16),
       DRAM or L1 interleaved, or L1 width/height/block sharded, on w's device.
    w: AutoMatmulWeight from prepare_weight, or a plain ttnn weight [1, 1, K, N] / [K, N] on the device (TILE layout,
       bfloat16 / bfloat8_b / bfloat4_b): DRAM WIDTH_SHARDED or DRAM interleaved with N a multiple of 256, read in place
       (wrapped once and cached per buffer).
    memory_config: output placement, DRAM (default) or L1 interleaved, or L1 sharded (with a shard spec, or
       ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG for tt-metal's DRAM-sharded matmul output layout).
    output_tensor: optional preallocated output (same spec as the default output).
    plan: force a path for experiments: "2D", "BANDS", "1D", "ROWS", "P<P>c<cs>k<ks>", a band count P, or "gather"
       / "gather:P=..,cs=..,ks=..,S=.." (the L1 activation-relay program).
    activation: None, "relu", "silu", "gelu" ("gelu_approx" fast), "gelu_tanh", "tanh", "sigmoid", "relu6",
       "hardsigmoid", "hardtanh", a ttnn.UnaryOpType / ttnn.UnaryWithParam of those, or "swiglu" (a paired weight:
       silu(a @ W_gate) * (a @ W_up), [..., M, n]).
    math_fidelity: for a plain ttnn weight only (default HiFi2, as ttnn.linear with a bf16 activation).
    dtype: output dtype, ttnn.bfloat16 (default) or ttnn.float32 (the fp32 accumulator, after the activation).
    compute_kernel_config: optional, as ttnn.linear's: its math_fidelity (a plain ttnn weight; a prepared weight must
       match it) and fp32_dest_acc_en (False: a bf16 Dst and bf16 partials, the caller's accuracy choice, as tt-metal;
       without a config the Dst is fp32). A float32 output keeps the fp32 Dst.
    Returns [..., M, N] (swiglu: [..., M, n]) in dtype, TILE layout with the input's tile height."""
    raw = isinstance(w, ttnn.Tensor)
    dst_fp32 = True
    if compute_kernel_config is not None:  # ISR-7: the caller's compute config (fidelity, Dst accumulation format)
        mf = getattr(compute_kernel_config, "math_fidelity", None)
        if math_fidelity is None and mf is not None:
            math_fidelity = mf
        dst_fp32 = bool(getattr(compute_kernel_config, "fp32_dest_acc_en", True))
    if raw:
        w = _raw_weight(w, math_fidelity)
    elif not isinstance(w, AutoMatmulWeight):
        raise TypeError("w must come from ttnn.experimental.automatmul.prepare_weight or be a ttnn weight tensor")
    elif math_fidelity is not None and _fid_name(math_fidelity) != w.fidelity:
        raise ValueError(f"w was prepared with math_fidelity={w.fidelity}; prepare another copy for {math_fidelity}")
    w0 = w
    if not dst_fp32:
        w = w.with_dst(False)
    try:
        act = _act_arg(activation)
        if _is_swiglu(act) and not w.pairs:
            raise ValueError('activation="swiglu" needs a paired weight: prepare_weight(device, (W_gate, W_up), '
                             'swiglu=True)')
        y = _N.automatmul_matmul(a, w.W, w.layout, activation=act, dtype=_odt(dtype), memory_config=memory_config,
                                 output_tensor=output_tensor, plan=None if plan is None else str(plan),
                                 kernel_dir=KDIR, arg_tables=_debug.get("ARGTAB") != "0")
    finally:
        if raw:
            w.W = w0.W = None  # the cache does not keep the caller's tensor alive
    return output_tensor if output_tensor is not None else y


# ------------------------------------------------------------------------------------------------ fused decode MLP
class MLPWeight:
    """gate | up (paired, SwiGLU) and down AutoMatmulWeights of one MLP."""

    def __init__(self, gu, dn):
        if gu.n_half != dn.K:
            raise ValueError(f"hidden width {gu.n_half} (gate / up) does not match the down weight's K {dn.K}")
        self.gu, self.dn = gu, dn
        self.device = gu.device

    @property
    def last_info(self):
        return _op().automatmul_last_info(self.gu.layout)


def prepare_mlp(device, w_gate, w_up, w_down, *, dtype=ttnn.bfloat8_b, down_dtype=None, math_fidelity="LoFi",
                gu_shard_dim=None, down_shard_dim=None):
    """torch W_gate, W_up [K, n] and W_down [n, K'] (y = x @ W) -> MLPWeight for mlp(). On a mesh, column-parallel TP is
    gu_shard_dim=1, down_shard_dim=0 (each device's partial output is then reduced by the caller). One math fidelity
    for both (the fused program has one compute kernel)."""
    gu = prepare_weight(device, (w_gate, w_up), swiglu=True, dtype=dtype, math_fidelity=math_fidelity,
                        mesh_shard_dim=gu_shard_dim)
    dn = prepare_weight(device, w_down, dtype=down_dtype or dtype, math_fidelity=math_fidelity,
                        mesh_shard_dim=down_shard_dim)
    return MLPWeight(gu, dn)


def mlp(a, wm, *, memory_config=None, plan=None):
    """y = (silu(a @ W_gate) * (a @ W_up)) @ W_down. a: [1, 1, M, K] bf16 TILE, DRAM or L1 interleaved. memory_config:
    output placement (interleaved; default DRAM). plan: None (priced), "fused" or "split" (experiments)."""
    if not isinstance(wm, MLPWeight):
        raise TypeError("wm must come from automatmul.prepare_mlp")
    return _op().automatmul_mlp_call(a, wm.gu.W, wm.gu.layout, wm.dn.W, wm.dn.layout, memory_config=memory_config,
                                     plan=plan, kernel_dir=KDIR, arg_tables=_debug.get("ARGTAB") != "0")


# ------------------------------------------------------------------------------------------------ fused collectives
CollectiveWeight = getattr(_N, "AutomatmulCollectiveWeight", None)


def _per_die(weight, dim, n=4):
    """A list of n per-rank (or one per mesh die) weights as given; one tensor split into n along dim."""
    if isinstance(weight, (list, tuple)):
        return [t.float() for t in weight]
    return [t.contiguous().float() for t in weight.chunk(n, dim=dim)]


def _group_size(mesh, cluster_axis):
    """(axis, n): the collective's mesh axis (given, or the only axis longer than 1) and its group size."""
    shape = tuple(mesh.shape)
    if cluster_axis is None:
        long = [a for a in (0, 1) if shape[a] > 1]
        if len(long) != 1:
            raise ValueError(f"the mesh {shape} has two axes: pass cluster_axis")
        cluster_axis = long[0]
    return cluster_axis, shape[cluster_axis]


def prepare_ag_weight(mesh, weight, *, dtype=ttnn.bfloat8_b, math_fidelity="LoFi", swiglu=False, kbw=None, ilv=None,
                      cluster_axis=None):
    """Weight for all_gather_matmul: y_r = gather(x) @ W_r on rank r of each group of cluster_axis (QB2: the (1, 4)
    ring; a Galaxy: the 8-die columns (axis 0) or 4-die rows (axis 1) of the 8 x 4 mesh, ring or line as the fabric
    connects them). weight: [W_0 .. W_{n-1}] torch [K, N'] each, the same on every group (or one per mesh die,
    row-major), or one [K, n N'] split column-parallel; swiglu: pairs (W_gate_r, W_up_r), or (W_gate, W_up) split."""
    from ._ccl import _mesh_check

    _mesh_check(mesh)
    axis, n = _group_size(mesh, cluster_axis)
    fid = _fid_name(math_fidelity)
    if swiglu:
        if isinstance(weight, (list, tuple)) and isinstance(weight[0], (list, tuple)):
            gs, us = [p[0].float() for p in weight], [p[1].float() for p in weight]
        else:
            gs, us = _per_die(weight[0], 1, n), _per_die(weight[1], 1, n)
        return _op().automatmul_prepare_ag_swiglu_weight(mesh, [_host(t) for t in gs], [_host(t) for t in us], dtype,
                                                         fid, kbw=kbw or 0, ilv=2 if ilv is None else ilv,
                                                         cluster_axis=axis)
    return _op().automatmul_prepare_ag_weight(mesh, [_host(t) for t in _per_die(weight, 1, n)], dtype, fid,
                                              kbw=kbw or 0, ilv=2 if ilv is None else ilv, cluster_axis=axis)


def prepare_rs_weight(mesh, weight, *, dtype=ttnn.bfloat8_b, math_fidelity="LoFi", cluster_axis=None):
    """Weight for matmul_reduce_scatter: rank r of each group of cluster_axis holds the row-parallel shard W_r [K_r, N]
    (a list of n, the same on every group, or one per mesh die, row-major; or one [n K_r, N] split on K)."""
    from ._ccl import _mesh_check

    _mesh_check(mesh)
    axis, n = _group_size(mesh, cluster_axis)
    return _op().automatmul_prepare_rs_weight(mesh, [_host(t) for t in _per_die(weight, 0, n)], dtype,
                                              _fid_name(math_fidelity), cluster_axis=axis)


def all_gather_matmul(x, w, *, activation=None, path=None):
    """y_r = act(gather(x) @ W_r) on every die of the weight's groups: x [1, 1, S, K / n] per die (sharded on dim 3).
    path: None (priced), "fused" or "split"."""
    return _op().automatmul_all_gather_matmul(x, w, activation=_act_arg(activation),
                                              path=path if path is not None else _debug.get("AG_PATH"),
                                              kernel_dir=KDIR)


def matmul_reduce_scatter(x, w, *, path=None):
    """out_r = columns [r N/n, (r+1) N/n) of sum_q x_q @ W_q over the die's group: x [1, 1, S, K_r] per die. path: None (priced),
    "decoupled", "fused" or "split"."""
    return _op().automatmul_matmul_reduce_scatter(x, w, path=path if path is not None else _debug.get("RS_PATH"),
                                                  kernel_dir=KDIR)


# ------------------------------------------------------------------------------------------------ measurement tools
def calibrate_clock(*args, **kwargs):
    """The per-die clock probe that writes the contour cache the C++ planner reads (a measurement tool of the Python
    reference: _pyref._clockcal.calibrate_clock)."""
    from ._pyref._clockcal import calibrate_clock as f

    return f(*args, **kwargs)


def __getattr__(name):
    """amm._hw / amm._ccl / amm._pyref on first use (the Python implementation is imported only when asked for)."""
    if name in ("_hw", "_ccl", "_pyref"):
        import importlib

        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
