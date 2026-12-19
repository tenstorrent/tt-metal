# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""automatmul: one Blackhole matmul, out[M, N] = a[M, K] @ W[K, N], that picks its own execution per call.

    amm = ttnn.experimental.automatmul
    w = amm.prepare_weight(device, torch_w, dtype=ttnn.bfloat8_b, math_fidelity="LoFi")
    # on a mesh: prepare_weight(mesh_device, torch_w, ..., mesh_shard_dim=1) for column-parallel TP
    y = amm.matmul(a, w)                                   # a: [..., M, K] TILE, interleaved or L1 sharded
    y = amm.matmul(a, w, activation="silu")                # fused activation epilogue
    w_gu = amm.prepare_weight(device, (w_gate, w_up), swiglu=True)
    y = amm.matmul(a, w_gu, activation="swiglu")           # silu(a @ W_gate) * (a @ W_up)
    y = amm.matmul(a, w, dtype=ttnn.float32)               # the fp32 accumulator as output
    y = amm.matmul(a, w_ttnn)                              # a ttnn weight on device, read in place (README)
    y = amm.linear(x, w_ttnn, fallback=True)               # calls automatmul refuses run ttnn.linear (last_info says why)
    amm.warmup(w, [32, 128, 1024])                         # plan and build signatures before a trace capture
    amm.export_plans("plans.json", device)                 # ... and save the plans; a deployment then loads them:
    amm.import_plans("plans.json", device)                 # first calls skip planning (same tree / firmware / setup)
    amm.stats(device), amm.last_info(w)["terms"]           # counters, store size; the last plan's price terms
    y = amm.linear(x, w, bias=b, dtype=ttnn.bfloat8_b, memory_config=mc, program_config=pc, compute_kernel_config=ckc)
                                                           # ttnn.linear's arguments (SUPPORT_MATRIX.md)
    wm = amm.prepare_mlp(device, w_gate, w_up, w_down); y = amm.mlp(a, wm)
    w = amm.prepare_ag_weight(mesh, [W_0, .., W_3]); y = amm.all_gather_matmul(x, w)
    w = amm.prepare_rs_weight(mesh, [W_0, .., W_3]); y = amm.matmul_reduce_scatter(x, w)

The op is C++ (ttnn/cpp/ttnn/operations/experimental/automatmul, bound as ttnn.experimental.automatmul_*): program
configs and factories for every mode, the planner and its cost models, the clock contour, the weight preparation, the
argument tables and the fused collectives. This package is the Python face of it: argument checks, the torch-side
weight split, and the weight objects. The C++ op is the only implementation (the Python planner _pyref was removed,
DESIGN.md §2.34). See README.md.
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

__all__ = ["prepare_weight", "matmul", "linear", "AutoMatmulWeight", "input_tile_height", "prepare_mlp", "mlp",
           "MLPWeight", "prepare_ag_weight", "prepare_rs_weight", "all_gather_matmul", "matmul_reduce_scatter",
           "CollectiveWeight", "warmup", "reserve", "release", "stats", "last_info", "set_clock", "clock",
           "calibrate", "export_plans", "import_plans", "sparse_matmul",
           # GCL2 (DESIGN.md §2.52): the fused collectives at tt-metal's signatures (REL: were missing from __all__)
           "all_gather_minimal_matmul_async", "all_gather_matmul_async", "minimal_matmul_strided_reduce_scatter_async",
           "matmul_reduce_scatter_async"]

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
    "selu": ("SELU", (1.0507009873554805, 1.6732632423543772)),  # NAT round 3: (scale, alpha), tt-metal's defaults
    "softplus": ("SOFTPLUS", (1.0, 20.0)),  # NAT round 3: (beta, threshold)
    "swiglu": ("SWIGLU", ()),  # binary epilogue on a paired weight: silu(gate) * up, half the columns
}
_KACT = ("GELU", "GELU_TANH", "TANH", "SILU", "RELU6", "SIGMOID", "HARDSIGMOID", "HARDTANH", "SELU", "SOFTPLUS")
# USE (DESIGN.md §2.40): the other strings ttnn.linear(activation=...) takes (ttnn's string_to_unary_with_param,
# unary_op_utils.cpp, same parameters): not fused; run after the matmul by one ttnn.unary_chain, as ttnn.linear runs
# an activation it cannot fuse
TRAIL_STRINGS = {
    "sqrt": ("SQRT", (0.0,)), "rsqrt": ("RSQRT", (0.0,)), "exp": ("EXP", (1.0,)), "recip": ("RECIP", ()),
    "log": ("LOG", (1.0,)), "log1p": ("LOG1P", (1.0,)), "log2": ("LOG2", (1.0,)), "log10": ("LOG10", (1.0,)),
    "sin": ("SIN", ()), "cos": ("COS", ()), "cosh": ("COSH", ()), "sinh": ("SINH", ()), "abs": ("ABS", ()),
    "sign": ("SIGN", ()), "square": ("SQUARE", ()), "xielu": ("XIELU", (0.8, 0.8)), "hardmish": ("HARDMISH", ()),
    "mish": ("MISH", (0.0,)), "mish_approx": ("MISH", (1.0,)),
}


def _split_act(activation):
    """-> (the activation automatmul fuses, or None; a ttnn.UnaryWithParam run after the call, or None). USE: an
    activation outside the fused list (a TRAIL_STRINGS name, or a ttnn.UnaryOpType / UnaryWithParam of another op) is
    applied by one ttnn.unary_chain after the matmul (and its bias), as ttnn.linear does; unknown strings raise."""
    if activation is None:
        return None, None
    if isinstance(activation, str):
        name = activation.lower()
        if name in ACT_STRINGS:
            return activation, None
        if name in TRAIL_STRINGS:
            op, params = TRAIL_STRINGS[name]
            return None, ttnn.UnaryWithParam(getattr(ttnn.UnaryOpType, op), *params)
        raise ValueError(f"activation {activation!r} not supported; one of {sorted(ACT_STRINGS) + sorted(TRAIL_STRINGS)}")
    if isinstance(activation, tuple) and len(activation) == 4:
        return activation, None
    op = str(getattr(activation, "op_type", activation)).split(".")[-1].upper()
    if op in ("RELU", "SWIGLU", *_KACT):
        return activation, None
    if isinstance(activation, ttnn.UnaryWithParam):
        return None, activation
    if isinstance(activation, ttnn.UnaryOpType):
        return None, ttnn.UnaryWithParam(activation)
    raise ValueError(f"activation {activation!r} not supported")


def _f32_bits(x):
    import struct

    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def _act_arg(activation):
    """None, an activation string, ttnn.UnaryOpType, ttnn.UnaryWithParam or a key tuple (op, p0, p1, p2) -> the C++
    op's activation argument: the name, or "KEY:op:p0:p1:p2" for a parameterised form (tt-metal's
    get_activation_params, as the C++ hw::act_key)."""
    if activation is None:
        return None
    if isinstance(activation, str):
        if activation.startswith("KEY:"):  # NAT12: a C++ key as given (KEY:UNARY:... from _unary_key)
            return activation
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
    elif op == "SELU":  # NAT round 3: (scale, alpha)
        p0 = _f32_bits(p[0] if p[0] is not None else 1.0507009873554805)
        p1 = _f32_bits(p[1] if p[1] is not None else 1.6732632423543772)
    elif op == "SOFTPLUS":  # NAT round 3: (beta, threshold); the kernel's 1 / beta is derived from beta
        p0 = _f32_bits(p[0] if p[0] is not None else 1.0)
        p1 = _f32_bits(p[1] if p[1] is not None else 20.0)
    else:  # SILU
        p0, p1 = 0, 0
    return f"KEY:{op}:{p0}:{p1}:0"


def _is_swiglu(act):
    return act == "swiglu" or (act is not None and act.startswith("KEY:SWIGLU:"))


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

    terms = None  # (no price terms: the C++ planner reports mode and t_us)


class AutoMatmulWeight:
    """A weight in automatmul's layout: the device tensor (W) and its layout (AutomatmulWeightLayout: strips, die
    geometry). act / odt: the epilogue plan() prices (set per call by matmul; None / "bf16" by default)."""

    def __init__(self, device, W, layout, fidelity, wdtype, layout_kind="strips", pairs=False, n_half=None,
                 transposed=False):
        self.device, self.W, self.layout, self.fidelity = device, W, layout, fidelity
        self.transposed = transposed  # prepared from a [N, K] weight (prepare_weight(..., transpose_b=True))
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
        """What the last call on this weight ran (mode, P / cs / ks, wslot, the 1D config, ...), or None. USE: after a
        fallback, {"mode": "ttnn.linear" | "ttnn.matmul", "fallback": the refusal}; the package's own conversions
        (in0_column_offset, a following activation) lead its "io" list. USE2: "terms", the plan's price terms as its
        model reports them ({name: value}, us unless noted; README "Logging, stats and last_info"), and "t_us", the
        price."""
        extra = self.__dict__.get("_py_last")
        if extra is not None and extra.get("fallback"):
            return dict(extra)
        li = _op().automatmul_last_info(self.layout)
        if extra is not None and extra.get("io") and li is not None:
            li = dict(li)
            li["io"] = list(extra["io"]) + list(li.get("io", []))
        return li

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
        return self.with_numerics(dst_fp32, self.layout.act_exact)

    def with_numerics(self, dst_fp32, act_exact):
        """ISR-7 + CLK task 2: this weight with the numerics a caller's compute_kernel_config asks for: fp32_dest_acc_en
        (dst_fp32) and math_approx_mode=False (act_exact: tt-metal's fp32-accurate activation forms). The same device
        tensor, a layout copy with its own plans (cached on the weight)."""
        dst_fp32, act_exact = bool(dst_fp32), bool(act_exact)
        if dst_fp32 == self.layout.dst_fp32 and act_exact == self.layout.act_exact:
            return self
        cache = self.__dict__.setdefault("_dst_copies", {})
        w = cache.get((dst_fp32, act_exact))
        if w is None:
            w = copy.copy(self)
            w.layout = _op().automatmul_layout_numerics(self.layout, dst_fp32, act_exact)
            w.__dict__.pop("_dst_copies", None)
            cache[(dst_fp32, act_exact)] = w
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


def _wrap_checks(t, transposed=False, sparse=False):
    mc = t.memory_config()
    batched = any(d != 1 for d in list(t.shape)[:-2])  # NAT round 3: [..., B, K, N] (per head / per expert)
    if t.layout == ttnn.TILE_LAYOUT and list(t.tile.tile_shape) == [32, 16]:
        # NAT8 (DESIGN.md §2.73): a weight in 32x16 tiles (tt-metal's matmul takes it): read in place tile by tile by
        # the 1D / 2D programs, the output in [32, 16] tiles (the C++ wrap checks the layout: no transpose, one matrix)
        if t.dtype not in _DTYPES and t.dtype != ttnn.float32:
            raise ValueError(f"a weight in 32x16 tiles must be bfloat16 / bfloat8_b / bfloat4_b / float32, got {t.dtype}")
        if mc.buffer_type == ttnn.BufferType.L1:
            return "l1_tiles"
        return "interleaved_tiles" if mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED else "dram_tiles"
    if (sparse and batched and mc.buffer_type == ttnn.BufferType.L1 and t.layout == ttnn.TILE_LAYOUT and
            list(t.tile.tile_shape) == [32, 32]):
        # SPM2: sparse_matmul's experts in L1, interleaved or sharded in any layout (the C++ wrap checks the rest)
        return "batched"
    # NAT-4: an L1 weight (interleaved or sharded) and a float32 weight are read in place tile by tile (1D / 2D,
    # through the weight's TensorAccessor), as tt-metal's 1D / 2D programs read them
    if (not batched and t.layout == ttnn.TILE_LAYOUT and list(t.tile.tile_shape) == [32, 32] and
            (t.dtype in _DTYPES or t.dtype == ttnn.float32) and
            (mc.buffer_type == ttnn.BufferType.L1 or t.dtype == ttnn.float32)):
        if (transposed and mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED and
                mc.buffer_type == ttnn.BufferType.L1):
            raise ValueError("transpose_b=True reads an interleaved or DRAM-sharded [N, K] weight in place; convert "
                             "this L1-sharded one once with ttnn.experimental.automatmul.prepare_weight(device, w, "
                             "transpose_b=True)")
        if mc.buffer_type == ttnn.BufferType.L1 and mc.memory_layout == ttnn.TensorMemoryLayout.HEIGHT_SHARDED:
            raise ValueError("an L1 HEIGHT_SHARDED weight is not supported (tt-metal refuses it too); use L1 "
                             "interleaved, WIDTH or BLOCK_SHARDED, or ttnn.experimental.automatmul.prepare_weight(device, w)")
        return "l1_tiles" if mc.buffer_type == ttnn.BufferType.L1 else "interleaved_tiles"
    if batched and t.layout == ttnn.TILE_LAYOUT and list(t.tile.tile_shape) == [32, 32] and (
            t.dtype in _DTYPES or t.dtype == ttnn.float32) and (
            mc.buffer_type == ttnn.BufferType.DRAM or mc.memory_layout in (
                ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.TensorMemoryLayout.HEIGHT_SHARDED,
                ttnn.TensorMemoryLayout.BLOCK_SHARDED)):
        # NAT round 3: a batched weight [..., B, K, N] (per head / per expert) in DRAM, any float dtype: read in place
        # by the batched mode (L1 interleaved or sharded by batch: NWT-3 / PV; NAT6: any DRAM-sharded layout, through
        # its TensorAccessor; the C++ wrap checks the rest)
        return "batched"
    if mc.buffer_type != ttnn.BufferType.DRAM:
        raise ValueError("a ttnn weight is read in place in DRAM (interleaved or sharded in any layout) or L1 "
                         f"(interleaved, WIDTH or BLOCK_SHARDED), got {mc.buffer_type} {mc.memory_layout}; convert it "
                         "once with ttnn.experimental.automatmul.prepare_weight(device, w)")
    if t.dtype not in _DTYPES or t.layout != ttnn.TILE_LAYOUT or list(t.tile.tile_shape) != [32, 32]:
        raise ValueError("a ttnn weight is read in place only as bfloat16 / bfloat8_b / bfloat4_b in TILE layout with "
                         f"32x32 tiles, got {t.dtype} {t.layout}; convert it once with "
                         "ttnn.experimental.automatmul.prepare_weight(device, w)")
    if batched:  # NAT round 3: read in place by the batched mode (every core its own in0 / in1 sender)
        return "batched"
    # (NAT6, F15 / F16: a DRAM-sharded weight outside tt-metal's DRAM-sharded layout, and an [N, K] one under
    # transpose_b, is read tile by tile through its TensorAccessor: "dram_tiles", from the C++ layout's dsh)
    # NAT: a DRAM-interleaved weight with ceil(N / 32) % 8 != 0, or stored [N, K] (transpose_b), is read tile by tile
    # through its TensorAccessor (1D / 2D, as tt-metal reads it)
    Nt = t.padded_shape[-2 if transposed else -1] // 32
    if mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED:
        return "interleaved_tiles" if (transposed or Nt % 8) else "interleaved"
    return "dram_sharded"


def _in_place(t):
    """A device weight matmul reads where it lies: DRAM, TILE 32x32, bf16 / bf8 / bf4, [1, 1, K, N] or [K, N], and
    DRAM WIDTH_SHARDED or interleaved with ceil(N / 32) % 8 == 0."""
    mc = t.memory_config()
    if mc.buffer_type != ttnn.BufferType.DRAM or t.layout != ttnn.TILE_LAYOUT or t.dtype not in _DTYPES:
        return False
    if list(t.tile.tile_shape) != [32, 32] or any(d != 1 for d in list(t.shape)[:-2]):
        return False
    if mc.memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED:
        return True
    return mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED and (t.padded_shape[-1] // 32) % 8 == 0


def prepare_weight(device, weight, *, dtype=ttnn.bfloat8_b, math_fidelity="LoFi", mesh_shard_dim=None, swiglu=False,
                   transpose_b=False):
    """Convert a torch weight [K, N] (y = x @ W) to the automatmul layout on `device` (one die or a mesh).

    dtype: weight storage (bfloat8_b, bfloat16 or bfloat4_b). math_fidelity: "LoFi" | "HiFi2" | "HiFi4" or a
    ttnn.MathFidelity. Both are fixed per weight. On a mesh of D devices: mesh_shard_dim=None replicates W;
    1 (or -1) gives device d columns [d N / D, (d + 1) N / D) (column-parallel); 0 (or -2) rows [d K / D, (d + 1) K / D)
    (row-parallel, the caller reduces); or pass a list of D per-device [K', N'] tensors. Every per-device K must be a
    multiple of 32.
    weight may also be a ttnn weight tensor on the device, [1, 1, K, N] or [K, N] TILE (dtype taken from it):
    DRAM-sharded (WIDTH_SHARDED in DRAM over the 8 banks, the last shard may be partial) or DRAM-interleaved with N a
    multiple of 256: used in place, no copy;
    DRAM-interleaved otherwise: converted once through the host into the strip layout (single device).
    Any other device weight (L1, row-major, another sharding, fp32, ...) is converted once through the host into the
    strip layout (single device; dtype: the tensor's if bf16 / bf8 / bf4, else the dtype argument).
    Most ttnn weights need no prepare step at all: matmul / linear read them in place when passed as they are (DRAM
    interleaved or WIDTH_SHARDED, [N, K] with transpose_b, transposed 32x32 tiles, L1 interleaved / WIDTH /
    BLOCK_SHARDED, fp32, batched DRAM or L1-interleaved; README "Inputs and outputs"). Only row-major, DRAM
    HEIGHT_SHARDED (single), ND-sharded and non-32x32-tile weights need this conversion.
    swiglu=True: weight = (W_gate, W_up), torch [K, n] each (or a list of per-device pairs): one paired weight for
    matmul(a, w, activation="swiglu") = silu(a @ W_gate) * (a @ W_up).
    transpose_b=True: weight is stored [N, K] (ttnn.linear(..., transpose_b=True)); the prepared weight is its
    transpose and matmul / linear then take transpose_b=True with it. Returns an AutoMatmulWeight."""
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
        if not transpose_b and _in_place(weight):
            try:
                kind = _wrap_checks(weight)
                return AutoMatmulWeight(device, weight, N_.automatmul_wrap_weight(weight, fid), fid, weight.dtype, kind)
            except ValueError:  # a DRAM-sharded weight the programs do not read in place: converted below
                if nd > 1:
                    raise
        # converted once through the host into the strip layout
        if nd > 1:
            raise ValueError("converting a device weight that is not read in place (transpose_b, N % 256 != 0 "
                             "interleaved, L1, other layouts) is single-device only; pass the torch weight with "
                             "mesh_shard_dim instead")
        if any(d != 1 for d in list(weight.shape)[:-2]):
            raise ValueError(f"weight must be [1, 1, K, N] or [K, N], got {list(weight.shape)}: a batched second "
                             "operand is not a prepared weight: pass it to amm.matmul(a, w_batched) as it is (DRAM "
                             "interleaved / height-sharded by batch or L1 interleaved, read in place)")
        host = ttnn.to_torch(weight).reshape(weight.shape[-2], weight.shape[-1])
        wdt = weight.dtype if (weight.dtype in _DTYPES or weight.dtype == ttnn.float32) else dtype
        return prepare_weight(device, host, dtype=wdt, math_fidelity=math_fidelity, transpose_b=transpose_b)
    if transpose_b:
        if isinstance(weight, (list, tuple)):
            weight = [t.T for t in weight]
        else:
            weight = weight.T
        w = prepare_weight(device, weight, dtype=dtype, math_fidelity=math_fidelity, mesh_shard_dim=mesh_shard_dim)
        w.transposed = True
        return w
    if dtype == ttnn.float32:
        # NAT-4 / HRV: a float32 weight keeps its precision: the strip layout has no float32 tiles, so it is uploaded
        # DRAM-interleaved in float32 and read in place tile by tile (the 1D / 2D programs' TensorAccessor read, as
        # tt-metal's own programs read a float32 weight). On a mesh: replicated, or one [K', N'] part per device
        # (mesh_shard_dim, or a list of per-device tensors), as ttnn.matmul takes a float32 weight on a mesh.
        if isinstance(weight, (list, tuple)):
            parts = [t.contiguous().float() for t in weight]
            if len(parts) != nd:
                raise ValueError(f"need {nd} per-device weights, got {len(parts)}")
        elif weight.dim() != 2:
            raise ValueError(f"weight must be [K, N], got {tuple(weight.shape)}")
        elif nd == 1 or mesh_shard_dim is None:
            parts = None
        else:
            dim = mesh_shard_dim % 2
            if weight.shape[dim] % nd:
                raise ValueError(f"dim {dim} of {tuple(weight.shape)} does not split over {nd} devices")
            parts = [t.contiguous().float() for t in weight.chunk(nd, dim=dim)]
        k = (parts[0] if parts is not None else weight).shape[0]
        if k % 32:
            raise ValueError(f"per-device K = {k} must be a multiple of 32")
        kw = dict(dtype=ttnn.float32, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        if parts is not None:
            import torch

            W = ttnn.from_torch(torch.stack(parts), mesh_mapper=ttnn.ShardTensorToMesh(device, dim=0), **kw)
        elif nd > 1:
            W = ttnn.from_torch(weight.contiguous().float(), mesh_mapper=ttnn.ReplicateTensorToMesh(device), **kw)
        else:
            W = ttnn.from_torch(weight.contiguous().float(), **kw)
        return AutoMatmulWeight(device, W, N_.automatmul_wrap_weight(W, fid), fid, ttnn.float32, _wrap_checks(W))
    if dtype not in _DTYPES:
        raise ValueError(f"dtype must be bfloat16, bfloat8_b, bfloat4_b or float32, got {dtype}")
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


# Raw ttnn weights passed to matmul: wrapped once (in place) and cached per tensor spec. NWT R3 (2026-12-16): the key
# is everything the wrapper (its checks, layout and plans) depends on, and not the buffer address: device, logical and
# padded shape, dtype, layout (TILE / ROW_MAJOR), tile shape and transpose, the whole memory config (layout, buffer type,
# shard grid / shape / orientation, ND shard spec), fidelity and transpose_b. The layout and its plans never depend on
# the address (interleaved pages start at bank 0 whatever the address; a sharded buffer's pages follow its spec), and
# the call takes the address from the tensor it is given (the program factory patches it through the io slots; the
# program cache key carries no address: native_launch_hash). So a runtime second operand re-allocated every call
# (attention, GDN state, MoE combine) and every same-spec weight of a model share one entry: one wrap and one plan per
# call signature instead of one per address (the per-address key re-planned every call: milliseconds, slower than
# tt-metal; DROPIN_AUDIT item 21). The entry does not keep the tensor alive between calls.
_RAW = collections.OrderedDict()
_RAW_MAX = 1024
RAW_DEFAULT_FIDELITY = "HiFi2"  # ttnn.linear's default for a bf16 activation without a program config


def _mesh_key(dev):
    """GCL4: a device's identity for the weight caches: the MeshDevice's own id (MeshDevice::id(), never reused by a
    later mesh). The Python object's id() was the key before, and CPython reuses it: a mesh opened after another was
    closed hit the closed mesh's wrapped weights (REL2 291754 / 291817: "prepared on mesh 6, the input is on mesh 13")."""
    try:
        return ("mesh", int(dev.id()))
    except Exception:  # noqa: BLE001  (a device object without an id: its Python identity)
        return ("obj", id(dev))


def _raw_key(t, fid, transposed=False, sparse=False):
    """_RAW's key of a raw weight tensor (see above). fid: the fidelity name. sparse: sparse_matmul's wrap (SPM2)."""
    mc = t.memory_config()
    ss = mc.shard_spec
    return (_mesh_key(t.device()), tuple(t.padded_shape), tuple(t.shape), t.dtype, mc.memory_layout,
            mc.buffer_type, tuple(ss.shape) if ss is not None else None, fid, bool(transposed), t.layout,
            tuple(t.tile.tile_shape), bool(t.tile.transpose_within_face), str(mc), bool(sparse))


def _raw_weight(t, fidelity, transposed=False, sparse=False):
    fid = _fid_name(fidelity if fidelity is not None else RAW_DEFAULT_FIDELITY)
    dev = t.device()
    key = _raw_key(t, fid, transposed, sparse)
    w = _RAW.get(key)
    if w is not None and getattr(w, "_mesh_key", None) != key[0]:  # GCL4: an entry of another mesh: wrapped again
        w = None
    if w is None:
        kind = _wrap_checks(t, transposed, sparse)
        lay = (_op().automatmul_wrap_weight(t, fid, bool(transposed), sparse=True) if sparse else
               _op().automatmul_wrap_weight(t, fid, bool(transposed)))
        if kind == "dram_sharded" and getattr(lay, "dsh", False):
            kind = "dram_tiles"  # NAT6: read tile by tile through the accessor
        w = AutoMatmulWeight(dev, t, lay, fid, t.dtype, kind, transposed=bool(transposed))
        w._mesh_key = key[0]
        _RAW[key] = w
        if len(_RAW) > _RAW_MAX:
            _RAW.popitem(last=False)
    else:
        _RAW.move_to_end(key)
    w.W = t
    return w


_IO_LOGGED = set()  # USE2: the package's own conversions, logged once per kind


def _log_io(entries):
    """USE2 (DESIGN.md §2.51): a conversion the package ran around the call (a slice, an activation after it), logged once
    per kind (the C++ op logs its own); last_info()["io"] lists every call's."""
    for e in entries:
        kind = e.split(" by ")[0].split("=")[0] if e.startswith("in0_column_offset") else e
        if kind in _IO_LOGGED or len(_IO_LOGGED) > 512:
            continue
        _IO_LOGGED.add(kind)
        from loguru import logger

        logger.info(f"automatmul: a converted call (one ttnn op): {e} (logged once per kind; last_info()['io'] lists "
                    "each call's)")


def _ckc_fidelity(ckc):
    f = getattr(ckc, "math_fidelity", None) if ckc is not None else None
    return None if f is None else _fid_name(f)


# USE (DESIGN.md §2.40): the opt-in fallback. Off by default (no silent conversion to another op): fallback=True on the
# call, or AMM_FALLBACK=1 in the environment for every call that does not pass fallback.
FALLBACK_ENV = "AMM_FALLBACK"
_FB_LOGGED = set()  # (reason, shapes) logged once
_LAST_RAW = collections.OrderedDict()  # raw weight (device, address) -> what its last call ran (last_info(tensor))


_ENV_FALSE = ("", "0", "false", "no", "off")
_ENV_TRUE = ("1", "true", "yes", "on")


def _env_bool(name, default=False):
    """REL (DESIGN.md §2.40): a boolean environment switch. Unset: default; "", 0, false, no, off (any case): False;
    1, true, yes, on: True; anything else raises ValueError naming the variable (AMM_FALLBACK=false used to turn the
    fallback on: every value but "" / "0" did)."""
    v = os.environ.get(name)
    if v is None:
        return default
    t = v.strip().lower()
    if t in _ENV_FALSE:
        return False
    if t in _ENV_TRUE:
        return True
    raise ValueError(f"automatmul: {name}={v!r} is not a boolean (use 1 / true / yes / on or 0 / false / no / off)")


def _fallback_on(fallback):
    if fallback is None:
        return _env_bool(FALLBACK_ENV)
    return bool(fallback)


def _same_act(x, y):
    try:
        return _act_arg(x) == _act_arg(y)
    except ValueError:
        return str(x).lower() == str(y).lower()


def _raw_slot(t):
    return (_mesh_key(t.device()), t.buffer_address())


def _note_raw(t, info):
    k = _raw_slot(t)
    _LAST_RAW[k] = info
    _LAST_RAW.move_to_end(k)
    if len(_LAST_RAW) > _RAW_MAX:
        _LAST_RAW.popitem(last=False)


def _to_ttnn(err, a, w, kw, linear_call):
    """The fallback: the call as ttnn.linear (bias, in0_column_offset or amm.linear) or ttnn.matmul, with the caller's
    own arguments; recorded on the weight (last_info) and logged once per refusal and shapes."""
    if isinstance(w, AutoMatmulWeight):
        if w.layout_kind == "strips" or w.pairs or w.W is None:
            raise ValueError(f"{err} [fallback: this weight is in automatmul's own layout (prepare_weight from torch "
                             "or a SwiGLU pair), which ttnn cannot read; keep the ttnn weight for the fallback]") from err
        wt = w.W
    else:
        wt = w
    reason = f"{type(err).__name__}: {err}"
    tkw = {k: kw[k] for k in ("memory_config", "dtype", "program_config", "activation", "compute_kernel_config",
                              "core_grid", "output_tile", "global_cb", "sub_device_id") if kw.get(k) is not None}
    out = kw.get("output_tensor") if kw.get("output_tensor") is not None else kw.get("optional_output_tensor")
    if out is not None:
        tkw["optional_output_tensor"] = out
    if kw.get("transpose_a"):
        tkw["transpose_a"] = True
    if kw.get("transpose_b"):
        tkw["transpose_b"] = True
    if kw.get("prefetcher_pipes"):
        tkw["prefetcher_pipes"] = kw["prefetcher_pipes"]
    if kw.get("math_fidelity") is not None and "compute_kernel_config" not in tkw:  # (automatmul's own argument)
        tkw["compute_kernel_config"] = ttnn.init_device_compute_kernel_config(
            a.device().arch(), math_fidelity=getattr(ttnn.MathFidelity, _fid_name(kw["math_fidelity"])),
            fp32_dest_acc_en=True)
    tkw.update(kw.get("extra") or {})
    use_linear = linear_call or kw.get("bias") is not None or kw.get("in0_column_offset") is not None
    if use_linear:
        y = ttnn.linear(a, wt, bias=kw.get("bias"), in0_column_offset=kw.get("in0_column_offset"), **tkw)
    else:
        y = ttnn.matmul(a, wt, **tkw)
    info = {"mode": "ttnn.linear" if use_linear else "ttnn.matmul", "fallback": reason, "io": []}
    if isinstance(w, AutoMatmulWeight):
        w._py_last = info
    else:
        _note_raw(w, info)
    sig = (reason, tuple(a.shape), tuple(wt.shape))
    if sig not in _FB_LOGGED:
        if len(_FB_LOGGED) > 4096:
            _FB_LOGGED.clear()
        _FB_LOGGED.add(sig)
        from loguru import logger

        logger.warning(f"automatmul: fallback to {info['mode']} for a {list(a.shape)} x {list(wt.shape)} call: {reason}")
    return y


def matmul(a, w, *, memory_config=None, output_tensor=None, plan=None, activation=None, math_fidelity=None,
           dtype=None, bias=None, transpose_a=False, transpose_b=False, program_config=None,
           compute_kernel_config=None, core_grid=None, output_tile=None, optional_output_tensor=None, global_cb=None,
           sub_device_id=None, prefetcher_pipes=None, in0_column_offset=None, fallback=None, **kwargs):
    """y = act(a @ W + bias): ttnn.matmul / ttnn.linear's arguments, planned and run by the C++ op (no tuning).

    a: ttnn tensor [..., M, K] on w's device. Native: bfloat16 / bfloat8_b / bfloat4_b / float32 in TILE 32x32
       (bf16 / bf8 / bf4 also 16x32 tiles up to 256 rows, bf16 8x32 tiles at M <= 32), DRAM or L1 interleaved, or L1
       width/height/block sharded (ROW_MAJOR or COL_MAJOR) at any M. Converted by one ttnn op first: fp32 in tiny tiles
       (typecast), ROW_MAJOR (tilized), DRAM sharded or an ND shard spec (made interleaved; tt-metal's matmul refuses
       those), bf16 / fp32 16x32 tiles above 256 rows (retiled). Block-float 8x32 tiles are refused, as by tt-metal.
       Leading dims against the one weight are folded into M (a view, no copy).
    w: AutoMatmulWeight from prepare_weight, or a plain ttnn weight read in place (TILE, 32x32 tiles, also stored
       transposed): bf16 / bf8 / bf4 / fp32, DRAM WIDTH_SHARDED or DRAM interleaved (any N; [N, K] with transpose_b),
       L1 interleaved / WIDTH / BLOCK_SHARDED (an L1 HEIGHT_SHARDED weight is refused, as by tt-metal), K padded to
       whole tiles as tt-metal; batched [..., B, K, N] in DRAM (interleaved or height-sharded by batch) or L1
       interleaved (a batched operand L1-sharded by batch, attention P V's V, is refused for now: NWT-3). Wrapped once
       per tensor spec (not address), so a runtime operand re-allocated every call is planned once. Row-major, DRAM
       HEIGHT_SHARDED (single), ND-sharded and non-32x32-tile weights: prepare_weight(device, w) once.
    memory_config: output placement (default DRAM interleaved). L1 interleaved / L1 sharded native; DRAM sharded and
       ND shard specs are converted from an interleaved result.
    dtype: output dtype; None = a's dtype, as ttnn.matmul. bfloat16 / float32 / bfloat8_b / bfloat4_b packed by the
       kernels (block-float in 32x32 and 16x32 tiles; a bias added after the call: typecast after; 8x32 tiles:
       refused, as ttnn.typecast writes past its buffer on tiny tiles).
    output_tensor / optional_output_tensor: a preallocated output (written in place when it is the default output's
       spec, else filled by a copy).
    activation: fused into the kernels: "relu", "silu", "gelu" ("gelu_approx" fast), "gelu_tanh", "tanh", "sigmoid",
       "sigmoid_approx", "relu6", "hardsigmoid", "hardtanh", "selu", "softplus", a ttnn.UnaryOpType /
       ttnn.UnaryWithParam of those, or "swiglu" (a paired weight). NAT12: every other ttnn.linear activation
       (TRAIL_STRINGS: "exp", "sqrt", "mish", ...; or any UnaryOpType / UnaryWithParam ttnn's unary ops run) is fused
       too, by tt-metal's own SFPU op on the final Dst tiles (after the bias): no op after the call (ttnn.linear runs
       it as a separate ttnn.unary_chain).
       program_config.fused_activation is taken when activation is None.
    bias: act(a W + b), as ttnn.linear: fused into the kernels (BANDS, GATHER, 2D, 1D); added by one ttnn op after the
       call otherwise (ROWS, SwiGLU, a full [M, N] bias).
    transpose_a: a is [..., K, M]: read in place by the 1D / 2D programs (swapped tile strides, tiles transposed in
       compute, as tt-metal) for an interleaved 32x32-tile input of one batch with an interleaved output; otherwise
       transposed first (ttnn.transpose). transpose_b: a plain [N, K] weight read in place, or a prepared one.
    math_fidelity / compute_kernel_config.math_fidelity: a plain ttnn weight's fidelity (default HiFi2, as
       ttnn.linear); a prepared weight's must match. compute_kernel_config.fp32_dest_acc_en (ISR-7): False runs a bf16
       Dst and bf16 partials (the caller's accuracy choice, as tt-metal; a float32 output keeps the fp32 Dst); without
       a config the Dst is fp32. compute_kernel_config.math_approx_mode (CLK, DESIGN.md §2.47): False runs tt-metal's
       fp32-accurate SFPU forms for a fused activation (as ttnn.linear with that config); True, or no config, runs
       automatmul's form-H code for silu, sigmoid, gelu, gelu_tanh and swiglu on a bf16 (or bf8 / bf4) output (within 1
       bf16 ulp of fp32-accurate: at least as accurate as tt-metal's approximate forms, and as its accurate ones within
       that ulp). packer_l1_acc, dst_full_sync_en: accepted and ignored. K is accumulated in automatmul's own K blocks:
       results are not bit-exact with ttnn but are as accurate or more against fp32 (README "Numerics").
    program_config: on the whole grid, fused_activation and untilize_out (a row-major output: to_layout after the
       call) are used; the tuning fields (blocking, subblocks, per_core_*, num_workers_per_dram_bank, hop_cores, ...)
       are ignored, as automatmul plans the grid and blocking itself. USE: a config whose
       compute_with_storage_grid_size is smaller than the device's worker grid is refused (ValueError; the cores it
       leaves free would be used) unless a sub_device_id is passed. core_grid (USE): refused (ValueError): automatmul
       plans its own grid; a rectangular sub_device_id keeps it on a rectangle, ttnn.matmul runs on a given grid.
       output_tile: must be the output's tile (the input's tile height x the weight's tile width: 32, or 16 for a weight in
       32x16 tiles) or None.
    sub_device_id: planned and run on that sub-device's worker rectangle (1D / 2D programs; NAT-4).
    global_cb (GCB, DESIGN.md 2.64): tt-metal's DRAM-prefetcher call, served natively: w is the prefetcher's DRAM
       weight (shape and dtype; its data arrives through global_cb from ttnn.dram_prefetcher), a is L1 width-sharded on
       the ring (global_cb's receivers, shard i = K block i), memory_config L1 width-sharded on the ring (tt-metal's
       gather_in0 contract); program_config's blocking is ignored as everywhere. automatmul's program reads the global
       CB in place and hands each page back to the prefetcher as soon as it is consumed.
    prefetcher_pipes (PIPE, DESIGN.md 2.74): tt-metal's PrefetcherPipe transport, served natively with the
       MatmulMultiCoreReuseMultiCast1DProgramConfig tt-metal requires (gather_in0 or mcast_in0): w is the weight the
       pipes' producer reads (shape and dtype), the weight's K blocks arrive over the pipes, each entry handed back as
       soon as compute has drained it. An empty prefetcher_pipes (ttnn's default) is accepted.
    in0_column_offset (USE; NAT5): a's K columns start at this tile-aligned column of a wider interleaved TILE a
       (ttnn.linear's argument): read in place (the in0 readers' row stride is a's width), no copy.
    fallback (USE, DESIGN.md §2.40): True runs a call automatmul refuses (ValueError / TypeError / NotImplementedError,
       an unknown keyword argument included) as ttnn.linear (with a bias, in0_column_offset, or from amm.linear) or
       ttnn.matmul with the same arguments; last_info then reads {"mode": "ttnn.linear" | "ttnn.matmul", "fallback":
       the refusal} and the refusal is logged once. None: the AMM_FALLBACK environment switch (default off). Needs a
       weight ttnn can read (a ttnn tensor, or prepare_weight of one read in place). A trace-capture refusal never
       falls back.
    plan: force a path for experiments: "2D", "BANDS", "1D", "ROWS", "P<P>c<cs>k<ks>", a band count P, or "gather"
       / "gather:P=..,cs=..,ks=..,S=.." (the L1 activation-relay program).
    A call signature first seen inside a trace capture raises ValueError: warm it up first (warmup()).
    Returns [..., M, N] (swiglu: [..., M, n]) in dtype, TILE layout with the input's tile height. See SUPPORT_MATRIX.md."""
    linear_call = bool(kwargs.pop("_linear", False))
    # GCL4 (two-tensor input, private): a is the K prefix and _a2 the K suffix of an activation concatenated over K
    # (tt-metal's two-tensor reduce-scatter x), read in place by the 2D program's own in0 sender; never falls back
    a2 = kwargs.pop("_a2", None)
    kw = dict(memory_config=memory_config, output_tensor=output_tensor, activation=activation,
              math_fidelity=math_fidelity, dtype=dtype, bias=bias, transpose_a=transpose_a, transpose_b=transpose_b,
              program_config=program_config, compute_kernel_config=compute_kernel_config, core_grid=core_grid,
              output_tile=output_tile, optional_output_tensor=optional_output_tensor, global_cb=global_cb,
              sub_device_id=sub_device_id, prefetcher_pipes=prefetcher_pipes, in0_column_offset=in0_column_offset,
              extra=kwargs)
    try:
        if kwargs:
            raise TypeError(f"automatmul: unknown argument(s) {sorted(kwargs)} (pass fallback=True to run such a call "
                            "as ttnn.linear / ttnn.matmul)")
        return _matmul(a, w, plan=plan, linear_call=linear_call, a2=a2,
                       **{k: v for k, v in kw.items() if k != "extra"})
    except (ValueError, TypeError, NotImplementedError) as e:
        if not _fallback_on(fallback) or "trace capture" in str(e) or a2 is not None:
            raise
        return _to_ttnn(e, a, w, kw, linear_call)


def _grid_xy(g):
    if g is None:
        return None
    if hasattr(g, "x") and hasattr(g, "y"):
        return int(g.x), int(g.y)
    x, y = tuple(g)
    return int(x), int(y)


def _check_config_grid(a, program_config, sub_device_id):
    """USE (DESIGN.md §2.40, user decision 2026-12-16): a program_config whose grid (compute_with_storage_grid_size)
    is smaller than the device's worker grid is refused: automatmul plans its own grid over the whole device, so the
    cores the caller meant to leave free would be used. The config's tuning fields (blocking, subblocks, per_core_*,
    num_workers_per_dram_bank, hop_cores, ...) are ignored; fused_activation and untilize_out are taken. With a
    sub_device_id the sub-device's rectangle already confines the programs: no check."""
    if program_config is None or sub_device_id is not None:
        return
    g = _grid_xy(getattr(program_config, "compute_with_storage_grid_size", None))
    if g is None:
        return
    d = a.device().compute_with_storage_grid_size()
    if g[0] < d.x or g[1] < d.y:
        raise ValueError(
            f"automatmul: program_config.compute_with_storage_grid_size {g} is smaller than the device's {d.x} x {d.y} "
            "worker grid: automatmul plans its own grid over the whole device, so the cores the config leaves free "
            "would be used. Pass a rectangular sub_device_id to keep it on those cores, use ttnn.matmul / ttnn.linear "
            "(or fallback=True), or give a config on the whole grid (its blocking fields are ignored either way)")


def _matmul(a, w, *, memory_config, output_tensor, plan, activation, math_fidelity, dtype, bias, transpose_a,
            transpose_b, program_config, compute_kernel_config, core_grid, output_tile, optional_output_tensor,
            global_cb, sub_device_id, in0_column_offset, prefetcher_pipes=None, linear_call=False, a2=None):
    if a2 is not None and (prefetcher_pipes or global_cb is not None):  # GCL4: the two-tensor input is 2D's
        raise ValueError("automatmul: a two-tensor input (concatenated over K) is not served with global_cb / "
                         "prefetcher_pipes")
    if core_grid is not None:  # USE (user decision, 2026-12-16): not ignored silently
        raise ValueError("automatmul: core_grid is not supported: automatmul plans its own grid over the whole device. "
                         "To keep it on a rectangle of cores, pass a rectangular sub_device_id (planned and run on that "
                         "sub-device's workers); to run on exactly this grid, use ttnn.matmul / ttnn.linear (or "
                         "fallback=True)")
    if prefetcher_pipes and global_cb is not None:  # (as tt-metal: alternative weight transports)
        raise ValueError("automatmul: global_cb and prefetcher_pipes are alternative weight transports; pass one")
    if global_cb is None and not prefetcher_pipes:  # GCB / PIPE: the pipes' receivers fix the cores, not the planner
        _check_config_grid(a, program_config, sub_device_id)
    if optional_output_tensor is not None:
        if output_tensor is not None and output_tensor is not optional_output_tensor:
            raise ValueError("pass one of output_tensor / optional_output_tensor")
        output_tensor = optional_output_tensor
    fused = getattr(program_config, "fused_activation", None) if program_config is not None else None
    if fused is not None:
        if activation is None:
            activation = fused
        elif not _same_act(activation, fused):
            raise ValueError(f"activation={activation!r} and program_config.fused_activation={fused!r} differ")
    activation, trail = _split_act(activation)  # trail: an op the pack-thread epilogue lacks (NAT12: KEY:UNARY, fused)
    ckc_fid = _ckc_fidelity(compute_kernel_config)
    if math_fidelity is not None and ckc_fid is not None and _fid_name(math_fidelity) != ckc_fid:
        raise ValueError(f"math_fidelity={math_fidelity} and compute_kernel_config.math_fidelity={ckc_fid} differ")
    fidelity = math_fidelity if math_fidelity is not None else ckc_fid
    dst_fp32, act_exact = True, False
    if compute_kernel_config is not None:  # ISR-7: the caller's Dst accumulation format
        dst_fp32 = bool(getattr(compute_kernel_config, "fp32_dest_acc_en", True))
        # CLK task 2: math_approx_mode=False -> tt-metal's fp32-accurate activation forms (form H otherwise); only a
        # call with a fused activation gets its own layout copy (without one the programs are the same)
        act_exact = activation is not None and not bool(getattr(compute_kernel_config, "math_approx_mode", True))
    if prefetcher_pipes:  # PIPE (GCB3, DESIGN.md 2.74): the weight arrives over tt-metal PrefetcherPipes
        return _pipe_matmul(a, w, list(prefetcher_pipes), program_config, activation=activation, trail=trail,
                            fidelity=fidelity, dst_fp32=dst_fp32, act_exact=act_exact, dtype=dtype, bias=bias,
                            transpose_a=transpose_a, transpose_b=transpose_b, memory_config=memory_config,
                            output_tensor=output_tensor, sub_device_id=sub_device_id,
                            in0_column_offset=in0_column_offset, output_tile=output_tile, linear_call=linear_call)
    if global_cb is not None:  # GCB (DESIGN.md 2.64): the weight arrives through tt-metal's prefetcher
        return _gcb_matmul(a, w, global_cb, activation=activation, trail=trail, fidelity=fidelity, dst_fp32=dst_fp32,
                           act_exact=act_exact, dtype=dtype, bias=bias, transpose_a=transpose_a,
                           transpose_b=transpose_b, memory_config=memory_config, output_tensor=output_tensor,
                           sub_device_id=sub_device_id, in0_column_offset=in0_column_offset,
                           untilize_out=getattr(program_config, "untilize_out", False), output_tile=output_tile)
    raw = isinstance(w, ttnn.Tensor)
    t_raw = w
    if raw:
        w = _raw_weight(w, fidelity, bool(transpose_b))  # NAT: an [N, K] weight is read in place (tile transpose)
    elif not isinstance(w, AutoMatmulWeight):
        raise TypeError("w must come from ttnn.experimental.automatmul.prepare_weight or be a ttnn weight tensor")
    else:
        if fidelity is not None and _fid_name(fidelity) != w.fidelity:
            raise ValueError(f"w was prepared with math_fidelity={w.fidelity}; prepare another copy for {fidelity}")
        if bool(transpose_b) != w.transposed:
            raise ValueError(f"transpose_b={bool(transpose_b)} but w was prepared with transpose_b={w.transposed}")
    w0 = w
    if not dst_fp32 or act_exact:
        w = w.with_numerics(dst_fp32, act_exact)
    py_io = []
    try:
        act = _act_arg(activation)
        if _is_swiglu(act) and not w.pairs:
            raise ValueError('activation="swiglu" needs a paired weight: prepare_weight(device, (W_gate, W_up), '
                             'swiglu=True)')
        # (NAT6, F13: a bfloat4_b output is taken; tt-metal's linear writes bf4 and runs unary_chain on it, exabox
        # 291640; NAT12 applies the op to the fp32 result before the bf4 pack)
        if trail is not None and not _unary_after(trail):  # NAT12: fused natively (tt-metal's SFPU op on the final
            act = _unary_key(trail)                          # Dst tiles), no unary_chain
            trail = None
        if trail is not None and _is_swiglu(act):
            raise ValueError(f"activation {trail} runs after the call (ttnn.unary_chain), which takes no SwiGLU pair")
        if output_tile is not None:
            th = a.tile.tile_shape[0] if a.layout == ttnn.TILE_LAYOUT else 32
            tw = int(getattr(w.layout, "tw", 32))  # NAT8: [th, 16] with a weight in 32x16 tiles (tt-metal's output tile)
            if list(output_tile.tile_shape) != [th, tw]:
                raise ValueError(f"output_tile {list(output_tile.tile_shape)} unsupported: the output takes the "
                                 f"input's tile height and the weight's tile width ([{th}, {tw}])")
        coff = None
        if in0_column_offset is not None:  # NAT5: ttnn.linear's wider-input read, read in place by 1D / 2D
            coff = int(in0_column_offset)
            mc = a.memory_config()
            if (transpose_a or coff < 0 or coff % 32 or mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED or
                    a.layout != ttnn.TILE_LAYOUT or coff + w.K > a.padded_shape[-1]):
                raise ValueError(f"in0_column_offset={in0_column_offset} needs a tile-aligned offset into an "
                                 f"interleaved TILE input of width >= offset + K ({coff} + {w.K}) and no transpose_a "
                                 "(as ttnn.linear)")
        out_mm = output_tensor if trail is None else None
        if trail is not None:  # NAT13: LGAMMA (_UNARY_AFTER), as ttnn.linear
            py_io.append(f"activation {trail} after the call by ttnn.unary_chain (no one-tile SFPU form; as ttnn.linear)")
        # NAT12b: program_config.untilize_out -> a row-major output written by the programs (C++: 1D / 2D; elsewhere
        # converted after, recorded in last_info io); tt-metal's own untilize_out is wrong on BH
        # (as tt-metal: ttnn.linear builds its MatmulParams with untilize_out false, so only ttnn.matmul honours it;
        # GCB4, QB2 292977)
        untilize = (output_tensor is None and not linear_call and
                    bool(getattr(program_config, "untilize_out", False)))
        if untilize and int(getattr(w.layout, "tw", 32)) != 32:  # NAT8: no untilize of [32, 16] tiles (wrong on BH)
            raise ValueError("program_config.untilize_out with a weight in 32x16 tiles is not supported (ttnn's untilize "
                             "of 32x16 tiles is wrong on Blackhole; DESIGN.md 2.73)")
        untilize_after = untilize and trail is not None  # (NAT13: LGAMMA's unary_chain runs on the tiled result)
        if untilize_after:
            py_io.append("out: program_config.untilize_out -> row-major by ttnn.to_layout after the activation's "
                         "unary_chain")
        w._py_last = w0._py_last = {"io": py_io} if py_io else None
        if py_io:
            _log_io(py_io)
        y = _op().automatmul_matmul(a, w.W, w.layout, activation=act, dtype=dtype, memory_config=memory_config,
                                    output_tensor=out_mm, plan=None if plan is None else str(plan),
                                    kernel_dir=KDIR, arg_tables=_debug.get("ARGTAB") != "0", bias=bias,
                                    transpose_a=bool(transpose_a), sub_device_id=sub_device_id,
                                    in0_column_offset=coff, untilize_out=untilize and not untilize_after, a2=a2)
        if trail is not None:
            z = ttnn.unary_chain(y, [trail], memory_config=y.memory_config(), output_tensor=output_tensor)
            ttnn.deallocate(y)
            y = z
        if untilize_after:
            z = ttnn.to_layout(y, ttnn.ROW_MAJOR_LAYOUT)
            ttnn.deallocate(y)
            y = z
    finally:
        if raw:
            w.W = w0.W = None  # the cache does not keep the caller's tensor alive
            _note_raw(t_raw, w)  # (NAT5: the weight that ran: a numerics copy has its own plans and last call)
    if output_tensor is not None:
        return output_tensor
    return y


def _gcb_matmul(a, w, global_cb, *, activation, trail, fidelity, dst_fp32, act_exact, dtype, bias, transpose_a,
                transpose_b, memory_config, output_tensor, sub_device_id, in0_column_offset, untilize_out, output_tile):
    """GCB (DESIGN.md 2.64): tt-metal's gather_in0 + global_cb call. The weight w is the prefetcher's DRAM tensor (its
    shape and dtype only: the data arrives through global_cb from ttnn.dram_prefetcher); the activation is L1
    width-sharded on the ring cores (global_cb's receivers), the output L1 width-sharded on the ring. What tt-metal's
    gather_in0 refuses (a bias, transpose_a / transpose_b) is refused; a prepared AutoMatmulWeight is refused (the data
    is the prefetcher's)."""
    if not (hasattr(global_cb, "receiver_cores") and hasattr(global_cb, "size")):
        raise ValueError(f"automatmul: global_cb must be a ttnn global circular buffer (ttnn.create_global_circular_buffer), "
                         f"got {type(global_cb).__name__}")
    if isinstance(w, AutoMatmulWeight):
        raise ValueError("automatmul: global_cb takes the prefetcher's ttnn weight tensor (its data arrives through the "
                         "global CB), not a prepared AutoMatmulWeight")
    if not isinstance(w, ttnn.Tensor):
        raise TypeError("w must be a ttnn weight tensor with global_cb")
    if bias is not None or transpose_a or transpose_b or in0_column_offset is not None:
        raise ValueError("automatmul: global_cb with a bias, transpose_a, transpose_b or in0_column_offset is not "
                         "supported (tt-metal's gather_in0 refuses them too)")
    if output_tile is not None and list(output_tile.tile_shape) != [32, 32]:
        raise ValueError(f"automatmul: global_cb: output_tile {list(output_tile.tile_shape)} unsupported (32x32 tiles)")
    act = _act_arg(activation)
    if _is_swiglu(act):
        raise ValueError('automatmul: global_cb: activation="swiglu" needs automatmul\'s paired weight')
    if trail is not None and not _unary_after(trail):  # NAT12: fused natively (tt-metal's SFPU op on the final Dst
        act = _unary_key(trail)                          # tiles), no unary_chain
        trail = None
    out_mm = output_tensor if trail is None else None
    y, info = _op().automatmul_gcb_matmul(
        a, w, global_cb, activation=act, dtype=dtype, memory_config=memory_config, output_tensor=out_mm,
        fidelity=_fid_name(fidelity) if fidelity is not None else "HiFi2", dst_fp32=bool(dst_fp32),
        act_exact=bool(act_exact), kernel_dir=KDIR, sub_device_id=sub_device_id)
    io = []
    if trail is not None:  # NAT13: LGAMMA (_UNARY_AFTER), as ttnn.linear
        z = ttnn.unary_chain(y, [trail], memory_config=y.memory_config(), output_tensor=output_tensor)
        ttnn.deallocate(y)
        y = z
        io.append(f"activation {trail} after the call by ttnn.unary_chain (no one-tile SFPU form; as ttnn.linear)")
    if untilize_out:  # tt-metal's 1D config with a row-major output
        r = ttnn.to_layout(y, ttnn.ROW_MAJOR_LAYOUT)
        ttnn.deallocate(y)
        y = r
        io.append("untilize_out: ttnn.to_layout after the call (converted)")
    info = dict(info)
    info["io"] = io
    _note_raw(w, info)
    if output_tensor is not None and trail is None and not untilize_out:
        return output_tensor
    return y


# NAT13 (DESIGN.md "Dedicated-kernel ops"): ttnn unary ops with no one-tile SFPU form (tt-metal's unary program runs
# LGAMMA with its own five-Dst-tile kernel): run after the call by one ttnn.unary_chain, as ttnn.linear runs every
# activation; every other UnaryOpType is fused (hw::unary_act_defines; the other dedicated-kernel ops as one-tile chains)
_UNARY_AFTER = ("LGAMMA",)


def _unary_after(u):
    op = getattr(u, "op_type", u)
    return str(op).split(".")[-1].upper() in _UNARY_AFTER


def _unary_key(u):
    """GCB4 (DESIGN.md 2.74 "Native epilogue"): a ttnn.UnaryWithParam automatmul's own epilogue does not implement ->
    the C++ key KEY:UNARY:p0:p1:p2 (p0 = UnaryOpType | parameter count << 16, p1 / p2 = the parameters' fp32 bits): the
    pipe programs run tt-metal's SFPU op for it on the final Dst tiles."""
    params = [float(x) for x in (getattr(u, "params", ()) or ())]
    if len(params) > 2:
        raise ValueError(f"automatmul: activation {u} has more than two parameters")
    bits = [_f32_bits(x) for x in params] + [0, 0]
    op = u.op_type
    op = int(op.value) if hasattr(op, "value") else int(op)  # (a nanobind enum: .value, not int())
    return "KEY:UNARY:%d:%d:%d" % (op | (len(params) << 16), bits[0], bits[1])


def _pipe_matmul(a, w, pipes, program_config, *, activation, trail, fidelity, dst_fp32, act_exact, dtype, bias,
                 transpose_a, transpose_b, memory_config, output_tensor, sub_device_id, in0_column_offset,
                 output_tile, linear_call=False):
    """PIPE (GCB3, DESIGN.md 2.74): tt-metal's matmul / linear with prefetcher_pipes. As tt-metal, the call needs a
    MatmulMultiCoreReuseMultiCast1DProgramConfig with gather_in0 or mcast_in0: the pipe transport fixes its form,
    stream_in1, in0_block_w (mcast_in0: one pipe entry's K depth), per_core_M / per_core_N and the grid (mcast_in0's
    workers); its other fields (subblocks, hop_cores, ...) are tuning and ignored. w is the weight tensor the pipes'
    producer reads (its shape and dtype; the data arrives over the pipes)."""
    pc = program_config
    gather = bool(getattr(pc, "gather_in0", False)) if pc is not None else False
    mcast = bool(getattr(pc, "mcast_in0", False)) if pc is not None else False
    if pc is None or not hasattr(pc, "per_core_N") or not (gather or mcast):
        raise ValueError("automatmul: prefetcher_pipes needs a MatmulMultiCoreReuseMultiCast1DProgramConfig with "
                         "gather_in0=True or mcast_in0=True (as tt-metal's matmul: pass that program config)")
    if isinstance(w, AutoMatmulWeight):
        raise ValueError("automatmul: prefetcher_pipes takes the weight tensor the pipes' producer reads (its data "
                         "arrives over the pipes), not a prepared AutoMatmulWeight")
    if not isinstance(w, ttnn.Tensor):
        raise TypeError("w must be a ttnn weight tensor with prefetcher_pipes")
    if transpose_b or in0_column_offset is not None:
        # (QB2 292977: tt-metal refuses in0_column_offset without its 2D config; transpose_b: the pipes deliver the
        # weight's K blocks. transpose_a is taken: mcast_in0 with an interleaved [K, M] activation, GCB4)
        raise ValueError("automatmul: prefetcher_pipes with transpose_b or in0_column_offset is not supported "
                         "(tt-metal refuses them over pipes too)")
    if bias is not None and gather:
        raise ValueError("automatmul: prefetcher_pipes: gather_in0 takes no bias (tt-metal's gather_in0 refuses one too)")
    if output_tile is not None and list(output_tile.tile_shape) != [32, 32]:
        raise ValueError(f"automatmul: prefetcher_pipes: output_tile {list(output_tile.tile_shape)} unsupported "
                         "(32x32 tiles)")
    if mcast and not getattr(pc, "fuse_batch", True):
        lead = 1
        for d in list(a.shape)[:-2]:
            lead *= int(d)
        if lead > 1:
            raise ValueError("automatmul: prefetcher_pipes, mcast_in0 with fuse_batch=False and a batched activation "
                             "is not supported (GCB3 open item PIPE-2)")
    act = _act_arg(activation)
    if _is_swiglu(act):
        raise ValueError('automatmul: prefetcher_pipes: activation="swiglu" needs automatmul\'s paired weight')
    after = None
    if trail is not None:  # GCB4: fused natively (tt-metal's SFPU op on the final Dst tiles), not a unary_chain after
        if _unary_after(trail):  # NAT13 / NAT17: LGAMMA (no one-tile SFPU form): one ttnn.unary_chain after the call,
            after = trail        # as ttnn.linear runs every activation (never refused here: the pipes' producer is queued)
        else:
            act = _unary_key(trail)
        trail = None
    untilize = bool(getattr(pc, "untilize_out", False)) and not linear_call
    g = _grid_xy(getattr(pc, "compute_with_storage_grid_size", None)) or (1, 1)
    out_mm = output_tensor
    y, info = _op().automatmul_pipe_matmul(
        a, w, pipes, gather=gather, stream_in1=bool(getattr(pc, "stream_in1", False)),
        in0_block_w=int(getattr(pc, "in0_block_w", 1)), per_core_M=int(getattr(pc, "per_core_M", 1)),
        per_core_N=int(pc.per_core_N), grid_x=int(g[0]), grid_y=int(g[1]), activation=act, dtype=dtype,
        memory_config=memory_config, output_tensor=out_mm, bias=bias,
        fidelity=_fid_name(fidelity) if fidelity is not None else "HiFi2", dst_fp32=bool(dst_fp32),
        act_exact=bool(act_exact), kernel_dir=KDIR, sub_device_id=sub_device_id,
        untilize_out=untilize and after is None, transpose_a=bool(transpose_a))
    # GCB4: the activation (any ttnn unary op) and untilize_out run inside the program: no op before or after it
    # (NAT17: except LGAMMA: its unary_chain on the tiled result, then the row-major conversion if untilize_out)
    info = dict(info)
    info["io"] = []
    if after is not None:
        ttnn.unary_chain(y, [after], memory_config=y.memory_config(), output_tensor=y)
        info["io"].append(f"activation {after} after the call by ttnn.unary_chain (no one-tile SFPU form; as ttnn.linear)")
        if untilize and output_tensor is None:
            z = ttnn.to_layout(y, ttnn.ROW_MAJOR_LAYOUT)
            ttnn.deallocate(y)
            y = z
            info["io"].append("out: program_config.untilize_out -> row-major by ttnn.to_layout after the unary_chain")
    _note_raw(w, info)
    if output_tensor is not None:
        return output_tensor
    return y


def linear(input_tensor_a, input_tensor_b, *, bias=None, **kwargs):
    """ttnn.linear's signature: matmul(input_tensor_a, input_tensor_b, bias=bias, ...); with fallback, a refused call
    runs ttnn.linear."""
    return matmul(input_tensor_a, input_tensor_b, bias=bias, _linear=True, **kwargs)


_SP_GRID_LOGGED = set()  # SPM: config grids already logged as overridden


def _sp_note_once(key, msg):
    """SPM2: a log_info once per key (an accepted-and-ignored sparse_matmul argument)"""
    if key in _SP_GRID_LOGGED:
        return
    _SP_GRID_LOGGED.add(key)
    from loguru import logger

    logger.info(msg)


def _sp_grid_note(a, program_config, sub_device_id):
    """SPM (DESIGN.md §2.43 R1, coordinator 2026-12-17): ttnn.sparse_matmul requires a program_config, and the models
    pass small grids (3x4, 8x4, 11x4, ...). Its grid is a tuning field here: automatmul plans on the whole grid (or on
    the sub-device's rectangle with sub_device_id). Logged once per grid the first time a smaller one is overridden."""
    if program_config is None or sub_device_id is not None:
        return
    g = _grid_xy(getattr(program_config, "compute_with_storage_grid_size", None))
    if g is None:
        return
    d = a.device().compute_with_storage_grid_size()
    if (g[0] < d.x or g[1] < d.y) and g not in _SP_GRID_LOGGED:
        _SP_GRID_LOGGED.add(g)
        from loguru import logger

        logger.info(f"automatmul sparse_matmul: program_config grid {g} is a tuning field here: planned on the device's "
                    f"{d.x} x {d.y} worker grid (pass sub_device_id to keep it on a sub-device's cores; logged once)")


def _sp_to_ttnn(err, input_tensor_a, input_tensor_b, kw):
    """SPM: the fallback of a refused sparse_matmul: ttnn.sparse_matmul with the caller's own arguments (logged once
    per refusal and shapes; last_info(input_tensor_b) says why)."""
    reason = f"{type(err).__name__}: {err}"
    tkw = {k: v for k, v in kw.items() if v is not None}
    if not tkw.get("prefetcher_pipes"):
        tkw.pop("prefetcher_pipes", None)
    y = ttnn.sparse_matmul(input_tensor_a, input_tensor_b, **tkw)
    _note_raw(input_tensor_b, {"mode": "ttnn.sparse_matmul", "fallback": reason, "io": []})
    sig = (reason, tuple(input_tensor_a.shape), tuple(input_tensor_b.shape))
    if sig not in _FB_LOGGED:
        if len(_FB_LOGGED) > 4096:
            _FB_LOGGED.clear()
        _FB_LOGGED.add(sig)
        from loguru import logger

        logger.warning(f"automatmul: fallback to ttnn.sparse_matmul for a {list(input_tensor_a.shape)} x "
                       f"{list(input_tensor_b.shape)} call: {reason}")
    return y


def sparse_matmul(input_tensor_a, input_tensor_b, *, sparsity=None, program_config=None, nnz=None,
                  is_input_a_sparse=False, is_input_b_sparse=True, memory_config=None, dtype=None,
                  compute_kernel_config=None, core_grid=None, output_tile=None, optional_output_tensor=None,
                  global_cb=None, sub_device_id=None, indices=None, bias=None, prefetcher_pipes=None,
                  math_fidelity=None, fallback=None):
    """NWT R1 / SPM (DESIGN.md §2.43 R1): ttnn.sparse_matmul's arguments, planned and run natively (no conversion).

    input_tensor_b: the experts [1, E, K, N] (TILE 32x32, natural or transposed tiles, or 32x16 tiles (SPM7-T16: with
       a 32x32-tile activation, the output in [32, 16] tiles), bf16 / bf8 / bf4 / fp32; DRAM
       interleaved, DRAM HEIGHT_SHARDED by expert, or L1 interleaved or sharded), read in place as a batched weight. Modes as ttnn.sparse_matmul:
       b-sparse (a [A.., M, K], sparsity [A.., 1, E], output [A.., 1, E, M, N]), a-sparse (a [A.., M, K] with
       A.. = A' x E batches, sparsity over them, output [A.., M, N]), both (a [1, E, M, K], sparsity [1, 1, 1, E], output
       [1, E, M, N]), indexed (indices: one ROW_MAJOR UINT16 stick of k ids; sparsity checked, not read; output with
       the expert axis k). input_tensor_a: TILE in th x 32 tiles (th 1 .. 32; the output in the same tiles, as
       ttnn.sparse_matmul), any float dtype, interleaved or sharded. The output: DRAM / L1, interleaved or sharded.
       The expanded output's inactive slots are written as zeros by the same program (tt-metal runs a fill op first);
       optional_output_tensor may be the compact [1, nnz, M, N] with nnz. nnz: the active count (exact pricing; None:
       priced at every item). Unlike tt-metal a wrong nnz does not hang (a compact output drops the extra items).
    program_config: required by ttnn.sparse_matmul; here a tuning field (coordinator, 2026-12-17): automatmul plans
       the grid and blocking itself on the whole device grid, or on the sub-device's worker rectangle with
       sub_device_id. A config grid smaller than the device's is overridden and logged once (log_info).
    compute_kernel_config.math_fidelity / math_fidelity: the experts' fidelity; default as ttnn.sparse_matmul (a
       program config is always given): LoFi, HiFi4 for float32 a and b. fp32_dest_acc_en, packer_l1_acc,
       math_approx_mode: accepted; the program accumulates in an fp32 Dst (as accurate or more).
    bias: the indexed mode's per-group bias (TILE bf16 interleaved, padded [E, 32, N], in the experts' tile width;
       tile row ids[j] added to slot j), fused as ttnn.sparse_matmul's.
    output_tile: None or [th, tw] (the input's tile height, the experts' tile width; the output's tiles). core_grid (ttnn.sparse_matmul refuses it
       with the program config it requires) and prefetcher_pipes are refused (ValueError). The per-group bias works with
       any input tile height (SPM4).
    global_cb: accepted and ignored, as by ttnn.sparse_matmul (its program never reads it; logged once).
    fallback: True runs a refused call (ValueError / TypeError / NotImplementedError) as ttnn.sparse_matmul with the
       same arguments (last_info(input_tensor_b) says why; logged once). None: the AMM_FALLBACK environment switch."""
    kw = dict(sparsity=sparsity, program_config=program_config, nnz=nnz, is_input_a_sparse=is_input_a_sparse,
              is_input_b_sparse=is_input_b_sparse, memory_config=memory_config, dtype=dtype,
              compute_kernel_config=compute_kernel_config, core_grid=core_grid, output_tile=output_tile,
              optional_output_tensor=optional_output_tensor, global_cb=global_cb, sub_device_id=sub_device_id,
              indices=indices, bias=bias, prefetcher_pipes=prefetcher_pipes)
    try:
        return _sparse_matmul(input_tensor_a, input_tensor_b, math_fidelity=math_fidelity, **kw)
    except (ValueError, TypeError, NotImplementedError) as e:
        if not _fallback_on(fallback) or "trace capture" in str(e):
            raise
        if math_fidelity is not None and compute_kernel_config is None:  # (automatmul's own argument)
            kw["compute_kernel_config"] = ttnn.init_device_compute_kernel_config(
                input_tensor_a.device().arch(), math_fidelity=getattr(ttnn.MathFidelity, _fid_name(math_fidelity)),
                fp32_dest_acc_en=True)
        return _sp_to_ttnn(e, input_tensor_a, input_tensor_b, kw)


def _sparse_matmul(input_tensor_a, input_tensor_b, *, sparsity, program_config, nnz, is_input_a_sparse,
                   is_input_b_sparse, memory_config, dtype, compute_kernel_config, core_grid, output_tile,
                   optional_output_tensor, global_cb, sub_device_id, indices, bias, prefetcher_pipes, math_fidelity):
    if core_grid is not None:
        raise ValueError("automatmul sparse_matmul: core_grid is not supported (automatmul plans its own grid; a "
                         "rectangular sub_device_id keeps it on a rectangle of cores)")
    if prefetcher_pipes:
        raise ValueError("automatmul sparse_matmul: prefetcher_pipes (the DRAM prefetcher) is not supported; "
                         "automatmul reads the experts from DRAM itself")
    if global_cb is not None:
        # SPM2 (GCB's inventory, 2026-12-17): ttnn.sparse_matmul validates global_cb against prefetcher_pipes (at most
        # one) and otherwise never reads it (its program factory has no global CB); accepted and ignored, as there
        _sp_note_once("global_cb", "automatmul sparse_matmul: global_cb is accepted and ignored (as by "
                                   "ttnn.sparse_matmul, whose program never reads it); logged once")
    th = list(input_tensor_a.tile.tile_shape)[0] if isinstance(input_tensor_a, ttnn.Tensor) else 32
    # (SPM7-T16: experts in 32x16 tiles: the output in [th, 16] tiles, tt-metal's {in0 tile height, in1 tile width})
    tw = list(input_tensor_b.tile.tile_shape)[1] if isinstance(input_tensor_b, ttnn.Tensor) else 32
    if output_tile is not None and list(output_tile.tile_shape) != [th, tw]:
        # (tt-metal's sparse factory writes {a's tile height, b's tile width} tiles whatever output_tile says; SPM2)
        raise ValueError(f"automatmul sparse_matmul: output_tile {list(output_tile.tile_shape)} unsupported (the "
                         f"input's tile height x the experts' tile width: [{th}, {tw}])")
    if sparsity is None:
        raise TypeError("automatmul sparse_matmul: sparsity is required (as ttnn.sparse_matmul)")
    if not isinstance(input_tensor_b, ttnn.Tensor) or not isinstance(input_tensor_a, ttnn.Tensor):
        raise TypeError("automatmul sparse_matmul: input_tensor_a / input_tensor_b must be ttnn device tensors")
    ckc_fid = _ckc_fidelity(compute_kernel_config)
    if math_fidelity is not None and ckc_fid is not None and _fid_name(math_fidelity) != ckc_fid:
        raise ValueError(f"math_fidelity={math_fidelity} and compute_kernel_config.math_fidelity={ckc_fid} differ")
    fidelity = math_fidelity if math_fidelity is not None else ckc_fid
    if fidelity is None:  # ttnn.sparse_matmul's default (a program config is always given): LoFi, HiFi4 for fp32 a, b
        fidelity = "HiFi4" if (input_tensor_a.dtype == ttnn.float32 and input_tensor_b.dtype == ttnn.float32) else "LoFi"
    _sp_grid_note(input_tensor_a, program_config, sub_device_id)
    w = _raw_weight(input_tensor_b, fidelity, sparse=True)
    try:
        y = _op().automatmul_sparse_matmul(
            input_tensor_a, input_tensor_b, w.layout, sparsity=sparsity, indices=indices,
            nnz=None if nnz is None else int(nnz), is_input_a_sparse=bool(is_input_a_sparse),
            is_input_b_sparse=bool(is_input_b_sparse), dtype=dtype, memory_config=memory_config,
            output_tensor=optional_output_tensor, kernel_dir=KDIR, arg_tables=_debug.get("ARGTAB") != "0",
            sub_device_id=sub_device_id, bias=bias)
        _note_raw(input_tensor_b, {"mode": "sparse_matmul", "fallback": None, "io": []})
        return y
    finally:
        w.W = None  # the cache does not keep the caller's tensor alive


def last_info(w=None):
    """USE: what the last call on w ran: an AutoMatmulWeight's last_info, or for a ttnn weight tensor passed to
    matmul / linear its call's (a fallback: {"mode": "ttnn.linear" | "ttnn.matmul", "fallback": the refusal})."""
    if isinstance(w, AutoMatmulWeight):
        return w.last_info
    if isinstance(w, ttnn.Tensor):
        r = _LAST_RAW.get(_raw_slot(w))
        return r.last_info if isinstance(r, AutoMatmulWeight) else (dict(r) if r is not None else None)
    raise TypeError("last_info takes an AutoMatmulWeight or a ttnn weight tensor")


# ------------------------------------------------------------------------------------------------ warm-up, store, stats
def _device_of(w):
    return w.device if isinstance(w, AutoMatmulWeight) else w.device()


def warmup(w, Ms, *, input_dtype=ttnn.bfloat16, input_memory_config=None, input_tile=None, **kwargs):
    """USE (DESIGN.md §2.40): plan and build the call signatures of w at each M of Ms before a trace capture or a timed
    run: one call per M on a zero input [..., M, K] (input_dtype, TILE with input_tile rows x 32 if given,
    input_memory_config: a MemoryConfig, or a function of M for sharded inputs; default DRAM interleaved), with the
    matmul keyword arguments the model's calls use (bias=, activation=, dtype=, memory_config=, transpose_a=, ...).
    That plans the signature, places its argument tables, builds and compiles its programs and any conversion op, so
    the same calls inside begin_trace_capture / end_trace_capture then only replay. Plans are cached on whole tiles
    (M 33 and M 64 share one plan) but programs per exact M: warm the exact Ms the trace will run.
    -> [{"M", "mode", "s" (wall seconds of the call, device synchronized), "planned" (a new plan)}]."""
    import time

    import torch

    dev = _device_of(w)
    if _op().automatmul_capturing(dev):
        raise ValueError("automatmul.warmup: a trace is being captured; warm up before begin_trace_capture")
    transposed = bool(kwargs.get("transpose_b", False))
    if isinstance(w, AutoMatmulWeight):
        K, lead = w.K, [1, 1]
    else:
        K = w.shape[-1] if transposed else w.shape[-2]
        lead = list(w.shape[:-2]) or [1, 1]
        if all(d == 1 for d in lead):
            lead = [1, 1]
    nd = _num_devices(dev)
    out = []
    for M in Ms:
        shape = lead + ([K, M] if kwargs.get("transpose_a") else [M, K])
        mc = input_memory_config(M) if callable(input_memory_config) else input_memory_config
        fk = dict(dtype=input_dtype, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=mc or ttnn.DRAM_MEMORY_CONFIG)
        if input_tile is not None:
            fk["tile"] = ttnn.Tile(input_tile)
        if nd > 1:
            fk["mesh_mapper"] = ttnn.ReplicateTensorToMesh(dev)
        a = ttnn.from_torch(torch.zeros(shape), **fk)
        p0 = _op().automatmul_matmul_stats()["planned"]
        t0 = time.perf_counter()
        y = matmul(a, w, **kwargs)
        ttnn.synchronize_device(dev)
        dt = time.perf_counter() - t0
        li = last_info(w) or {}
        out.append({"M": M, "mode": li.get("mode"), "s": dt,
                    "planned": _op().automatmul_matmul_stats()["planned"] > p0})
        if kwargs.get("output_tensor") is None and kwargs.get("optional_output_tensor") is None:
            ttnn.deallocate(y)
        ttnn.deallocate(a)
    return out


def reserve(device, kb=16):
    """USE: hold at least kb KB per core (16 by default, at most 64) in the device's argument-table store now. Call it
    right after opening the device, before the model's own L1 tensors exist, so the store sits at the top of L1: a
    growth chunk made later would land below those tensors and is refused (DESIGN.md §2.18 N13 / X7), and its kernels
    then keep per-core runtime args (device time in traced replays). prepare_weight does reserve(device, 16) on first
    sight. -> bytes per core held."""
    return _op().automatmul_argtab_reserve(device, int(kb))


def release(device):
    """USE: free the device's argument-table store (16-64 KB of L1 per core) when the model is done with automatmul.
    Programs built before are never launched again (the release epoch is in their program-cache key: they are rebuilt,
    with new tables, on their next call). A captured trace replays its programs as they were, table addresses
    included: release (ttnn.release_trace) every trace that holds an automatmul call before release(device), and
    capture again after it (warm the signatures first: the rebuilt programs place new tables). Refused (ValueError)
    inside a trace capture and on a device that ran a fused collective. -> bytes per core freed."""
    return _op().automatmul_argtab_release(device)


def stats(device=None, w=None):
    """USE: the op's counters: calls, planned, replanned (a call planned again because the caller's L1 tensors grew
    into its CB room; logged as a warning), imported (USE2: signatures served by import_plans' plans, not planned),
    plan_ns / plan_max_ns (host planning time), evicted (plan cache LRU), plan_cache_max (signatures kept per weight).
    With a device, its argument-table store too (store_* keys: bytes_per_core held on every worker core,
    l1_bytes_total over the device's cores and dies, used_bytes_per_core, max_bytes_per_core, chunks, writes, write_ns,
    refused_n13 / refused_full, converted / kept_store / kept_unwrappable kernels, release_epoch). USE2: with a weight w
    (an AutoMatmulWeight, or a ttnn weight tensor passed to matmul), "last": last_info(w), the last plan with its price
    "terms"."""
    s = dict(_op().automatmul_matmul_stats())
    if device is not None:
        s.update({f"store_{k}": v for k, v in _op().automatmul_argtab_stats(device).items()})
    if w is not None:
        s["last"] = last_info(w)
    return s


def set_clock(device, mhz):
    """CLK: plan this device's calls for a pinned AICLK of mhz MHz (800..1350; ValueError outside), or None to clear the
    pin. For a model run with the clock forced (e.g. prefill under tt_umd's arc_msg 0x33): the planner prices every
    candidate at that clock instead of the TDP contour's (DESIGN.md §2.47). Precedence: this call, then the
    AMM_AICLK_MHZ environment variable (read when the device is first seen), then the contour. Plans re-derive (the pin
    is part of the plan-cache key). CAL (§2.57): this device's plans only (every die of the mesh), never another
    device's. It does not change the device's clock."""
    _op().automatmul_set_clock(device, None if mhz is None else float(mhz))


def clock(device):
    """CLK / CAL: the clock model the planner uses for this device (each MeshDevice has its own, DESIGN.md §2.57):
    {"pin_mhz": MHz or None, "source": "amm.set_clock" | "AMM_AICLK_MHZ" | "contour", "contour": where the contour came
    from (AMM_DIE_CONTOUR, the mesh's cache record, or the measured record for its TDP cap), "measured": a measured
    contour (not the 125 W default), "tdp_w": the lowest chip TDP cap over the mesh's dies (W, hwmon power1_max; None
    if not read), "tdps_w": every die's, "key": the cache key (the dies' chip ids), "contour_id",
    "model_pin_mhz" / "model_all_pinned": as pin_mhz (kept from CLK)}."""
    _op().automatmul_new_device(device)
    return dict(_op().automatmul_clock(device))


def calibrate(device, *, precisions=None, cores=None, write=True, install=True, verbose=False, role=None):
    """CAL (DESIGN.md §2.57): measure this device's TDP contour (AICLK against activity, per precision) with
    automatmul's own L1-resident compute probe, telemetry-free, and write it to the mesh's cache record
    (~/.cache/automatmul/contour_<chip ids>.json, or AMM_CACHE_DIR), which later processes read for this mesh (checked
    against the firmware bundle and the TDP cap). install=True also prices this device's later plans on it (no other
    device's). Opt-in and never run on its own: run it with the device otherwise idle (~1 s per point on a QB2, ~4 s on
    a Galaxy chip; 12 precisions x up to 9 core counts by default). precisions: [(dtype, fidelity)], dtype "bf16" |
    "bf8" | "bf4", fidelity "LoFi" | "HiFi2" | "HiFi4" (+ "|d16" for the bf16-Dst probe); cores: a subset of
    16, 32, 55, 66, 77, 88, 99, 110, 120. A later call merges its precisions into the record. role (CAL-1, DESIGN.md
    §2.57 item 5): a role-pure probe on the same program factory instead of the contour probe, e.g. "dram_strip:16384",
    "noc_far:8192", "duty:10340", "sfpu_all", "in0:fp32", "blk:16" (calibrate.hpp); its points are returned, nothing is written or
    installed. -> the record (dict)."""
    import json

    rec = _op().automatmul_calibrate(device, KDIR, [tuple(p) for p in (precisions or [])], list(cores or []),
                                     bool(write), True, bool(install), 2.0 if not role else 0.0, bool(verbose),
                                     str(role or ""))
    return json.loads(rec)


def export_plans(path, device):
    """USE2 (DESIGN.md §2.51): write every call signature planned in this process (this generation) to `path` as JSON,
    with the planning identity of this process on `device`: the tree it was built from, the firmware bundle, the grid
    and Galaxy settings, the clock contour's fingerprint, the debug hooks and the AMM_* switches. Plans are keyed by the
    weight layout's fingerprint and the call key (M in whole tiles, tile, placements, activation, dtypes, bias, ...), so
    one file serves every weight of the same layout. Run the model's calls (or warmup(w, Ms, ...)) first.
    -> plans written.

        for w in weights: amm.warmup(w, Ms, **call_kwargs)       # once, on a machine like the deployment's
        amm.export_plans("plans.json", device)
        # deployment, after opening the device and before the first call:
        amm.import_plans("plans.json", device)"""
    import json

    text = _op().automatmul_export_plans(device)
    tmp = f"{path}.tmp{os.getpid()}"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)
    return len(json.loads(text)["plans"])


def import_plans(path, device):
    """USE2 (DESIGN.md §2.51): read a file export_plans wrote. Its call signatures then skip planning on their first
    calls (stats()["imported"] counts them); the programs are still built (their kernels compiled, disk-cached) on the
    first call, so warm up before a trace capture as usual. ValueError, reading nothing, when the file's format version
    or any identity field (tree, firmware, grid, Galaxy settings, clock contour, debug hooks, AMM_* switches) differs
    from this process's on `device`: plans made under another identity are not this process's plans. Import after
    opening every device the model uses: a debug hook afterwards drops the imported plans (planned again); a pinned
    clock or another contour on a device (CAL: the clock model is per device, in the call key) plans that device's
    calls again. Signatures not in the file are planned as usual. -> plans read."""
    with open(path) as f:
        text = f.read()
    return _op().automatmul_import_plans(device, text)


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
    """y = (silu(a @ W_gate) * (a @ W_up)) @ W_down, bfloat16. a: [..., M, K], anything matmul takes (USE2: the input
    goes through matmul's checks and conversions; last_info io lists them). memory_config: the output placement
    (default DRAM interleaved; anything matmul takes). plan: None or "split" (the pair: SwiGLU into L1, then down, each
    one matmul call), "fused" (the fused decode program, for a bf16 TILE interleaved [1, 1, M, K] input with an
    interleaved output where it fits; otherwise the pair)."""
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


# GCL2 (DESIGN.md 2.52): a ttnn weight read in place by the collectives (its natural K order; no torch-side
# preparation): the wrapped layout per (tensor spec, fidelity, kind, axis, kbw, swiglu), as _RAW for matmul. The object
# keeps no tensor: each call passes it (w_tensor).
_CCL_RAW = collections.OrderedDict()
_CCL_RAW_MESH = {}  # GCL4: each _CCL_RAW entry's mesh (_mesh_key), checked on a hit


def _ccl_weight(w, kind, *, math_fidelity=None, cluster_axis=None, kbw=None, swiglu=False):
    """(CollectiveWeight, the ttnn tensor of this call or None) for a prepared weight or a ttnn weight read in place."""
    if CollectiveWeight is not None and isinstance(w, CollectiveWeight):
        if w.kind != kind:
            raise ValueError(f"this collective weight is a {w.kind!r} weight, the call needs {kind!r}")
        return w, None
    if not isinstance(w, ttnn.Tensor):
        raise TypeError("w must come from prepare_ag_weight / prepare_rs_weight or be a ttnn weight tensor on the mesh")
    from ._ccl import _mesh_check

    mesh = w.device()
    _mesh_check(mesh)
    axis, _ = _group_size(mesh, cluster_axis)
    fid = _fid_name(math_fidelity if math_fidelity is not None else RAW_DEFAULT_FIDELITY)
    key = (_raw_key(w, fid), kind, axis, int(kbw or 0), bool(swiglu))
    cw = _CCL_RAW.get(key)
    if cw is not None and _CCL_RAW_MESH.get(key) != key[0][0]:  # GCL4: an entry of another mesh: wrapped again
        cw = None
    if cw is None:
        if kind == "ag":
            cw = _op().automatmul_wrap_ag_weight(w, fid, kbw=int(kbw or 0), cluster_axis=axis, swiglu=bool(swiglu))
        else:
            cw = _op().automatmul_wrap_rs_weight(w, fid, cluster_axis=axis)
        _CCL_RAW[key] = cw
        _CCL_RAW_MESH[key] = key[0][0]
        if len(_CCL_RAW) > _RAW_MAX:
            _CCL_RAW_MESH.pop(_CCL_RAW.popitem(last=False)[0], None)
    else:
        _CCL_RAW.move_to_end(key)
    return cw, w


def all_gather_matmul(x, w, *, activation=None, path=None, dtype=None, memory_config=None, bias=None,
                      output_tensor=None, gather_buffer=None, cluster_axis=None, math_fidelity=None, swiglu=False,
                      chunks=1, addcmul_input_tensor1=None, addcmul_input_tensor2=None, scalar=None):
    """y_r = act(gather(x) @ W_r + bias_r) on every die of the weight's groups: x [..., S, K / n] per die (sharded on its
    last dim; leading dims fold into M), bf16 / bf8_b / bf4_b (gathered as they are) or float32 (gathered by
    ttnn.all_gather, the split path).
    w: prepare_ag_weight's weight, or a ttnn mesh tensor [K, N'] per die read in place (bf16 / bf8_b / bf4_b / fp32,
       DRAM interleaved or DRAM width-sharded; swiglu=True: tt-metal's fuse_swiglu gate / up tile pairs); a ttnn
       weight takes cluster_axis, math_fidelity (default HiFi2) and swiglu.
    dtype: output dtype (default: x's, as tt-metal). memory_config: DRAM / L1 interleaved native, sharded converted.
    bias: per die [..., 1, N'] (fused). output_tensor: written in place. gather_buffer: the gathered x [.., >= M, K] in
    x's dtype, DRAM interleaved (tt-metal's persistent_output_buffer; default: the op's own).
    addcmul_input_tensor1 / 2, scalar (GCL5, C9): tt-metal's fused addcmul, y = a + scalar * (gather(x) @ W_r + bias_r)
    * b per die: a [..., S, N'] (the output's shape), b that or one row [..., 1, N']; no activation with it (as
    tt-metal). The 2D programs (the fused path, the split path's 2D plan) apply it in their kernels; with it the split
    path's planner offers 2D plans only (never a ttnn.addcmul after).
    path: None (priced), "fused" or "split".
    chunks > 1 (GCL4, C8): the output as that many equal column chunks, each its own tensor (a list, as tt-metal's
    chunks): written by the split path's 2D program; a fused-path call or one without a 2D plan is sliced (last_info
    io)."""
    if (addcmul_input_tensor1 is None) != (addcmul_input_tensor2 is None):
        raise ValueError("automatmul: addcmul_input_tensor1 and addcmul_input_tensor2 go together")
    act, after = _ccl_act(activation)
    if after is not None and (output_tensor is not None or addcmul_input_tensor1 is not None):
        raise ValueError(f"automatmul: activation {after} runs after the call (ttnn.unary_chain): no output_tensor or "
                         "addcmul with it")
    cw, wt = _ccl_weight(w, "ag", math_fidelity=math_fidelity, cluster_axis=cluster_axis, swiglu=swiglu)
    if int(chunks or 1) > 1:
        if output_tensor is not None:
            raise ValueError("automatmul: chunks > 1 takes no output_tensor (the chunks are the outputs)")
        ys = list(_op().automatmul_all_gather_matmul_chunks(
            x, cw, int(chunks), activation=act,
            path=path if path is not None else _debug.get("AG_PATH"), kernel_dir=KDIR, dtype=dtype,
            memory_config=memory_config, bias=bias, gather_buffer=gather_buffer, w_tensor=wt,
            addcmul_a=addcmul_input_tensor1, addcmul_b=addcmul_input_tensor2,
            scalar=None if scalar is None else float(scalar)))
        return [_ccl_after(t, after) for t in ys] if after is not None else ys
    y = _op().automatmul_all_gather_matmul(
        x, cw, activation=act, path=path if path is not None else _debug.get("AG_PATH"),
        kernel_dir=KDIR, dtype=dtype, memory_config=memory_config, bias=bias, output_tensor=output_tensor,
        gather_buffer=gather_buffer, w_tensor=wt, addcmul_a=addcmul_input_tensor1, addcmul_b=addcmul_input_tensor2,
        scalar=None if scalar is None else float(scalar))
    return _ccl_after(y, after) if after is not None else y


def _ccl_act(activation):
    """GCL4 (NAT17's P2, DESIGN 2.81): a collective's activation -> (the C++ op's argument, an op run after the call or
    None). Every ttnn UnaryOpType / UnaryWithParam is fused into the 2D epilogue (KEY:UNARY, tt-metal's SFPU op on the
    final Dst tiles, after the bias), as amm.matmul; LGAMMA runs after the call by one ttnn.unary_chain (as ttnn.linear)."""
    act, trail = _split_act(activation)
    if trail is None:
        return _act_arg(act), None
    if _unary_after(trail):
        return None, trail
    return _unary_key(trail), None


def _ccl_after(y, after):
    z = ttnn.unary_chain(y, [after])
    ttnn.deallocate(y)
    return z


def matmul_reduce_scatter(x, w, *, path=None, dtype=None, memory_config=None, bias=None, output_tensor=None,
                          cluster_axis=None, math_fidelity=None):
    """out_r = columns [r N/n, (r+1) N/n) of sum_q (x_q @ W_q + bias_q) over the die's group: x [..., S, K_r] per die.
    w: prepare_rs_weight's weight or a ttnn mesh tensor [K_r, N] per die read in place. dtype (default x's),
    memory_config, bias (per die [..., 1, N], added to the die's partial, as tt-metal's fused RS ops), output_tensor.
    The fused paths serve bf16 x and output, DRAM interleaved, a prepared weight and no bias; other calls run the
    split path. path: None (priced), "decoupled", "fused" or "split"."""
    cw, wt = _ccl_weight(w, "rs", math_fidelity=math_fidelity, cluster_axis=cluster_axis)
    return _op().automatmul_matmul_reduce_scatter(
        x, cw, path=path if path is not None else _debug.get("RS_PATH"), kernel_dir=KDIR, dtype=dtype,
        memory_config=memory_config, bias=bias, output_tensor=output_tensor, w_tensor=wt)


# ------------------------------------------------------------------------------------------------ tt-metal signatures
# GCL2 (user decision 2026-12-17): the fused collectives take tt-metal's own signatures, so a model swaps the call
# (ttnn.experimental.X -> automatmul.X). The transport and tuning arguments (semaphores, links, workers, buffers,
# grids, core offsets, configs, topology) are accepted and ignored: automatmul places its own workers and plans its own
# grid on the fabric the mesh has. What automatmul does not serve raises ValueError.
def _ckc_fid(ckc):
    f = _ckc_fidelity(ckc)
    return f if f is not None else "HiFi2"  # tt-metal's fused ops: HiFi2 by default


def _no_fsdp(fsdp_cluster_axis, fsdp_multi_device_global_semaphore, persistent_weight_buffer, fsdp_topology):
    if fsdp_cluster_axis is not None or fsdp_multi_device_global_semaphore or persistent_weight_buffer is not None \
            or fsdp_topology is not None:
        raise ValueError("automatmul: the FSDP weight gather (fsdp_cluster_axis, persistent_weight_buffer) is not "
                         "served; use ttnn.experimental.all_gather_minimal_matmul_async")


def _chunked(y, chunks, chunk_sizes, memory_config):
    """tt-metal's chunks / chunk_sizes: the output split along N (converted: one ttnn.slice per chunk)."""
    sizes = list(chunk_sizes or [])
    if not sizes and int(chunks or 1) <= 1:
        return [y]
    n = y.shape[-1]
    if not sizes:
        c = int(chunks)
        if n % c or (n // c) % 32:
            raise ValueError(f"automatmul: chunks={c} must split N = {n} into tile-aligned parts")
        sizes = [n // c] * c
    if sum(sizes) != n or any(v % 32 for v in sizes):
        raise ValueError(f"automatmul: chunk_sizes {sizes} must be tile-aligned and sum to N = {n}")
    out, at, shp = [], 0, list(y.shape)
    for v in sizes:
        out.append(ttnn.slice(y, [0] * (len(shp) - 1) + [at], shp[:-1] + [at + v], memory_config=memory_config))
        at += v
    ttnn.deallocate(y)
    return out


def all_gather_minimal_matmul_async(input_tensor, weight_tensor, *, bias_tensor=None, scalar=None,
                                    addcmul_input_tensor1=None, addcmul_input_tensor2=None, fused_activation=None,
                                    config=None, multi_device_global_semaphore=None, topology=None, memory_config=None,
                                    dtype=None, compute_kernel_config=None, persistent_output_buffer=None,
                                    num_links=1, cluster_axis=None, barrier_semaphore=None, force_transpose=True,
                                    num_workers_per_link=1, num_buffers_per_channel=1, chunks=1, dim=-1,
                                    fsdp_cluster_axis=None, fsdp_multi_device_global_semaphore=None,
                                    persistent_weight_buffer=None, fsdp_topology=None, fuse_swiglu=False,
                                    chunk_sizes=None, transpose_core_grid=None, use_mcast=False):
    """ttnn.experimental.all_gather_minimal_matmul_async's signature -> [output] (or the N chunks). Served: bias_tensor,
    fused_activation, fuse_swiglu, dtype, memory_config, compute_kernel_config (math_fidelity), persistent_output_buffer
    (the gathered x), cluster_axis, chunks / chunk_sizes and the addcmul ternary (GCL5: fused into the 2D programs,
    the split path's planner offers only those with it)."""
    _no_fsdp(fsdp_cluster_axis, fsdp_multi_device_global_semaphore, persistent_weight_buffer, fsdp_topology)
    if dim not in (-1, 3):
        raise ValueError(f"automatmul: dim={dim}: the gather runs on the last dim (as tt-metal's -1)")
    if fuse_swiglu and fused_activation is not None:
        raise ValueError("automatmul: fuse_swiglu and fused_activation exclude each other (as tt-metal)")
    tern = addcmul_input_tensor1 is not None or addcmul_input_tensor2 is not None
    if tern and (fuse_swiglu or fused_activation is not None):
        raise ValueError("automatmul: fused_activation / fuse_swiglu and the addcmul ternary exclude each other (as "
                         "tt-metal)")
    # GCL4 (C8): equal chunks (chunks, or chunk_sizes all equal) as separate tensors by automatmul's op (GCL5: the
    # addcmul applied in the same program); unequal chunk_sizes: sliced after (_chunked)
    sizes = [int(v) for v in (chunk_sizes or [])]
    nch = len(sizes) if sizes and len(set(sizes)) == 1 else (int(chunks or 1) if not sizes else 1)
    native_chunks = nch > 1
    y = all_gather_matmul(input_tensor, weight_tensor, activation="swiglu" if fuse_swiglu else fused_activation,
                          dtype=dtype, memory_config=memory_config, bias=bias_tensor,
                          gather_buffer=persistent_output_buffer, cluster_axis=cluster_axis,
                          math_fidelity=_ckc_fid(compute_kernel_config), swiglu=bool(fuse_swiglu),
                          addcmul_input_tensor1=addcmul_input_tensor1, addcmul_input_tensor2=addcmul_input_tensor2,
                          scalar=scalar, chunks=nch if native_chunks else 1)
    if native_chunks:
        return y
    return _chunked(y, chunks, chunk_sizes, memory_config)


def all_gather_matmul_async(input_tensor, weight_tensor, persistent_output_buffer=None, dim=3,
                            multi_device_global_semaphore=None, all_gather_core_grid_offset=None, *, bias=None,
                            num_links=1, memory_config_ag=None, topology=None, barrier_semaphore=None,
                            subdevice_id=None, memory_config_mm=None, transpose_a=False, transpose_b=False, dtype=None,
                            program_config=None, activation=None, compute_kernel_config=None, core_grid=None,
                            chunks_per_sync=None, num_workers_per_link=None, num_buffers_per_channel=None):
    """ttnn.experimental.all_gather_matmul_async's signature -> [ag_out, mm_out] (the whole mesh's group, as tt-metal's
    cluster_axis None). The gathered x is returned: the split path materializes it (into persistent_output_buffer when
    given; memory_config_ag applied by a conversion)."""
    if dim != 3:
        raise ValueError(f"automatmul: dim={dim}: the gather runs on dim 3 (as tt-metal)")
    if transpose_a or transpose_b:
        raise ValueError("automatmul: transpose_a / transpose_b are not served by the fused all-gather")
    if subdevice_id is not None or core_grid is not None:
        raise ValueError("automatmul: subdevice_id / core_grid are not served: automatmul plans its own grid")
    if activation is None and program_config is not None:
        activation = getattr(program_config, "fused_activation", None)
    if not isinstance(weight_tensor, ttnn.Tensor):
        raise ValueError("automatmul: all_gather_matmul_async returns the gathered x in natural K order: pass the "
                         "weight as a ttnn tensor (read in place)")
    mesh = input_tensor.device()
    gb = persistent_output_buffer
    if gb is None:
        shp = list(input_tensor.shape)
        _, n = _group_size(mesh, None)
        gb = ttnn.empty(shp[:-1] + [shp[-1] * n], input_tensor.dtype, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG)
    y = all_gather_matmul(input_tensor, weight_tensor, activation=activation, path="split", dtype=dtype,
                          memory_config=memory_config_mm, bias=bias, gather_buffer=gb,
                          math_fidelity=_ckc_fid(compute_kernel_config))
    ag = gb
    if memory_config_ag is not None and memory_config_ag != gb.memory_config():
        ag = ttnn.to_memory_config(gb, memory_config_ag)
    return [ag, y]


def _rs_common(input_tensor, weight_tensor, dim, cluster_axis, bias, dtype, mm_mc, rs_mc, compute_kernel_config,
               rs_out, intermediate=None, fused_activation=None, tern=None):
    if dim not in (3, -1):
        raise ValueError(f"automatmul: dim={dim}: the reduce-scatter runs on the last dim (3)")
    # GCL4 (two-tensor input): tt-metal's x = [prefix, suffix] concatenated over K (prefix [.., M, Kp], suffix
    # [.., M, K - Kp], the weight the full [K, N]): one matmul program whose in0 sender reads K tiles [0, Kp / 32) from
    # the prefix and the rest from the suffix, in place (no concat); refused (ValueError) where that does not apply
    a2 = None
    if isinstance(input_tensor, (list, tuple)):
        if len(input_tensor) != 2:
            raise ValueError(f"automatmul: a multi-tensor input takes two tensors (concatenated over K), got "
                             f"{len(input_tensor)}")
        input_tensor, a2 = input_tensor
    cw, wt = _ccl_weight(weight_tensor, "rs", math_fidelity=_ckc_fid(compute_kernel_config), cluster_axis=cluster_axis)
    # the matmul's output (tt-metal returns it): materialized by the split path (automatmul's matmul, then the RS)
    # GCL4 (F21): tt-metal's fused_activation applies to the matmul's output (bias included) before the reduction, as
    # its returned mm_out shows (Galaxy 291832 probe rs_relu: PCC 1.0 against the per-partial activation): the matmul's
    # own activation (fused in its epilogue where the plan fuses it, as amm.matmul)
    mm = matmul(input_tensor, wt if wt is not None else _rs_as_matmul_weight(cw), bias=bias, dtype=dtype,
                memory_config=mm_mc, output_tensor=intermediate, compute_kernel_config=compute_kernel_config,
                activation=fused_activation, **({} if a2 is None else {"_a2": a2}))
    # GCL5 (C9): the addcmul on the RS output, in the RS's last step (tt-metal's MMRS place for it)
    ta, tb, ts = tern if tern is not None else (None, None, None)
    if (ta is None) != (tb is None):
        raise ValueError("automatmul: addcmul_input_tensor1 and addcmul_input_tensor2 go together")
    y = _op().automatmul_ccl_tt_rs(mm, cw, memory_config=rs_mc, output_tensor=rs_out, addcmul_a=ta, addcmul_b=tb,
                                   scalar=None if ts is None else float(ts))
    return [mm, y]


def _rs_as_matmul_weight(cw):
    raise ValueError("automatmul: tt-metal's fused RS signatures take a ttnn weight (read in place); a prepared weight "
                     "goes through automatmul.matmul_reduce_scatter")


def minimal_matmul_strided_reduce_scatter_async(input_tensor, weight_tensor, dim, multi_device_global_semaphore=None,
                                                reduce_scatter_core_grid_offset=None, *, compute_kernel_config=None,
                                                num_links=1, memory_config_mm=None, rs_output_mem_config=None,
                                                rs_intermediate_mem_config=None, topology=None, cluster_axis=None,
                                                bias=None, fused_activation=None, config=None, barrier_semaphore=None,
                                                using_persistent_buffers=False, sub_device_id=None,
                                                num_workers_per_link=None, num_buffers_per_channel=None,
                                                chunk_width_in_mm_blocks=None, optional_rs_output_tensor=None,
                                                fused_ternary_scalar=None, addcmul_input_tensor1=None,
                                                addcmul_input_tensor2=None, dtype=None, mm_progress_counters=None,
                                                mm_window_blocks=None, mm_credit_counters=None):
    """ttnn.experimental.minimal_matmul_strided_reduce_scatter_async's signature -> [mm_out, rs_out]: automatmul's
    matmul (bias, dtype, memory_config_mm), then the reduce-scatter (rs_output_mem_config, optional_rs_output_tensor);
    the addcmul ternary on the RS output (GCL5: in the reduce-scatter's last step on a ring, DESIGN 2.76)."""
    if sub_device_id is not None:
        raise ValueError("automatmul: sub_device_id is not served by the fused reduce-scatter")
    mm, y = _rs_common(input_tensor, weight_tensor, dim, cluster_axis, bias, dtype, memory_config_mm,
                       rs_output_mem_config, compute_kernel_config, optional_rs_output_tensor,
                       fused_activation=fused_activation,
                       tern=(addcmul_input_tensor1, addcmul_input_tensor2, fused_ternary_scalar))
    return [mm, y]


def matmul_reduce_scatter_async(input_tensor, weight_tensor, persistent_intermediate_buffer=None,
                                persistent_output_buffer=None, dim=3, multi_device_global_semaphore=None,
                                reduce_scatter_core_grid_offset=None, *, barrier_semaphore=None, bias=None,
                                num_links=None, memory_config_rs=None, intermediate_memory_config_rs=None,
                                topology=None, subdevice_id=None, memory_config_mm=None, transpose_a=False,
                                transpose_b=False, dtype=None, program_config=None, activation=None,
                                compute_kernel_config=None, core_grid=None):
    """ttnn.experimental.matmul_reduce_scatter_async's signature -> [mm_out, rs_out] (the whole mesh's group, as
    tt-metal): mm_out into persistent_intermediate_buffer, rs_out into persistent_output_buffer when given."""
    if transpose_a or transpose_b or subdevice_id is not None or core_grid is not None:
        raise ValueError("automatmul: transpose_a / transpose_b / subdevice_id / core_grid are not served")
    if activation is None and program_config is not None:
        activation = getattr(program_config, "fused_activation", None)
    return _rs_common(input_tensor, weight_tensor, dim, None, bias, dtype, memory_config_mm, memory_config_rs,
                      compute_kernel_config, persistent_output_buffer, intermediate=persistent_intermediate_buffer,
                      fused_activation=activation)


def __getattr__(name):
    """amm._ccl on first use."""
    if name == "_ccl":
        import importlib

        return importlib.import_module(f"{__name__}.{name}")
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
