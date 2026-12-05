# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0
"""automatmul (Python reference, _pyref): one Blackhole matmul, out[M, N] = a[M, K] @ W[K, N], that picks its own execution per call.

    w = ttnn.experimental.automatmul.prepare_weight(device, torch_w, dtype=ttnn.bfloat8_b, math_fidelity="LoFi")
    # on a mesh: prepare_weight(mesh_device, torch_w, ..., mesh_shard_dim=1) for column-parallel TP
    y = ttnn.experimental.automatmul.matmul(a, w)          # a: [..., M, K] bf16, TILE layout, interleaved or L1 sharded
    y = ttnn.experimental.automatmul.matmul(a, w, activation="silu")    # fused activation epilogue
    w_gu = ttnn.experimental.automatmul.prepare_weight(device, (w_gate, w_up), swiglu=True)
    y = ttnn.experimental.automatmul.matmul(a, w_gu, activation="swiglu")  # silu(a @ W_gate) * (a @ W_up)
    y = ttnn.experimental.automatmul.matmul(a, w, dtype=ttnn.float32)    # the fp32 accumulator as output
    y = ttnn.experimental.automatmul.matmul(a, w_ttnn)     # a plain ttnn weight on device (DRAM-sharded or interleaved)

The weight is converted once into the automatmul DRAM layout (8 channels x 4 contiguous K-major strips). For each M
the planner chooses between the weight-streaming BANDS family (decode and mid M) and a 2D multicast matmul (prefill)
from a cost model, with no per-shape tuning. See README.md.
"""
import collections
import math
import re

import ttnn

from . import _debug, _dispatch

from ._bands import L1_BUDGET5, L1_CB_BUDGET_2D, AutoMatmulWeight
from ._hw import ODT, act_key, act_variant, is_pair, l1_banks, l1_cb_room, odt_name, out_tile_bytes

from ._clockcal import calibrate_clock
from ._clockcal import install as _install_clock

__all__ = ["prepare_weight", "matmul", "AutoMatmulWeight", "input_tile_height", "calibrate_clock", "prepare_mlp",
           "mlp", "MLPWeight", "prepare_ag_weight", "prepare_rs_weight", "all_gather_matmul", "matmul_reduce_scatter",
           "CollectiveWeight"]

_DTYPES = {ttnn.bfloat16, ttnn.bfloat8_b, ttnn.bfloat4_b}
_FIDELITY = {"LoFi": "LoFi", "HiFi2": "HiFi2", "HiFi4": "HiFi4"}


def _fid_name(f):
    if isinstance(f, str):
        if f not in _FIDELITY:
            raise ValueError(f"math_fidelity must be one of {sorted(_FIDELITY)}, got {f!r}")
        return f
    for name in _FIDELITY:
        if f == getattr(ttnn.MathFidelity, name):
            return name
    raise ValueError(f"unsupported math fidelity {f} (LoFi, HiFi2 or HiFi4)")


def _pair_columns(g, u):
    """gate [K, n], up [K, n] -> [K, 2 * n32] with gate / up tile pairs [g0 u0 g1 u1 ...] (n32 = n padded to whole
    tiles; tt-metal's prepare_for_fused_swiglu(gate_is_first=True) order)."""
    import torch

    K, n = g.shape
    n32 = -(-n // 32) * 32
    gp = torch.zeros(K, n32, dtype=torch.float32)
    up = torch.zeros(K, n32, dtype=torch.float32)
    gp[:, :n], up[:, :n] = g.float(), u.float()
    return torch.stack([gp.reshape(K, n32 // 32, 32), up.reshape(K, n32 // 32, 32)], dim=2).reshape(K, 2 * n32)


def _new_device(device):
    """Per-device setup on first sight: the die's clock contour (AMM_DIE_CONTOUR, the per-die cache, or the default)
    and the argument-table arena (allocated now, while L1 is normally empty: top of L1)."""
    from ._clockcal import _SEEN

    if id(device) not in _SEEN:
        _install_clock(device)
        _dispatch.ENV_GEN[0] += 1  # a contour installed for a new die changes later plans: no memoized call survives it
    _dispatch.reserve(device)


def prepare_weight(
    device, weight, *, dtype=ttnn.bfloat8_b, math_fidelity="LoFi", mesh_shard_dim=None, swiglu=False,
):
    """Convert a torch weight [K, N] (y = x @ W) to the automatmul layout on `device` (one die or a mesh).

    dtype: weight storage (bfloat8_b, bfloat16 or bfloat4_b). math_fidelity: "LoFi" | "HiFi2" | "HiFi4" or a
    ttnn.MathFidelity. Both are fixed per weight.
    On a mesh of D devices:
      mesh_shard_dim=None: replicate W on every device;
      mesh_shard_dim=1 (or -1): device d gets columns [d*N/D, (d+1)*N/D) (column-parallel, like
        ttnn.ShardTensorToMesh(mesh, dim=-1) on [1, 1, K, N]);
      mesh_shard_dim=0 (or -2): device d gets rows [d*K/D, (d+1)*K/D) (row-parallel; the caller reduces the partial
        outputs across devices, as with ttnn.linear);
      or pass a list of D per-device [K', N'] tensors.
    Every per-device K must be a multiple of 32. The weight goes into automatmul's strip layout (8 DRAM channels x 4
    contiguous K-major strips); a weight that ttnn.linear must also read can stay tt-metal's DRAM-sharded tensor
    (below).
    weight may also be an existing ttnn weight tensor on device, [1, 1, K, N] or [K, N] in TILE layout; dtype is taken
      from it:
      * DRAM-sharded (WIDTH_SHARDED in DRAM, 8 shards of [K, Wb*32]): used in place, no conversion or copy;
      * DRAM-interleaved with ceil(N / 32) % 8 == 0 (whole N tiles a multiple of 8): used in place (its banks hold a DRAM-sharded
        layout up to a column permutation, which the output writers undo);
      * DRAM-interleaved otherwise: converted once (through the host) into the strip layout; the returned weight owns
        that copy (same DRAM bytes as the original, which the caller may then free). Single device only.
    swiglu=True: weight is a pair (W_gate, W_up) of torch [K, n] tensors (y = x @ W, i.e. state_dict[...].T): one weight
      of 2 * n32 columns (n32 = n padded to whole tiles) in gate / up tile pairs, every strip holding whole pairs, for
      matmul(a, w, activation="swiglu") = silu(a @ W_gate) * (a @ W_up), [M, n]. On a mesh, mesh_shard_dim=1 gives
      device d columns [d n / D, (d + 1) n / D) of both gate and up (column-parallel TP), 0 splits K, None replicates;
      or pass a list of D per-device (gate, up) pairs.
    Returns an AutoMatmulWeight (holds the device tensor)."""
    _new_device(device)  # the argument-table arena, while L1 is (normally) still empty: top of L1
    from ._hw import num_devices

    if swiglu:
        nd = num_devices(device)
        if isinstance(weight, list) and all(isinstance(p, (list, tuple)) and len(p) == 2 for p in weight):
            pairs = [(g, u) for g, u in weight]
        elif isinstance(weight, (list, tuple)) and len(weight) == 2:
            g, u = weight
            if g.dim() != 2 or g.shape != u.shape:
                raise ValueError(f"swiglu: gate and up must be [K, n] of one shape, got {tuple(g.shape)}, {tuple(u.shape)}")
            if mesh_shard_dim is None or nd == 1:
                pairs = [(g, u)] * nd
            else:
                dim = mesh_shard_dim % 2
                if g.shape[dim] % nd:
                    raise ValueError(f"dim {dim} of {tuple(g.shape)} does not split over {nd} devices")
                pairs = list(zip(g.chunk(nd, dim=dim), u.chunk(nd, dim=dim)))
        else:
            raise ValueError("swiglu=True takes weight=(W_gate, W_up), torch [K, n] each (or a list of per-device pairs)")
        if dtype not in _DTYPES:
            raise ValueError(f"dtype must be bfloat16, bfloat8_b or bfloat4_b, got {dtype}")
        if len(pairs) != nd:
            raise ValueError(f"need {nd} (gate, up) pairs, got {len(pairs)}")
        n_half = pairs[0][0].shape[1]
        if pairs[0][0].shape[0] % 32:
            raise ValueError(f"per-device K = {pairs[0][0].shape[0]} must be a multiple of 32")
        same = all(p is pairs[0] for p in pairs)
        parts = _pair_columns(*pairs[0]) if same else [_pair_columns(g, u) for g, u in pairs]
        return AutoMatmulWeight(device, parts, wdtype=dtype, fidelity=_fid_name(math_fidelity), pairs=True,
                                n_half=n_half)

    if isinstance(weight, ttnn.Tensor):
        mc = weight.memory_config()
        if mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED and mc.buffer_type == ttnn.BufferType.DRAM \
                and (weight.padded_shape[-1] // 32) % 8:
            if num_devices(device) > 1:
                raise ValueError("converting an interleaved device weight with ceil(N / 32) % 8 != 0 is single-device "
                                 "only; pass the torch weight with mesh_shard_dim instead")
            if weight.dtype not in _DTYPES:
                raise ValueError(f"weight dtype must be bfloat16, bfloat8_b or bfloat4_b, got {weight.dtype}")
            if any(d != 1 for d in list(weight.shape)[:-2]):
                raise ValueError(f"weight must be [1, 1, K, N] or [K, N], got {list(weight.shape)}")
            host = ttnn.to_torch(weight).reshape(weight.shape[-2], weight.shape[-1])
            return prepare_weight(device, host, dtype=weight.dtype, math_fidelity=math_fidelity)
        return AutoMatmulWeight(device, weight, fidelity=_fid_name(math_fidelity), layout="dram_sharded")
    if dtype not in _DTYPES:
        raise ValueError(f"dtype must be bfloat16, bfloat8_b or bfloat4_b, got {dtype}")
    nd = num_devices(device)
    if isinstance(weight, (list, tuple)):
        parts = [t.float() for t in weight]
    else:
        if weight.dim() != 2:
            raise ValueError(f"weight must be [K, N], got {tuple(weight.shape)}")
        if mesh_shard_dim is None or nd == 1:
            parts = weight.float()
        else:
            dim = mesh_shard_dim % 2
            if weight.shape[dim] % nd:
                raise ValueError(f"dim {dim} of {tuple(weight.shape)} does not split over {nd} devices")
            parts = [t.contiguous().float() for t in weight.chunk(nd, dim=dim)]
    k = (parts[0] if isinstance(parts, list) else parts).shape[0]
    if k % 32:
        raise ValueError(f"per-device K = {k} must be a multiple of 32")
    return AutoMatmulWeight(device, parts, wdtype=dtype, fidelity=_fid_name(math_fidelity))


def _rows(a):
    shape = list(a.shape)
    if len(shape) < 2:
        raise ValueError(f"input must be [..., M, K], got {shape}")
    if any(d != 1 for d in shape[:-2]):
        raise ValueError(f"leading dims must be 1 (got {shape}); fold them into M")
    return shape[-2]


def input_tile_height(w, M):
    """Tile height (8, 16 or 32) the planner prefers for the input at this M. Inputs in standard 32x32 tiles always
    work; tiny tiles (M <= 16) save activation bytes at decode."""
    return w.tile_h_for(M)


def _cb_room(a, w, M, th, omc, out):
    """The L1 per core the program's CBs may use: what the caller's L1 tensors leave (whatever the I/O placement: DRAM
    I/O does not mean the caller holds no L1), less an L1 output about to be allocated (unless preallocated). None (the
    planners' full budgets) when nothing is in the way. Measured only when a call is planned (the slow path); a cached
    call relies on tt-metal's own CB-region check at launch and re-plans when it fails (_CB_CLASH)."""
    L1 = ttnn.BufferType.L1
    out_l1 = out is None and omc is not None and omc.buffer_type == L1
    out_pb = 0
    if out_l1:
        if omc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            from . import _l1s

            ss = _l1s.default_out_mc(a, w, omc, th, M).shard_spec.shape  # tt-metal's layout when no spec is given
            out_pb = ss[0] * ss[1] * ODT[w.odt]
        else:
            out_pb = -(-(-(-M // th) * w.out_Nt()) // l1_banks(w.device)) * out_tile_bytes(th, w.odt)
    room = l1_cb_room(w.device, out_pb)
    return None if room >= max(L1_CB_BUDGET_2D, L1_BUDGET5) else room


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
        _new_device(dev)
        if mc.buffer_type != ttnn.BufferType.DRAM or mc.memory_layout not in (
                ttnn.TensorMemoryLayout.INTERLEAVED, ttnn.TensorMemoryLayout.WIDTH_SHARDED):
            raise ValueError("a ttnn weight passed to automatmul.matmul must be DRAM interleaved or DRAM WIDTH_SHARDED "
                             "(tt-metal's DRAM-sharded weight); prepare other weights with prepare_weight")
        w = AutoMatmulWeight(dev, t, fidelity=fid, layout="dram_sharded")
        _RAW[key] = w
        if len(_RAW) > _RAW_MAX:
            _RAW.popitem(last=False)
    else:
        _RAW.move_to_end(key)
    w.W = t
    return w


def matmul(a, w, *, memory_config=None, output_tensor=None, plan=None, activation=None, math_fidelity=None,
           dtype=None):
    """y = act(a @ W).

    a: ttnn tensor [..., M, K] (leading dims 1), bfloat16, TILE layout (32x32 tiles, or 8/16-row tiles for M <= 16),
       DRAM or L1 interleaved, or L1 width/height/block sharded, on w's device.
    w: AutoMatmulWeight from prepare_weight, or a plain ttnn weight [1, 1, K, N] / [K, N] on the device (TILE layout,
       bfloat16 / bfloat8_b / bfloat4_b): DRAM WIDTH_SHARDED (tt-metal's DRAM-sharded weight) or DRAM interleaved with
       ceil(N / 32) % 8 == 0, read in place (wrapped once and cached per buffer; see README "Plain ttnn weights").
    memory_config: output placement, DRAM (default) or L1 interleaved, or L1 sharded (with a shard spec, or
       ttnn.L1_WIDTH_SHARDED_MEMORY_CONFIG for tt-metal's DRAM-sharded matmul output layout).
    output_tensor: optional preallocated output (same spec as the default output).
    plan: force a path for experiments: "2D", "BANDS" or a band count P.
    activation: None, "relu", "silu", "gelu" (accurate; "gelu_approx" fast), "gelu_tanh", "tanh", "sigmoid",
       "relu6", "hardsigmoid", "hardtanh", or a ttnn.UnaryOpType / ttnn.UnaryWithParam of those: applied to the
       fp32 result in the compute kernels before the final bf16 pack. With a bf16 output, silu / sigmoid / gelu /
       gelu_tanh / swiglu use bf16-grade SFPU forms (as accurate as tt-metal's fp32 ones at bf16, 2.5-2.9x cheaper);
       an fp32 output keeps tt-metal's (README "Fused activation").
       "swiglu": a weight from prepare_weight((W_gate, W_up), swiglu=True) only: y = silu(a @ W_gate) * (a @ W_up),
       [..., M, n] (the pair folded in the compute kernels before the pack, one output tile per gate / up pair).
    math_fidelity: for a plain ttnn weight only (default HiFi2, as ttnn.linear with a bf16 activation); a prepared
       weight keeps the fidelity it was prepared with.
    dtype: output dtype, ttnn.bfloat16 (default) or ttnn.float32 (the fp32 accumulator, after the activation, packed
       as is).
    Returns [..., M, N] (swiglu: [..., M, n]) in dtype, TILE layout with the input's tile height."""
    raw = isinstance(w, ttnn.Tensor)
    if raw:
        w = _raw_weight(w, math_fidelity)
    elif not isinstance(w, AutoMatmulWeight):
        raise TypeError("w must come from ttnn.experimental.automatmul.prepare_weight or be a ttnn weight tensor")
    try:
        if _debug.get("MEMO") != "0":
            key = _call_key(a, memory_config, output_tensor, plan, activation, None if raw else math_fidelity, dtype)
            memo = w.__dict__.get("_memo")
            if memo is None or memo[0] != _dispatch.ENV_GEN[0]:
                memo = w._memo = (_dispatch.ENV_GEN[0], {})  # a debug hook, switch or new die since: re-derive
            ent = memo[1].get(key)
            if ent is not None:
                out = _replay(a, w, ent, output_tensor)
                if out is not None:
                    return out
                memo[1].clear()  # the caller's L1 reached the CB region: plan again with the room it leaves now
            outer = _dispatch._REC is None
            if outer:
                _dispatch.start_recording()
            try:
                out = _matmul_checked(a, w, memory_config, output_tensor, plan, activation, math_fidelity, dtype, raw)
            finally:
                rec = _dispatch.stop_recording() if outer else None
            if rec:
                _memoize(w, key, a, out, output_tensor, rec)
            return out
        return _matmul_checked(a, w, memory_config, output_tensor, plan, activation, math_fidelity, dtype, raw)
    finally:
        if raw:
            w.W = None  # the cache does not keep the caller's tensor alive


# ------------------------------------------------------------------------------------------------ the call cache
# A call is planned and its programs built once per call signature (input shape, dtype, tile and memory config, output
# placement, plan, activation, output dtype). Later calls with the same signature only allocate the output, patch the
# io addresses into each program's common args and launch (_dispatch.Launcher): no planner, no environment reads, no
# L1 query. The experiment hooks (_debug) and the remaining AMM_* environment switches are read when a call signature
# is first planned: _debug.force() starts a new cache generation on entry and exit; a process that changes an AMM_*
# environment switch between calls calls _debug.reset_caches() (or uses `with _debug.switches(AMM_X="1"):`), and the
# next call takes the slow path again, whose plan / program caches key on them. Other inputs of the slow path: the
# caller's L1 (re-planned on tt-metal's CB-region error, below) and a die's clock contour (installed once per device,
# before its weights are planned; a new device starts a new cache generation). AMM_DEBUG=MEMO=0 turns the call cache
# off.
_CB_CLASH = re.compile(r"circular buffer", re.I)


def _mc_sig(mc):
    if mc is None:
        return None
    if mc.memory_layout == ttnn.TensorMemoryLayout.INTERLEAVED:
        return mc.buffer_type, mc.memory_layout
    return str(mc)  # sharded: the shard spec matters


def _call_key(a, memory_config, output_tensor, plan, activation, math_fidelity, dtype):
    omc = output_tensor.memory_config() if output_tensor is not None else memory_config
    act = activation if activation is None or isinstance(activation, str) else repr(activation)
    fid = math_fidelity if math_fidelity is None or isinstance(math_fidelity, str) else repr(math_fidelity)
    # FIX-5 (2026-11-27): the whole input tile shape, and a preallocated output's shape / dtype / layout / tile, so a
    # call the slow path would refuse (_check_out, the tile check) never replays a memoized one
    ot = None if output_tensor is None else (tuple(output_tensor.shape), output_tensor.dtype, output_tensor.layout,
                                             tuple(output_tensor.tile.tile_shape))
    return (tuple(a.shape), a.dtype, a.layout, tuple(a.tile.tile_shape), _mc_sig(a.memory_config()), _mc_sig(omc),
            ot, plan, act, fid, dtype)


def _spec_of(t):
    s = getattr(t, "spec", None)
    if s is None or callable(s):
        s = t.tensor_spec() if hasattr(t, "tensor_spec") else s()
    return s


def _memoize(w, key, a, out, output_tensor, rec):
    """Keep the call if it was exactly launches of [a, W, out] (no conversions or extra ops around them)."""
    if any(len(io) != 3 or io[0] is not a or io[1] is not w.W or io[2] is not out for _, io in rec):
        return
    try:
        spec = None if output_tensor is not None else _spec_of(out)
    except Exception:  # noqa: BLE001
        return
    w._memo[1][key] = (spec, [ln for ln, _ in rec], w.last_info)


def _replay(a, w, ent, output_tensor):
    spec, launchers, info = ent
    out = output_tensor if output_tensor is not None else ttnn.allocate_tensor_on_device(spec, w.device)
    io = [a, w.W, out]
    try:
        for ln in launchers:
            ln.run(io)
    except RuntimeError as e:
        if not _CB_CLASH.search(str(e)):
            raise
        if output_tensor is None:
            ttnn.deallocate(out)
        return None
    w.last_info = info
    return out


def _matmul_checked(a, w, memory_config, output_tensor, plan, activation, math_fidelity, dtype, raw):
    if not raw and math_fidelity is not None and _fid_name(math_fidelity) != w.fidelity:
        raise ValueError(f"w was prepared with math_fidelity={w.fidelity}; prepare another copy for {math_fidelity}")
    act = act_key(activation)
    if is_pair(act) and not getattr(w, "pairs", False):
        raise ValueError('activation="swiglu" needs a paired weight: prepare_weight(device, (W_gate, W_up), swiglu=True)')
    odt = odt_name(dtype)
    # the epilogue implementation (bf16-grade SFPU forms for a bf16 output, rows form, pack overlap: _hw.act_variant)
    act = act_variant(act, odt)
    return _matmul(a, w, memory_config, output_tensor, plan, act, odt)


def _check_out(a, w, out, th):
    """FIX-5 (2026-11-27): a preallocated output must be the default output's spec (the writers write [..., M, N] tiles
    of the call's output dtype and the input's tile height at its address; another spec would be overrun or misread)."""
    want = list(a.shape)[:-1] + [w.out_N()]
    if (list(out.shape) != want or out.dtype != w.out_dtype() or out.layout != ttnn.TILE_LAYOUT
            or list(out.tile.tile_shape) != [th, 32]):
        raise ValueError(f"output_tensor must be {want} {w.out_dtype()} in TILE layout with [{th}, 32] tiles, got "
                         f"{list(out.shape)} {out.dtype} {out.layout} tile {list(out.tile.tile_shape)}")


def _matmul(a, w, memory_config, output_tensor, plan, act, odt="bf16"):
    w.act = act
    w.odt = odt
    M = _rows(a)
    if a.shape[-1] != w.K:
        raise ValueError(f"input K = {a.shape[-1]} does not match weight K = {w.K}")
    if a.layout != ttnn.TILE_LAYOUT:
        raise ValueError("input must be in TILE layout")
    w.idt = odt_name(a.dtype)  # bf16 / fp32 / bf8 / bf4: unpacked as given (NAT)
    th = a.tile.tile_shape[0]
    if th != 32 and (w.idt in ("bf8", "bf4") or w.odt in ("bf8", "bf4")):
        raise ValueError("block-float inputs and outputs are read / written in 32x32 tiles only")
    if a.tile.tile_shape[1] != 32:
        raise ValueError(f"input tile {a.tile.tile_shape} unsupported (need [8|16|32, 32])")
    if output_tensor is not None:
        _check_out(a, w, output_tensor, th)
    _il = ttnn.TensorMemoryLayout.INTERLEAVED
    _omc = output_tensor.memory_config() if output_tensor is not None else memory_config
    gather = isinstance(plan, str) and plan.split(":")[0] == "gather"  # the activation-relay path, any input
    w.cb_room = _cb_room(a, w, M, th, _omc, output_tensor)
    w.out_geo = None  # ISR-5: set by _l1s.matmul for an L1-sharded output
    if gather or a.memory_config().memory_layout != _il or (_omc is not None and _omc.memory_layout != _il):
        from . import _l1s  # sharded L1 input and/or sharded output

        return _l1s.matmul(a, w, M, th, memory_config=memory_config, output_tensor=output_tensor, plan=plan)
    _o = _omc if _omc is not None else ttnn.DRAM_MEMORY_CONFIG
    io = (a.memory_config().buffer_type == ttnn.BufferType.L1, _o.buffer_type == ttnn.BufferType.L1)
    w.half32 = False
    p, _ = w.plan(M, th=th, force=plan, io=io)
    # (the 16-row view reads / writes half tiles as contiguous bytes: bf16 / fp32 only, NAT)
    if plan is None and th == 32 and M <= 16 and w.idt == "bf16" and w.odt in ("bf16", "fp32"):
        # 32-row input tiles at M <= 16: also price the 16-row plan (faces 0-1 of each tile read; F1 item 3) and run the
        # cheaper. The output keeps 32-row tiles, with rows 16-31 left unwritten. On since F1's QB2 check (2026-11-24,
        # 24 cases): PCC identical; traced -0.3 to -1.4 us, but up to +0.18 us on three L1 cases the model misranks (a
        # planner item, DESIGN.md 3 "TH16 off").
        # w.half32: the th = 16 view writes rows 16-31 of every output tile as zeros (ROWS_HALF_ZERO): _cost_bands
        # prices that second write per tile (N2 hook c), and plans / programs are cached per value (w.epi)
        w.half32 = True
        p16, _ = w.plan(M, th=16, io=io)
        if p16.t_us < p.t_us:
            p = p16
        else:
            w.half32 = False
    if output_tensor is None:
        mc = memory_config or ttnn.DRAM_MEMORY_CONFIG
        if mc.memory_layout != ttnn.TensorMemoryLayout.INTERLEAVED:
            raise ValueError("output must be interleaved (DRAM or L1)")
        output_tensor = ttnn.allocate_tensor_on_device(w.output_spec(a, p, mc), w.device)
    return w.run(a, M, p, output_tensor)


from ._mlp import MLPWeight, mlp, prepare_mlp  # noqa: E402  fused decode MLP (F1); imports this module lazily
from ._ccl import (  # noqa: E402  fused all-gather + matmul / matmul + reduce-scatter on the (1, 4) ring (X2)
    CollectiveWeight,
    all_gather_matmul,
    matmul_reduce_scatter,
    prepare_ag_weight,
    prepare_rs_weight,
)
