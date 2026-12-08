# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DSV41_FUSE_ENGRAM_GATE=1 (default OFF): the Engram gate of the decode layers L1 / L14 (everything after the kv matmul + all-gather,
``DSV41DeviceEngram._gate_matmul``, 22 programs) as ONE program (``ttnn.generic_op``) on NC cores (default 32).

Stock (tt/engram.py ``_gate_matmul``), x [T,1,4,D] fp32 streams, kv [1,1,T,5D] bf16 (row t = token t):
    key / value re-laid to the compact [1,1,4T,D] fp32 layout (to_layout / slice / reshape / repeat / typecast), xr = x viewed the same way
    a = sum x*x, b = sum k*k, c = sum (x*w')*k       matmuls with a ones column (w' = q_w * k_w * D^-0.5, row-tiled per T)
    rstd = rsqrt(a/D + eps) * rsqrt(b/D + eps); dot = c * rstd; gate = sigmoid(sign(dot) * sqrt(max(|dot|, 1e-6)))
    out = reshape(addcmul(xr, gate, value), [T,1,4,D])
Fused (tt/decfuse_kernels/eg2_{reader,compute,writer}.cpp, the ttsim bench kernels of case engram_gate, v2): core c owns D tile columns
[c * DPC, (c + 1) * DPC); x rows straight from the stream tiles, key / value re-laid by exact 0/1 selection matmuls, row sums as matmuls
with a ones column (the stock orientation), the 32 partial row sums gathered on core 0 (hi / lo split, fixed order), the gate with the
stock SFPU ops, multicast back, out = x + gate * v written as rows 0..3 of every [4, D] slab tile.

The writer leaves rows 4..31 of the output tiles untouched, and some consumers of the stream need that padding to be exactly 0 (the
mhc_stream_pool rule): the output is a persistent zero-initialised buffer per (Engram layer, T), allocated on the first (eager) call, like
``_weight_rows``. The [1,1,32,D] weight constant (row r = w'[r % 4]) is built on the first call too. Both before any trace capture.

Numerics: NOT bit-exact with the stock chain: the cross-core sum order of a, b, c differs from the stock single-core K loop. ttsim, previous
kernel revision vs stock: PCC 1.0, max abs diff 1.5e-4 .. 8.2e-4 on the fp32 output at T = 4 .. 24, NC = 32. These kernels were run fused
only: PCC 1.0 vs float64, max abs vs float64 at most 1.13x the stock chain's (T = 12). Accuracy gate: dsv4-logs/program/decode_fusion/
INTEGRATION_oc_eg_kc.md.

Covers the (T, NC) pairs in ``SUPPORTED`` (each one ttsim-run); anything else falls back to the stock chain (logged once per reason).
L1: ``cb_bytes(T, NC)`` per core (T = 24, NC = 32: 414 KiB), transient CBs only.

DSV41_FUSE_ENGRAM_GATE=2 (``gate_exact``): bit-exact with the stock chain. Three programs instead of 22: (1) the products x*x, k*k,
(x*w')*k on NC cores (egx_reader / egxa_*: the stock layouts, binary_ng's SFPU multiply) written as one stacked [1,1,3*32*NRT,D] fp32
tensor, row block k = the stock chain's k-th matmul input; (2) the stock ones-column matmul on that tensor, same compute config and core
grid (``create_matmul_1d_systolic_array_program_config`` gives in0_block_w = 160 / 16 = 10 at every M, so each row keeps the stock
K-block sum order; rows are independent); (3) on NC cores (egx_reader / egxc_*): the gate from the row sums with the calls binary_ng
generates for the stock ops, its column spread over the row with the SFPU column broadcast, value re-laid by an exact selection
matmul, out = the stock ternary addcmul SFPU call, written into the persistent output buffer. The row-sum chain stays one core per row
tile, serial over K, as in the stock matmul.
"""

import os
import struct

import torch

import ttnn

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "decfuse_kernels")
HC, D = 4, 5120
DT = D // 32  # 160 tile columns
FLOOR = 1e-6  # the stock gate's max(|dot|, 1e-6)
NUM_CBS = 64
# CB indices of eg2_*.cpp
(E_X, E_K, E_W, E_V, E_SEL, E_E, E_KC, E_VC, E_P, E_ACC, E_ZP, E_GROW, E_GST, E_G, E_GC) = range(15)
E_OUT = 16
T4, T2 = 4096, 2048
# (T rows per mesh row, cores): B = 4 / 8 / 16 at k = 3 / 5 on 32 cores, plus the two T = 16 core counts of the ttsim ranking
SUPPORTED = frozenset([(t, 32) for t in (4, 6, 8, 12, 16, 24)] + [(16, 20), (16, 40)])
_TAG = 0xD5F
_LOGGED = set()


def enabled():
    return mode() in ("1", "2")


def mode():
    """ "1": the one-program gate (not bit-exact), "2": the bit-exact three-program form, else stock."""
    return os.environ.get("DSV41_FUSE_ENGRAM_GATE", "0")


def n_cores():
    return int(os.environ.get("DSV41_FUSE_ENGRAM_GATE_CORES", "32"))


def f32_bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _log_once(key, msg):
    if key not in _LOGGED:
        _LOGGED.add(key)
        print(f"DSV41_FUSE_ENGRAM_GATE: {msg}", flush=True)


def geometry(T, nc):
    """(DPC tile columns per core, NRT compact tiles per column, NB Z' blocks)."""
    return DT // nc, (T + 7) // 8, (2 * nc + 31) // 32


def cb_plan(T, nc):
    """[(CB index, pages, page bytes, fp32?)] per core (the case's plan; E_ZP is used on core 0 only but sits at the same L1 address on
    every core because the other cores write into it)."""
    dpc, nrt, nb = geometry(T, nc)
    return [
        (E_X, dpc * nrt, T4, True),  # compact x tiles, kept for phase 2
        (E_K, 4 * dpc, T2, False),  # key tiles as stored, resident
        (E_W, dpc, T4, True),
        (E_V, dpc, T2, False),
        (E_SEL, 5 * nrt, T2, False),
        (E_E, 2 * nrt, T4, True),
        (E_KC, 2, T2, False),
        (E_VC, dpc * nrt, T2, False),  # compact value tiles, kept for phase 2
        (E_P, 3 * dpc, T4, True),
        (E_ACC, 6, T4, True),
        (E_ZP, 3 * nrt * nb, T4, True),
        (E_GROW, 1, T4, True),
        (E_GST, 1, T4, True),
        (E_G, nrt, T4, True),
        (E_GC, nrt, T4, True),
        (E_OUT, 2, T4, True),
    ]


def cb_bytes(T, nc):
    return sum(p * s for _, p, s, _ in cb_plan(T, nc))


def _interleaved(t):
    return not t.memory_config().is_sharded()


def reason(x, kv, nc):
    """None when the fused program covers this call exactly, else why not."""
    try:
        T = int(x.shape[0])
        if (T, nc) not in SUPPORTED:
            return f"T={T} cores={nc} (not a ttsim-verified shape)"
        if [int(s) for s in x.shape] != [T, 1, HC, D] or x.dtype != ttnn.float32 or x.layout != ttnn.TILE_LAYOUT:
            return f"x {list(x.shape)} {x.dtype} {x.layout}"
        if (
            [int(s) for s in kv.shape] != [1, 1, T, (HC + 1) * D]
            or kv.dtype != ttnn.bfloat16
            or kv.layout != ttnn.TILE_LAYOUT
        ):
            return f"kv {list(kv.shape)} {kv.dtype} {kv.layout}"
        if not (_interleaved(x) and _interleaved(kv)):
            return "x / kv sharded"
        grid = x.device().compute_with_storage_grid_size()
        if grid.x < 4 or nc // 4 > grid.y:
            return f"grid {grid.x}x{grid.y} has no 4 x {nc // 4} block"
    except Exception as e:  # noqa: BLE001 (anything unexpected: stock path)
        return f"inspect failed ({type(e).__name__})"
    return None


def _wcmp(eng):
    """[1,1,32,D] fp32 constant, row r = w'[r % 4] (the stock ``_weight_rows`` values, one tile row for every T); built once per layer."""
    t = getattr(eng, "_eg_wcmp", None)
    if t is None:
        t = ttnn.from_torch(
            eng._w_scaled_torch.repeat(32 // HC, 1).reshape(1, 1, 32, D).contiguous(),
            device=eng.md,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(eng.md),
        )
        eng._eg_wcmp = t
    return t


def _persistent(eng, key, T, shape):
    """a persistent zero-initialised fp32 tile tensor per (engine, key, T), allocated on the first (eager) call."""
    bufs = eng.__dict__.setdefault(key, {})
    t = bufs.get(T)
    if (
        t is not None and not t.is_allocated()
    ):  # freed by a caller (must not happen in a traced model): re-create, never inside a capture
        t = None
    if t is None:
        t = ttnn.from_torch(
            torch.zeros(*shape),
            device=eng.md,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(eng.md),
        )
        bufs[T] = t
    return t


def _out_buf(eng, T):
    """persistent [T,1,4,D] fp32 output, padding rows 4..31 of every tile zero (the kernel writes rows 0..3 only)."""
    return _persistent(eng, "_eg_out", T, (T, 1, HC, D))


def _kernel(name, cores, ct, rt, cfg):
    return ttnn.KernelDescriptor(
        kernel_source=os.path.join(KDIR, name),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cores,
        compile_time_args=ct,
        defines=[],
        runtime_args=rt,
        config=cfg,
    )


def gate(eng, x, kv):
    """``eng._gate_matmul(x, kv)`` as one program -> streams [T,1,4,D] fp32 (a persistent buffer), or None (stock chain) when not covered."""
    if mode() == "2":
        return gate_exact(eng, x, kv)
    nc = n_cores()
    why = reason(x, kv, nc)
    if why is not None:
        _log_once(why, f"stock chain ({why})")
        return None
    _alloc_both(eng, int(x.shape[0]))
    mesh = x.device()
    T = int(x.shape[0])
    dpc, nrt, nb = geometry(T, nc)
    logical = [(c % 4, c // 4) for c in range(nc)]  # a 4 x nc/4 block: one multicast rectangle
    phys = [mesh.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy)) for (cx, cy) in logical]
    x0, x1 = min(p.x for p in phys), max(p.x for p in phys)
    y0, y1 = min(p.y for p in phys), max(p.y for p in phys)
    if (x1 - x0 + 1) * (y1 - y0 + 1) != nc:  # the gate multicast would reach cores outside the program
        _log_once("rect", f"stock chain (NoC rectangle {x0},{y0}..{x1},{y1} is not exactly the {nc} cores)")
        return None
    w = _wcmp(eng)
    out = _out_buf(eng, T)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, nc // 4 - 1))])
    ct = [T, dpc, nc, f32_bits(1.0 / D), f32_bits(eng.eps), f32_bits(FLOOR)]
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    ct_rd = ct + acc(x) + acc(kv) + acc(w)
    ct_wr = ct + acc(out)
    p0 = phys[0]
    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c, (cx, cy) in enumerate(logical):
        root = 1 if c == 0 else 0
        rd[cx][cy] = [x.buffer_address(), kv.buffer_address(), w.buffer_address(), c * dpc, root]
        wr[cx][cy] = [out.buffer_address(), c * dpc, c, p0.x, p0.y, root, x0, y0, x1, y1]
        cp[cx][cy] = [root]
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en = True
    cfg.math_approx_mode = False
    modes = [ttnn.UnpackToDestMode.Default] * NUM_CBS
    for i in (E_X, E_W, E_KC, E_VC, E_G, E_GC):  # matmul operands (K, V, SEL, E, P, Z') stay Default
        modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    kernels = [
        _kernel("eg2_reader.cpp", cores, ct_rd, rd, ttnn.ReaderConfigDescriptor()),
        _kernel("eg2_writer.cpp", cores, ct_wr, wr, ttnn.WriterConfigDescriptor()),
        _kernel("eg2_compute.cpp", cores, ct, cp, cfg),
    ]
    cbs = []
    for i, pages, size, f32 in cb_plan(T, nc):
        fmt = ttnn.CBFormatDescriptor(
            buffer_index=i, data_format=ttnn.float32 if f32 else ttnn.bfloat16, page_size=size
        )
        cbs.append(ttnn.CBDescriptor(total_size=pages * size, core_ranges=cores, format_descriptors=[fmt]))
    sems = [
        ttnn.SemaphoreDescriptor(
            id=0, core_type=ttnn.CoreType.WORKER, core_ranges=cores, initial_value=0
        ),  # partials arrived
        ttnn.SemaphoreDescriptor(
            id=1, core_type=ttnn.CoreType.WORKER, core_ranges=cores, initial_value=0
        ),  # gate ready
    ]
    prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
    # compile-time args (T, geometry, eps, accessors) and the core block; addresses / NoC coordinates are runtime args
    prog.custom_program_hash = (_TAG << 40) | (hash((tuple(ct_rd), tuple(ct_wr), nc)) & ((1 << 40) - 1))
    ttnn.generic_op([x, kv, w, out], prog)
    return out


# ---- DSV41_FUSE_ENGRAM_GATE=2: bit-exact form (kernels egx_reader.cpp, egxa_*.cpp, egxc_*.cpp)
(X_X, X_K, X_W, X_V, X_SEL, X_S, X_KC, X_VC, X_P) = (0, 1, 2, 3, 4, 5, 6, 7, 8)
X_GB, X_OUT = 14, 16
_TAG_X = 0xD60
_TAG_Y = 0xD61  # the spread layout (DSV41_EGX_SPREAD=1)


def cb_plan_exact(T, nc, phase):
    dpc, nrt = DT // nc, (T + 7) // 8
    common = [(X_X, 2, T4, True), (X_SEL, 5 * nrt, T2, False)]
    if phase == 0:
        return common + [(X_K, 4 * dpc, T2, False), (X_W, dpc, T4, True), (X_KC, 2, T2, False), (X_P, 6, T4, True)]
    return common + [
        (X_S, 3 * nrt, T4, True),
        (X_V, dpc, T2, False),
        (X_VC, 2, T2, False),
        (X_GB, nrt, T4, True),
        (X_OUT, 2, T4, True),
    ]


def _p_buf(eng, T):
    """persistent stacked products [1,1,3*32*NRT,D] fp32: row block k (32*NRT rows) = the stock chain's k-th matmul input."""
    return _persistent(eng, "_egx_p", T, (1, 1, 3 * 32 * ((T + 7) // 8), D))


def _out_buf_x(eng, T):
    """the exact form's own persistent output (same layout as ``_out_buf``)."""
    return _persistent(eng, "_egx_out", T, (T, 1, HC, D))


def _alloc_both(eng, T):
    """the persistent buffers of both forms, so that one eager call of either (the A/B harness's compile pass, which runs each flag at
    its highest value only) allocates them before any trace exists."""
    _wcmp(eng), _out_buf(eng, T), _p_buf(eng, T), _out_buf_x(eng, T)


def _program_exact(T, nc, phase, ins, out_t, eng):
    dpc = DT // nc
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, nc // 4 - 1))])
    ct = [T, dpc, nc, phase, f32_bits(1.0 / D), f32_bits(eng.eps), f32_bits(FLOOR)]
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    ct_rd = ct + acc(ins[0]) + acc(ins[1]) + acc(ins[2])
    ct_wr = ct + acc(out_t)
    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for c in range(nc):
        cx, cy = c % 4, c // 4
        rd[cx][cy] = [ins[0].buffer_address(), ins[1].buffer_address(), ins[2].buffer_address(), c * dpc]
        wr[cx][cy] = [out_t.buffer_address(), c * dpc]
        cp[cx][cy] = [0]
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en = True
    cfg.math_approx_mode = False
    modes = [ttnn.UnpackToDestMode.Default] * NUM_CBS
    for i in (X_X, X_W, X_S, X_GB):  # fp32 copies straight to DST; the selection matmul operands stay Default
        modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    tag = "egxa" if phase == 0 else "egxc"
    kernels = [
        _kernel("egx_reader.cpp", cores, ct_rd, rd, ttnn.ReaderConfigDescriptor()),
        _kernel(f"{tag}_writer.cpp", cores, ct_wr, wr, ttnn.WriterConfigDescriptor()),
        _kernel(f"{tag}_compute.cpp", cores, ct, cp, cfg),
    ]
    cbs = []
    for i, pages, size, f32 in cb_plan_exact(T, nc, phase):
        fmt = ttnn.CBFormatDescriptor(
            buffer_index=i, data_format=ttnn.float32 if f32 else ttnn.bfloat16, page_size=size
        )
        cbs.append(ttnn.CBDescriptor(total_size=pages * size, core_ranges=cores, format_descriptors=[fmt]))
    prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    prog.custom_program_hash = (_TAG_X << 40) | (hash((tuple(ct_rd), tuple(ct_wr), nc, phase)) & ((1 << 40) - 1))
    return prog


def spread():
    """DSV41_EGX_SPREAD=1: the exact form's two custom programs spread over the grid (egy_*.cpp), one row tile per core group."""
    return os.environ.get("DSV41_EGX_SPREAD", "0") == "1"


def spread_plan(T, gx, gy, cap=0):
    """(DPC, R, [(x, y, rt0, d0, ND)]): NRT groups of cores, group g owns compact row tile g; a group's ND <= DPC tile columns
    per core over as many cores as the grid (or ``cap``) allows."""
    nrt = (T + 7) // 8
    ncores = gx * gy if cap <= 0 else min(cap, gx * gy)
    if nrt > ncores:
        return None
    dpc = -(-DT // (ncores // nrt))
    ncd = -(-DT // dpc)
    cores, j = [], 0
    for g in range(nrt):
        for c in range(ncd):
            cores.append((j % gx, j // gx, g, c * dpc, min(dpc, DT - c * dpc)))
            j += 1
    return dpc, 1, cores


def _cb_plan_spread(T, dpc, R, phase):
    nrt = (T + 7) // 8
    common = [(X_X, R * dpc, T4, True), (X_SEL, 5 * R, T2, False)]
    if phase == 0:
        return common + [(X_K, 4 * dpc, T2, False), (X_W, dpc, T4, True), (X_KC, 2, T2, False), (X_P, 6, T4, True)]
    return common + [
        (X_S, 3 * nrt, T4, True),
        (X_V, dpc, T2, False),
        (X_VC, 2, T2, False),
        (X_GB, R, T4, True),
        (X_OUT, 2, T4, True),
    ]


def _program_spread(T, plan, phase, ins, out_t, eng):
    dpc, R, layout = plan
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(cx, cy), ttnn.CoreCoord(cx, cy)) for cx, cy, *_ in layout])
    ct = [T, dpc, len(layout), phase, f32_bits(1.0 / D), f32_bits(eng.eps), f32_bits(FLOOR), R]
    acc = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())
    ct_rd = ct + acc(ins[0]) + acc(ins[1]) + acc(ins[2])
    ct_wr = ct + acc(out_t)
    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    for cx, cy, rt0, d0, nd in layout:
        rd[cx][cy] = [ins[0].buffer_address(), ins[1].buffer_address(), ins[2].buffer_address(), d0, nd, rt0]
        wr[cx][cy] = [out_t.buffer_address(), d0, nd, rt0]
        cp[cx][cy] = [nd] if phase == 0 else [nd, rt0]
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en = True
    cfg.math_approx_mode = False
    modes = [ttnn.UnpackToDestMode.Default] * NUM_CBS
    for i in (X_X, X_W, X_S, X_GB):
        modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    tag = "egya" if phase == 0 else "egyc"
    kernels = [
        _kernel("egy_reader.cpp", cores, ct_rd, rd, ttnn.ReaderConfigDescriptor()),
        _kernel(f"{tag}_writer.cpp", cores, ct_wr, wr, ttnn.WriterConfigDescriptor()),
        _kernel(f"{tag}_compute.cpp", cores, ct, cp, cfg),
    ]
    cbs = []
    for i, pages, size, f32 in _cb_plan_spread(T, dpc, R, phase):
        fmt = ttnn.CBFormatDescriptor(
            buffer_index=i, data_format=ttnn.float32 if f32 else ttnn.bfloat16, page_size=size
        )
        cbs.append(ttnn.CBDescriptor(total_size=pages * size, core_ranges=cores, format_descriptors=[fmt]))
    prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=[], cbs=cbs)
    prog.custom_program_hash = (_TAG_Y << 40) | (
        hash((tuple(ct_rd), tuple(ct_wr), tuple(layout), phase)) & ((1 << 40) - 1)
    )
    return prog


def gate_exact(eng, x, kv):
    """``eng._gate_matmul(x, kv)`` bit for bit in 3 programs -> streams [T,1,4,D] fp32 (a persistent buffer), or None when not covered."""
    nc = n_cores()
    why = reason(x, kv, nc)
    if why is not None:
        _log_once(why, f"stock chain ({why})")
        return None
    T = int(x.shape[0])
    _alloc_both(eng, T)
    w, p, out = _wcmp(eng), _p_buf(eng, T), _out_buf_x(eng, T)
    plan = None
    if spread():
        g = x.device().compute_with_storage_grid_size()
        plan = spread_plan(T, g.x, g.y, int(os.environ.get("DSV41_EGX_SPREAD_CORES", "0")))
        if plan is None:
            _log_once(("spread", T), f"spread: T={T} has more row tiles than cores; 32-core layout")
    if plan is not None:
        ttnn.generic_op([x, kv, w, p], _program_spread(T, plan, 0, (x, kv, w), p, eng))
    else:
        ttnn.generic_op([x, kv, w, p], _program_exact(T, nc, 0, (x, kv, w), p, eng))
    mm = lambda t: ttnn.matmul(
        t, eng._ones_col, compute_kernel_config=eng.ckc_norm, dtype=ttnn.float32, core_grid=ttnn.CoreGrid(y=2, x=8)
    )  # the stock ``mm`` of _gate_matmul
    if (
        os.environ.get("DSV41_EGX_SPLIT_MM", "0") == "1"
    ):  # one matmul per row block, as the stock chain calls it (A/B of the stacking)
        r = 32 * ((T + 7) // 8)
        s = ttnn.concat([mm(ttnn.slice(p, [0, 0, k * r, 0], [1, 1, (k + 1) * r, D])) for k in range(3)], dim=2)
    else:
        s = mm(p)  # [1,1,3*32*NRT,1]
    if plan is not None:
        ttnn.generic_op([x, kv, s, out], _program_spread(T, plan, 1, (x, kv, s), out, eng))
    else:
        ttnn.generic_op([x, kv, s, out], _program_exact(T, nc, 1, (x, kv, s), out, eng))
    return out
