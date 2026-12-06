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
    return os.environ.get("DSV41_FUSE_ENGRAM_GATE", "0") == "1"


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


def _out_buf(eng, T):
    """persistent [T,1,4,D] fp32 output, padding rows 4..31 of every tile zero (the kernel writes rows 0..3 only)."""
    bufs = eng.__dict__.setdefault("_eg_out", {})
    t = bufs.get(T)
    if (
        t is not None and not t.is_allocated()
    ):  # freed by a caller (must not happen in a traced model): re-create, never inside a capture
        t = None
    if t is None:
        t = ttnn.from_torch(
            torch.zeros(T, 1, HC, D),
            device=eng.md,
            dtype=ttnn.float32,
            layout=ttnn.TILE_LAYOUT,
            memory_config=ttnn.DRAM_MEMORY_CONFIG,
            mesh_mapper=ttnn.ReplicateTensorToMesh(eng.md),
        )
        bufs[T] = t
    return t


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
    nc = n_cores()
    why = reason(x, kv, nc)
    if why is not None:
        _log_once(why, f"stock chain ({why})")
        return None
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
