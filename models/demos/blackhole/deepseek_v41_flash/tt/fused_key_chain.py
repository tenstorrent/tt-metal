# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DSV41_FUSE_KEY_CHAIN=1 (default OFF): the index-key chain of the owner layers (L2, L8, L14 ratio 2, L20 ratio 1) of the spec verify block as
ONE 4-core program (``ttnn.generic_op``) instead of 6; key_rows / key_append after it stay as they are.

Stock (tt/spec_paged.py ``SpecIndexer.append_key_block``), on the block's pre-RoPE latents lat_pre [1,1,R,512] bf16, R = U * n rows:
    k = linear(lat_pre, wk, ckc)                                    wk [1,1,512,128] bf16, ckc = HiFi4 + fp32 accumulation
    k = rms_norm(typecast(k, bf16), weight=k_norm_w, epsilon=k_eps)
    k = addcmul(multiply(k, iCg), matmul(k, P, ckc), iSg)            P = the pair swap on dims 64..127
Fused (tt/decfuse_kernels/kc_{reader,compute,writer}.cpp, the ttsim bench kernels of case key_chain): core j = key tile column j; the linear
(16 tile products, fp32 accumulation, packed bf16), the norm with a 4-core row-sum exchange, and the RoPE rows in one pass.

Numerics: NOT bit-exact with the stock chain (ttsim: PCC 1.0, max abs diff 0.031 on 335 .. 1662 of 512 .. 3072 values; the stock rms_norm keeps
bf16 intermediates, the fused one fp32; vs float64 fused 0.016 .. 0.031, stock 0.031 .. 0.047, never worse per shape). Accuracy gate:
dsv4-logs/program/decode_fusion/INTEGRATION_oc_eg_kc.md.
DSV41_FUSE_KEY_CHAIN_EXACT=1 (with DSV41_FUSE_KEY_CHAIN=1; ttsim case variant ok_x): the bit-exact form, at every SUPPORTED shape on ttsim
and on one chip. A 5th core runs the stock rms_norm in a 16-bit DST (tt/fused_norm16.py) and the RoPE multiply / addcmul round as the
stock ops (KC_EXACT in kc_*.cpp). No norm core in the grid: stock chain.

Covers R in ``SUPPORTED`` (B=4 / 8 / 16 at k = 3 / 5, each one ttsim-run); anything else or tensors in another layout fall back to the stock
chain (logged once per reason).
"""

import os
import struct

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import fused_norm16 as _N16

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "decfuse_kernels")
DIM, IN_DIM = 128, 512
NC = 4  # one core per key tile column
NUM_CBS = 64
# CB indices of kc_*.cpp
(C_L, C_W, C_X, C_SQ, C_E, C_PART, C_ZP, C_GAM, C_LAT, C_C, C_S, C_P) = range(12)
C_OUT = 16
T4, T2 = 4096, 2048
SUPPORTED = frozenset(
    (4, 6, 8, 12, 16, 24)
)  # rows per mesh row: users per row (1 / 2 / 4) x (k + 1) (ttsim shapes T4 .. T24)
_TAG = 0xD5E
_LOGGED = set()


def enabled():
    return os.environ.get("DSV41_FUSE_KEY_CHAIN", "0") == "1"


def exact():
    return os.environ.get("DSV41_FUSE_KEY_CHAIN_EXACT", "0") == "1"


def f32_bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _log_once(key, msg):
    if key not in _LOGGED:
        _LOGGED.add(key)
        print(f"DSV41_FUSE_KEY_CHAIN: {msg}", flush=True)


def cb_plan():
    """[(CB index, pages, page bytes, fp32?)] per core (the case's plan, ~100 KiB of which 64 KiB are the linear's operands)."""
    return [
        (C_L, 16, T2, False),
        (C_W, 16, T2, False),
        (C_X, 1, T2, False),
        (C_SQ, 1, T4, True),
        (C_E, 2, T4, True),
        (C_PART, 1, T4, True),
        (C_ZP, 1, T4, True),  # the exchange tile: same L1 address on every core
        (C_GAM, 1, T2, False),
        (C_LAT, 1, T2, False),
        (C_C, 1, T2, False),
        (C_S, 1, T2, False),
        (C_P, 1, T2, False),
        (C_OUT, 1, T2, False),
    ]


def cb_bytes():
    return sum(p * s for _, p, s, _ in cb_plan())


def _tile(t, shape, dtype):
    return (
        [int(s) for s in t.shape] == list(shape)
        and t.dtype == dtype
        and t.layout == ttnn.TILE_LAYOUT
        and not t.memory_config().is_sharded()
    )


def reason(lat_pre, wk, gamma, iCg, iSg, P):
    """None when the fused program covers this call exactly, else why not."""
    try:
        R = int(lat_pre.shape[-2])
        if R not in SUPPORTED:
            return f"R={R} (not a ttsim-verified shape)"
        if not _tile(lat_pre, [1, 1, R, IN_DIM], ttnn.bfloat16):
            return f"lat_pre {list(lat_pre.shape)} {lat_pre.dtype} {lat_pre.layout}"
        if not _tile(wk, [1, 1, IN_DIM, DIM], ttnn.bfloat16):
            return f"wk {list(wk.shape)} {wk.dtype}"
        if not _tile(gamma, [1, 1, 1, DIM], ttnn.bfloat16):
            return f"k_norm_w {list(gamma.shape)} {gamma.dtype}"
        for nm, t in (("iCg", iCg), ("iSg", iSg)):
            if not _tile(t, [1, 1, R, DIM], ttnn.bfloat16):
                return f"{nm} {list(t.shape)} {t.dtype} {t.layout}"
        if not _tile(P, [1, 1, DIM, DIM], ttnn.bfloat16):
            return f"P {list(P.shape)} {P.dtype}"
    except Exception as e:  # noqa: BLE001 (anything unexpected: stock path)
        return f"inspect failed ({type(e).__name__})"
    return None


def _acc(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def _kernel(name, cores, ct, rt, cfg, defines=()):
    return ttnn.KernelDescriptor(
        kernel_source=os.path.join(KDIR, name),
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cores,
        compile_time_args=ct,
        defines=list(defines),
        runtime_args=rt,
        config=cfg,
    )


def key_chain(lat_pre, wk, gamma, iCg, iSg, P, eps):
    """lat_pre [1,1,R,512] bf16 -> RoPE'd normalised keys [1,1,R,128] bf16 TILE DRAM, or None (stock chain) when not covered."""
    why = reason(lat_pre, wk, gamma, iCg, iSg, P)
    if why is not None:
        _log_once(why, f"stock chain ({why})")
        return None
    mesh = lat_pre.device()
    x_mode = exact()
    if x_mode:
        why = _N16.grid_reason(mesh)
        if why is not None:
            _log_once("exact " + why, f"stock chain (exact form: {why})")
            return None
    R = int(lat_pre.shape[-2])
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, R, DIM]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    logical = [(j, 0) for j in range(NC)]
    phys = [mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y)) for (x, y) in logical]
    x0, x1 = min(p.x for p in phys), max(p.x for p in phys)
    y0, y1 = min(p.y for p in phys), max(p.y for p in phys)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(NC - 1, 0))])
    # exact form: every CB and the norm semaphores on the 4 cores + the norm core (one L1 address per CB everywhere)
    cbcores = _N16.core_set((NC - 1, 0)) if x_mode else cores
    defines = [("KC_EXACT", "1")] if x_mode else []
    if x_mode:
        nphys = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*_N16.NORM_CORE))
    ins = (lat_pre, wk, gamma, iCg, iSg, P)
    ct = [R, NC, f32_bits(1.0 / DIM), f32_bits(eps * DIM)]
    ct_rd = ct + sum((_acc(t) for t in ins), [])
    ct_wr = ct + [0] + _acc(out)
    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    ucast = [v for p in phys for v in (p.x, p.y)]
    for j, (x, y) in enumerate(logical):
        rd[x][y] = [t.buffer_address() for t in ins] + [j]
        wr[x][y] = [0, out.buffer_address(), j, x0, y0, x1, y1] + ucast + ([nphys.x, nphys.y] if x_mode else [])
        cp[x][y] = [j]
    reader = _kernel("kc_reader.cpp", cores, ct_rd, rd, ttnn.ReaderConfigDescriptor(), defines)
    writer = _kernel("kc_writer.cpp", cores, ct_wr, wr, ttnn.WriterConfigDescriptor(), defines)
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en = True
    cfg.math_approx_mode = False
    modes = [ttnn.UnpackToDestMode.Default] * NUM_CBS
    for i in (C_X, C_GAM, C_LAT, C_C, C_S):  # matmul operands (L, W, SQ, E, ZP, P) stay Default
        modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    compute = _kernel("kc_compute.cpp", cores, ct, cp, cfg, defines)
    cbs = []
    for i, pages, size, f32 in cb_plan():
        fmt = ttnn.CBFormatDescriptor(
            buffer_index=i, data_format=ttnn.float32 if f32 else ttnn.bfloat16, page_size=size
        )
        cbs.append(ttnn.CBDescriptor(total_size=pages * size, core_ranges=cbcores, format_descriptors=[fmt]))
    sems = [ttnn.SemaphoreDescriptor(id=0, core_type=ttnn.CoreType.WORKER, core_ranges=cores, initial_value=0)]
    kernels, ct_n = [reader, writer, compute], ()
    if x_mode:
        nk, ncbs, nsems, ct_n = _N16.parts(cbcores, phys, gamma, DIM, eps, C_LAT)
        kernels, cbs, sems = kernels + nk, cbs + ncbs, sems + nsems
    prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
    key = (tuple(ct_rd), tuple(ct_wr), tuple(ct), NC, x_mode, tuple(ct_n))
    prog.custom_program_hash = (_TAG << 40) | (hash(key) & ((1 << 40) - 1))
    ttnn.generic_op(list(ins) + [out], prog)
    return out
