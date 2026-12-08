# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""DSV41_FUSE_OWNER_CMP=1 (default OFF): the ratio-2 compressor tail of the CSA owner layers (L2, L8, L14) of the spec verify block as ONE
16-core program (``ttnn.generic_op``) instead of 13.

Stock (tt/spec_attention.py ``_compress_block``, DSV41_CMP_FUSE=1 branch; then attention.py ``_rope_rows``; spec_paged.py ``_compress_keep_pre``):
    a = cmp_fuse.compress_shift(cs, prev_cs)              cs [1,1,T,1024] fp32 = [kv | score], T = U * n rows
    d = subtract(a, cs); pooled = addcmul(cs[..., :512], d[..., :512], sigmoid(d)[..., 512:])
    lat = rms_norm(typecast(pooled, bf16), weight=c_norm, eps)
    lat_pre = clone(lat)                                  (owner layers with an indexer: the index key is derived from it)
    out = addcmul(multiply(lat, Cg), linear(lat, Pf), Sg) (RoPE rows; Pf = the pair swap on the last 64 dims)
Fused (tt/decfuse_kernels/oc16_{reader,compute,writer}.cpp, the ttsim bench kernels of case owner_cmp): core j of a 4 x 4 block owns latent
tile column j; the shift is addressing (cs tiles j, j + 16 + prev_cs rows), the norm's row sums are exchanged between the 16 cores (unicast rows
+ semaphore), every core sums them in the same fixed order. Writes lat_pre and out.

Numerics: NOT bit-exact with the stock chain (ttsim, oc6 kernels: PCC 1.0, max abs diff 0.031 .. 0.0625 on 1272 .. 7312 values at T = 4 .. 24;
the stock rms_norm keeps bf16 intermediates, the fused one fp32; the stock RoPE rounds lat * C to bf16 before the addcmul). Against float64 the
fused output is never further off than the stock one (max abs 0.016 .. 0.031 vs 0.031 .. 0.047). Accuracy gate: see
dsv4-logs/program/decode_fusion/INTEGRATION_oc_eg_kc.md.
DSV41_FUSE_OWNER_CMP_EXACT=1 (with DSV41_FUSE_OWNER_CMP=1; ttsim case variant ok_x): the bit-exact form, at every SUPPORTED shape on ttsim
and on one chip. A 17th core runs the stock rms_norm in a 16-bit DST (tt/fused_norm16.py); the pooled addcmul / typecast and the RoPE
multiply / addcmul round as the stock ops (OC_EXACT in oc16_*.cpp). No norm core in the grid: stock chain.

Covers the served (U, n) of B=4 / 8 / 16 at k = 3 / 5 (``SUPPORTED``, each one ttsim-run); anything else, the RoPE flags that change the stock
``_rope_rows`` maths, or tensors in another layout fall back to the stock chain (logged once per reason).
"""

import os
import struct

import ttnn
from models.demos.blackhole.deepseek_v41_flash.tt import fused_norm16 as _N16

KDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "decfuse_kernels")
HEAD = 512
NC = 16  # one core per latent tile column
NUM_CBS = 64  # host NUM_CIRCULAR_BUFFERS: length of the unpack-to-dest mode list
# CB indices of oc16_*.cpp
(C_A, C_CS, C_X, C_SQ, C_E, C_PART, C_ZP, C_GAM, C_LAT, C_C, C_S, C_P, C_MM, C_M, C_ZERO, C_PRE, C_OUT) = range(17)
T4, T2 = 4096, 2048  # fp32 / bf16 tile bytes
# (users per mesh row, rows per user) of the spec verify block: B = 4 / 8 / 16 -> U = 1 / 2 / 4, k = 3 / 5 -> n = 4 / 6 (ttsim shapes
# U1n4_T4, U1n6_T6, U2n4_T8, U2n6_T12, U4n4_T16, U4n6_T24)
SUPPORTED = frozenset((u, n) for u in (1, 2, 4) for n in (4, 6))
_TAG = 0xD5C
_LOGGED = set()


def enabled():
    return os.environ.get("DSV41_FUSE_OWNER_CMP", "0") == "1"


def exact():
    return os.environ.get("DSV41_FUSE_OWNER_CMP_EXACT", "0") == "1"


def f32_bits(v):
    return struct.unpack("<I", struct.pack("<f", float(v)))[0]


def _log_once(key, msg):
    if key not in _LOGGED:
        _LOGGED.add(key)
        print(f"DSV41_FUSE_OWNER_CMP: {msg}", flush=True)


def cb_plan():
    """[(CB index, pages, page bytes, fp32?)] per core of the 16 cores (the case's plan, ~52 KiB; no persistent L1). C_ZP, the exchange
    tile, has the same L1 address on every core (identical CB layout), which the remote row writes rely on."""
    return [
        (C_A, 2, T4, True),
        (C_CS, 2, T4, True),
        (C_X, 1, T2, False),
        (C_SQ, 1, T4, True),
        (C_E, 2, T4, True),
        (C_PART, 1, T4, True),
        (C_ZP, 1, T4, True),
        (C_GAM, 1, T2, False),
        (C_LAT, 1, T2, False),
        (C_C, 1, T2, False),
        (C_S, 1, T2, False),
        (C_P, 1, T2, False),
        (C_PRE, 1, T2, False),
        (C_OUT, 1, T2, False),
    ]


def cb_bytes():
    return sum(p * s for _, p, s, _ in cb_plan())


def _interleaved(t):
    mc = t.memory_config()
    return not mc.is_sharded()


def _tile(t, shape, dtype):
    return (
        [int(s) for s in t.shape] == list(shape)
        and t.dtype == dtype
        and t.layout == ttnn.TILE_LAYOUT
        and _interleaved(t)
    )


def stock_rope_reason():
    """None when the stock ``_rope_rows`` of the owner layer is the 3-op HiFi4 / fp32-accumulating chain the kernel reproduces."""
    if os.environ.get("DSV41_ATTN_FUSED_ROPE", "1") == "1" and os.environ.get("DSV41_ROPE_ROWS_FUSED", "0") == "1":
        return "DSV41_ROPE_ROWS_FUSED=1 (fused rows-layout RoPE)"
    lofi = os.environ.get("DSV41_ATTN_LIN_LOFI")
    if lofi == "fp32" or (
        lofi == "1" and "SW" in os.environ.get("DSV41_ATTN_LIN_LOFI_OPS", "QKV+QB+OA+OB+SWO+CP+SW").split("+")
    ):
        return f"DSV41_ATTN_LIN_LOFI={lofi} (LoFi RoPE linear)"
    if os.environ.get("DSV41_ATTN_LIN_HIFI2") == "1":
        return "DSV41_ATTN_LIN_HIFI2=1"
    if os.environ.get("DSV41_ATTN_LIN_FID", "HiFi4") != "HiFi4" or os.environ.get("DSV41_ATTN_LIN_FP32", "1") != "1":
        return "DSV41_ATTN_LIN_FID / DSV41_ATTN_LIN_FP32 changed"
    return None


def reason(cs, prev_cs, gamma, Cg, Sg, Pf, U, n):
    """None when the fused program covers this call exactly, else why not."""
    if (U, n) not in SUPPORTED:
        return f"U={U} n={n} (not a ttsim-verified shape)"
    why = stock_rope_reason()
    if why is not None:
        return why
    T = U * n
    try:
        if not _tile(cs, [1, 1, T, 2 * HEAD], ttnn.float32):
            return f"cs {list(cs.shape)} {cs.dtype} {cs.layout}"
        if not _tile(prev_cs, [1, 1, U, 2 * HEAD], ttnn.float32):
            return f"prev_cs {list(prev_cs.shape)} {prev_cs.dtype}"
        if not _tile(gamma, [1, 1, 1, HEAD], ttnn.bfloat16):
            return f"c_norm {list(gamma.shape)} {gamma.dtype} {gamma.layout}"
        for nm, t in (("Cg", Cg), ("Sg", Sg)):
            if not _tile(t, [1, 1, T, HEAD], ttnn.bfloat16):
                return f"{nm} {list(t.shape)} {t.dtype} {t.layout}"
        if not _tile(Pf, [1, 1, HEAD, HEAD], ttnn.bfloat16):
            return f"Pf {list(Pf.shape)} {Pf.dtype}"
    except Exception as e:  # noqa: BLE001 (anything unexpected: stock path)
        return f"inspect failed ({type(e).__name__})"
    return None


def _acc(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def _cb(idx, pages, size, fmt, cores):
    f = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=fmt, page_size=size)
    return ttnn.CBDescriptor(total_size=pages * size, core_ranges=cores, format_descriptors=[f])


def _kernel(name, cores, ct, rt, cfg, defines=()):
    return ttnn.KernelDescriptor(
        kernel_source=os.path.join(KDIR, name),  # absolute path: never resolved against the CWD
        source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
        core_ranges=cores,
        compile_time_args=ct,
        defines=list(defines),
        runtime_args=rt,
        config=cfg,
    )


def owner_cmp(cs, prev_cs, gamma, Cg, Sg, Pf, U, n, eps):
    """-> (lat_pre, rope) [1,1,T,512] bf16 TILE DRAM, or None (stock chain) when the call is not covered."""
    why = reason(cs, prev_cs, gamma, Cg, Sg, Pf, U, n)
    if why is not None:
        _log_once(why, f"stock chain ({why})")
        return None
    mesh = cs.device()
    x_mode = exact()
    if x_mode:
        why = _N16.grid_reason(mesh)
        if why is not None:
            _log_once("exact " + why, f"stock chain (exact form: {why})")
            return None
    T = U * n
    alloc = lambda: ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, T, HEAD]), ttnn.bfloat16, ttnn.TILE_LAYOUT, mesh, ttnn.DRAM_MEMORY_CONFIG
    )
    pre, out = alloc(), alloc()
    logical = [(j % 4, j // 4) for j in range(NC)]  # core j = latent tile column j
    phys = [mesh.worker_core_from_logical_core(ttnn.CoreCoord(x, y)) for (x, y) in logical]
    # the multicast rectangle is passed for the kernel's multicast variants only (the default exchange is unicast)
    x0, x1 = min(p.x for p in phys), max(p.x for p in phys)
    y0, y1 = min(p.y for p in phys), max(p.y for p in phys)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(3, 3))])
    # exact form: every CB and the norm semaphores on the 16 cores + the norm core (one L1 address per CB everywhere)
    cbcores = _N16.core_set((3, 3)) if x_mode else cores
    defines = [("OC_EXACT", "1")] if x_mode else []
    if x_mode:
        nphys = mesh.worker_core_from_logical_core(ttnn.CoreCoord(*_N16.NORM_CORE))
    ins = (cs, prev_cs, gamma, Cg, Sg, Pf)
    ct = [U, n, f32_bits(1.0 / HEAD), f32_bits(eps * HEAD)]
    ct_rd = ct + sum((_acc(t) for t in ins), [])
    ct_wr = ct + [NC] + _acc(pre) + _acc(out)
    # one RuntimeArgs object per kernel (a shared object writes out of bounds for kernels on other core groups)
    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    ucast = [v for p in phys for v in (p.x, p.y)]
    for j, (x, y) in enumerate(logical):
        # buffer addresses are runtime args: a captured trace keeps the addresses of its own allocations
        rd[x][y] = [t.buffer_address() for t in ins] + [j]
        wr[x][y] = (
            [pre.buffer_address(), out.buffer_address(), j, x0, y0, x1, y1]
            + ucast
            + ([nphys.x, nphys.y] if x_mode else [])
        )
        cp[x][y] = [j]
    reader = _kernel("oc16_reader.cpp", cores, ct_rd, rd, ttnn.ReaderConfigDescriptor(), defines)
    writer = _kernel("oc16_writer.cpp", cores, ct_wr, wr, ttnn.WriterConfigDescriptor(), defines)
    # the case's compute settings: HiFi4, fp32 DST, UnpackToDestFp32 on the eltwise input CBs; matmul operands (x^2, E, Z', Pf) stay
    # Default (SrcA / SrcB hold Tf32 at most)
    cfg = ttnn.ComputeConfigDescriptor()
    cfg.math_fidelity = ttnn.MathFidelity.HiFi4
    cfg.fp32_dest_acc_en = True
    cfg.math_approx_mode = False
    modes = [ttnn.UnpackToDestMode.Default] * NUM_CBS
    for i in (C_A, C_CS, C_X, C_GAM, C_LAT, C_C, C_S):
        modes[i] = ttnn.UnpackToDestMode.UnpackToDestFp32
    cfg.unpack_to_dest_mode = modes
    compute = _kernel("oc16_compute.cpp", cores, ct, cp, cfg, defines)
    cbs = [_cb(i, p, sz, ttnn.float32 if f32 else ttnn.bfloat16, cbcores) for i, p, sz, f32 in cb_plan()]
    sems = [ttnn.SemaphoreDescriptor(id=0, core_type=ttnn.CoreType.WORKER, core_ranges=cores, initial_value=0)]
    kernels, ct_n = [reader, writer, compute], ()
    if x_mode:
        nk, ncbs, nsems, ct_n = _N16.parts(cbcores, phys, gamma, HEAD, eps, C_LAT)
        kernels, cbs, sems = kernels + nk, cbs + ncbs, sems + nsems
    prog = ttnn.ProgramDescriptor(kernels=kernels, semaphores=sems, cbs=cbs)
    # every program input except runtime-arg VALUES (re-applied from this descriptor on a cache hit): compile-time args (U, n, eps, the
    # accessors), the form and the core set
    key = (tuple(ct_rd), tuple(ct_wr), tuple(ct), NC, x_mode, tuple(ct_n))
    prog.custom_program_hash = (_TAG << 40) | (hash(key) & ((1 << 40) - 1))
    ttnn.generic_op(list(ins) + [pre, out], prog)
    return pre, out
