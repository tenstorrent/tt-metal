# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""qkv projection with qk_norm_rope fused as its epilogue, one ttnn.generic_op.

    q, k, v = qkv_norm_rope(x, w_qkv, cos, sin_signed, gamma_q, gamma_k, num_heads=8, num_kv_heads=2, eps=...)

= tt/qk_norm_rope.qk_norm_rope(x @ w_qkv, ...) without the qkv tensor ever reaching DRAM (it was written and read
back once per layer: 2 x 16384 x 3072 bfp8 = 107 MB at 32x512). The matmul is the row-owning design of
tt/mm_row.py: every core owns whole tile rows of x (all K resident), w streamed as full-K
panels of pw = 4 tiles multicast from one sender; two panels = one 256-wide head. Per owned row and q/k head the
epilogue runs RMSNorm(1 + w) + RoPE on the head's 8 tiles (bf16 in L1) and writes Q/K head-major; V heads are
packed straight to the V layout. Matmul at mm_fid (LLK template fidelity), epilogue at `fidelity`, fp32 DST.
x [1, 1, M, K] TILE (bf16); w [1, 1, K, (nq + 2 nkv) * D] (bfp8, permuted q/k channels as for qk_norm_rope);
cos / sin_signed [1, 1, M, D]; gamma_q / gamma_k [1, 1, 32, D] fp32. Outputs as qk_norm_rope (one dtype for q/k/v).
Kernels: tt/kernels/qkv_nr/. plan() is None when the resident rows do not fit the CB budget (then use the old path).

Without the bias channel the 2D variant (qkv_norm_rope_2d, kernels *2d.cpp) runs instead whenever it fits: grid column
= head, grid row = block of tile rows. Each head's weight column is read once per grid column and multicast down it
(resident), and x rows and cos / sin are multicast along grid rows, so no single core streams the whole weight. It also
covers row counts whose resident rows do not fit the 1D plan (32768+ rows). Same op order as the 1D kernel.
"""

from __future__ import annotations

import struct
from pathlib import Path

import ttnn
from models.demos.pplx_embed_v2_context.tt.attn_l1 import cb_budget

TILE = 32
KDIR = Path(__file__).resolve().parent / "kernels" / "qkv_nr"
_TB = {ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088, ttnn.bfloat4_b: 576, ttnn.float32: 4096}
_FID = {"lofi": ttnn.MathFidelity.LoFi, "hifi2": ttnn.MathFidelity.HiFi2, "hifi3": ttnn.MathFidelity.HiFi3,
        "hifi4": ttnn.MathFidelity.HiFi4}
_FID_INT = {"lofi": 0, "hifi2": 2, "hifi3": 3, "hifi4": 4}
CB_BUDGET = 1100 * 1024  # as mm_config.MM_CB_BUDGET (the L1 residual stream shares L1)
PW = 4
# The weight sender's writer (NOC1) reads the panels from DRAM while its reader multicasts on NOC0, with a single-sender
# credit handshake (3-panel weight CB; kernels/qkv_nr reader.cpp / writer.cpp WREAD): 8x512 259 -> 187 us, 16x512
# 302 -> 264, 32x512 470 -> 450 (op alone, trace replay). Bit-identical.
XD2 = 2  # x / cos / sin row slots of the 2D kernel


def _f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def _acc(t):
    return list(ttnn.TensorAccessorArgs(t).get_compile_time_args())


def _cb_list(rmax, kt, dt, x_dtype, w_dtype, cs_dtype, out_dtype, wd=2):
    """(cb index, pages, dtype) of the program."""
    return [
        (0, max(1, rmax) * kt, x_dtype),
        (1, wd * kt * PW, w_dtype),
        (2, max(1, rmax) * dt, cs_dtype),
        (3, max(1, rmax) * dt, cs_dtype),
        (4, 1, ttnn.bfloat16),
        (5, dt, ttnn.float32),
        (6, dt, ttnn.float32),
        (7, max(1, rmax) * dt, ttnn.bfloat16),
        (16, 2 * dt, out_dtype),
        (24, dt, ttnn.float32),
        (25, 1, ttnn.float32),
        (26, dt, ttnn.bfloat16),
    ]


def _units(mt, hpr, num_cores):
    """Per core (first row, rows, first head of the first row, last head of the last row) of an even split of the
    mt * hpr (row, head) units over num_cores cores (row-major core order)."""
    base, extra = divmod(mt * hpr, num_cores)
    out, u0 = [], 0
    for i in range(num_cores):
        cnt = base + (1 if i < extra else 0)
        if cnt == 0:
            out.append((0, 0, 0, 0))
            continue
        u1 = u0 + cnt
        r0, r1 = u0 // hpr, (u1 - 1) // hpr
        out.append((r0, r1 - r0 + 1, u0 % hpr, (u1 - 1) % hpr))
        u0 = u1
    return out


def plan(device, m_rows, k, d, x_dtype, w_dtype, cs_dtype, out_dtype, hpr=12, wd=2):
    """rows per core max, or None when the resident rows exceed the CB budget."""
    if any(t not in _TB for t in (x_dtype, w_dtype, cs_dtype, out_dtype)) or k % TILE or d != 2 * PW * TILE:
        return None
    g = device.compute_with_storage_grid_size()
    rmax = max(1, max(nr for _, nr, _, _ in _units(m_rows // TILE, hpr, g.x * g.y)))
    total = sum(p * _TB[t] for _, p, t in _cb_list(rmax, k // TILE, d // TILE, x_dtype, w_dtype, cs_dtype, out_dtype, wd))
    total += (2 + rmax) * _TB[out_dtype]  # bias-channel pad tiles (cb 27)
    return rmax if total <= cb_budget(device, CB_BUDGET) else None


def qkv_norm_rope(x, w, cos, sin_signed, gamma_q, gamma_k, *, num_heads, num_kv_heads, eps, out_dtype=ttnn.bfloat8_b,
                  rows_per_batch=None, mm_fid="lofi", fidelity="hifi4", pad=None):
    """pad (bias channel): (cst, kb) out_dtype tile tensors -- cst [1, 1, 64, 32] (tile 0: col 0 = 1, tile 1: 0),
    kb [1, 1, M, 32] (col 0 = key bias of the row's key position). q/k/v come out D + 32 wide: q pad = cst[0],
    k pad = kb[row], v pad = 0, so an SDPA over D + 32 adds 1 * bias to every score (no mask needed)."""
    if pad is None and plan2d(x.device(), x.shape[-2], x.shape[-1], cos.shape[-1], w.shape[-1],
                              num_heads + 2 * num_kv_heads, x.dtype, w.dtype, cos.dtype, out_dtype):
        return qkv_norm_rope_2d(x, w, cos, sin_signed, gamma_q, gamma_k, num_heads=num_heads, num_kv_heads=num_kv_heads,
                                eps=eps, out_dtype=out_dtype, rows_per_batch=rows_per_batch, mm_fid=mm_fid,
                                fidelity=fidelity)
    device = x.device()
    m_rows, k = x.shape[-2], x.shape[-1]
    d = cos.shape[-1]
    n = w.shape[-1]
    hpr = num_heads + 2 * num_kv_heads
    if n != hpr * d or d != 2 * PW * TILE or cos.shape[-2] != m_rows or m_rows % TILE:
        raise ValueError(f"qkv_norm_rope: x {tuple(x.shape)} w {tuple(w.shape)} cos {tuple(cos.shape)}")
    if plan(device, m_rows, k, d, x.dtype, w.dtype, cos.dtype, out_dtype, hpr) is None:
        raise ValueError("qkv_norm_rope: no plan (CB budget)")
    mt, kt, nt, dt = m_rows // TILE, k // TILE, n // TILE, d // TILE
    wr = plan(device, m_rows, k, d, x.dtype, w.dtype, cos.dtype, out_dtype, hpr, wd=3) is not None  # else reader-side reads
    wd = 3 if wr else 2
    s_rows = rows_per_batch or m_rows
    if m_rows % s_rows or s_rows % TILE:
        raise ValueError(f"qkv_norm_rope: rows_per_batch {s_rows} must divide {m_rows}")
    nb = m_rows // s_rows
    rs = s_rows // TILE if rows_per_batch else 0
    dram = ttnn.DRAM_MEMORY_CONFIG

    padt = 1 if pad is not None else 0
    if padt and (pad[0].dtype != out_dtype or pad[1].dtype != out_dtype or pad[1].shape[-2] != m_rows):
        raise ValueError("qkv_norm_rope: pad tensors must be out_dtype, kb M rows")

    def alloc(h):
        return ttnn.allocate_tensor_on_device(ttnn.Shape([nb, h, s_rows, d + TILE * padt]), out_dtype, ttnn.TILE_LAYOUT,
                                              device, dram)

    q, kk, v = alloc(num_heads), alloc(num_kv_heads), alloc(num_kv_heads)
    g = device.compute_with_storage_grid_size()
    num_cores = g.x * g.y
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
    # balanced ownership: units u = row * hpr + head split evenly; a core owns rows u0 // hpr .. (u1 - 1) // hpr,
    # the first row from head u0 % hpr, the last up to head (u1 - 1) % hpr (5 vs 4.27 whole rows per core with whole-row ownership)
    work = _units(mt, hpr, num_cores)
    rmax = max(1, max(nr for _, nr, _, _ in work))
    lo = device.worker_core_from_logical_core(ttnn.CoreCoord(0, 0))
    hi = device.worker_core_from_logical_core(ttnn.CoreCoord(g.x - 1, g.y - 1))
    in_addrs = [t.buffer_address() for t in (x, w, cos, sin_signed, gamma_q, gamma_k)]
    out_addrs = [t.buffer_address() for t in (q, kk, v)]
    rd_rt, wr_rt, cp_rt = [], [], []
    for (r0, nr, hf, hl), c in zip(work, ttnn.corerange_to_cores(cores, row_wise=True)):
        is_sender = int(c.x == 0 and c.y == 0)
        rd_rt.append(((c.x, c.y), [*in_addrs, r0, nr, is_sender, lo.x, lo.y, lo.x, lo.y, hi.x, hi.y]))
        wr_rt.append(((c.x, c.y), [*out_addrs, r0, nr, hf, hl, *([pad[0].buffer_address(), pad[1].buffer_address()]
                                                               if padt else [0, 0]), w.buffer_address(), is_sender]))
        cp_rt.append(((c.x, c.y), [nr, hf, hl]))
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(KDIR / "reader.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[kt, nt, PW, nt // PW, num_cores, dt, *_acc(x), *_acc(w), *_acc(cos), *_acc(sin_signed),
                               *_acc(gamma_q), *_acc(gamma_k),
                               # gammas ([32, D], equal rows) are read as row 0 per face + local replication
                               int(all(t.dtype == ttnn.float32 and tuple(t.padded_shape)[-2] == TILE
                                       for t in (gamma_q, gamma_k))),
                               int(wr)],
            runtime_args=rd_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KDIR / "writer.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[dt, PW, num_heads, num_kv_heads, mt, rs, *_acc(q), *_acc(kk), *_acc(v), padt,
                               *_acc(pad[0] if padt else q), *_acc(pad[1] if padt else q), int(wr), kt, nt, nt // PW, wd,
                               *_acc(w)],
            runtime_args=wr_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KDIR / "compute.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[kt, PW, dt, num_heads, num_kv_heads, _f32_bits(1.0 / d), _f32_bits(eps), _FID_INT[mm_fid],
                               max(1, rmax)],
            runtime_args=cp_rt,
            config=ttnn.ComputeConfigDescriptor(math_fidelity=_FID[fidelity], math_approx_mode=False,
                                                fp32_dest_acc_en=True),
        ),
    ]
    cbs = [
        ttnn.CBDescriptor(
            total_size=p * _TB[t],
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=t, page_size=_TB[t])],
        )
        for i, p, t in _cb_list(rmax, kt, dt, x.dtype, w.dtype, cos.dtype, out_dtype, wd) + ([(27, 2 + rmax, out_dtype)] if padt else [])
    ]
    sems = [ttnn.SemaphoreDescriptor(id=0, core_ranges=cores, initial_value=0),
            ttnn.SemaphoreDescriptor(id=1, core_ranges=cores, initial_value=0)]
    if wr:  # sender-local reader <-> writer weight-slot handshake (2, 3) and the credit counters (4, 5, 6)
        sems += [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in (2, 3, 4, 5, 6)]
    ttnn.generic_op([x, w, cos, sin_signed, gamma_q, gamma_k, q, kk, v, *(pad if padt else ())],
                    ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems))
    return q, kk, v


def _cb_list2d(kt, dt, x_dtype, w_dtype, cs_dtype, out_dtype):
    return [
        (0, XD2 * kt, x_dtype),
        (1, kt * dt, w_dtype),
        (2, XD2 * dt, cs_dtype),
        (3, XD2 * dt, cs_dtype),
        (4, 1, ttnn.bfloat16),
        (5, dt, ttnn.float32),
        (7, dt, ttnn.bfloat16),
        (16, 2 * dt, out_dtype),
        (24, dt, ttnn.float32),
        (25, 1, ttnn.float32),
        (26, dt, ttnn.bfloat16),
    ]


def plan2d(device, m_rows, k, d, n, hpr, x_dtype, w_dtype, cs_dtype, out_dtype) -> bool:
    """The 2D kernel applies (>= hpr grid columns, one head = 2 panels, CBs within the budget)."""
    if any(t not in _TB for t in (x_dtype, w_dtype, cs_dtype, out_dtype)) or k % TILE or m_rows % TILE:
        return False
    if d != 2 * PW * TILE or n != hpr * d:
        return False
    g = device.compute_with_storage_grid_size()
    if g.x < hpr:
        return False
    total = sum(p * _TB[t] for _, p, t in _cb_list2d(k // TILE, d // TILE, x_dtype, w_dtype, cs_dtype, out_dtype))
    return total <= cb_budget(device, CB_BUDGET)


def qkv_norm_rope_2d(x, w, cos, sin_signed, gamma_q, gamma_k, *, num_heads, num_kv_heads, eps, out_dtype=ttnn.bfloat8_b,
                     rows_per_batch=None, mm_fid="lofi", fidelity="hifi4"):
    """Same contract as qkv_norm_rope without pad. Grid columns 0..hpr-1 x all grid rows; column cx = head cx
    (q 0..nq-1, k, v), grid row cy = tile rows [r0(cy), r0(cy) + n(cy))."""
    device = x.device()
    m_rows, k = x.shape[-2], x.shape[-1]
    d = cos.shape[-1]
    n = w.shape[-1]
    hpr = num_heads + 2 * num_kv_heads
    mt, kt, nt, dt = m_rows // TILE, k // TILE, n // TILE, d // TILE
    s_rows = rows_per_batch or m_rows
    if m_rows % s_rows or s_rows % TILE:
        raise ValueError(f"qkv_norm_rope_2d: rows_per_batch {s_rows} must divide {m_rows}")
    if gamma_q.dtype != gamma_k.dtype:
        raise ValueError("qkv_norm_rope_2d: gamma dtypes differ")
    nb = m_rows // s_rows
    rs = s_rows // TILE if rows_per_batch else 0
    dram = ttnn.DRAM_MEMORY_CONFIG

    def alloc(h):
        return ttnn.allocate_tensor_on_device(ttnn.Shape([nb, h, s_rows, d]), out_dtype, ttnn.TILE_LAYOUT, device, dram)

    q, kk, v = alloc(num_heads), alloc(num_kv_heads), alloc(num_kv_heads)
    gy = device.compute_with_storage_grid_size().y
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(hpr - 1, gy - 1))])
    base, extra = divmod(mt, gy)
    blocks, r0 = [], 0
    for j in range(gy):
        cnt = base + (1 if j < extra else 0)
        blocks.append((r0, cnt))
        r0 += cnt

    def phys(cx, cy):
        return device.worker_core_from_logical_core(ttnn.CoreCoord(cx, cy))

    rd_rt, wr_rt, cp_rt = [], [], []
    for cy in range(gy):
        row0, nrows = blocks[cy]
        xs = phys(0, cy)
        xlo, xhi = phys(1, cy), phys(hpr - 1, cy)
        for cx in range(hpr):
            ws = phys(cx, 0)
            wlo, whi = (phys(cx, 1), phys(cx, gy - 1)) if gy > 1 else (ws, ws)
            epi = int(cx < num_heads + num_kv_heads)
            gam = gamma_q if cx < num_heads else gamma_k
            rd_rt.append(((cx, cy), [x.buffer_address(), w.buffer_address(), cos.buffer_address(),
                                     sin_signed.buffer_address(), gam.buffer_address(), row0, nrows, cx, epi,
                                     int(cx == 0), xs.x, xs.y, xlo.x, xlo.y, xhi.x, xhi.y,
                                     int(cy == 0), ws.x, ws.y, wlo.x, wlo.y, whi.x, whi.y]))
            wr_rt.append(((cx, cy), [q.buffer_address(), kk.buffer_address(), v.buffer_address(), row0, nrows, cx]))
            cp_rt.append(((cx, cy), [nrows, epi]))
    kernels = [
        ttnn.KernelDescriptor(
            kernel_source=str(KDIR / "reader2d.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            # gamma_q / gamma_k share one accessor layout (same shape / dtype / memory): the per-core address picks one
            compile_time_args=[kt, nt, dt, hpr - 1, gy - 1, *_acc(x), *_acc(w), *_acc(cos), *_acc(sin_signed),
                               *_acc(gamma_q)],
            runtime_args=rd_rt,
            config=ttnn.ReaderConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KDIR / "writer2d.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[dt, num_heads, num_kv_heads, mt, rs, *_acc(q), *_acc(kk), *_acc(v)],
            runtime_args=wr_rt,
            config=ttnn.WriterConfigDescriptor(),
        ),
        ttnn.KernelDescriptor(
            kernel_source=str(KDIR / "compute2d.cpp"),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=[kt, PW, dt, _f32_bits(1.0 / d), _f32_bits(eps), _FID_INT[mm_fid]],
            runtime_args=cp_rt,
            config=ttnn.ComputeConfigDescriptor(math_fidelity=_FID[fidelity], math_approx_mode=False,
                                                fp32_dest_acc_en=True),
        ),
    ]
    cbs = [
        ttnn.CBDescriptor(
            total_size=p * _TB[t],
            core_ranges=cores,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=t, page_size=_TB[t])],
        )
        for i, p, t in _cb_list2d(kt, dt, x.dtype, w.dtype, cos.dtype, out_dtype)
    ]
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in range(4)]
    ttnn.generic_op([x, w, cos, sin_signed, gamma_q, gamma_k, q, kk, v],
                    ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems))
    return q, kk, v
