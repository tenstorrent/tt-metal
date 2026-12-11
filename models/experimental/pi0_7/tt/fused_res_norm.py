# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""Fused residual RMSNorm pair for the expert's width-sharded stream, in one ttnn.generic_op:

    x' = x + rms_norm(a) * w1              (post norm, adaRMS gate folded into w1, + residual)
    h  = rms_norm(x') * w2 + b2            (the next pre norm with adaRMS scale / shift; optional)

Replaces rms_norm + add + rms_norm + to_memory_config (18.2 us traced on [64, 1280]). a, x and x' are width-sharded
with one tile column per core; h is interleaved L1 for the next matmul. The mean over the width crosses cores: each
core sends its row sums of squares (one 64-byte row per tile row) to a reducer core, which sums them with a ones matmul
and multicasts rsqrt back (see kernels/res_norm_compute.cpp)."""

from __future__ import annotations

from pathlib import Path

import torch
import ttnn

_K = Path(__file__).resolve().parent / "kernels"


def _bf16_bits(v):
    return int(torch.tensor([v], dtype=torch.bfloat16).view(torch.int16).item()) & 0xFFFF


def fused_res_norm(x, a, w1, w2=None, b2=None, *, eps, h_dtype=ttnn.bfloat16, prefetch=None, xi=None, mem=None):
    """-> (x', h) with h None when w2 is None. eps and the mean are over the full (padded) width. h_dtype: bf8 halves
    what the next matmul multicasts (qkv 15.2 -> 11.3 us, up|gate 16.9 -> 15.0).
    prefetch: (w, t0) to also read tiles t0.. of the next fused_mm64's weights (fused_mm64.shard_cols) into its landing
    CB, on the 64 cores this kernel does not use (fused_down read tiles 0 .. t0 before).
    xi, mem (x, a, w1 None): norm only, x' = xi (interleaved L1) in the width-sharded layout mem, and h; replaces
    to_memory_config + rms_norm + to_memory_config where a pipeline stage starts from the received hidden state.
    w1 / w2 / b2 are row vectors ([.., 1, W] or [.., W]), or all per row ([1, 1, M, W]: RTC's per-token adaRMS)."""
    norm_only = xi is not None
    if norm_only:
        assert x is None and a is None and w1 is None and w2 is not None and prefetch is None
        x = xi
    dev = x.device()
    M, W = int(x.shape[-2]), int(x.shape[-1])
    Mt, NC = M // 32, W // 32
    has2 = w2 is not None
    ws = [t for t in (w1, w2, b2) if t is not None]
    per_row = len(ws[0].shape) == 4 and int(ws[0].shape[-2]) == M
    assert all((len(t.shape) == 4 and int(t.shape[-2]) == M) == per_row for t in ws), [t.shape for t in ws]
    WT = Mt if per_row else 1  # weight tiles per core
    xmc = mem if norm_only else x.memory_config()
    spec = xmc.shard_spec
    assert xmc.memory_layout == ttnn.TensorMemoryLayout.WIDTH_SHARDED and list(spec.shape) == [M, 32]
    assert spec.orientation == ttnn.ShardOrientation.ROW_MAJOR
    bb = spec.grid.bounding_box()
    gx, gy = bb.end.x - bb.start.x + 1, bb.end.y - bb.start.y + 1
    assert bb.start.x == 0 and bb.start.y == 0 and gx * gy == NC, (bb, NC)
    cset = spec.grid

    xo = (
        ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, W]), ttnn.bfloat16, ttnn.TILE_LAYOUT, dev, mem)
        if norm_only
        else ttnn.allocate_tensor_on_device(x.spec, dev)
    )
    h = (
        ttnn.allocate_tensor_on_device(ttnn.Shape([1, 1, M, W]), h_dtype, ttnn.TILE_LAYOUT, dev, ttnn.L1_MEMORY_CONFIG)
        if has2
        else None
    )
    noc = lambda lx, ly: dev.worker_core_from_logical_core(ttnn.CoreCoord(lx, ly))  # noqa: E731
    # multicast rectangles: runs of logical columns with contiguous NoC x (Blackhole's worker columns jump 7 -> 10)
    runs, x0 = [], 0
    for lx in range(1, gx + 1):
        if lx == gx or noc(lx, 0).x != noc(lx - 1, 0).x + 1:
            runs.append((x0, lx - 1))
            x0 = lx
    assert len(runs) <= 2, runs
    rects = []
    for i, (lx0, lx1) in enumerate(runs):
        a0, a1 = noc(lx0, 0), noc(lx1, gy - 1)
        rects += [a0.x, a0.y, a1.x, a1.y, (lx1 - lx0 + 1) * gy, int(i == 0)]  # core 0 (the sender) is in run 0
    # tile row r is reduced by core r (anywhere: only core 0, in run 0, multicasts)
    assert Mt <= NC, (Mt, NC)
    reds = [v for r in range(Mt) for v in (noc(r % gx, r // gx).x, noc(r % gx, r // gx).y)]

    rd, wr, cp = ttnn.RuntimeArgs(), ttnn.RuntimeArgs(), ttnn.RuntimeArgs()
    w2a = w2.buffer_address() if has2 else 0
    b2a = b2.buffer_address() if has2 else 0
    for c in range(NC):
        lx, ly = c % gx, c // gx
        rd[lx][ly] = [(xi if norm_only else w1).buffer_address(), w2a, b2a, c]
        wr[lx][ly] = [h.buffer_address() if has2 else 0, c, len(runs), *rects, *reds]
        cp[lx][ly] = [c if c < Mt else 0xFF]

    tb = 2048

    def cb(idx, n):
        return ttnn.CBDescriptor(
            total_size=n * tb,
            core_ranges=cset,
            format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=idx, data_format=ttnn.bfloat16, page_size=tb)],
        )

    nt = NC // 32 + 1  # gather tiles per tile row, with a spare row for eps
    pf_cbs, pf_ks = [], []
    if prefetch is not None:
        from models.experimental.pi0_7.tt import fused_mm64

        pw, t0 = prefetch
        tiles, _, land = fused_mm64.prefetch_plan(dev, pw, 12)
        pf_cbs = [fused_mm64.placeholder_cb(dev, pw, 11), land]  # first: same offsets as in fused_down / fused_mm64
        pf_ks = fused_mm64.prefetch_kernels(dev, pw, t0, tiles, 12)
    cbs = [
        *pf_cbs,
        *(
            []
            if norm_only
            else [ttnn.cb_descriptor_from_sharded_tensor(0, a), ttnn.cb_descriptor_from_sharded_tensor(1, x)]
        ),
        ttnn.cb_descriptor_from_sharded_tensor(16, xo),
        cb(2, WT),
        cb(5, 1),
        cb(10, 1),
        cb(6, Mt * nt),
        cb(8, Mt),
        cb(24, Mt),
        cb(25, Mt),
        cb(26, 1),  # one tile at a time (the reducer's mean, then its rsqrt column)
        cb(27, 1),
    ]
    if has2:
        hb = {ttnn.bfloat16: 2048, ttnn.bfloat8_b: 1088}[h_dtype]
        cbs += [cb(3, WT), cb(4, WT), cb(7, Mt * nt), cb(9, Mt)]
        cbs.append(
            ttnn.CBDescriptor(
                total_size=2 * hb,
                core_ranges=cset,
                format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=17, data_format=h_dtype, page_size=hb)],
            )
        )
    ta = lambda t: list(ttnn.TensorAccessorArgs(t).get_compile_time_args())  # noqa: E731
    nd = ([("NORM_ONLY", "1")] if norm_only else []) + ([("PER_ROW", str(NC))] if per_row else [])
    desc = ttnn.ProgramDescriptor(
        kernels=[
            ttnn.KernelDescriptor(
                kernel_source=str(_K / "res_norm_reader.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cset,
                compile_time_args=[Mt, int(has2), _bf16_bits(1.0 / W) * 0x10001, *ta(w2 if norm_only else w1)]
                + ([*ta(xi), NC] if norm_only else []),
                defines=nd,
                runtime_args=rd,
                config=ttnn.ReaderConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(_K / "res_norm_writer.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cset,
                compile_time_args=[Mt, NC, int(has2), _bf16_bits(eps * W) * 0x10001, *ta(h if has2 else w1)],
                defines=nd,
                runtime_args=wr,
                config=ttnn.WriterConfigDescriptor(),
            ),
            ttnn.KernelDescriptor(
                kernel_source=str(_K / "res_norm_compute.cpp"),
                source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                core_ranges=cset,
                compile_time_args=[Mt, NC, int(has2)],
                defines=nd,
                runtime_args=cp,
                config=ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi4, fp32_dest_acc_en=True, math_approx_mode=False
                ),
            ),
            *pf_ks,
        ],
        cbs=cbs,
        semaphores=[ttnn.SemaphoreDescriptor(id=i, core_ranges=cset, initial_value=0) for i in range(4)],
    )
    io = (
        ([xi, xo] if norm_only else [x, a, w1, xo])
        + ([w2, b2, h] if has2 else [])
        + ([prefetch[0]] if prefetch is not None else [])
    )
    ttnn.generic_op(io, desc)
    return xo, h
