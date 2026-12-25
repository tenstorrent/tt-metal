# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Bidirectional grouped-query attention of a few short rows as one ttnn.generic_op (tt/kernels/gqa_attention/).

    o = gqa_attention(q, k, v, lens, memory_config=...)

q        [B, H, S, 256], k, v [B, Hk, S, 256] TILE bfp8 interleaved; the softmax scale is already in q
lens     valid tokens per row of the batch; later keys are excluded
o        [1, 1, B * S, H * 256] TILE bfp8: softmax(q k^T) v with the heads concatenated

The same scheme as tt/vision/global_attention.py: the exponential runs in DEST right after the score matmul, without a
max pass, and the row sums are one more matmul column (ones next to v). Padded keys have zero rows in v and in the ones,
which replaces the mask on the scores.

Every K/V head has a rectangle of cores that share its query rows; one core reads k, another v, and they multicast it.

Range: the weights are exp(s - SHIFT) in bf16, so every score s = q k^T has to be in SHIFT - 140 .. SHIFT + 79 and the
largest score of every row above SHIFT - 80."""

from __future__ import annotations

from pathlib import Path

import ttnn
from models.demos.pplx_embed_v2_context.tt.qk_norm_rope import _TILE_BYTES, _accessor, _cb

TILE = 32
D = 8  # tiles of a head
SHIFT = 30.0
K_PARTS = 3  # key chunks at least
KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "gqa_attention"
# LoFi drops low mantissa bits, which shrinks scores and outputs on average: factors that undo it
SCORE_GAIN = {"lofi": 1.01, "hifi2": 1.0}
OUT_GAIN = {"lofi": 1.0125, "hifi2": 1.0015}
_FID = {"lofi": "LoFi", "hifi2": "HiFi2"}


def rectangles(gx: int, gy: int, n: int):
    """(columns, rows) of the largest rectangle of which `n` fit the grid side by side, or None."""
    fits = [(gx // nx, gy // -(-n // nx)) for nx in range(1, gx + 1) if gy >= -(-n // nx)]
    return max(fits, key=lambda r: r[0] * r[1], default=None)


def supported(q, k, v) -> bool:
    b8, g = ttnn.bfloat8_b, q.device().compute_with_storage_grid_size()
    return (
        q.dtype == b8
        and k.dtype == b8
        and v.dtype == b8
        and q.padded_shape[-1] == D * TILE
        and q.shape[1] % k.shape[1] == 0
        and q.padded_shape[-2] == k.padded_shape[-2]
        and rectangles(g.x, g.y, k.shape[0] * k.shape[1]) is not None
    )


def gqa_attention(q, k, v, lens, memory_config=None, score_fid="hifi2", value_fid="hifi2", l1_free=None):
    device = q.device()
    b, h, s, d = tuple(q.padded_shape)
    hk = k.shape[1]
    st, group, b8, b16 = s // TILE, h // hk, ttnn.bfloat8_b, ttnn.bfloat16
    out = ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, b * s, h * d]), b8, ttnn.TILE_LAYOUT, device, memory_config or ttnn.DRAM_MEMORY_CONFIG
    )
    grid = device.compute_with_storage_grid_size()
    w, t = rectangles(grid.x, grid.y, b * hk)
    n = w * t
    rm = -(-group * st // n)
    free = (l1_free(device) if l1_free else None) or 700 * 1024
    for parts in range(min(K_PARTS, st), st + 1):  # the longest key chunks that fit L1
        kc = -(-st // parts)
        slots = 1 if kc == st else 2
        need = _TILE_BYTES[b8] * (D * rm + slots * (2 * D + 1) * kc + 2 * D) + _TILE_BYTES[b16] * (
            rm * kc + (D + 1) * rm
        )
        if need <= free:
            break
    reader_rt, writer_rt, compute_rt, ranges = [], [], [], []
    for head in range(b * hk):
        ox, oy = head % (grid.x // w) * w, head // (grid.x // w) * t
        rect = [(ox + i % w, oy + i // w) for i in range(n)]
        ranges.append(ttnn.CoreRange(ttnn.CoreCoord(*rect[0]), ttnn.CoreCoord(*rect[-1])))
        phys = [device.worker_core_from_logical_core(ttnn.CoreCoord(*c)) for c in (rect[0], rect[-1])]
        corners = [x for c in phys for x in (c.x, c.y)]
        row = 0
        for i, c in enumerate(rect):
            rows = group * st // n + (i < group * st % n)
            # the first core shares k, the last one v
            reader_rt.append(
                (
                    c,
                    [
                        q.buffer_address(),
                        k.buffer_address(),
                        head,
                        row,
                        rows,
                        int(i == 0),
                        *corners,
                        phys[0].x,
                        phys[0].y,
                        n,
                    ],
                )
            )
            writer_rt.append(
                (
                    c,
                    [
                        v.buffer_address(),
                        out.buffer_address(),
                        head,
                        row,
                        rows,
                        int(i == n - 1),
                        *corners,
                        phys[1].x,
                        phys[1].y,
                        n,
                        lens[head // hk],
                    ],
                )
            )
            compute_rt.append((c, [rows]))
            row += rows
    cores = ttnn.CoreRangeSet(ranges)
    weights = ttnn.CBDescriptor(
        total_size=rm * kc * _TILE_BYTES[b16],
        core_ranges=cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=f, page_size=_TILE_BYTES[b16])
            for i, f in ((3, b16), (4, ttnn.uint16))
        ],
    )
    cbs = [
        _cb(0, D * rm, b8, cores),
        _cb(1, slots * D * kc, b8, cores),
        _cb(2, slots * (D + 1) * kc, b8, cores),
        weights,
        _cb(5, D * rm, b16, cores),
        _cb(6, rm, b16, cores),
        _cb(16, 2 * D, b8, cores),
    ]

    def kernel(name, ct, rt, config, defines=()):
        return ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / name),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ct,
            runtime_args=rt,
            config=config,
            defines=list(defines),
        )

    kernels = [
        kernel(
            "reader.cpp", [st, kc, rm, group, *_accessor(q), *_accessor(k)], reader_rt, ttnn.ReaderConfigDescriptor()
        ),
        kernel(
            "writer.cpp",
            [st, kc, slots, group, hk, *_accessor(v), *_accessor(out)],
            writer_rt,
            ttnn.WriterConfigDescriptor(),
        ),
        kernel(
            "compute.cpp",
            [st, kc, rm],
            compute_rt,
            ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.LoFi, math_approx_mode=True, fp32_dest_acc_en=False
            ),
            [
                ("SCORE_FID", _FID[score_fid]),
                ("VALUE_FID", _FID[value_fid]),
                ("EXP_SHIFT", f"{SHIFT}f"),
                ("SCORE_GAIN", f"{SCORE_GAIN[score_fid]:.5f}f"),
                ("OUT_GAIN", f"{OUT_GAIN[value_fid]:.5f}f"),
            ],
        ),
    ]
    semaphores = [ttnn.SemaphoreDescriptor(id=i, core_ranges=cores, initial_value=0) for i in range(4)]
    ttnn.generic_op([q, k, v, out], ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=semaphores))
    return out
