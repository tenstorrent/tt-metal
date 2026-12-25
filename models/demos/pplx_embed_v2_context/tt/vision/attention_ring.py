# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Attention branch of a vision block, from the normalized input to the output projection, as one ttnn.generic_op:

    y = attention_ring(x, w, rot, pre, loaded, following)

x    [1, 1, S, K] TILE bf16 or bfp8 interleaved (one image), or already with the cores that pass it on (input_target)
rot  [1, 1, S, 128], see heads_rope.rope_table
y    bf16, laid out like the core-local residual (ln_split.residual_buffer) = proj(attention(rotary(qkv(x))))

The cores form M groups of H (heads) consecutive cores. A group owns some tile rows, a core of it one head:
  - x goes around the group row by row, each row read by one core; every core projects all rows of the group to q, k, v of its head.
  - Rotary and attention run as in global_attention.rope_attention: keys and values go around the M cores of a head.
  - The outputs of the heads go around the group; then every core computes two tile columns of the output projection.
So q, k, v and the partial results never go through interleaved memory.

The M cores of a head share its part of the qkv weight: each reads a share and passes the others on. While the
attention runs, the op loads the shares of the block after it (`following`) to pre (share_buffer); `loaded`: pre holds those of this block.

Rows that are left over (128 rows for 9 groups: two): two groups take one more, but only for the projections and the rotary. The
attention of these rows runs on two spare cores, six heads each, which fetch keys and values from the groups (kernels: spare_*.cpp).

The biases are extra inner steps of the matmuls as in mlp_ring.py. The limits of global_attention on the scores hold here too.
Kernels: tt/vision/kernels/attention_ring/."""

from __future__ import annotations

from dataclasses import dataclass
from math import lcm
from pathlib import Path

import torch

import ttnn
from models.demos.pplx_embed_v2_context.tt.config import TILE
from models.demos.pplx_embed_v2_context.tt.qk_norm_rope import _TILE_BYTES, _accessor, _cb
from models.demos.pplx_embed_v2_context.tt.vision.mlp_ring import _bias_rows
from models.demos.pplx_embed_v2_context.tt.vision.ln_split import residual_buffer, residual_map, target

KERNEL_DIR = Path(__file__).resolve().parent / "kernels" / "attention_ring"
QKV = 6  # tile columns of q, k, v of a head
SLOTS = {
    ttnn.bfloat16: 6,
    ttnn.bfloat8_b: 11,
}  # tile rows of x in flight by its dtype, see kernels/attention_ring/layout.h
SPARE_HEADS, SPARE_ROWS, UNIT = 6, 2, 32  # see kernels/attention_ring/layout.h
B16, B8 = ttnn.bfloat16, ttnn.bfloat8_b


@dataclass
class AttentionRingWeights:
    qkv: ttnn.Tensor  # [H * (K + 32), 192] bfp8: per head the part of W^T for its q, k, v, then the bias rows
    proj: ttnn.Tensor  # [H * (K + 32), 64] bfp8: the same for the output columns of the head's cores


def attention_ring_weights(device, w_qkv, b_qkv, w_proj, b_proj, heads: int) -> AttentionRingWeights:
    """w_qkv [3 K, K], w_proj [K, K] (torch, already rounded for LoFi), b_qkv [3 K], b_proj [K]"""
    k = w_proj.shape[1]
    d = k // heads

    def up(w, b, cols):
        t = torch.cat([torch.cat((w[c].float().T, _bias_rows(b[c]))) for c in cols])[None, None].contiguous()
        return ttnn.from_torch(
            t, dtype=B8, layout=ttnn.TILE_LAYOUT, device=device, memory_config=ttnn.DRAM_MEMORY_CONFIG
        )

    part = [torch.arange(h * d, (h + 1) * d) for h in range(heads)]
    return AttentionRingWeights(
        up(w_qkv, b_qkv, [torch.cat([c + j * k for j in range(3)]) for c in part]), up(w_proj, b_proj, part)
    )


def _split(st: int, m: int):
    """Tile rows (first, count) of the groups. The larger groups come last: the first ones get x later (measured)."""
    base, extra = divmod(st, m)
    return [(i * base + max(i - (m - extra), 0), base + (i >= m - extra)) for i in range(m)]


def _core(j: int, h: int, heads: int) -> int:
    """Index of the core of head h in group j. The shift by 3 over 9 groups (99 cores: 9 grid rows of 11) closes the rings of the heads
    within a grid column. Without it the closing hops of three heads share every link of a grid row, which slowed all steps of these rings.
    """
    return j * heads + (h + j * 3 // 8) % heads


def supported(device, rows: int, k: int, heads: int) -> bool:
    g, st = device.compute_with_storage_grid_size(), rows // TILE
    m = g.x * g.y // heads
    if m < 2 or st < m or st > 128 or k != heads * 2 * TILE:
        return False
    return -(-st // m) <= 16


def share_buffer(device, k: int, heads: int):
    """L1 on every core, at one address, for its share of a qkv weight"""
    g = device.compute_with_storage_grid_size()
    n = -(-(k // TILE + 1) // (g.x * g.y // heads)) * QKV
    return ttnn.allocate_tensor_on_device(
        ttnn.Shape([1, 1, n * g.x * g.y * TILE, TILE]), B8, ttnn.TILE_LAYOUT, device, ttnn.L1_MEMORY_CONFIG
    )


def _buffers(cores, m, heads, kc, kt, x_dtype, rot_dtype, spare: bool):
    """-> circular buffers of the cores of the groups, first tile of the qkv weight in the region, spare tiles of the weight buffer"""
    # The region (layout.h): weights of the attention | x units and the qkv weight | outputs of all heads
    b16, b8 = _TILE_BYTES[B16], _TILE_BYTES[B8]
    slots, xb = SLOTS[x_dtype], _TILE_BYTES[x_dtype]
    wq0 = -(-slots * kt * xb // b8)
    need = max(kc * kc * b16, (wq0 + (kt + 1) * QKV) * b8, heads * kc * 2 * b8)
    step = lcm(b16, b8)
    region_bytes = -(-need // step) * step
    pad = region_bytes // b16 - kc * kc
    region = ttnn.CBDescriptor(
        total_size=region_bytes,
        core_ranges=cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=f, page_size=p)
            for i, f, p in ((3, B16, b16), (4, ttnn.uint16, b16), (11, x_dtype, xb), (12, B8, b8), (13, B8, b8))
        ],
    )
    # Three users of one memory, one after the other: q, k and v before the rotary (8), the attention's accumulators (5), the output (16).
    acc = ttnn.CBDescriptor(
        total_size=max(QKV * kc, 8 * -(-kc // 4)) * b16,
        core_ranges=cores,
        format_descriptors=[
            ttnn.CBFormatDescriptor(buffer_index=i, data_format=f, page_size=p)
            for i, f, p in ((5, B16, b16), (8, B16, b16), (16, B16, b16))
        ],
    )
    token = lambda i, n: ttnn.CBDescriptor(  # noqa: E731
        total_size=n * 64,
        core_ranges=cores,
        format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=i, data_format=B8, page_size=64)],
    )
    cbs = [
        region,
        _cb(0, 2 * kc, B8, cores),
        _cb(1, 2 * 2 * kc, B8, cores),
        _cb(2, 2 * 3 * kc, B8, cores),
        acc,
        _cb(9, 16, rot_dtype, cores),
        _cb(10, 8, B8, cores),
        _cb(14, 1, B16, cores),
        _cb(15, (kt + 1) * 2, B8, cores),
        token(17, slots),
        token(18, m),
        token(21, heads),
        token(25, 4),
        *(token(i, 1) for i in (19, 20, 22)),
    ]
    if spare:
        cbs += [_cb(23, 5 * kc + 4, B8, cores), token(24, 1)]
    return cbs, wq0, pad


def _uses_spare(g, st, m, heads) -> bool:
    return st % m == SPARE_ROWS and heads == 2 * SPARE_HEADS and g.x * g.y >= m * heads + 2


def input_target(device, shape, heads: int, dtype=B16, rot_dtype=B8):
    """Where ln_split.layer_norm puts x for attention_ring: every core gets the rows it passes on to its group. That takes more L1
    than an interleaved x. None if the circular buffers of the op would then not fit below the tensors that are in L1 now.
    """
    g = device.compute_with_storage_grid_size()
    m, rows, wt = g.x * g.y // heads, shape[0] // TILE, shape[1] // TILE
    kc = _split(rows, m)[-1][1]
    into = target(device, rows, wt, -(-kc // heads) * wt, dtype, 2, (m, heads))
    y = residual_buffer(device, rows, wt)  # the op allocates its output next
    free = ttnn.get_memory_view(device, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank
    ttnn.deallocate(y)
    cores = ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, g.y - 1))])
    if (
        sum(
            c.total_size for c in _buffers(cores, m, heads, kc, wt, dtype, rot_dtype, _uses_spare(g, rows, m, heads))[0]
        )
        > free
    ):
        ttnn.deallocate(into.tensor)
        return None
    return into


def attention_ring(
    x,
    w: AttentionRingWeights,
    rot,
    pre,
    loaded: bool,
    following: AttentionRingWeights | None = None,
    math_exp: int = 2,
    batch: int = 2,
    spare: bool = True,
    zones: int = 0,
    shape=None,
    row_max: bool = False,
):
    """row_max: subtract the largest score of every row before the exponential, for scores outside global_attention.LOGIT_RANGE (slower).
    shape: (rows, K) if x is an input_target's tensor"""
    device = x.device()
    rows_all, k = shape or (x.shape[-2], x.shape[-1])
    st, kt = rows_all // TILE, k // TILE
    heads = kt // 2
    g = device.compute_with_storage_grid_size()
    m = g.x * g.y // heads
    split = _split(st, m)
    kc = split[-1][1]
    y = residual_buffer(device, st, kt)
    coords = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(m * heads)]
    full, rem = divmod(m * heads, g.x)
    rects = [ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(g.x - 1, full - 1))] if full else []
    if rem:
        rects.append(ttnn.CoreRange(ttnn.CoreCoord(0, full), ttnn.CoreCoord(rem - 1, full)))
    cores = ttnn.CoreRangeSet(rects)
    at = [device.worker_core_from_logical_core(c) for c in coords]

    used = m * heads
    spare = spare and not (row_max and st % UNIT) and _uses_spare(g, st, m, heads)
    if spare and row_max:  # the buffers for both need more L1 than each alone
        need = (
            sum(c.total_size for c in _buffers(cores, m, heads, kc, kt, x.dtype, rot.dtype, True)[0])
            + (3 * kc + 1) * _TILE_BYTES[B16]
            + kc * 64
        )
        spare = need <= ttnn.get_memory_view(device, ttnn.BufferType.L1).largest_contiguous_bytes_free_per_bank
    helpers = [ttnn.CoreCoord(i % g.x, i // g.x) for i in range(used, used + 2)] if spare else []
    every = ttnn.CoreRangeSet([*rects, *(ttnn.CoreRange(c, c) for c in helpers)])
    helper_at = [device.worker_core_from_logical_core(c) for c in helpers]

    b16 = _TILE_BYTES[B16]
    slots = SLOTS[x.dtype]
    cbs, wq0, pad = _buffers(cores, m, heads, kc, kt, x.dtype, rot.dtype, spare)
    if row_max:
        for q, n in (
            (cores, kc),
            *(((ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in helpers]), SPARE_ROWS),) if spare else ()),
        ):
            cbs += [
                _cb(6, 2 * n, B16, q),
                _cb(7, n, B16, q),
                _cb(26, 1, B16, q),
                ttnn.CBDescriptor(
                    total_size=n * 64,
                    core_ranges=q,
                    format_descriptors=[ttnn.CBFormatDescriptor(buffer_index=27, data_format=B8, page_size=64)],
                ),
            ]
    if spare:
        only = ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in helpers])
        cbs += [
            _cb(0, 2 * 2 * SPARE_ROWS, B8, only),
            _cb(1, 2 * 2 * UNIT, B8, only),
            _cb(2, 2 * 3 * UNIT, B8, only),
            ttnn.CBDescriptor(
                total_size=SPARE_ROWS * UNIT * b16,
                core_ranges=only,
                format_descriptors=[
                    ttnn.CBFormatDescriptor(buffer_index=i, data_format=f, page_size=b16)
                    for i, f in ((3, B16), (4, ttnn.uint16))
                ],
            ),
            _cb(5, (6 if row_max else 3) * SPARE_ROWS, B16, only),
            _cb(16, 2 * 2 * SPARE_ROWS, B8, only),
        ]

    def kernel(name, ct, rt, config):
        return ttnn.KernelDescriptor(
            kernel_source=str(KERNEL_DIR / name),
            source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
            core_ranges=cores,
            compile_time_args=ct,
            runtime_args=list(zip(((c.x, c.y) for c in coords), rt)),
            config=config,
            defines=[
                ("X_SLOTS", str(slots)),
                ("X_BFP8", str(int(x.dtype == B8))),
                *([("ZONES", "1")] if zones else []),
                *([("ROW_MAX", "1")] if row_max else []),
            ],
        )

    reader, writer, compute = [], [], []
    for i in range(m * heads):
        j = i // heads
        h = (i - j * 3 // 8) % heads  # see _core
        r0, n = split[j]
        prev, nxt = (at[_core(q % m, h, heads)] for q in (j - 1, j + 1))
        before, after = (at[_core(j, q % heads, heads)] for q in (h - 1, h + 1))
        closes = int(
            i % heads == heads - 1
        )  # the next core of the group is the first one of its row of cores: a short way on NOC 1 only
        reader.append(
            [
                x.buffer_address(),
                h,
                r0,
                n,
                prev.x,
                prev.y,
                nxt.x,
                nxt.y,
                before.x,
                before.y,
                after.x,
                after.y,
                int(spare and n == kc),
                y.buffer_address(),
                i % g.x,
                i // g.x,
                closes,
            ]
        )
        writer.append(
            [
                w.qkv.buffer_address(),
                w.proj.buffer_address(),
                rot.buffer_address(),
                y.buffer_address(),
                j,
                prev.x,
                prev.y,
                h,
                r0,
                n,
                int(loaded),
                pre.buffer_address(),
                following.qkv.buffer_address() if following else 0,
                i % g.x,
                i // g.x,
                closes,
                after.x,
                after.y,
                *(
                    (helper_at[h // SPARE_HEADS].x, helper_at[h // SPARE_HEADS].y, h % SPARE_HEADS, int(n == kc))
                    if spare
                    else ()
                ),
            ]
        )
        compute.append([j, h])
    kernels = [
        kernel(
            "reader.cpp",
            [m, kc, heads, kt, batch, int(spare), int(shape is not None), *_accessor(x), *residual_map(device, st, kt)],
            reader,
            ttnn.ReaderConfigDescriptor(),
        ),
        kernel(
            "writer.cpp",
            [
                kc,
                heads,
                kt,
                wq0,
                batch,
                m,
                int(spare),
                *_accessor(w.qkv),
                *_accessor(w.proj),
                *_accessor(rot),
                *residual_map(device, st, kt),
            ],
            writer,
            ttnn.WriterConfigDescriptor(),
        ),
        # HiFi2 (all bits of the bfp8 table) is for the rotary; the matmuls are LoFi.
        kernel(
            "compute.cpp",
            [st, m, kc, heads, kt, wq0, pad, math_exp, int(spare)],
            compute,
            ttnn.ComputeConfigDescriptor(
                math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=True, fp32_dest_acc_en=False
            ),
        ),
    ]
    if spare:
        near = [
            [
                c
                for h in range(SPARE_HEADS)
                for j in range(m)
                for q in (at[_core(j, s * SPARE_HEADS + h, heads)],)
                for c in (q.x, q.y)
            ]
            for s in range(2)
        ]
        for name, ct, rt, config in (
            ("spare_reader.cpp", [st, m, kc], near, ttnn.ReaderConfigDescriptor()),
            ("spare_writer.cpp", [st, m, kc], near, ttnn.WriterConfigDescriptor()),
            (
                "spare_compute.cpp",
                [st, math_exp],
                [[], []],
                ttnn.ComputeConfigDescriptor(
                    math_fidelity=ttnn.MathFidelity.HiFi2, math_approx_mode=True, fp32_dest_acc_en=False
                ),
            ),
        ):
            kernels.append(
                ttnn.KernelDescriptor(
                    kernel_source=str(KERNEL_DIR / name),
                    source_type=ttnn.KernelDescriptor.SourceType.FILE_PATH,
                    core_ranges=only,
                    compile_time_args=ct,
                    runtime_args=list(zip(helpers, rt)),
                    config=config,
                    defines=[
                        ("X_SLOTS", "0"),
                        ("X_BFP8", "0"),
                        *([("ZONES", "1")] if zones else []),
                        *([("ROW_MAX", "1")] if row_max else []),
                    ],
                )
            )
    sems = [ttnn.SemaphoreDescriptor(id=i, core_ranges=every, initial_value=0) for i in range(15)]
    ttnn.generic_op(
        [x, w.qkv, w.proj, rot, pre, *([following.qkv] if following else []), y],
        ttnn.ProgramDescriptor(kernels=kernels, cbs=cbs, semaphores=sems),
    )
    return y
