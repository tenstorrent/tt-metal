# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""pone Ph3 (track tail): fit ttnn.bringup.grouped_matmul's circular buffers into the L1 the allocator actually leaves free.

grouped_matmul.plan checks a layout against a fixed 1 MiB budget with 2 K blocks, while its program allocates ``depth`` K blocks:
  CB_IN0  depth x MT x BW tiles of x        CB_IN1  depth x BW x pn tiles of w
  CB_PART MT x pn fp32 tiles                CB_OUT  MT x pn tiles of the output        (pn = the widest core's column tiles)
On P's TP path for rel7's dense shards (DENSE_SRC=rel7, layers 21-39) wo_a's M is the SP row's whole block (1280 rows = 40 row tiles
at chunk 5120 on 4x8, vs 5 on the sp32 path), so depth 4 / block_w 4 needs ~1.31 MiB of CBs [C]: it fits P alone, not under rel7's
top-of-L1 buffers in the same process (wire r3, 12-03: CB end 1,483,200 > an L1 buffer at 1,479,872). ``choose`` picks the largest
(block_w, depth) whose CBs fit ``budget`` (the allocator's free CB room less a margin, measured by the caller), or None (the caller
takes the stock matmul). Nothing here imports ttnn."""

from __future__ import annotations

FP32_TILE = 4096


def column_split(nt: int, gx: int) -> list[int]:
    """Output column tiles per grid column (grouped_matmul.column_split)."""
    base, rem = divmod(nt, gx)
    return [base + (1 if i < rem else 0) for i in range(gx)]


def cb_bytes(mt: int, bw: int, pn: int, depth: int, a: int, b: int, o: int) -> int:
    """The CB bytes a core of grouped_matmul.program allocates."""
    return depth * mt * bw * a + depth * bw * pn * b + mt * pn * FP32_TILE + mt * pn * o


def choose(m: int, k: int, n: int, gx: int, a: int, b: int, o: int, budget: int, bw0: int, depth0: int):
    """(block_w, depth) for x [.., m, k] @ w [.., k, n] on ``gx`` grid columns with tile bytes a (x) / b (w) / o (out): the configured
    (bw0, depth0) when it fits ``budget``, else depth 2, then narrower blocks (depth0, then 2); None when nothing fits.
    """
    mt, kt, nt = m // 32, k // 32, n // 32
    gx = max(1, min(int(gx), nt))
    pn = max(column_split(nt, gx))
    # (the tuned block width first, a shallower buffer before a narrower block: depth 2 and 4 within 0.001 ms, WO_A_GMM_DEPTH)
    for bw in [x for x in dict.fromkeys((int(bw0), 8, 4, 2, 1)) if x <= int(bw0) and kt % x == 0]:
        for depth in dict.fromkeys((int(depth0), 2)):
            if cb_bytes(mt, bw, pn, depth, a, b, o) <= int(budget):
                return bw, depth
    return None
