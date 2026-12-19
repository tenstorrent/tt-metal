# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""Frozen `minimal_matmul` blockings for the DiT block's linears on the unfused path (a Linear-topology mesh,
where the TP all-gather runs as its own op and the linears run plain `minimal_matmul`).

One blocking per layer, keyed on the compute grid and the per-device `(K, N)`: the op's program depends on
the row count only through `M > N`, so a pinned config serves every sequence length with one program. The
shape-keyed tables of `utils/matmul.py` key on M, so without a pin every length past the swept ones falls
back to the generic 8x8x8 blocking.

Values are `(M_block, K_block, N_block, subblock_h, subblock_w)`. With M > N the op parallelizes M over the
grid's x axis and N over its y axis.
"""

from __future__ import annotations

import os

import ttnn

from ....utils.device_constants import BLACKHOLE_P150_COMPUTE_GRID, compute_grid_key

UNFUSED_MM_PINS: dict[tuple[int, int], dict[tuple[int, int], tuple[int, int, int, int, int]]] = {
    # QuietBox 2 (P150, 11x10), TP=2. Swept with minimal_matmul on one chip at 18880 rows per device (5 s @
    # 768P), HiFi2 / fp32 accumulation; per-core work is 54 M tiles x (N tiles / 10). Single-chip wall per call
    # at 125 W, mean of 3 interleaved rounds, against the generic 8x8x8 / 2x2.
    BLACKHOLE_P150_COMPUTE_GRID: {
        (5376, 10752): (14, 6, 6, 2, 2),  # to_qkv: 13.66 vs 14.68 ms
        # to_out: 4.88 vs 5.52 ms with the fused gated residual, 4.72 vs 5.23 plain. The single-chip best
        # (6, 14, 9, 1, 3) overflows L1 in the block once the addcmul inputs' buffers join it.
        (7168, 2688): (6, 8, 9, 1, 3),
        (5376, 14336): (8, 14, 6, 2, 2),  # ff1 (fused SwiGLU, packed gate|up): 19.62 vs 19.80 ms
        (7168, 5376): (9, 8, 10, 3, 1),  # ff2: 9.03 vs 9.51 ms
    },
}


def _override(k: int, n: int, blocking: tuple[int, ...] | None) -> tuple[int, ...] | None:
    """For sweeping: `MINIMAX_H3_MM_PIN_<K>_<N>="M,K,N,subblock_h,subblock_w"` replaces the layer's pin; "none"
    drops it (the generic shape-keyed path)."""
    value = os.environ.get(f"MINIMAX_H3_MM_PIN_{k}_{n}")
    if not value:
        return blocking
    if value == "none":
        return None
    fields = tuple(int(v) for v in value.split(","))
    if len(fields) != 5:
        raise ValueError(f"MINIMAX_H3_MM_PIN_{k}_{n}={value!r}: expected M,K,N,subblock_h,subblock_w")
    return fields


def unfused_mm_config(k: int, n: int, grid: ttnn.CoreCoord) -> ttnn.MinimalMatmulConfig | None:
    """The pinned `minimal_matmul` config of a `(K, N)` layer on `grid`, or None (use the generic path)."""
    blocking = _override(k, n, UNFUSED_MM_PINS.get(compute_grid_key(grid), {}).get((k, n)))
    if blocking is None:
        return None
    m_block, k_block, n_block, subblock_h, subblock_w = blocking
    return ttnn.MinimalMatmulConfig(
        M_block_size=m_block,
        K_block_size=k_block,
        N_block_size=n_block,
        subblock_h=subblock_h,
        subblock_w=subblock_w,
        compute_with_storage_grid_size=grid,
    )
