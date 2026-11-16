# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Program configs for the decode projections (QWEN38_DECODE_MATMUL_1D, RunConfig.decode_matmul_1d).

On the Galaxy's 2D mesh qwen36 turns its tuned decode configs off (Qwen36ModelArgs: is_2d_tp clears proj_1d_decode,
because the DRAM-sharded / fused all-gather paths are not wired for the 2D layout), so every serving decode projection
runs the TTNN default config. A decode step reads each projection weight once for a single tile of rows, so it is
DRAM-bandwidth bound, and the small-grid 1D mcast_in0 config (tp_common.create_matmul_1d_decode_progcfg) needs only the
interleaved weights the 2D mesh already loads: no relayout, no new weight cache.

The configs, per chip (decode M = 1 tile):

| Projection                          | K    | N              | Config            |
|-------------------------------------|------|----------------|-------------------|
| GDN qkvz (separate weight)          | 2560 | qkvz / tp      | GDN_QKVZ_CORES    |
| GDN qkvzab (fused, Task 49)         | 2560 | qkvzab / tp    | qwen36's          |
| GDN out                             | value / tp | 2560     | qwen36's          |
| Slot attention k / v                | 2560 | nkv hd         | SLOT_KV_CORES     |
| Slot attention out                  | nh hd | 2560          | SLOT_WO_CORES     |

The one-user-per-chip attention runs every head (TP 1), so it gets its own configs instead of the TP-sliced qwen36 ones.

Core counts from the Galaxy sweep (tests/test_galaxy_decode_matmul.py, traced, device us per call, 2026-11-15):
GDN qkvz 48.4 -> 35.4 (16 cores), GDN out 33.1 -> 16.5 (qwen36's 33), slot k / v 36.1 -> 14.2 (8), slot out 123.7 ->
50.3 (16). The wide projections keep the TTNN default, which the 1D config does not beat: slot q+gate (88.6 vs 92.8 at
best), the fused [q | k | v | gate] (98.7 vs 101.5) and the LM head (494 vs 495).
"""

import math
from dataclasses import dataclass

import ttnn
from models.demos.blackhole.qwen36.tt import tp_common as tpc

TILE = ttnn.TILE_SIZE

# Swept core counts (output tiles per core in brackets, for the Qwen3.8-Flash-Next shapes).
GDN_QKVZ_CORES = 16  # 4096 columns = 128 tiles (6 per core: 22 cores of a 12 x 2 grid)
SLOT_KV_CORES = 8  # 512 columns = 16 tiles (2 per core: 8 x 1)
SLOT_WO_CORES = 16  # 2560 columns = 80 tiles (4 per core: 20 cores of a 12 x 2 grid)


def decode_1d_config(k, n, num_cores, grid):
    """1D mcast_in0 config of a decode matmul [1 tile, k] x [k, n] on at most num_cores cores of grid (the device's
    compute_with_storage_grid_size), shaped wide-first; None when the grid cannot hold the output."""
    num_cores = min(num_cores, grid.x * grid.y)
    cols = min(grid.x, num_cores)
    if math.ceil(num_cores / cols) > grid.y:
        return None
    return tpc.create_matmul_1d_decode_progcfg(TILE, k, n, num_cores, grid_w=grid.x)


@dataclass(frozen=True)
class SlotAttentionDecodeConfigs:
    """The one-user-per-chip attention's decode configs (every head on the chip)."""

    k: object
    v: object
    wo: object
    # TTNN default (no gain from the 1D config): q_proj (q and gate interleaved per head) and the fused
    # [q | k | v | gate] of Task 49.
    qg: object = None
    qkv_fused: object = None


def slot_attention_decode_configs(dim, n_heads, n_kv_heads, head_dim, grid):
    q, kv = n_heads * head_dim, n_kv_heads * head_dim
    return SlotAttentionDecodeConfigs(
        k=decode_1d_config(dim, kv, SLOT_KV_CORES, grid),
        v=decode_1d_config(dim, kv, SLOT_KV_CORES, grid),
        wo=decode_1d_config(q, dim, SLOT_WO_CORES, grid),
    )


def is_decode(x):
    """A decode step's activation: one tile of rows."""
    return x.shape[-2] <= TILE
