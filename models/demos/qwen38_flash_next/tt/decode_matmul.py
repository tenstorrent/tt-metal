# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Program configs for the decode projections (QWEN38_DECODE_MATMUL_1D, RunConfig.decode_matmul_1d).

On the Galaxy's 2D mesh qwen36 turns its tuned decode configs off (Qwen36ModelArgs: is_2d_tp clears proj_1d_decode,
because the DRAM-sharded / fused all-gather paths are not wired for the 2D layout), so every serving decode projection
runs the TTNN default config. A decode step reads each projection weight once for a single tile of rows, so it is
DRAM-bandwidth bound, and the small-grid 1D mcast_in0 config (tp_common.create_matmul_1d_decode_progcfg) needs only the
interleaved weights the 2D mesh already loads: no relayout, no new weight cache.

Only the projections the Galaxy sweep validated take a config, each one at its own call site (Qwen38GatedDeltaNet,
Qwen38SlotAttention); proj_1d_decode stays off, so none of qwen36's other proj_1d_decode branches (and none of its
weight cache names) change. Every other decode projection keeps its qwen36 path, the TTNN default on the 2D mesh.

A config asks for a core budget; create_matmul_1d_decode_progcfg shapes the grid wide-first (cols = min(grid width,
budget), rows = ceil(budget / cols)), gives every grid core per_core_N = ceil(N tiles / grid cores) output tiles, and
ceil(N tiles / per_core_N) cores hold output. Per chip (decode M = 1 tile), on the 12 x 10 compute grid the Galaxy
returned in the sweep:

| Projection                 | K     | N                 | Budget | Grid   | per_core_N | Cores with output |
|----------------------------|-------|-------------------|--------|--------|------------|-------------------|
| GDN qkvz (separate weight) | 2560  | 4096 (qkvz / tp)  | 16     | 12 x 2 | 6          | 22                |
| GDN out                    | 1536  | 2560              | 33     | 12 x 3 | 3          | 27                |
| Slot attention k / v       | 2560  | 512 (nkv hd)      | 8      | 8 x 1  | 2          | 8                 |
| Slot attention out         | 6144  | 2560              | 16     | 12 x 2 | 4          | 20                |

The one-user-per-chip (slot) attention runs every head (TP 1), so it gets its own configs instead of the TP-sliced
qwen36 ones. The row layout's attention (Qwen38Attention) was not swept and keeps the TTNN default.

Galaxy sweep (tests/test_galaxy_decode_matmul.py, traced, device us per call, default -> 1D, 2026-11-15): GDN qkvz 48.4
-> 35.4, GDN out 33.1 -> 16.5, slot k / v 36.1 -> 14.2, slot out 123.7 -> 50.3. The wide projections keep the TTNN
default, which the 1D config does not beat: slot q+gate (88.6 vs 92.8 at best), the fused [q | k | v | gate] (98.7 vs
101.5) and the LM head (494 vs 495).
"""

from dataclasses import dataclass

import ttnn
from models.demos.blackhole.qwen36.tt import tp_common as tpc

TILE = ttnn.TILE_SIZE

# Core budgets from the Galaxy sweep (the grid each one becomes: the table above).
GDN_QKVZ_CORE_BUDGET = 16
GDN_OUT_CORE_BUDGET = 33  # qwen36's gdn_out_decode_1d_progcfg budget, the sweep's starting point
SLOT_KV_CORE_BUDGET = 8
SLOT_WO_CORE_BUDGET = 16


def decode_1d_config(k, n, core_budget, grid):
    """1D mcast_in0 config of a decode matmul [1 tile, k] x [k, n] on a wide-first grid of about core_budget cores
    inside grid (the device's compute_with_storage_grid_size). A budget larger than grid is clamped to the whole grid,
    whose wide-first shape (cols = grid width) then always fits."""
    core_budget = min(core_budget, grid.x * grid.y)
    return tpc.create_matmul_1d_decode_progcfg(TILE, k, n, core_budget, grid_w=grid.x)


@dataclass(frozen=True)
class DecodeMatmulConfigs:
    """The decode projections that run a 1D config (the ones the Galaxy sweep validated). Any projection not named
    here keeps its qwen36 path: the slot q+gate and fused [q | k | v | gate], the GDN's folded [qkv | z | a | b] and a
    / b, the row layout's attention, the LM head."""

    gdn_qkvz: object  # the separate [qkv | z] weight
    gdn_out: object
    slot_k: object
    slot_v: object
    slot_wo: object


def decode_matmul_configs(args, grid):
    """The configs for the per-chip shapes of args (Qwen38FlashNextModelArgs after its TP config) on grid."""
    q_dim, kv_dim = args.n_heads * args.head_dim, args.n_kv_heads * args.head_dim
    return DecodeMatmulConfigs(
        gdn_qkvz=decode_1d_config(args.dim, args.gdn_qkvz_dim_tp, GDN_QKVZ_CORE_BUDGET, grid),
        gdn_out=decode_1d_config(args.gdn_value_dim_tp, args.dim, GDN_OUT_CORE_BUDGET, grid),
        slot_k=decode_1d_config(args.dim, kv_dim, SLOT_KV_CORE_BUDGET, grid),
        slot_v=decode_1d_config(args.dim, kv_dim, SLOT_KV_CORE_BUDGET, grid),
        slot_wo=decode_1d_config(q_dim, args.dim, SLOT_WO_CORE_BUDGET, grid),
    )


def active_configs(args):
    """args' DecodeMatmulConfigs while the switch (args.decode_matmul_1d) is on, else None. The configs are built once
    with the args (on the 2D mesh only); the switch is read at each call, so RunConfig.apply_to_args on built args
    turns them on or off."""
    configs = getattr(args, "decode_projection_configs", None)
    return configs if configs is not None and getattr(args, "decode_matmul_1d", False) else None


def decode_configs(args, x):
    """active_configs(args) when x is a decode step's activation (one tile of rows), else None."""
    configs = active_configs(args)
    return configs if configs is not None and is_decode(x) else None


def is_decode(x):
    """A decode step's activation: one tile of rows."""
    return x.shape[-2] <= TILE
