# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""B2-HCDENSE constants, derived from Qwen4Config (the checkpoint's config.json) instead of literals.

Replicated residual: 4 streams x 2048 x 32 rows live whole on every chip (no CCL). TP4 per-chip dense shapes are (K, N).
"""
import os
from pathlib import Path

from models.demos.blackhole.qwen4_35b_a3b.config import Qwen4Config

SNAPSHOT = Path(
    os.environ.get(
        "QWEN4_CHECKPOINT",
        Path.home()
        / ".cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920",
    )
)
CFG = Qwen4Config.from_json(SNAPSHOT / "config.json")
PC = CFG.per_chip(4)

TILE = 32
ROWS = 32  # B=32 decode users = one tile row
HIDDEN = CFG.hidden_size
BRANCHES = CFG.residual_branches
RANK = CFG.residual_rank  # hc_lowrank
FLAT = CFG.residual_width  # (branch, hidden) flattened = K of down/inject, N of up
EPS = CFG.rms_norm_eps
INJECT_COLS = BRANCHES
# down|inject fused weight: rank tiles + 1 inject tile (4 live columns) = 288 columns (9 tiles).
PARTIAL_WIDTH = RANK + TILE
RESIDUAL_SHAPE = (1, BRANCHES, ROWS, HIDDEN)
FLAT_SHAPE = (1, 1, ROWS, FLAT)

# Part B per-chip TP4 decode projections: name -> (K, N). OP_PLAN s3.8 / b1/ROOFLINE.md.
_QSA = PC.qsa
DENSE_SHAPES = {
    # q|k|v | z | a | b: a and b are value_heads (8) wide each, one padded tile apiece -> 3136 = 98 tiles (3088 logical, 97 tiles if
    # a|b shared one tile; both pad to 13 tiles per bank, so the bank-padded stream is identical)
    "gdn_in": (HIDDEN, PC.gdn.qkv_width + PC.gdn.value_width + 2 * TILE),
    "gdn_out": (PC.gdn.value_width, HIDDEN),
    "shared_gate_up": (HIDDEN, 2 * PC.shared_inter_per_chip),
    "shared_gate_up_sc": (HIDDEN, 2 * PC.shared_inter_per_chip + TILE),  # + scalar-gate tile (ROOFLINE D-MOE-07 form)
    "shared_down": (PC.shared_inter_per_chip, HIDDEN),
    # q|gate (2 x q) , k , v , index q (heads x dim) + index k (dim)
    "qsa_qkvgi": (
        HIDDEN,
        2 * _QSA.q_width_per_chip
        + 2 * _QSA.kv_width_per_chip
        + _QSA.index_heads_per_chip * CFG.index_head_dim
        + CFG.index_head_dim,
    ),
    "qsa_out": (_QSA.q_width_per_chip, HIDDEN),
    "lm_head": (HIDDEN, PC.vocab_per_chip),
    "router": (HIDDEN, CFG.num_experts),
    # P1 merge probe (not a plan row): router logits | shared gate | shared up share the HC-read output x -> one matmul, one fewer op/MoE block
    # P1 pad probe: the brief's "try pad to 104 tiles" (the DRAM-sharded bank layout already pads 98 -> 13 tiles x 8 banks = 104)
    "gdn_in_pad104": (HIDDEN, 104 * TILE),
    "moe_in_merged": (HIDDEN, CFG.num_experts + 2 * PC.shared_inter_per_chip),
}
# bytes per 32x32 tile by weight dtype name
TILE_BYTES = {"bf16": 2048, "bf8": 1088, "bf4": 576}
