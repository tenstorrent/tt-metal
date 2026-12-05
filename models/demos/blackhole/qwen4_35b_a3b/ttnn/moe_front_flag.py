# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""b2-moeblock: the fused ``moe_front`` (router + shared expert + x rows in ONE program) in the model.

``QWEN4_MOE_FRONT=1`` selects it for every ``MoeShard`` (fp32 partials = the strict router-id gate, ``RESULT.md`` of b2-moeblock section 9);
unset / ``0`` keeps the stock chain.  With the front on, the stock chain's router / shared weights are NOT uploaded (``front_keep_stock=False``:
DRAM x1, not x2) and the front's per-layer output tensors are shared across the layers of a model (they are consumed before the next layer's
front runs, in one command queue): ``QWEN4_MOE_FRONT_KEEP_STOCK=1`` keeps the stock chain built too (``MoeBlock.use_front`` A/B in one process).
"""

from __future__ import annotations

import os

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import moe_block as mb

ENV = "QWEN4_MOE_FRONT"
OUTPUTS = (
    "idx",
    "scores",
    "idx_l1",
    "scores_l1",
    "x_rows",
    "shared",
    "dbg",
)  # status stays per layer (its records are the diagnosis)


def enabled() -> bool:
    return os.environ.get(ENV, "0") == "1"


def block_opts() -> mb.BlockOpts:
    """The ``BlockOpts`` of one ``MoeShard``'s block."""
    if not enabled():
        return mb.BlockOpts()
    return mb.BlockOpts(
        fused_front=True, front_partial="fp32", front_keep_stock=os.environ.get(ENV + "_KEEP_STOCK", "0") == "1"
    )


def share_outputs(build, front) -> None:
    """Alias the output tensors of ``front`` (a ``MoeFront`` or None) onto the first layer's: 40 layers x ~0.3 MB DRAM and 80 L1 shards on the drain core -> one set."""
    if front is None:
        return
    pool = build.shared.get("front_out")
    if pool is None:
        build.shared["front_out"] = {n: getattr(front, n) for n in OUTPUTS}
        return
    for n in OUTPUTS:
        ttnn.deallocate(getattr(front, n))
        setattr(front, n, pool[n])
