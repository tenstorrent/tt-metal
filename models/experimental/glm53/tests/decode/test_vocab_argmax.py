# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The LM head's two-level argmax (``vocab_sharded_argmax``) on one 1 x 4 stage against torch, ties included."""

from __future__ import annotations

import pytest
import torch

import ttnn
from models.experimental.glm53.tt.common import TPContext
from models.experimental.glm53.tt.decode.model import argmax_constants, vocab_sharded_argmax

VOCAB = 154880


@pytest.mark.parametrize("case", ["random", "tie_across_chips", "tie_in_chip", "last_chip"])
def test_vocab_sharded_argmax(stage, case):
    torch.manual_seed(0)
    ctx = TPContext(stage)
    local = VOCAB // ctx.tp
    lg = torch.randn(1, 1, 1, VOCAB).to(torch.bfloat16)
    if case == "tie_across_chips":
        lg[..., [local + 5, 3 * local + 7]] = 50.0  # chip 1 and chip 3: chip 1's wins
    elif case == "tie_in_chip":
        lg[..., [2 * local + 9, 2 * local + 1000]] = 50.0
    elif case == "last_chip":
        lg[..., VOCAB - 1] = 50.0
    want = int(torch.argmax(lg.float()))  # first index on ties
    dev = ttnn.from_torch(
        lg, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=ctx.device, mesh_mapper=ctx.shard(-1)
    )
    offset, _ = argmax_constants(ctx, local)
    tok = vocab_sharded_argmax(ctx, dev, offset)
    got = ttnn.to_torch(tok, mesh_composer=ttnn.ConcatMeshToTensor(ctx.device, dim=0)).reshape(-1)
    assert got.tolist() == [want] * ctx.tp, f"{case}: {got.tolist()} != {want}"
