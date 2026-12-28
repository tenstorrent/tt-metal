# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The decode trace's sampler (``tt/decode/sampler.py``) on one TP8 stage against its host reference
(``tt/sampling.noise_sample_reference``): the same token for the same logits, noise and parameters.

pytest models/experimental/glm53/tests/decode/test_sampler.py
"""

from __future__ import annotations

import pytest
import torch

import ttnn
from models.experimental.glm53.tt.common import TPContext
from models.experimental.glm53.tt.decode.model import argmax_constants
from models.experimental.glm53.tt.decode.sampler import CandidateSampler
from models.experimental.glm53.tt.sampling import (
    CHECKPOINT_DEFAULT,
    MAX_TOP_K,
    SamplingParams,
    noise_sample_reference,
    step_noise,
)

VOCAB = 154880
PARAMS = [
    SamplingParams(CHECKPOINT_DEFAULT.temperature, CHECKPOINT_DEFAULT.top_k, CHECKPOINT_DEFAULT.top_p, seed=1),
    SamplingParams(0.6, 5, 1.0, seed=2),
    SamplingParams(1.6, 20, 0.7, seed=3),
    SamplingParams(1.0, None, 1.0, seed=2**63 - 1),
    SamplingParams(0.01, None, 1.0, seed=4),
]


def _logits(rows: int, seed: int) -> torch.Tensor:
    """LM-like rows: a few strong candidates over a long tail, some of them equal (bf16 logits tie often)."""
    g = torch.Generator().manual_seed(seed)
    lg = torch.randn(1, 1, rows, VOCAB, generator=g) * 2
    for r in range(rows):
        at = torch.randperm(VOCAB, generator=g)[:40]
        lg[0, 0, r, at] = (12 + 6 * torch.rand(40, generator=g)).mul(4).round().div(4)  # quarters: ties
    return lg.to(torch.bfloat16)


@pytest.mark.parametrize("rows", [1, 2, 8])
def test_candidate_sampler(column, rows) -> None:
    ctx = TPContext(column)
    local = VOCAB // ctx.tp
    offset, _ = argmax_constants(ctx, local)
    sampler = CandidateSampler(ctx, local, offset, rows)
    wrong = []
    n = 0
    for case in range(4):
        lg = _logits(rows, case)
        dev = ttnn.from_torch(
            lg, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=ctx.device, mesh_mapper=ctx.shard(-1)
        )
        for p in PARAMS:
            pos = 100 * case + 7
            sampler.write(p, pos)
            got = [[int(ttnn.to_torch(c)) for c in ttnn.get_device_tensors(t)] for t in sampler(dev)]
            noise = step_noise(p.seed, pos, rows, ctx.tp * MAX_TOP_K)
            for r in range(rows):
                want = noise_sample_reference(lg[0, 0, r], p, noise[r], n_shards=ctx.tp)
                assert len(set(got[r])) == 1, f"the chips disagree: {got[r]}"
                n += 1
                # equal logits of one chip: ttnn.topk and torch.topk may order them differently, so the same candidate
                # may be another of the tied tokens
                row = lg[0, 0, r]
                if row[got[r][0]] != row[want] or got[r][0] // local != want // local:
                    wrong.append((case, p, r, got[r][0], want))
    assert not wrong, f"{len(wrong)} of {n}: {wrong}"
