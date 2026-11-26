# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""``TtTokenSampler`` on crafted logits, replayed from a trace as the decode step replays it: the seed
and drawing settings the host writes between replays take effect, a masked token is never drawn, and
the drawn token is left as the next step's input."""

import pytest
import torch

import ttnn
from models.experimental.alpamayo2_edge.host.generation import TEMPERATURE, TOP_P, mask_logits
from models.experimental.alpamayo2_edge.tests.common import prompt_config, text_config
from models.experimental.alpamayo2_edge.tt.text.sampling import TtTokenSampler
from models.experimental.alpamayo2_edge.tt.trace import TtTrace

DRAWS = 24


def crafted_logits() -> torch.Tensor:
    """``[vocab]`` with a handful of close favourites spread over the folded rows, and a masked id
    above them all."""
    config, vocab = prompt_config(), text_config().vocab_size
    logits = torch.full((vocab,), -10.0)
    favourites = [0, vocab // 32 - 1, vocab // 32, 70000, config.future_start_id, vocab - 1]
    logits[favourites] = torch.linspace(4.0, 3.0, len(favourites))
    logits[config.future_first_id] = 20.0
    return logits


@pytest.mark.parametrize("device_params", [{"trace_region_size": 16 << 20}], indirect=True)
def test_token_sampler(device):
    logits = crafted_logits()
    vocab = logits.shape[0]
    sampler = TtTokenSampler(device, prompt_config(), vocab)
    device_logits = ttnn.from_torch(
        logits.reshape(1, 1, 1, vocab), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )
    trace = TtTrace(device, lambda: sampler(device_logits), lambda token: int(ttnn.to_torch(token).reshape(-1)[0]))

    def draw(seed: int, temperature: float, top_p: float) -> int:
        sampler.set_seed(seed)
        sampler.set_settings(temperature, top_p)
        return trace()

    allowed = mask_logits(logits, prompt_config())
    probs = torch.softmax(allowed / TEMPERATURE, -1)
    ranked = probs.argsort(descending=True)
    nucleus = set(ranked[: int((probs[ranked].cumsum(0) < TOP_P).sum()) + 1].tolist())

    try:
        # Greedy until set otherwise: the most likely allowed token, not the masked one above it.
        greedy = [draw(seed, 0, 1.0) for seed in range(4)]
        assert greedy == [int(allowed.argmax())] * 4, f"greedy draws {greedy}"
        assert (ttnn.to_torch(sampler.token) == greedy[0]).all(), "the drawn token is not the next step's input"

        sampled = [draw(seed, TEMPERATURE, TOP_P) for seed in range(DRAWS)]
        assert set(sampled) <= nucleus, f"drew {set(sampled) - nucleus} outside the nucleus {nucleus}"
        assert len(set(sampled)) > 1, f"every seed drew {sampled[0]}: the replays do not read the new seed"
        assert [draw(seed, TEMPERATURE, TOP_P) for seed in range(DRAWS)] == sampled, "a seed did not repeat its draw"

        # Back to greedy in the same trace.
        assert draw(0, 0, 1.0) == greedy[0]
    finally:
        trace.release()
