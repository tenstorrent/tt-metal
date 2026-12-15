# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""`TtTokenSampler` replayed from a trace as the decode step replays it: on the logits of the official processor
chain's capture every draw is a token the official chain keeps, the seed the host writes between replays takes
effect, and the drawn token is left as the next step's input; on two-token logits the temperature and top-p
settings decide what it draws."""

import pytest
import torch

import ttnn
from models.experimental.alpamayo2_edge.tests._util import checkpoint_only
from models.experimental.alpamayo2_edge.tests.capture import load
from models.experimental.alpamayo2_edge.tt.text.sampling import TtTokenSampler, logits_mask
from models.experimental.alpamayo2_edge.tt.trace import TtTrace
from models.experimental.alpamayo2_edge.validation import cases

DRAWS = 24
SETTINGS_DRAWS = 64
# The runner-up's logit gap below the leader in the two-token case. At the default temperature its share is
# under the 2 % that top-p 0.98 cuts; at temperature 1 it is about 8 %, so 64 draws all but surely include it.
RUNNER_UP_GAP = 2.4

trace_region = pytest.mark.parametrize("device_params", [{"trace_region_size": 16 << 20}], indirect=True)


def _device_logits(logits: torch.Tensor, device) -> ttnn.Tensor:
    vocab = logits.shape[0]
    return ttnn.from_torch(
        logits.reshape(1, 1, 1, vocab), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )


def _drawer(device, sampler: TtTokenSampler, logits: ttnn.Tensor):
    """`draw(seed)` replays the sampler's trace with `seed`; release the returned trace."""
    trace = TtTrace(device, lambda: sampler(logits), lambda token: int(ttnn.to_torch(token).reshape(-1)[0]))

    def draw(seed: int) -> int:
        sampler.set_seed(seed)
        return trace()

    return draw, trace


# Weight-independent.
@checkpoint_only
@trace_region
@pytest.mark.parametrize("row", range(3))
def test_token_sampler(device, cfg, row):
    captured = load(cases.PROCESSORS)
    logits, scores = captured["logits"][row], captured["scores"][row]
    vocab = logits.shape[0]
    device_logits = _device_logits(logits, device)
    kept = set(torch.isfinite(scores).nonzero().flatten().tolist())

    greedy_sampler = TtTokenSampler(device, cfg.tokens, vocab, temperature=0)
    greedy, greedy_trace = _drawer(device, greedy_sampler, device_logits)
    sampler = TtTokenSampler(device, cfg.tokens, vocab)
    draw, trace = _drawer(device, sampler, device_logits)
    try:
        # bf16 logits can tie the top two, within one bf16 step of the largest logits (0.125 from 16 to 32).
        top = int(greedy(0))
        best = logits[scores.argmax()]
        assert top in kept and logits[top] >= best - 0.125, f"greedy drew {top}, logit {logits[top]} vs {best}"
        assert (ttnn.to_torch(greedy_sampler.token) == top).all(), "the drawn token is not the next step's input"

        sampled = [draw(seed) for seed in range(DRAWS)]
        assert set(sampled) <= kept, f"drew {set(sampled) - kept}, which the official chain removes"
        assert len(set(sampled)) > 1, f"every seed drew {sampled[0]}: the replays do not read the new seed"
        assert [draw(seed) for seed in range(DRAWS)] == sampled, "a seed did not repeat its draw"
        assert (ttnn.to_torch(sampler.token) == sampled[-1]).all(), "the drawn token is not the next step's input"
    finally:
        greedy_trace.release()
        trace.release()


@checkpoint_only
@trace_region
def test_token_sampler_settings(device, cfg):
    """The default temperature and top-p leave only the leader of two close tokens; temperature 1 without top-p
    draws both."""
    vocab = cfg.text.vocab
    leader, runner_up = (logits_mask(cfg.tokens, vocab) == 0).nonzero().flatten()[:2].tolist()
    logits = torch.full((vocab,), -100.0)
    logits[leader], logits[runner_up] = 10.0, 10.0 - RUNNER_UP_GAP
    device_logits = _device_logits(logits, device)

    default_draw, default_trace = _drawer(device, TtTokenSampler(device, cfg.tokens, vocab), device_logits)
    flat_draw, flat_trace = _drawer(
        device, TtTokenSampler(device, cfg.tokens, vocab, temperature=1.0, top_p=1.0), device_logits
    )
    try:
        default = {default_draw(seed) for seed in range(SETTINGS_DRAWS)}
        flat = {flat_draw(seed) for seed in range(SETTINGS_DRAWS)}
    finally:
        default_trace.release()
        flat_trace.release()
    assert default == {leader}, f"the default settings drew {default}, top-p keeps only {leader}"
    assert flat == {leader, runner_up}, f"temperature 1 without top-p drew {flat}, expected both {leader, runner_up}"
