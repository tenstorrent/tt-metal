# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""`TtTokenSampler` replayed from a trace: on the logits of the official processor chain's capture every draw is a
token the official chain keeps, a seed the host writes before a replay takes effect, and the drawn token is left as
the next step's input; on two-token logits the temperature and top-p settings decide what it draws; at the step
`TtDecodePositions` marks it takes the anchor, and at any other step it keeps its draw. A draft's draws match the
draws of the decode steps they stand for, and the draft is kept up to its first token that differs from them."""

import pytest
import torch

import ttnn
from models.experimental.alpamayo2_edge.tests._util import checkpoint_only, traced_model
from models.experimental.alpamayo2_edge.tests.capture import load
from models.experimental.alpamayo2_edge.tt.model import DRAFT_TOKENS
from models.experimental.alpamayo2_edge.tt.positions import TtDecodePositions
from models.experimental.alpamayo2_edge.tt.text.sampling import TtTokenSampler, logits_mask
from models.experimental.alpamayo2_edge.tt.trace import TtTrace
from models.experimental.alpamayo2_edge.tt.traced_prefill import host_row_tile
from models.experimental.alpamayo2_edge.validation import cases

DRAWS = 24
DRAFT_SEEDS = range(4)
SETTINGS_DRAWS = 64
# The runner-up's logit gap below the leader in the two-token case. At the default temperature its share is
# under the 2 % that top-p 0.98 cuts; at temperature 1 it is about 8 %, so 64 draws all but surely include it.
RUNNER_UP_GAP = 2.4


def _device_logits(logits: torch.Tensor, device) -> ttnn.Tensor:
    """``[vocab]`` or ``[rows, vocab]`` logits as ``[1, 1, rows, vocab]`` row-major on device."""
    vocab = logits.shape[-1]
    return ttnn.from_torch(
        logits.reshape(1, 1, -1, vocab), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT, device=device
    )


def _draft_tiles(device, rows: int, vocab: int):
    """Device ``expected`` and ``row_anchor`` for ``draw_draft``, and ``write(draft, anchor_index)`` over them."""
    expected = ttnn.to_device(host_row_tile(torch.zeros(rows, dtype=torch.int32)), device)
    row_anchor = ttnn.to_device(host_row_tile(torch.zeros(rows, dtype=torch.int32)), device)

    def write(draft: list[int], anchor_index: int):
        ids = torch.full((rows,), vocab, dtype=torch.int32)
        ids[: len(draft)] = torch.tensor(draft, dtype=torch.int32)
        ttnn.copy_host_to_device_tensor(host_row_tile(ids), expected)
        anchor = (torch.arange(rows) == anchor_index).to(torch.int32)
        ttnn.copy_host_to_device_tensor(host_row_tile(anchor), row_anchor)

    return expected, row_anchor, write


def _read_draft(outputs) -> tuple[list[int], int]:
    drawn, accepted = outputs
    return ttnn.to_torch(drawn).reshape(-1).tolist(), int(ttnn.to_torch(accepted).reshape(-1)[0])


def _drawer(device, sampler: TtTokenSampler, logits: ttnn.Tensor):
    """`draw(seed)` replays the sampler's trace with `seed`; release the returned trace."""
    trace = TtTrace(device, lambda: sampler(logits))

    def draw(seed: int) -> int:
        sampler.set_seed(seed)
        return trace(lambda token: int(ttnn.to_torch(token).reshape(-1)[0]))

    return draw, trace


# Weight-independent.
@checkpoint_only
@traced_model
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


# Weight-independent.
@checkpoint_only
@traced_model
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


# Weight-independent.
@checkpoint_only
@traced_model
def test_token_sampler_anchor(device, cfg):
    """The step that decodes the anchor row takes the anchor; every other step keeps the largest unmasked id it
    draws, which tests the uint32 select on an id as large as the vocabulary allows."""
    vocab, anchor = cfg.text.vocab, cfg.tokens.future_start
    largest = int((logits_mask(cfg.tokens, vocab) == 0).nonzero().max())
    logits = torch.full((vocab,), -100.0)
    logits[largest] = 10.0
    device_logits = _device_logits(logits, device)
    sampler = TtTokenSampler(device, cfg.tokens, vocab, temperature=0)
    positions = TtDecodePositions(device, cfg.action.n_waypoints)

    def step():
        at_anchor = positions.at_anchor()
        token = sampler(device_logits, at_anchor)
        ttnn.deallocate(at_anchor)
        return token

    trace = TtTrace(device, step)
    row, delta = 100, -3
    try:
        # Op by op, then captured and replayed, then replayed: each with the anchor and without it.
        for _ in range(3):
            for anchor_row, expected in ((row, anchor), (row + 1, largest), (None, largest)):
                positions.write(row, delta, anchor_row=anchor_row)
                token = trace(lambda token: ttnn.to_torch(token).reshape(-1))
                assert (token == expected).all(), f"anchor row {anchor_row}: drew {token.tolist()}, not {expected}"
                assert (ttnn.to_torch(sampler.token) == expected).all(), "the token is not the next step's input"
    finally:
        trace.release()


# Weight-independent.
@checkpoint_only
@traced_model
def test_token_sampler_draft(device, cfg):
    """Greedy, every row of a draft's logits has its own leader: the draft is kept up to its first token that is
    not its row's leader, that row's draw becomes the next step's input, and the seed and the decode positions
    advance by one per kept token and one for that draw. The row at the anchor index draws the anchor. Op by op,
    then captured, then replayed, each with every draft."""
    vocab, anchor = cfg.text.vocab, cfg.tokens.future_start
    rows = DRAFT_TOKENS + 1
    # The largest unmasked ids, which test the uint32 compare and select on ids as large as the vocabulary allows.
    unmasked = (logits_mask(cfg.tokens, vocab) == 0).nonzero().flatten()
    leaders, wrong = unmasked[-rows:].tolist(), int(unmasked[-rows - 1])
    logits = torch.full((rows, vocab), -100.0)
    logits[torch.arange(rows), leaders] = 10.0
    device_logits = _device_logits(logits, device)
    sampler = TtTokenSampler(device, cfg.tokens, vocab, temperature=0, draft_tokens=DRAFT_TOKENS)
    positions = TtDecodePositions(device, cfg.action.n_waypoints)
    expected, row_anchor, write = _draft_tiles(device, rows, vocab)

    def step():
        drawn, accepted = sampler.draw_draft(device_logits, row_anchor, expected)
        positions.advance_by(accepted)
        return drawn, accepted

    def wrong_at(k):
        draft = leaders[:DRAFT_TOKENS]
        return draft[:k] + [wrong] + draft[k + 1 :]

    no_anchor = rows
    # (draft, anchor index, kept tokens)
    cases = {
        "wrong first": (wrong_at(0), no_anchor, 0),
        "wrong middle": (wrong_at(4), no_anchor, 4),
        "whole": (leaders[:DRAFT_TOKENS], no_anchor, DRAFT_TOKENS),
        "short": (leaders[:4], no_anchor, 4),
        "empty": ([], no_anchor, 0),
        "anchored": (leaders[:5] + [anchor], 5, 6),
        "anchor in the way": (leaders[:DRAFT_TOKENS], 3, 3),
    }
    seed, row, delta = 1000, 100, -3
    trace = TtTrace(device, step)
    try:
        for _ in range(3):
            for name, (draft, anchor_index, kept) in cases.items():
                write(draft, anchor_index)
                sampler.set_seed(seed)
                positions.write(row, delta)
                drawn, accepted = trace(_read_draft)
                draws = list(leaders)
                if anchor_index < rows:
                    draws[anchor_index] = anchor
                assert drawn == draws, f"{name}: drew {drawn}, not {draws}"
                assert accepted == kept == TtTokenSampler.accepted_draft(drawn, draft), f"{name}: kept {accepted}"
                token = ttnn.to_torch(sampler.token).reshape(-1)
                assert (token == draws[kept]).all(), f"{name}: next input {token.tolist()}, not {draws[kept]}"
                next_seed = int(ttnn.to_torch(sampler.seed).reshape(-1)[0])
                assert next_seed == seed + kept + 1, f"{name}: seed {next_seed}, not {seed + kept + 1}"
                cache_index = int(ttnn.to_torch(positions.cache_index).reshape(-1)[0])
                rope = ttnn.to_torch(positions.rope_position).reshape(-1)
                expert = ttnn.to_torch(positions.expert_positions).reshape(-1)
                position = row + kept + delta
                assert cache_index == row + kept, f"{name}: cache index {cache_index}, not {row + kept}"
                assert (rope == position).all(), f"{name}: rotary position {rope.tolist()}, not {position}"
                assert expert.tolist() == list(range(position, position + cfg.action.n_waypoints)), name
    finally:
        trace.release()


# Weight-independent.
@checkpoint_only
@traced_model
def test_token_sampler_draft_seeds(device, cfg):
    """Sampled, a draft's row ``j`` draws what a one-row draw from the same logits draws with the seed plus ``j``,
    the seed of the decode step it stands for."""
    captured = load(cases.PROCESSORS)["logits"]
    vocab = captured[0].shape[-1]
    rows = DRAFT_TOKENS + 1
    logits = torch.stack([captured[j % len(captured)] for j in range(rows)])
    row_logits = [_device_logits(logits[j], device) for j in range(rows)]
    draft_logits = _device_logits(logits, device)
    single = TtTokenSampler(device, cfg.tokens, vocab)
    sampler = TtTokenSampler(device, cfg.tokens, vocab, draft_tokens=DRAFT_TOKENS)
    expected, row_anchor, write = _draft_tiles(device, rows, vocab)

    def draw_single(j: int, seed: int) -> int:
        single.set_seed(seed)
        token = single(row_logits[j])
        drawn = int(ttnn.to_torch(token).reshape(-1)[0])
        ttnn.deallocate(token)
        return drawn

    singles = {seed: [draw_single(j, seed + j) for j in range(rows)] for seed in DRAFT_SEEDS}
    assert len({tuple(draws) for draws in singles.values()}) > 1, "every seed drew the same tokens"
    trace = TtTrace(device, lambda: sampler.draw_draft(draft_logits, row_anchor, expected))
    write([], rows)
    try:
        for _ in range(3):
            for seed in DRAFT_SEEDS:
                sampler.set_seed(seed)
                drawn, _ = trace(_read_draft)
                assert drawn == singles[seed], f"seed {seed}: the draft drew {drawn}, the decode steps {singles[seed]}"
    finally:
        trace.release()
