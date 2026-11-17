# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Greedy speculative decoding on the Galaxy, one user per chip: the reference verify step (tt/spec_verify.py) and the
generator loop (Qwen38FlashNextGenerator.generate_speculative), on the bounded random-weight stack of
test_galaxy_slots (layers 0-3: GDN, GDN + PLE, GDN, attention).

- test_speculative_generation_matches_greedy: generate_speculative gives exactly generate()'s tokens, for users of
  different lengths whose prompts repeat (so prompt lookup drafts, and some drafts are accepted, some not).
- test_rollback_to_every_accept_length: a verify step whose drafts are the true greedy continuation with one wrong
  token at index a keeps a + 1 inputs; the user's state after commit (GDN, PLE history and n-gram context, QSA block
  sum, position) must equal the plain decode's after a + 1 steps, bit for bit, and so must the logits of the plain
  steps that follow (they read the KV rows and QSA blocks the dropped inputs left stale). A user that does not take
  the step keeps everything.
"""

import pytest
import torch

from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy
from models.demos.qwen38_flash_next.tests.test_galaxy_slots import _model, _session_state
from models.demos.qwen38_flash_next.tt.generator import Qwen38FlashNextGenerator
from models.demos.qwen38_flash_next.tt.slot_trace import TRACE_REGION_SIZE
from models.demos.qwen38_flash_next.tt.spec_verify import ReferenceVerifier

K = 3
NEW_TOKENS = 24
FOLLOW_STEPS = 6  # plain steps after the rollback, compared bit for bit


def _repeating_prompts(vocab, g):
    """Prompts of different lengths that repeat a random phrase, so prompt lookup finds drafts."""
    out = []
    for length, phrase in ((96, 12), (200, 20), (150, 9)):
        base = torch.randint(10, vocab, (phrase,), generator=g)
        out.append(base.repeat(length // phrase + 1)[:length])
    return out


def _grid(model, gen, per_user, fill, dtype=torch.long, shape=()):
    grid = torch.full((model.rows, model.cols, *shape), fill, dtype=dtype)
    for i, s in enumerate(gen.slots):
        grid[divmod(s, model.cols)] = per_user[i]
    return grid


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
def test_speculative_generation_matches_greedy(mesh_device):
    model, _, cfg = _model(mesh_device)
    gen = Qwen38FlashNextGenerator(model)
    prompts = _repeating_prompts(min(cfg.vocab_size, 2000), torch.Generator().manual_seed(17))
    plain = gen.generate(prompts, NEW_TOKENS, stop_at_eos=False)
    spec = gen.generate_speculative(prompts, NEW_TOKENS, K, stop_at_eos=False)
    print(f"plain: {plain.decode_steps} steps; speculative k={K}: {spec.decode_steps} verify steps")
    assert torch.equal(spec.tokens, plain.tokens), "speculative tokens differ from greedy"
    assert spec.decode_steps <= plain.decode_steps


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
@pytest.mark.parametrize("accepted", list(range(K + 1)))
def test_rollback_to_every_accept_length(mesh_device, accepted):
    model, _, cfg = _model(mesh_device)
    gen = Qwen38FlashNextGenerator(model)
    prompts = _repeating_prompts(min(cfg.vocab_size, 2000), torch.Generator().manual_seed(23))
    users = len(prompts)
    first = gen.prefill_forward(prompts).argmax(dim=-1)
    waiting = users - 1  # the last user does not take the verify step
    active = torch.tensor([u != waiting for u in range(users)])
    slots = [gen.slots[u] for u in range(users)]

    # Plain greedy path from the same state: the continuation, the state after accepted + 1 steps, the follow logits.
    start = model.slots.position.clone()
    tokens = [first]
    for _ in range(K + 1):
        tokens.append(gen.decode_forward(tokens[-1], active=active, greedy=True))
    cont = torch.stack(tokens, dim=1)  # [users, K + 2]: cont[:, i + 1] follows cont[:, i]
    # Rewind to the prefill's end: a fresh prefill of the same prompts (decode_forward moved the state on).
    gen.prefill_forward(prompts)
    assert torch.equal(model.slots.position, start)
    for i in range(accepted + 1):
        gen.decode_forward(cont[:, i], active=active, greedy=True)
    expected_state = _session_state(model, slots)
    follow_in = cont[:, accepted + 1]
    expected_follow = []
    for _ in range(FOLLOW_STEPS):
        logits = gen.decode_forward(follow_in, active=active)
        expected_follow.append(logits)
        follow_in = logits.argmax(dim=-1)

    # Speculative path: drafts = the continuation with draft `accepted` wrong (none wrong for accepted = K).
    gen.prefill_forward(prompts)
    drafts = cont[:, 1 : K + 1].clone()
    if accepted < K:
        drafts[:, accepted] = (drafts[:, accepted] + 1) % cfg.vocab_size
    inputs = torch.cat([cont[:, :1], drafts], dim=1)  # [users, K + 1]
    verifier = ReferenceVerifier(model, K)
    picks = verifier.verify(_grid(model, gen, inputs, 0, shape=(K + 1,)), _grid(model, gen, active, False, torch.bool))
    picks_users = torch.stack([picks[divmod(s, model.cols)] for s in slots])
    assert torch.equal(picks_users[active, : accepted + 1], cont[active, 1 : accepted + 2]), "verify picks"
    kept = torch.where(active, accepted + 1, 0)
    verifier.commit(_grid(model, gen, kept, 0))
    state = _session_state(model, slots)
    differ = [name for name in expected_state if not torch.equal(state[name], expected_state[name])]
    assert not differ, f"state after rollback to {accepted + 1} inputs differs: {differ[:6]}"
    follow_in = cont[:, accepted + 1]
    for step, expected in enumerate(expected_follow):
        logits = gen.decode_forward(follow_in, active=active)
        assert torch.equal(logits[active], expected[active]), f"logits of follow step {step} differ after the rollback"
        follow_in = logits.argmax(dim=-1)
