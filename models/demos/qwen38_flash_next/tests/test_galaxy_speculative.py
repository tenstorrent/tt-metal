# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Greedy speculative decoding on the Galaxy, one user per chip: the verify steps (tt/spec_verify.py) and the generator
loop (Qwen38FlashNextGenerator.generate_speculative), on the bounded random-weight stack of test_galaxy_slots (layers
0-3: GDN, GDN + PLE, GDN, attention).

- test_speculative_generation_matches_greedy: generate_speculative gives generate()'s tokens, for users of different
  lengths whose prompts repeat (so prompt lookup drafts, and some drafts are accepted, some not): exactly on the
  reference verify step; on the one-pass step the dense blocks see 4 (k + 1) rows per mesh row instead of 4, so a
  near-tie may round the other way (printed; the step test below compares the two steps directly).
- test_one_pass_matches_reference: from the same state, the one-pass verify step's picks equal the reference step's,
  and after the same commit the users' state agrees (PCC).
- test_traced_verify_matches_eager: the traced verify / commit steps give the eager one-pass tokens bit for bit.
- test_rollback_to_every_accept_length: a verify step whose drafts are the true greedy continuation with one wrong
  token at index a keeps a + 1 inputs; the user's state after commit (GDN, PLE history and n-gram context, QSA block
  sum, position) must equal the plain decode's after a + 1 steps, bit for bit, and so must the logits of the plain
  steps that follow (they read the KV rows and QSA blocks the dropped inputs left stale). A user that does not take
  the step keeps everything.
- test_join_leaves_running_users_alone: a request joining a running generation (generate_speculative joins) leaves
  the running users' tokens bit for bit, eager and traced.
- test_a_user_at_the_end_of_its_context: a user whose prompt leaves fewer positions than a step's k + 1 inputs takes
  fewer drafts, down to its last token alone, and stops with its context full; the verify passes' fixed-width KV write
  lands its stale rows in the cache's headroom (VERIFY_KV_HEADROOM). Reference = plain greedy, traced = eager.
- test_sampled_verify (item 6): seeded sampled speculative decoding vs plain sampled decode, a greedy user in a sampled
  batch, traced sampled variant == eager.
"""

import pytest
import torch

from models.demos.qwen38_flash_next.sim import ON_SIMULATOR
from models.demos.qwen38_flash_next.tests.galaxy import parametrize_galaxy, pcc
from models.demos.qwen38_flash_next.tests.test_galaxy_slots import MAX_SEQ_LEN, _model, _session_state
from models.demos.qwen38_flash_next.tt.generator import Qwen38FlashNextGenerator
from models.demos.qwen38_flash_next.tt.sampling import UserParams
from models.demos.qwen38_flash_next.tt.slot_trace import TRACE_REGION_SIZE
from models.demos.qwen38_flash_next.tt.spec_verify import OnePassVerifier, ReferenceVerifier

K = 3
NEW_TOKENS = 24
FOLLOW_STEPS = 6  # plain steps after the rollback, compared bit for bit
STATE_PCC = 0.9999  # one-pass vs reference state after the same commit (the dense blocks see more rows per call)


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
@pytest.mark.parametrize("one_pass", [False, True], ids=["reference", "one_pass"])
def test_speculative_generation_matches_greedy(mesh_device, one_pass):
    model, _, cfg = _model(mesh_device)
    gen = Qwen38FlashNextGenerator(model)
    prompts = _repeating_prompts(min(cfg.vocab_size, 2000), torch.Generator().manual_seed(17))
    plain = gen.generate(prompts, NEW_TOKENS, stop_at_eos=False)
    spec = gen.generate_speculative(prompts, NEW_TOKENS, K, stop_at_eos=False, one_pass=one_pass)
    print(f"plain: {plain.decode_steps} steps; speculative k={K}: {spec.decode_steps} verify steps")
    same = (spec.tokens == plain.tokens).all(dim=1)
    for u in torch.nonzero(~same).flatten().tolist():
        first = int(torch.nonzero(spec.tokens[u] != plain.tokens[u])[0])
        print(f"user {u}: first difference at token {first}")
    if one_pass:
        assert bool(same.float().mean() >= 2 / 3), "one-pass speculative tokens differ from greedy for most users"
    else:
        assert bool(same.all()), "speculative tokens differ from greedy"
    assert spec.decode_steps <= plain.decode_steps


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
def test_one_pass_matches_reference(mesh_device):
    model, _, cfg = _model(mesh_device)
    gen = Qwen38FlashNextGenerator(model)
    prompts = _repeating_prompts(min(cfg.vocab_size, 2000), torch.Generator().manual_seed(31))
    users = len(prompts)
    results = {}
    for name, verifier_cls in (("reference", ReferenceVerifier), ("one_pass", OnePassVerifier)):
        first = gen.prefill_forward(prompts).argmax(dim=-1)
        slots = list(gen.slots)
        g = torch.Generator().manual_seed(37)  # the same drafts for both: random, so most are rejected at some point
        drafts = torch.randint(10, min(cfg.vocab_size, 2000), (users, K), generator=g)
        inputs = torch.cat([first[:, None], drafts], dim=1)
        active = torch.ones(users, dtype=torch.bool)
        verifier = verifier_cls(model, K)
        picks = verifier.verify(
            _grid(model, gen, inputs, 0, shape=(K + 1,)), _grid(model, gen, active, False, torch.bool)
        )
        picks_users = torch.stack([picks[divmod(s, model.cols)] for s in slots])
        # Keep a different number of inputs per user, so the commit selects different snapshots.
        kept = torch.tensor([1 + u % (K + 1) for u in range(users)])
        verifier.commit(_grid(model, gen, kept, 0))
        results[name] = (picks_users, _session_state(model, slots))
    ref_picks, ref_state = results["reference"]
    one_picks, one_state = results["one_pass"]
    print(f"picks reference {ref_picks.tolist()}\npicks one-pass  {one_picks.tolist()}")
    assert torch.equal(one_picks, ref_picks), "one-pass picks differ from the reference verify step"
    for key, ref_value in ref_state.items():
        value = one_state[key]
        if ref_value.numel() > 1 and ref_value.float().std() > 0:
            p = pcc(value.float().flatten(), ref_value.float().flatten())
            assert p >= STATE_PCC, f"{key}: PCC {p:.6f} < {STATE_PCC}"
        else:
            assert torch.allclose(value.float(), ref_value.float()), f"{key} differs"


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


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
def test_traced_verify_matches_eager(mesh_device):
    """Traced verify and commit steps (tt/spec_trace.py, captured by the warm-up with spec_tokens = K) give the eager
    one-pass step's tokens bit for bit (the same ops on fixed tensors), with nothing captured after the warm-up."""
    model, _, cfg = _model(mesh_device)
    gen = Qwen38FlashNextGenerator(model)
    prompts = _repeating_prompts(min(cfg.vocab_size, 2000), torch.Generator().manual_seed(41))
    eager = gen.generate_speculative(prompts, NEW_TOKENS, K, stop_at_eos=False)
    gen.trace, gen.spec_tokens = True, K
    traced = gen.generate_speculative(prompts, NEW_TOKENS, K, stop_at_eos=False)
    verify = gen._verify_traces[K]
    print(f"verify replays {verify.replays}, commits {verify.commits}; warm-up {gen.warm_up_report.get('verify')}")
    assert torch.equal(traced.tokens, eager.tokens), "traced speculative tokens differ from eager"
    assert traced.decode_steps == eager.decode_steps
    assert sum(verify.replays.values()) == traced.decode_steps
    widths = set(verify.traces)
    gen.generate_speculative(prompts, NEW_TOKENS, K, stop_at_eos=False)  # a second batch: no new capture
    assert set(verify.traces) == widths
    gen.release_trace()


SAMPLED = UserParams(temperature=0.8, top_k=20, top_p=0.95, seed=1234)  # the checkpoint's generation_config style


def _plain_sampled(gen, prompts, n, params):
    """Plain sampled decode of the prompts (decode_forward(sampling=...), host draw: device_sampling off), the first
    token drawn from the prefill logits as generate_speculative draws it -> tokens [users, n]."""
    logits = gen.prefill_forward(prompts)
    tokens = torch.tensor([gen.sampler.from_logits(s, params, logits[i])[0] for i, s in enumerate(gen.slots)])
    out = [tokens]
    for _ in range(n - 1):
        tokens = gen.decode_forward(tokens, sampling=params)
        out.append(tokens)
    return torch.stack(out, dim=1)


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
@pytest.mark.parametrize("traced", [False, True], ids=["eager", "traced"])
def test_join_leaves_running_users_alone(mesh_device, traced):
    """A request that joins a running speculative generation (generate_speculative joins: prefill_slots of its slot
    alone, mid-run, with the verify traces captured when traced) changes no running user's tokens: they equal the run
    without the join bit for bit (every verify step has the same shapes whatever the live users). The joiner's tokens
    equal those of the same prompt started with the batch in the same slot from its first tokens on (a later difference
    is printed: its steps may take another QSA width with other users at other positions)."""
    model, _, cfg = _model(mesh_device)
    gen = Qwen38FlashNextGenerator(model)
    if traced:
        gen.trace, gen.spec_tokens = True, K
    prompts = _repeating_prompts(min(cfg.vocab_size, 2000), torch.Generator().manual_seed(53))
    alone = gen.generate_speculative(prompts[:2], NEW_TOKENS, K, stop_at_eos=False)
    joined = gen.generate_speculative(prompts[:2], NEW_TOKENS, K, stop_at_eos=False, joins=[(3, prompts[2])])
    (join,) = gen.last_spec_stats["joins"]
    together = gen.generate_speculative(prompts, NEW_TOKENS, K, stop_at_eos=False)
    print(f"join: {join}; verify steps alone {alone.decode_steps}, joined {joined.decode_steps}")
    assert join["slot"] == gen.slots[2], "the join takes the slot the batch's third user takes (rows first)"
    assert torch.equal(joined.tokens[:2], alone.tokens), "a join changed a running user's tokens"
    if not torch.equal(joined.tokens[2], together.tokens[2]):
        first = int(torch.nonzero(joined.tokens[2] != together.tokens[2])[0])
        print(f"joiner vs batch start: first difference at token {first}")
    assert torch.equal(joined.tokens[2][:4], together.tokens[2][:4]), "the joiner's first tokens differ"
    if traced:
        gen.release_trace()


CONTEXT_LEFT = 10  # positions the long user's prompt leaves: fewer than a step's k + 1 inputs near the end


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
def test_a_user_at_the_end_of_its_context(mesh_device):
    """Two users: a short prompt, and one of MAX_SEQ_LEN - CONTEXT_LEFT tokens (both repeat a phrase, so prompt lookup
    offers k drafts that the context end has to cap). The long user gets CONTEXT_LEFT + 1 tokens (the prefill's, then
    one per position left) and stops with its position at max_seq_len; nothing asserts or writes past the KV cache.
    - reference verify steps: plain greedy's tokens exactly (generate() over the same CONTEXT_LEFT + 1 tokens);
    - one-pass, eager and traced (the fixed-width KV write): traced == eager bit for bit; vs plain printed (the dense
      blocks see more rows per call, test_speculative_generation_matches_greedy)."""
    model, _, cfg = _model(mesh_device)
    assert model.args.max_seq_len == MAX_SEQ_LEN
    gen = Qwen38FlashNextGenerator(model)
    g = torch.Generator().manual_seed(61)
    vocab = min(cfg.vocab_size, 2000)
    short = torch.randint(10, vocab, (12,), generator=g).repeat(8)  # 96 tokens
    long_ = torch.randint(10, vocab, (10,), generator=g).repeat(MAX_SEQ_LEN // 10)[: MAX_SEQ_LEN - CONTEXT_LEFT]
    prompts = [short, long_]
    fits = CONTEXT_LEFT + 1

    def run(**kwargs):
        out = gen.generate_speculative(prompts, NEW_TOKENS, K, stop_at_eos=False, **kwargs)
        position = int(model.slots.position[divmod(gen.slots[1], model.cols)])
        assert position == MAX_SEQ_LEN, f"the long user stopped at position {position}, not with its context full"
        assert out.tokens.shape[1] == NEW_TOKENS, "the short user still gets all its tokens"
        return out

    plain = gen.generate(prompts, fits, stop_at_eos=False)
    reference = run(one_pass=False)
    assert torch.equal(reference.tokens[:, :fits], plain.tokens), "reference speculative tokens differ from greedy"
    eager = run()
    gen.trace, gen.spec_tokens = True, K
    traced = run()
    for name, spec in (("one-pass eager", eager), ("one-pass traced", traced)):
        for u in range(len(prompts)):
            diff = torch.nonzero(spec.tokens[u, :fits] != plain.tokens[u]).flatten()
            if diff.numel():
                print(f"{name}: user {u} first difference vs plain at token {int(diff[0])}")
    print(
        f"verify steps: reference {reference.decode_steps}, one-pass {eager.decode_steps}, plain {plain.decode_steps}"
    )
    assert torch.equal(traced.tokens, eager.tokens), "traced speculative tokens differ from eager at the context end"
    gen.release_trace()


@torch.no_grad()
@parametrize_galaxy(trace_region_size=TRACE_REGION_SIZE)
@pytest.mark.timeout(3600)
@pytest.mark.skipif(ON_SIMULATOR, reason="sparse_sdpa: hardware only")
def test_sampled_verify(mesh_device):
    """Item 6, sampled verify: (1) a seeded sampled speculative run emits plain sampled decode's tokens for most users
    (bit for bit while the verify rows' candidates equal the decode step's; a near-tie on the k + 1 row tiles may
    differ, printed, as in test_speculative_generation_matches_greedy); (2) a greedy user in a sampled batch keeps the
    greedy speculative tokens; (3) traced (spec_sampled: the sampled variant captured by the warm-up) equals eager bit
    for bit, sampled steps replay the sampled variant, all-greedy steps the greedy traces, nothing captured after the
    warm-up."""
    model, _, cfg = _model(mesh_device)
    model.spec_gumbel = False  # Task 146's sampled verify (the Gumbel-coupled one: test_galaxy_gumbel_spec)
    assert not model.device_sampling, "the plain reference draws on the host"
    gen = Qwen38FlashNextGenerator(model)
    prompts = _repeating_prompts(min(cfg.vocab_size, 2000), torch.Generator().manual_seed(53))
    plain = _plain_sampled(gen, prompts, NEW_TOKENS, SAMPLED)
    eager = gen.generate_speculative(prompts, NEW_TOKENS, K, stop_at_eos=False, sampling=SAMPLED)
    same = (eager.tokens == plain).all(dim=1)
    print(f"sampled: plain {NEW_TOKENS - 1} steps, speculative {eager.decode_steps}; same users {same.tolist()}")
    print(f"sampler paths: {gen.sampler.take_path_counts()}")
    assert bool(same.float().mean() >= 2 / 3), "sampled speculative tokens differ from plain sampling for most users"
    greedy = gen.generate_speculative(prompts, NEW_TOKENS, K, stop_at_eos=False)
    mixed = gen.generate_speculative(
        prompts, NEW_TOKENS, K, stop_at_eos=False, sampling=[SAMPLED, UserParams(), SAMPLED]
    )
    assert torch.equal(mixed.tokens[1], greedy.tokens[1]), "a greedy user in a sampled batch changed"
    gen.trace, gen.spec_tokens, gen.spec_sampled = True, K, True
    traced = gen.generate_speculative(prompts, NEW_TOKENS, K, stop_at_eos=False, sampling=SAMPLED)
    verify = gen._verify_traces[K]
    print(f"traced: replays {verify.replays}, sampled {verify.sampled_replays}, reads {verify.last_sampled_reads}")
    print(f"split (sampled, last 8 steps): {verify.split_summary(8)}")
    assert torch.equal(traced.tokens, eager.tokens), "traced sampled speculative tokens differ from eager"
    assert verify.sampled_replays == traced.decode_steps
    widths = set(verify.traces)
    traced_greedy = gen.generate_speculative(prompts, NEW_TOKENS, K, stop_at_eos=False)
    print(f"split (greedy, last 8 steps): {verify.split_summary(8)}")
    assert torch.equal(traced_greedy.tokens, greedy.tokens), "traced greedy speculative tokens differ from eager"
    assert verify.sampled_replays == traced.decode_steps, "an all-greedy step replayed the sampled variant"
    assert set(verify.traces) == widths
    gen.release_trace()
