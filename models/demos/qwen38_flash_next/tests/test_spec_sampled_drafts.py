# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only checks of sampled draft 1 (Task 146, tt/spec_sampling.py SampledDrafts / sampled_draft_accept): a sampled
user's draft 1 drawn from the MTP head's own filtered distribution q_1, verified with the general rejection rule, its
drafts 2..k the head's argmax chain (point masses). No device.

The target is test_spec_sampled_verify's toy bigram model (each chip's top candidates of table[last token]); the "head"
is another bigram table, its candidates of the row after each target cut the same way.

- draw_draft: q is the request's temperature / top-k / top-p on the head's candidates, and the draws follow it;
- one verify step: draft 1 is accepted with probability sum min(p, q) and a rejection emits the residual
  norm(max(0, p - q)) (binomial + chi-square), for a close, a far and an identical drafter;
- the joint distribution of the first 3 emitted tokens equals plain sampling's (chi-square) with a good drafter, a bad
  one (q's support disjoint from p's: every draft 1 rejected), q == p (every draft 1 accepted) and k = 1 / 3; the
  negative control (the q rule on an argmax draft, i.e. a draft not drawn from the recorded q) fails the same check;
- SampledDrafts hands a record over only to the next step of the same request whose draft 1 is the drawn token;
- a seeded request is reproducible given its seed (and no longer equals plain sampled decode token for token);
- through SpecSteps (vLLM's step driver) with the switch on: the sampled slots' draft 1 is drawn and verified with
  its q, the joint of 3 tokens is plain sampling's, greedy slots keep the greedy chain, seeded runs repeat, and with
  the switch off the drafts are the head's argmax as before;
- through generate_speculative with MTP drafts: the same draws and records, seeded runs repeat, greedy users unchanged;
- Qwen38FlashNextModel.mtp_verify_device keeps its calls without candidates; the switch is on with its reason.
The device side (the sampled MTP trace's candidate program, the read): Galaxy checks, not run here.
"""

from types import SimpleNamespace

import pytest
import torch
from scipy.stats import binom

from models.demos.qwen38_flash_next.tests.test_spec_joins import COLS, ROWS, _Device, _prompts
from models.demos.qwen38_flash_next.tests.test_spec_sampled_verify import (
    FALSE_ALARM,
    PARAMS,
    TRIALS,
    VOCAB,
    ToyOutputs,
    _chi_square,
    _chip_candidates,
    _joint_plain,
    _plain_probs,
    _plain_run,
    _table,
)
from models.demos.qwen38_flash_next.tests.test_spec_serving import _Model
from models.demos.qwen38_flash_next.tt import model as model_module
from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel
from models.demos.qwen38_flash_next.tt.sampling import PATH_CANDIDATES, SlotRequest, TokenSampler, UserParams
from models.demos.qwen38_flash_next.tt.spec_sampling import (
    DraftDistribution,
    SampledDrafts,
    VerifySampling,
    _on_union,
    draw_draft,
    head_distribution,
    sample_verify_targets,
)
from models.demos.qwen38_flash_next.tt.spec_serving import SpecSteps
from models.demos.qwen38_flash_next.tt.speculative import accept


def _head_q(draft_table, last, params=PARAMS):
    """The head's q after token last (its candidates of draft_table[last]) -> (ids, probs float64) on the vocabulary."""
    ids, vals = _chip_candidates(draft_table[last])
    q_ids, kept = head_distribution(ids, vals, params)
    probs = torch.zeros(VOCAB, dtype=torch.float64)
    probs[q_ids] = kept.softmax(dim=-1).double()
    return probs


def _q_drafts(draft_table, last, k, params, generator, mode="q"):
    """Draft 1 drawn from the head's q after last (mode "q"), or its argmax claimed as drawn from q ("argmax_as_q":
    the negative control), then the head's argmax chain -> (drafts, DraftDistribution)."""
    ids, vals = _chip_candidates(draft_table[last])
    q = draw_draft(ids, vals, params, generator)
    if mode == "argmax_as_q":
        q = DraftDistribution(int(draft_table[last].argmax()), q.ids, q.probs)
        if float(q.probs[q.ids == q.token].sum()) == 0:  # the argmax is always in q's support (top-k keeps it)
            raise AssertionError("argmax outside q")
    drafts = [q.token]
    for _ in range(k - 1):
        drafts.append(int(draft_table[drafts[-1]].argmax()))
    return drafts, q


def _spec_run(table, draft_table, start, n_tokens, k, sampler, slot=0, params=PARAMS, mode="q"):
    """Sampled speculative decoding of one user with draft 1 from the head's q (sample_verify_targets with its
    record) -> (tokens, draft 1s accepted, draft 1s offered)."""
    out, last, hits, offered = [], start, 0, 0
    req = {(0, 0): SlotRequest(slot, params)}
    while len(out) < n_tokens:
        drafts, q = _q_drafts(draft_table, last, k, params, sampler.generator(slot, params.seed), mode)
        tokens = torch.tensor([[[last] + drafts]])
        takes = torch.ones_like(tokens, dtype=torch.bool)
        targets = sample_verify_targets(ToyOutputs(table, tokens), tokens, takes, req, sampler, {(0, 0): q})
        a, emitted = accept(drafts, targets[0, 0].tolist())
        hits, offered = hits + (a >= 1), offered + 1
        out += emitted
        last = emitted[-1]
    return out[:n_tokens], hits, offered


def _drafter(kind, table):
    if kind == "close":
        return table + _table(8, scale=0.8)
    if kind == "far":
        return _table(9)
    if kind == "same":
        return table.clone()
    assert kind == "disjoint"
    return -table  # q's top-k are p's bottom (PARAMS.top_k 5 of 48): no common support


def test_draw_draft_follows_the_heads_filtered_distribution():
    """q = the request's temperature / top-k / top-p on the head's candidates (here they cover the top-k, so q is
    plain sampling's distribution of the head's table); the drawn drafts follow q (chi-square)."""
    head, last = _table(31), 4
    want = _plain_probs(head, last)
    ids, vals = _chip_candidates(head[last])
    g = torch.Generator().manual_seed(5)
    counts = torch.zeros(VOCAB, dtype=torch.float64)
    q = None
    for _ in range(TRIALS // 4):
        q = draw_draft(ids, vals, PARAMS, g)
        counts[q.token] += 1
    got = torch.zeros(VOCAB, dtype=torch.float64)
    got[q.ids] = q.probs
    torch.testing.assert_close(got, want, atol=1e-6, rtol=1e-5)
    assert bool((q.probs > 0).all()) and abs(float(q.probs.sum()) - 1) < 1e-9
    ok, stat = _chi_square(counts, want)
    assert ok, f"draws vs q: chi-square {stat:.1f}"
    # top_k off: every candidate, top-p only
    q_ids, kept = head_distribution(ids, vals, UserParams(temperature=1.0, top_k=0, top_p=1.0))
    assert q_ids.numel() == ids.numel() and bool(torch.isfinite(kept).all())


@pytest.mark.parametrize("kind", ["close", "far", "same"])
def test_draft_1_is_accepted_with_sum_min_and_rejections_follow_the_residual(kind):
    """One verify row (k = 1): P(accept d_1) = sum_t min(p(t), q(t)) (two-sided binomial test) and the token a
    rejection emits is distributed as norm(max(0, p - q)) (chi-square)."""
    table, prev = _table(5), 3
    head = _drafter(kind, table)
    p, q = _plain_probs(table, prev), _head_q(head, prev)
    rate = min(float(torch.minimum(p, q).sum()), 1.0)  # 1 up to rounding when q == p
    sampler = TokenSampler(VOCAB, seed=123)
    req = {(0, 0): SlotRequest(0, PARAMS)}
    accepted, rejected = 0, torch.zeros(VOCAB, dtype=torch.float64)
    for _ in range(TRIALS):
        drafts, rec = _q_drafts(head, prev, 1, PARAMS, sampler.generator(0, None))
        tokens = torch.tensor([[[prev] + drafts]])
        targets = sample_verify_targets(
            ToyOutputs(table, tokens), tokens, torch.ones_like(tokens, dtype=torch.bool), req, sampler, {(0, 0): rec}
        )
        a, emitted = accept(drafts, targets[0, 0].tolist())
        if a == 1:
            accepted += 1
        else:
            rejected[emitted[-1]] += 1
    lo, hi = binom.ppf(FALSE_ALARM / 2, TRIALS, rate), binom.ppf(1 - FALSE_ALARM / 2, TRIALS, rate)
    assert lo <= accepted <= hi, f"{kind}: accepted {accepted} of {TRIALS}, sum min(p, q) = {rate:.4f}"
    residual = (p - q).clamp(min=0)
    if float(residual.sum()) > 1e-6:  # q == p leaves a rounding residual only
        ok, stat = _chi_square(rejected, residual / residual.sum())
        assert ok, f"{kind}: rejections vs residual: chi-square {stat:.1f}"
    else:
        assert float(rejected.sum()) == 0  # q == p: every draft accepted
    if kind == "close":  # the point of sampling draft 1: more accepted than the head's argmax (p of it)
        assert rate > float(p[int(head[prev].argmax())])


@pytest.mark.parametrize("kind, k", [("close", 1), ("close", 3), ("disjoint", 2), ("same", 3)], ids=lambda x: str(x))
def test_sampled_draft_tokens_follow_plain_sampling(kind, k):
    """The joint distribution of the first 3 emitted tokens equals plain sampling's: draft 1 drawn from the head's q
    (general rule) and drafts 2..k its argmax chain (point masses), with drafters from good (q == p: every draft 1
    accepted) to bad (disjoint support: every draft 1 rejected)."""
    table, start, n = _table(7), 2, 3
    head = _drafter(kind, table)
    sampler = TokenSampler(VOCAB, seed=99)
    counts = torch.zeros((VOCAB,) * n, dtype=torch.float64)
    hits = offered = 0
    for _ in range(TRIALS):
        out, h, o = _spec_run(table, head, start, n, k, sampler)
        counts[tuple(out)] += 1
        hits, offered = hits + h, offered + o
    ok, stat = _chi_square(counts, _joint_plain(table, start, n))
    assert ok, f"{kind} k={k}: chi-square {stat:.1f}"
    if kind == "disjoint":
        assert hits == 0
    elif kind == "same":
        assert offered - hits < offered * 1e-3  # q == p up to rounding: draft 1 is (almost) always accepted
    else:
        assert 0 < hits < offered, "draft 1 must be both accepted and rejected"


def test_the_joint_check_catches_the_q_rule_on_a_draft_not_drawn_from_q():
    """Negative control: verifying the head's argmax with the general rule as if it had been drawn from q (what a
    stale or mismatched record would do) emits a wrong distribution, which the joint check rejects. SampledDrafts.take
    therefore hands a record over only for the very token it drew."""
    table, start, n = _table(7), 2, 3
    head = _drafter("close", table)
    sampler = TokenSampler(VOCAB, seed=99)
    counts = torch.zeros((VOCAB,) * n, dtype=torch.float64)
    for _ in range(TRIALS // 2):
        out, _, _ = _spec_run(table, head, start, n, 2, sampler, mode="argmax_as_q")
        counts[tuple(out)] += 1
    ok, _ = _chi_square(counts, _joint_plain(table, start, n))
    assert not ok


def test_take_hands_a_record_only_to_the_next_step_of_its_request():
    """A record goes to the step whose request (slot) samples in its chip and takes the drawn token as draft 1; a
    different token, a new request in the slot, a greedy request, no draft 1 taken, or a later step: none. take()
    clears all; forget() drops a slot's."""
    head = _table(31)
    sampler = TokenSampler(VOCAB, seed=1)
    candidates = _chip_candidates(head[torch.arange(4)].reshape(1, 4, 1, VOCAB).expand(ROWS, COLS, 2, VOCAB))
    requests = {(0, c): SlotRequest(c, PARAMS) for c in range(4)}
    requests[(0, 3)] = SlotRequest(3, UserParams())  # greedy: never drawn
    sd = SampledDrafts()
    argmax = torch.full((ROWS, COLS), 7)
    firsts = sd.draw(candidates, argmax, torch.ones(ROWS, COLS, dtype=torch.long), torch.ones(ROWS, COLS).bool(),
                     requests, sampler)  # fmt: skip
    assert sd.drawn == 3 and set(sd.pending) == {(0, 0), (0, 1), (0, 2)}
    assert int(firsts[0, 3]) == 7 and int(firsts[1, 0]) == 7  # greedy / no request: the argmax
    for c in range(3):  # each drawn from its own row's q
        rec = sd.pending[(0, c)][1]
        assert rec.token == int(firsts[0, c]) and rec.token in _chip_candidates(head[c])[0].reshape(-1).tolist()
    tokens = torch.zeros(ROWS, COLS, 3, dtype=torch.long)
    tokens[..., 1] = firsts
    tokens[0, 1, 1] = (int(firsts[0, 1]) + 1) % VOCAB  # the server changed slot 1's draft
    takes = torch.ones(ROWS, COLS, 3, dtype=torch.bool)
    later = dict(requests)
    later[(0, 2)] = SlotRequest(9, PARAMS)  # a new request in chip (0, 2)
    got = sd.take(tokens, takes, later)
    assert set(got) == {(0, 0)} and got[(0, 0)].token == int(firsts[0, 0]) and sd.used == 1
    assert sd.pending == {} and sd.take(tokens, takes, requests) == {}
    sd.draw(candidates, argmax, torch.ones(ROWS, COLS, dtype=torch.long), torch.ones(ROWS, COLS).bool(), requests,
            sampler)  # fmt: skip
    no_draft = takes.clone()
    no_draft[0, 1, 1:] = False
    tokens[0, 0, 1], tokens[0, 1, 1] = sd.pending[(0, 0)][1].token, sd.pending[(0, 1)][1].token
    tokens[0, 2, 1] = (sd.pending[(0, 2)][1].token + 1) % VOCAB  # not the drawn token
    sd.forget([(0, 0)])
    assert set(sd.take(tokens, no_draft, requests)) == set()  # (0, 0) forgotten, (0, 1) takes no draft 1
    assert sd.draw(None, argmax, None, None, requests, sampler).tolist() == argmax.tolist()  # no candidates


def test_on_union_puts_both_distributions_on_the_same_ids():
    ids, p, q = _on_union(
        torch.tensor([5, 2]), torch.tensor([0.25, 0.75]), torch.tensor([2, 9]), torch.tensor([0.5, 0.5])
    )
    assert ids.tolist() == [2, 5, 9] and p.tolist() == [0.75, 0.25, 0.0] and q.tolist() == [0.5, 0.0, 0.5]


@pytest.mark.parametrize("k", [1, 3])
def test_a_seeded_request_is_reproducible_given_its_seed(k):
    """The draft draws, the accept uniforms and the residuals come from the request's generator: the same seed gives
    the same tokens, and (draft draws take generator values) not plain sampled decode's token for token."""
    table, head = _table(11), _drafter("close", _table(11))
    params = UserParams(temperature=0.9, top_k=6, top_p=0.95, seed=4242)
    one, _, _ = _spec_run(table, head, 1, 40, k, TokenSampler(VOCAB), params=params)
    two, _, _ = _spec_run(table, head, 1, 40, k, TokenSampler(VOCAB, seed=5), params=params)  # shared seed: unused
    assert one == two
    assert one != _plain_run(table, 1, 40, TokenSampler(VOCAB), params=params)
    other, _, _ = _spec_run(table, head, 1, 40, k, TokenSampler(VOCAB), params=UserParams(0.9, 6, 0.95, seed=1))
    assert other != one


def test_a_mixed_batch_greedy_seeded_unseeded_and_point_mass_users():
    """One step of a greedy user (its picks), a seeded and an unseeded user with q records, and a sampled user without
    one (point mass): each takes its own rule; the record of a user whose draft 1 differs is not used."""
    table, head = _table(3), _drafter("close", _table(3))
    sampler = TokenSampler(VOCAB, seed=0)
    seeded = UserParams(temperature=0.8, top_k=5, top_p=0.9, seed=77)
    requests = {
        (0, 0): SlotRequest(0, UserParams()),
        (0, 1): SlotRequest(1, seeded),
        (0, 2): SlotRequest(2, PARAMS),
        (0, 3): SlotRequest(3, PARAMS),
    }
    rows, recs = [], {}
    for c, last in enumerate([4, 6, 8, 10]):
        drafts, rec = _q_drafts(head, last, 2, PARAMS, torch.Generator().manual_seed(c))
        rows.append([last] + drafts)
        if c in (1, 2):
            recs[(0, c)] = rec
    recs[(0, 3)] = DraftDistribution((rows[3][1] + 1) % VOCAB, torch.tensor([0]), torch.tensor([1.0]))  # stale
    tokens = torch.tensor([rows])
    takes = torch.ones_like(tokens, dtype=torch.bool)
    outputs = ToyOutputs(table, tokens)
    targets = sample_verify_targets(outputs, tokens, takes, requests, sampler, recs)
    assert torch.equal(targets[0, 0], outputs.full[0, 0].argmax(dim=-1))  # greedy: the picks
    for c in (1, 2, 3):
        a, out = accept(rows[c][1:], targets[0, c].tolist())
        assert out[-1] in torch.nonzero(_plain_probs(table, rows[c][a])).flatten().tolist()
    assert "logits" not in outputs.reads
    assert set(sampler.take_path_counts()) == {PATH_CANDIDATES}
    # The same step with the same seeded generator state gives the seeded user the same row.
    again = sample_verify_targets(ToyOutputs(table, tokens), tokens, takes, {(0, 1): SlotRequest(1, seeded)},
                                  TokenSampler(VOCAB, seed=3), {(0, 1): recs[(0, 1)]})  # fmt: skip
    assert torch.equal(again[0, 1], targets[0, 1])


# --- SpecSteps (vLLM's step driver) with a head that has candidates --------------------------------------------------

BIGRAM_VOCAB = 104


class _QVerifier:
    """OnePassVerifier's interface on a bigram target (table) and a bigram head (head): picks / sampled targets of the
    k + 1 rows, drafts = the head's argmax after each target, draft_candidates() = the head's candidates of the row
    after each target of a sampled step (DraftCandidates' layout), the chain = the head's argmax chain."""

    def __init__(self, device, k, table, head):
        self.device, self.k, self.table, self.head = device, k, table, head
        self.calls, self.drafts, self._held = [], None, None

    def verify(self, tokens, active, **kwargs):
        sampling = kwargs.get("sampling")
        self.calls.append(("sampled" if sampling is not None else "greedy", sorted(kwargs)))
        outputs = ToyOutputs(self.table, tokens)
        picks = outputs.picks() if sampling is None else sampling.targets(outputs, tokens, active)
        self.drafts = self.head[picks].argmax(dim=-1)
        self._held = None
        if sampling is not None:
            ids, vals = _chip_candidates(self.head[picks])
            self._held = SimpleNamespace(candidates=lambda: (ids, vals))
        return picks

    def draft_candidates(self):
        return self._held

    def commit(self, kept):
        pass

    def chain_drafts(self, first, kept, active, limits, from_verify=True, depth=None):
        depth = self.k if depth is None else depth
        first = torch.as_tensor(first, dtype=torch.long)
        out = torch.zeros(*first.shape, depth, dtype=torch.long)
        out[..., 0] = first
        for d in range(1, depth):
            out[..., d] = self.head[out[..., d - 1]].argmax(dim=-1)
        return out * torch.as_tensor(active, dtype=torch.long)[..., None]


def _bigram_tables():
    table = torch.randn(BIGRAM_VOCAB, BIGRAM_VOCAB, generator=torch.Generator().manual_seed(77)) * 2.0
    head = table + torch.randn(BIGRAM_VOCAB, BIGRAM_VOCAB, generator=torch.Generator().manual_seed(78)) * 1.0
    return table, head


def _q_steps(k=3, on=True):
    device = _Device()
    model = _Model(device)
    model.spec_sampled_drafts = on
    table, head = _bigram_tables()
    verifier = _QVerifier(device, k, table, head)
    for s, p in enumerate(_prompts(range(3, 3 + ROWS * COLS))):
        device.prefill_slots({s: p})
    return SpecSteps(model, {k: verifier}), verifier, table, head


def _joint_plain_big(table, start, n, params):
    probs = {}

    def walk(prefix, last, mass):
        if len(prefix) == n:
            probs[tuple(prefix)] = probs.get(tuple(prefix), 0.0) + mass
            return
        p = top_k_top_p_probs(table[last], params)
        for t in torch.nonzero(p).flatten().tolist():
            walk(prefix + [t], t, mass * float(p[t]))

    walk([], start, 1.0)
    return probs


def top_k_top_p_probs(logits, params):
    from models.demos.qwen38_flash_next.tt.sampling import top_k_top_p

    return top_k_top_p(logits / params.temperature, params.top_k, params.top_p).softmax(dim=-1).double()


def test_spec_steps_sampled_slots_draw_draft_1_and_follow_plain_sampling():
    """Every slot sampled, each run from the same last token with no drafts on its first step (its token is a plain
    draw; its draft 1 for the next step is drawn from the head's q): the joint of the first 3 emitted tokens over all
    slots and runs equals plain sampling's (chi-square), draft 1s are drawn and verified with their q, and the first
    draft 1 offered differs from the head's argmax at times (it is a draw)."""
    params, start, n = UserParams(temperature=0.8, top_k=4, top_p=0.9), 5, 3
    sampler = TokenSampler(BIGRAM_VOCAB, seed=11)
    counts, drawn_differs, runs = {}, 0, 0
    used = drawn = 0
    while sum(counts.values()) < 9600:
        steps, verifier, table, head = _q_steps()
        requests = {divmod(s, COLS): SlotRequest(s, params) for s in range(ROWS * COLS)}
        outs = {s: [] for s in range(ROWS * COLS)}
        inputs = {s: (start, []) for s in range(ROWS * COLS)}
        while min(len(o) for o in outs.values()) < n:
            result = steps.step(inputs, sampling=VerifySampling(requests, sampler))
            for s, (emitted, nxt) in result.items():
                if runs == 0 and not outs[s] and nxt:
                    drawn_differs += nxt[0] != int(head[emitted[-1]].argmax())
                outs[s] += emitted
                inputs[s] = (emitted[-1], nxt)
        for o in outs.values():
            counts[tuple(o[:n])] = counts.get(tuple(o[:n]), 0) + 1
        used, drawn = used + steps.sampled_drafts.used, drawn + steps.sampled_drafts.drawn
        runs += 1
    want = _joint_plain_big(table, start, n, params)
    cells = sorted(set(want) | set(counts))
    ok, stat = _chi_square(
        torch.tensor([float(counts.get(c, 0)) for c in cells]), torch.tensor([want.get(c, 0.0) for c in cells])
    )
    assert ok, f"chi-square {stat:.1f}"
    assert drawn > 0 and used > 0 and drawn_differs > 0


def test_spec_steps_greedy_slots_keep_the_greedy_chain_and_seeded_runs_repeat():
    """A greedy slot beside seeded sampled ones: its tokens are the greedy chain; two runs with the same seeds give
    the same tokens; the switch off gives the head's argmax as every draft 1 (point masses, as before)."""
    seeded = [UserParams(temperature=0.8, top_k=5, top_p=0.9, seed=100 + i) for i in range(2)]

    def run(on):
        steps, verifier, table, head = _q_steps(on=on)
        sampler = TokenSampler(BIGRAM_VOCAB, seed=0)
        params = {0: seeded[0], 1: seeded[1], 2: UserParams()}
        requests = {divmod(s, COLS): SlotRequest(s, p) for s, p in params.items()}
        outs = {s: [] for s in params}
        inputs = {s: (7 + s, []) for s in params}
        firsts_are_argmax = True
        while min(len(o) for o in outs.values()) < 20:
            result = steps.step(inputs, sampling=VerifySampling(requests, sampler))
            for s, (emitted, nxt) in result.items():
                outs[s] += emitted
                inputs[s] = (emitted[-1], nxt)
                if s < 2 and nxt:
                    firsts_are_argmax &= nxt[0] == int(head[emitted[-1]].argmax())
        assert all(kind == "sampled" for kind, _ in verifier.calls)
        greedy, last = [], 9
        for _ in range(len(outs[2])):
            last = int(table[last].argmax())
            greedy.append(last)
        assert outs[2] == greedy
        return {s: o[:20] for s, o in outs.items()}, firsts_are_argmax, steps.sampled_drafts

    one, argmax_one, sd = run(True)
    two, _, _ = run(True)
    assert one == two and not argmax_one and sd.used > 0
    off, argmax_off, sd_off = run(False)
    assert argmax_off and sd_off.drawn == 0 and off[2] == one[2]


# --- generate_speculative(sampling=...) with MTP drafts ---------------------------------------------------------------


def test_generator_mtp_draws_sampled_draft_1s_and_seeded_runs_repeat(monkeypatch):
    """generate_speculative with the MTP drafter on a stand-in (bigram target and head): the sampled users' draft 1s
    are drawn and verified with their q (last_spec_stats["sampled_drafts"]), two runs with the same seeds repeat, and
    the greedy user's tokens are the greedy chain."""
    from models.demos.qwen38_flash_next.tests.test_spec_sampled_verify import BigramModel
    from models.demos.qwen38_flash_next.tt import generator as generator_module
    from models.demos.qwen38_flash_next.tt.generator import Qwen38FlashNextGenerator

    table, head = _table(21, scale=1.0), _table(21, scale=1.0) + _table(22, scale=0.5)

    class Model(BigramModel):
        def __init__(self):
            super().__init__(table)
            self.mtp, self.spec_sampled_drafts = object(), True

        def mtp_first_draft(self, tokens, active):
            return head[torch.as_tensor(tokens)].argmax(dim=-1) * torch.as_tensor(active, dtype=torch.long)

    class Verifier(_QVerifier):
        def __init__(self, model, k):
            super().__init__(None, k, table, head)

    monkeypatch.setattr(generator_module, "log_active_config", lambda model, traced, extra=None: None)
    monkeypatch.setattr(generator_module, "OnePassVerifier", Verifier)
    params = [UserParams(temperature=0.9, top_k=6, seed=10 + i) for i in range(2)] + [UserParams()]
    prompts = [torch.tensor([3, 17, 5, 30 + i]) for i in range(3)]

    def run():
        model = Model()
        gen = Qwen38FlashNextGenerator(model)
        spec = gen.generate_speculative(prompts, 25, k=3, stop_at_eos=False, sampling=params, drafter="mtp")
        return spec.tokens, gen.last_spec_stats["sampled_drafts"]

    one, stats = run()
    two, _ = run()
    assert torch.equal(one, two) and stats["drawn"] > 0 and stats["used"] > 0
    last, greedy = int(table[int(prompts[2][-1])].argmax()), []
    for _ in range(25):
        greedy.append(last)
        last = int(table[last].argmax())
    assert one[2].tolist() == greedy


# --- the model side ---------------------------------------------------------------------------------------------------


def test_mtp_verify_device_without_candidates_keeps_its_calls(monkeypatch):
    """mtp_verify_device: without candidates the same calls as before (logits, greedy pair, logits then the ROW_MAJOR
    copy freed) and (idx, val); with candidates the verify candidate program runs on the same logits before they are
    freed -> (idx, val, cidx, cval)."""
    log = []
    monkeypatch.setattr(model_module.ttnn, "deallocate", lambda t: log.append(("free", t)))

    class Logits(str):  # compares as "L" in the log, with the device tensor's shape
        shape = (1, 1, 8, 9)

    fake = SimpleNamespace(
        rows=2,
        mtp_chains={},
        mtp=SimpleNamespace(logits=lambda h, shape, vpass, ids, residual_out: log.append(("logits",)) or Logits("L")),
        _greedy_device=lambda logits: log.append(("greedy", logits)) or ("idx", "val", "rm"),
        _verify_candidates_device=lambda logits, rm: log.append(("candidates", logits, rm)) or ("cidx", "cval"),
        _verify_candidate_op=lambda users: None,  # the bf16 top-k chain: the greedy head runs
    )
    h = SimpleNamespace(shape=(1, 1, 8, 16))
    vpass = SimpleNamespace(n_tokens=2)
    out = Qwen38FlashNextModel.mtp_verify_device(fake, h, vpass, "ids")
    assert out == ("idx", "val") and log == [("logits",), ("greedy", "L"), ("free", "L"), ("free", "rm")]
    log.clear()
    out = Qwen38FlashNextModel.mtp_verify_device(fake, h, vpass, "ids", candidates=True)
    assert out == ("idx", "val", "cidx", "cval")
    assert log == [("logits",), ("greedy", "L"), ("candidates", "L", "rm"), ("free", "L"), ("free", "rm")]
    # With the candidate program the greedy pair is the program's: no greedy head, no ROW_MAJOR copy.
    log.clear()
    fake._verify_candidate_op = lambda users: (
        lambda logits: log.append(("program", users)) or ("ci", "cv", "gi", "gv")
    )
    out = Qwen38FlashNextModel.mtp_verify_device(fake, h, vpass, "ids", candidates=True)
    assert out == ("gi", "gv", "ci", "cv") and [e[0] for e in log] == ["logits", "program", "free"]


def test_draft_candidates_read_once_in_the_verify_rows_layout():
    """DraftCandidates: _candidates_host's token-major rows [rows, n * cols, chips, K] -> [rows, cols, n, chips, K],
    read once."""
    reads = []
    ids = torch.arange(2 * 3 * 4 * 2 * 5).reshape(2, 3 * 4, 2, 5)
    fake = SimpleNamespace(cols=4, _candidates_host=lambda a, b: reads.append((a, b)) or (ids, ids.float()))
    held = model_module.DraftCandidates(fake, ("cidx", "cval"))
    got_ids, got_vals = held.candidates()
    held.candidates()
    assert reads == [("cidx", "cval")] and tuple(got_ids.shape) == (2, 4, 3, 2, 5)
    assert torch.equal(got_ids[1, 2, 1], ids[1, 1 * 4 + 2])  # user 2's input 1: row 1 * cols + 2


def test_the_switch_is_on_by_default_with_its_reason():
    """spec_sampled_drafts ships on (the repo rule for an optimization), its reason next to it; stand-ins built
    without it (getattr) keep point masses."""
    import inspect

    source = inspect.getsource(Qwen38FlashNextModel.__init__)
    block = source[
        source.index("A sampled verify step's MTP trace also keeps") : source.index("spec_sampled_drafts = ")
    ]
    assert "On by default" in block and "off keeps point-mass drafts" in block
    assert "self.spec_sampled_drafts = True" in source
