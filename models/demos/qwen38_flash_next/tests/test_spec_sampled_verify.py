# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only checks of the sampled verify step (upstream spec-decoding item 6, tt/spec_sampling.py
point_mass_accept / sample_verify_targets, Qwen38FlashNextGenerator.generate_speculative(sampling=...)). No device.

The target is a toy bigram model (logits of the next token = a fixed row per previous token), split over 4 "chips" of
the vocabulary with each chip's top-K candidates, as the verify step's VerifySampledOutputs gives them.

- the point-mass accept math: drawing x ~ p and accepting while x == d accepts with probability p(d) and, on a
  rejection, emits a token distributed as the residual max(0, p - delta(d)) normalised (binomial + chi-square);
- the sampled speculative output's joint distribution (3 tokens) equals plain sampling's (chi-square, fixed seeds),
  and a negative control (always accepting the drafts) fails the same check;
- a seeded request emits exactly plain sampling's tokens (one draw per emitted token, the same generator order), also
  through generate_speculative with a stand-in verifier, the first token drawn from the prefill logits;
- greedy users keep the greedy picks (accept() bit for bit) and an all-greedy step never takes the sampled path;
- the reads: candidates only when they serve the request, the full logits for top_k off and for bf16 ties at the cut;
  penalties / logprobs are refused.
"""

import pytest
import torch
from scipy.stats import binom, chi2

from models.demos.qwen38_flash_next.tt import generator as generator_module
from models.demos.qwen38_flash_next.tt.generator import Qwen38FlashNextGenerator, user_slots
from models.demos.qwen38_flash_next.tt.sampling import (
    PATH_CANDIDATES,
    PATH_FULL_NEEDS_LOGITS,
    PATH_FULL_TIES,
    SlotRequest,
    TokenSampler,
    UserParams,
    candidates_cover,
    draw,
    merge_candidates,
    top_k_top_p,
)
from models.demos.qwen38_flash_next.tt.slots import SlotTable
from models.demos.qwen38_flash_next.tt.spec_sampling import (
    VerifySampling,
    _candidate_rows,
    point_mass_accept,
    point_mass_residual,
    sample_verify_targets,
)
from models.demos.qwen38_flash_next.tt.speculative import accept

FALSE_ALARM = 1e-3  # per check; the seeds are fixed, so a pass stays a pass
TRIALS = 20000
VOCAB, CHIPS, K_PER_CHIP = 48, 4, 8  # part 12 > K: the candidates are a real cut of each chip's logits
PARAMS = UserParams(temperature=0.8, top_k=5, top_p=0.9)
ROWS, COLS = 8, 4  # the Galaxy's mesh: one user per chip


def _table(seed, vocab=VOCAB, scale=2.0):
    return torch.randn(vocab, vocab, generator=torch.Generator().manual_seed(seed)) * scale


def _chip_candidates(logits, chips=CHIPS, k=K_PER_CHIP):
    """Logits [..., V] -> (global ids long, fp32 values) [..., chips, k]: each chip's k best of its vocab part (value
    descending, id ascending), as Qwen38FlashNextModel._candidates_host returns them."""
    *lead, vocab = logits.shape
    part = vocab // chips
    parts = logits.reshape(*lead, chips, part)
    vals, idx = parts.topk(k, dim=-1, sorted=True)
    return idx + (torch.arange(chips) * part).reshape(chips, 1), vals.float()


class ToyOutputs:
    """VerifySampledOutputs of a verify step on the bigram table: row j of user (r, c) is table[tokens[r, c, j]]."""

    def __init__(self, table, tokens):
        self.full = table[torch.as_tensor(tokens, dtype=torch.long)]  # [rows, cols, n, V]
        self.reads = []

    def picks(self):
        self.reads.append("picks")
        return self.full.argmax(dim=-1)

    def candidates(self):
        self.reads.append("candidates")
        return _chip_candidates(self.full)

    def logits(self):
        self.reads.append("logits")
        return self.full


def _plain_probs(table, prev, params=PARAMS):
    """vLLM's distribution of the next token after prev (full vocabulary) -> probs [V]."""
    return top_k_top_p(table[prev] / params.temperature, params.top_k, params.top_p).softmax(dim=-1).double()


def _point_mass_drafts(draft_table, last, k):
    out = []
    for _ in range(k):
        last = int(draft_table[last].argmax())
        out.append(last)
    return out


def _spec_run(table, draft_table, start, n_tokens, k, sampler, slot=0, params=PARAMS):
    """Sampled speculative decoding of one user (slot) from token start until n_tokens are emitted -> tokens."""
    out, last = [], start
    req = {(0, 0): SlotRequest(slot, params)}
    while len(out) < n_tokens:
        drafts = _point_mass_drafts(draft_table, last, k)
        tokens = torch.tensor([[[last] + drafts]])
        takes = torch.ones_like(tokens, dtype=torch.bool)
        targets = sample_verify_targets(ToyOutputs(table, tokens), tokens, takes, req, sampler)
        a, emitted = accept(drafts, targets[0, 0].tolist())
        out += emitted
        last = emitted[-1]
    return out[:n_tokens]


def _plain_run(table, start, n_tokens, sampler, slot=0, params=PARAMS):
    """Plain sampled decode of one user from its candidates (sampling.sample_step's candidate path) -> tokens."""
    out, last = [], start
    for _ in range(n_tokens):
        ids, vals = _chip_candidates(table[last])
        merged_ids, merged_vals = merge_candidates(ids.reshape(-1), vals.reshape(-1))
        last = sampler.from_candidates(slot, params, merged_ids, merged_vals, vals)
        assert last is not None
        out.append(last)
    return out


def test_point_mass_accept_with_the_picks_is_greedy_accept():
    g = torch.Generator().manual_seed(1)
    for _ in range(500):
        d = int(torch.randint(0, 5, (), generator=g))
        picks = torch.randint(0, 6, (d + 1,), generator=g).tolist()
        drafts = torch.randint(0, 6, (d,), generator=g).tolist()
        n_match = int(torch.randint(0, d + 1, (), generator=g))
        drafts[:n_match] = picks[:n_match]
        assert point_mass_accept(drafts, picks.__getitem__) == accept(drafts, picks)


def test_point_mass_accept_draws_lazily():
    """One draw per emitted token: a rejection at draft j draws rows 0..j only."""
    drawn = []

    def draw(j):
        drawn.append(j)
        return [5, 6, 9, 1][j]

    assert point_mass_accept([5, 6, 7], draw) == (2, [5, 6, 9])
    assert drawn == [0, 1, 2]


def test_point_mass_residual():
    p = torch.tensor([0.5, 0.3, 0.2])
    torch.testing.assert_close(point_mass_residual(p, 0), torch.tensor([0.0, 0.6, 0.4], dtype=torch.float64))
    assert point_mass_residual(torch.tensor([0.0, 1.0]), 1) is None  # always accepted
    torch.testing.assert_close(point_mass_residual(p, 2), torch.tensor([0.625, 0.375, 0.0], dtype=torch.float64))


@pytest.mark.parametrize("draft_rank", [0, 1, 3])
def test_accept_rate_is_p_of_the_draft_and_rejections_follow_the_residual(draft_rank):
    """One verify row: P(accept d) = p(d) (two-sided binomial test) and the token emitted on a rejection is
    distributed as point_mass_residual(p, d) (chi-square)."""
    table = _table(5)
    prev = 3
    p = _plain_probs(table, prev)
    d = int(p.argsort(descending=True)[draft_rank])
    sampler = TokenSampler(VOCAB, seed=123)
    req = {(0, 0): SlotRequest(0, PARAMS)}
    accepted, rejected = 0, torch.zeros(VOCAB, dtype=torch.float64)
    for _ in range(TRIALS):
        tokens = torch.tensor([[[prev, d]]])
        targets = sample_verify_targets(
            ToyOutputs(table, tokens), tokens, torch.ones_like(tokens, dtype=torch.bool), req, sampler
        )
        a, emitted = accept([d], targets[0, 0].tolist())
        if a == 1:
            accepted += 1
        else:
            rejected[emitted[-1]] += 1
    lo, hi = binom.ppf(FALSE_ALARM / 2, TRIALS, float(p[d])), binom.ppf(1 - FALSE_ALARM / 2, TRIALS, float(p[d]))
    assert lo <= accepted <= hi, f"accepted {accepted} of {TRIALS}, p(d) = {float(p[d]):.4f}"
    residual = point_mass_residual(p, d)
    ok, stat = _chi_square(rejected, residual)
    assert ok, f"rejections vs residual: chi-square {stat:.1f}"


def _chi_square(counts, probs, min_expected=5.0):
    """counts vs probs (same index space): no count outside the support, and the chi-square statistic (cells with
    expected < min_expected pooled into one) below its 1 - FALSE_ALARM quantile -> (passes, statistic)."""
    counts, probs = counts.double().flatten(), probs.double().flatten()
    support = probs > 0
    if float(counts[~support].sum()) > 0:
        return False, float("inf")
    n = float(counts.sum())
    e, c = probs[support] * n, counts[support]
    small = e < min_expected
    e = torch.cat([e[~small], e[small].sum().reshape(1)]) if small.any() else e
    c = torch.cat([c[~small], c[small].sum().reshape(1)]) if small.any() else c
    stat = float(((c - e) ** 2 / e).sum())
    return stat < chi2.ppf(1 - FALSE_ALARM, len(e) - 1), stat


def _joint_plain(table, start, n_tokens):
    """The exact joint distribution of plain sampling's next n_tokens -> probs [V] * n_tokens (flattened)."""
    probs = torch.zeros((VOCAB,) * n_tokens, dtype=torch.float64)

    def walk(prefix, last, mass):
        if len(prefix) == n_tokens:
            probs[tuple(prefix)] += mass
            return
        p = _plain_probs(table, last)
        for t in torch.nonzero(p).flatten().tolist():
            walk(prefix + [t], t, mass * float(p[t]))

    walk([], start, 1.0)
    return probs


@pytest.mark.parametrize("k", [1, 3])
def test_sampled_speculative_tokens_follow_plain_sampling(k):
    """The joint distribution of the first 3 emitted tokens equals plain sampling's: drafts from a different (point
    mass) drafter are accepted and rejected, and every emitted token still follows the target."""
    table, draft_table, start, n = _table(7), _table(7) + _table(8, scale=0.8), 2, 3
    sampler = TokenSampler(VOCAB, seed=99)
    counts = torch.zeros((VOCAB,) * n, dtype=torch.float64)
    first_accepts = 0
    for _ in range(TRIALS):
        out = _spec_run(table, draft_table, start, n, k, sampler)
        counts[tuple(out)] += 1
        first_accepts += out[0] == _point_mass_drafts(draft_table, start, 1)[0]
    ok, stat = _chi_square(counts, _joint_plain(table, start, n))
    assert ok, f"k={k}: chi-square {stat:.1f}"
    assert 0 < first_accepts < TRIALS, "the drafts must be both accepted and rejected"


def test_the_joint_check_catches_accepting_every_draft():
    """Negative control: a verify that keeps every draft emits the drafter's tokens, which the check rejects."""
    table, draft_table, start, n = _table(7), _table(7) + _table(8, scale=0.8), 2, 3
    counts = torch.zeros((VOCAB,) * n, dtype=torch.float64)
    sampler = TokenSampler(VOCAB, seed=99)
    for _ in range(2000):
        drafts = _point_mass_drafts(draft_table, start, n - 1)
        last = _spec_run(table, draft_table, drafts[-1], 1, 1, sampler)  # a correct token after them
        counts[tuple(drafts + last)] += 1
    ok, _ = _chi_square(counts, _joint_plain(table, start, n))
    assert not ok


@pytest.mark.parametrize("k", [1, 2, 4])
def test_a_seeded_request_emits_plain_sampling_tokens(k):
    """One draw per emitted token from the request's generator, in order: with the same logits a seeded request emits
    exactly the tokens plain sampled decode emits."""
    table, draft_table = _table(11), _table(11) + _table(12, scale=1.0)
    params = UserParams(temperature=0.9, top_k=6, top_p=0.95, seed=4242)
    plain = _plain_run(table, 1, 40, TokenSampler(VOCAB), params=params)
    spec = _spec_run(table, draft_table, 1, 40, k, TokenSampler(VOCAB), params=params)
    assert spec == plain


def _step_outcome_probs(table, prev, drafts, params=PARAMS):
    """The exact distribution of one sampled verify step's outcome (a accepted drafts, emitted token x) after input
    prev with point-mass drafts: P = prod_{j<a} p_j(d_j) * p_a(x), with x != d_a when a < k (the rejection) ->
    probs [(k + 1) * V] at index a * V + x."""
    k, probs, mass, last = len(drafts), torch.zeros((len(drafts) + 1) * VOCAB, dtype=torch.float64), 1.0, prev
    for a in range(k + 1):
        p = _plain_probs(table, last, params)
        row = p.clone()
        if a < k:
            row[drafts[a]] = 0.0  # x == d_a is an accept, not an outcome of this a
        probs[a * VOCAB : (a + 1) * VOCAB] = mass * row
        if a < k:
            mass, last = mass * float(p[drafts[a]]), drafts[a]
    return probs


def test_batched_unseeded_draws_follow_the_rejection_rule():
    """The unseeded users' rows are drawn in one batch (_draw_unseeded): every user of a step, each step, has the
    exact outcome distribution of point-mass rejection sampling (chi-square over (a, x)), with drafts deep enough that
    every a occurs; only emitted rows are counted in the sampler's paths."""
    table, prev, k = _table(13), 6, 3
    drafts = _point_mass_drafts(table, prev, k)  # the target's own argmax chain: accepted often
    tokens = torch.tensor([prev] + drafts).expand(ROWS, COLS, k + 1).contiguous()
    takes = torch.ones_like(tokens, dtype=torch.bool)
    requests = {(r, c): SlotRequest(r * COLS + c, PARAMS) for r in range(ROWS) for c in range(COLS)}
    sampler = TokenSampler(VOCAB, seed=7)
    counts, emitted_rows = torch.zeros((k + 1) * VOCAB, dtype=torch.float64), 0
    for _ in range(TRIALS // (ROWS * COLS)):
        targets = sample_verify_targets(ToyOutputs(table, tokens), tokens, takes, requests, sampler)
        for r in range(ROWS):
            for c in range(COLS):
                a, out = accept(drafts, targets[r, c].tolist())
                counts[a * VOCAB + out[-1]] += 1
                emitted_rows += a + 1
    want = _step_outcome_probs(table, prev, drafts)
    assert all(float(counts[a * VOCAB : (a + 1) * VOCAB].sum()) > 0 for a in range(k + 1)), "every a must occur"
    ok, stat = _chi_square(counts, want)
    assert ok, f"chi-square {stat:.1f}"
    assert sampler.take_path_counts() == {PATH_CANDIDATES: emitted_rows}


def test_a_seeded_request_in_a_batch_with_unseeded_ones_emits_plain_sampling_tokens():
    """The batch draw takes the unseeded users only, from the shared generator: a seeded user sharing every step with
    unseeded users still emits plain sampled decode's tokens."""
    table, draft_table, k = _table(11), _table(11) + _table(12, scale=1.0), 3
    seeded = UserParams(temperature=0.9, top_k=6, top_p=0.95, seed=4242)
    plain = _plain_run(table, 1, 40, TokenSampler(VOCAB), params=seeded)
    requests = {(0, 0): SlotRequest(0, seeded), (0, 1): SlotRequest(1, PARAMS), (0, 2): SlotRequest(2, PARAMS)}
    sampler, out, lasts = TokenSampler(VOCAB, seed=1), [], [1, 2, 3]
    while len(out) < 40:
        rows = [[last] + _point_mass_drafts(draft_table, last, k) for last in lasts]
        tokens = torch.tensor([rows])
        targets = sample_verify_targets(
            ToyOutputs(table, tokens), tokens, torch.ones_like(tokens, dtype=torch.bool), requests, sampler
        )
        for c in range(3):
            a, emitted = accept(rows[c][1:], targets[0, c].tolist())
            lasts[c] = emitted[-1]
            if c == 0:
                out += emitted
    assert out[:40] == plain


def test_greedy_users_keep_the_picks():
    """A greedy user in a sampled step gets the greedy picks row unchanged (accept() as in the greedy step); the sampled
    user's rows hold its accepted drafts then its emitted token."""
    table = _table(3)
    tokens = torch.tensor([[[4, 9, 2], [7, 1, 1]]])  # user (0, 0) greedy with 2 drafts, user (0, 1) sampled with 0
    takes = torch.tensor([[[True, True, True], [True, False, False]]])
    requests = {(0, 0): SlotRequest(0, UserParams()), (0, 1): SlotRequest(1, PARAMS)}
    outputs = ToyOutputs(table, tokens)
    targets = sample_verify_targets(outputs, tokens, takes, requests, TokenSampler(VOCAB, seed=0))
    assert torch.equal(targets[0, 0], outputs.full[0, 0].argmax(dim=-1))
    assert int(targets[0, 1, 0]) == int(targets[0, 1, 2])  # no drafts: its token, repeated past it
    assert "logits" not in outputs.reads
    assert not VerifySampling({(0, 0): requests[(0, 0)]}, None).active
    assert VerifySampling(requests, None).active


def test_full_logits_paths_and_refusals(expect_error):
    table = _table(3)
    tokens = torch.tensor([[[4]]])
    takes = torch.ones_like(tokens, dtype=torch.bool)
    sampler = TokenSampler(VOCAB, seed=0)
    # top_k off at temperature > 0: the candidates cannot serve it -> the full logits, no candidate read.
    outputs = ToyOutputs(table, tokens)
    sample_verify_targets(outputs, tokens, takes, {(0, 0): SlotRequest(0, UserParams(temperature=1.0))}, sampler)
    assert outputs.reads == ["logits"] and sampler.take_path_counts() == {PATH_FULL_NEEDS_LOGITS: 1}
    # top-k from the candidates: no logits read.
    outputs = ToyOutputs(table, tokens)
    sample_verify_targets(outputs, tokens, takes, {(0, 0): SlotRequest(0, PARAMS)}, sampler)
    assert outputs.reads == ["candidates"] and sampler.take_path_counts() == {PATH_CANDIDATES: 1}
    # bf16 ties at a chip's cut: its smallest candidate equals the k-th -> may miss a kept logit -> the full logits.
    flat = torch.zeros(1, VOCAB)
    outputs = ToyOutputs(flat, tokens * 0)
    sample_verify_targets(outputs, tokens * 0, takes, {(0, 0): SlotRequest(0, PARAMS)}, sampler)
    assert outputs.reads == ["candidates", "logits"] and sampler.take_path_counts() == {PATH_FULL_TIES: 1}
    for refused in (UserParams(temperature=1.0, top_k=5, repetition_penalty=1.2), UserParams(1.0, 5, logprobs=True)):
        with expect_error(NotImplementedError, "penalties / logprobs"):
            sample_verify_targets(ToyOutputs(table, tokens), tokens, takes, {(0, 0): SlotRequest(0, refused)}, sampler)


# --- generate_speculative(sampling=...) with a stand-in model and verifier ----------------------------------------------


class BigramModel:
    """The generator's view of a slot model whose next-token logits are table[last token] (prefill: of the prompt's
    last token). Its verify steps are BigramVerifier's."""

    def __init__(self, table):
        self.rows, self.cols, self.vocab = ROWS, COLS, table.shape[0]
        self.table = table
        self.slots = SlotTable(ROWS, COLS)
        self.device_sampling, self.device_sampler, self.mtp = False, None, None
        self.sampled_steps = self.greedy_steps = 0

    def split_fits(self, n):
        return True

    def row_split_unsupported(self):
        return None

    def prefill_slots(self, prompts):
        self.slots.start(prompts)
        return {s: self.table[int(p[-1])].clone() for s, p in prompts.items()}

    def settle_gdn_slots(self):
        pass

    def context_room(self):
        """As Qwen38FlashNextModel.context_room: no context limit in these runs."""
        return torch.full((self.rows, self.cols), 1 << 20)


class BigramVerifier:
    """OnePassVerifier's interface on the bigram model: picks / sampled targets of every user's k + 1 rows."""

    def __init__(self, model, k):
        self.model, self.k = model, k

    def verify(self, tokens, active, sampling=None):
        outputs = ToyOutputs(self.model.table, tokens)
        if sampling is not None and sampling.active:
            self.model.sampled_steps += 1
            return sampling.targets(outputs, tokens, active)
        self.model.greedy_steps += 1
        return outputs.picks()

    def commit(self, kept):
        pass


@pytest.fixture
def bigram_generator(monkeypatch):
    monkeypatch.setattr(generator_module, "log_active_config", lambda model, traced, extra=None: None)
    monkeypatch.setattr(generator_module, "OnePassVerifier", BigramVerifier)
    model = BigramModel(_table(21, vocab=VOCAB, scale=1.0))
    return model, Qwen38FlashNextGenerator(model)


def _prompts():
    phrase = [3, 17, 5, 30, 8, 12]
    return [torch.tensor(phrase * 3 + phrase[:i]) for i in range(3)]  # repeats: prompt lookup finds drafts


def test_generator_seeded_sampled_users_emit_plain_sampling_tokens(bigram_generator):
    """generate_speculative(sampling=...) with seeded users and one greedy user: each sampled user's tokens are the
    plain sampled decode's (its first token drawn from the prefill logits, then one candidate draw per token), the
    greedy user's are the greedy chain."""
    model, gen = bigram_generator
    params = [UserParams(temperature=0.9, top_k=6, seed=10 + i) for i in range(2)] + [UserParams()]
    n = 30
    spec = gen.generate_speculative(_prompts(), n, k=3, stop_at_eos=False, sampling=params)
    slots = user_slots(3, ROWS, COLS)
    for i, prompt in enumerate(_prompts()):
        p, sampler = params[i], TokenSampler(VOCAB)
        if p.greedy:
            want, last = [], int(model.table[int(prompt[-1])].argmax())
            for _ in range(n):
                want.append(last)
                last = int(model.table[last].argmax())
        else:
            first = sampler.from_logits(slots[i], p, model.table[int(prompt[-1])])[0]
            want = [first] + _plain_run(model.table, first, n - 1, sampler, slot=slots[i], params=p)
        assert spec.tokens[i].tolist() == want, f"user {i}"
    assert model.sampled_steps == spec.decode_steps and model.greedy_steps == 0
    assert spec.decode_steps < n  # drafts were accepted


def test_generator_all_greedy_keeps_the_greedy_step(bigram_generator):
    model, gen = bigram_generator
    greedy = gen.generate_speculative(_prompts(), 20, k=2, stop_at_eos=False)
    model.greedy_steps = 0
    with_params = gen.generate_speculative(_prompts(), 20, k=2, stop_at_eos=False, sampling=UserParams())
    assert torch.equal(greedy.tokens, with_params.tokens)
    assert model.sampled_steps == 0 and model.greedy_steps == with_params.decode_steps


class _Cands:
    def __init__(self, ids, vals):
        self.c = (ids, vals)

    def candidates(self):
        return self.c


@pytest.mark.parametrize("ties", [False, True], ids=["fp32", "bf16_ties"])
def test_batched_rows_equal_the_per_row_sampler(ties):
    """_candidate_rows (one topk, no sorts) gives TokenSampler.from_candidates' distribution bit for bit: the same kept
    logits in merged order (so the same token for the same generator), and a row it covers is one the per-row path
    covers. Real shapes: 4 chips x 64 candidates of a 62,080-id part, many params; with bf16 values, many ties."""
    g = torch.Generator().manual_seed(17)
    rows, cols, n, chips, k, part = 2, 4, 4, 4, 64, 62080
    vals = (torch.randn(rows, cols, n, chips, k, generator=g) * 4).sort(dim=-1, descending=True).values
    if ties:
        vals = vals.bfloat16().float()
        vals[0, 0, 0] = 1.5  # every candidate tied: the per-row path is not covered either
    ids = torch.randint(0, part, (rows, cols, n, chips, k), generator=g) + (torch.arange(chips) * part)[:, None]
    params = {}
    for r in range(rows):
        for c in range(cols):
            params[(r, c)] = UserParams(
                temperature=[0.3, 0.7, 1.0, 1.6][c],
                top_k=[1, 5, 20, 32][(r + c) % 4],
                top_p=[1.0, 0.95, 0.8, 0.3][(2 * r + c) % 4],
            )
    requests = {chip: SlotRequest(i, p) for i, (chip, p) in enumerate(params.items())}
    prepared = _candidate_rows(_Cands(ids, vals), requests, TokenSampler(chips * part))
    narrower = 0
    for chip, p in params.items():
        merged_ids, kept, covered = prepared[chip]
        for j in range(n):
            chip_vals = vals[chip][j]
            m_ids, m_vals = merge_candidates(ids[chip][j].reshape(-1), chip_vals.reshape(-1))
            ref_covered = candidates_cover(chip_vals, m_vals[min(p.top_k, m_vals.numel()) - 1])
            assert ref_covered or not bool(covered[j]), f"{chip} row {j}: covered here, not per row"
            if not bool(covered[j]):
                narrower += ref_covered
                continue
            want = top_k_top_p(m_vals / p.temperature, p.top_k, p.top_p)
            assert torch.equal(kept[j], want), f"{chip} row {j}: kept logits differ"
            assert torch.equal(merged_ids[j], m_ids[: merged_ids.shape[-1]])
            for seed in range(5):
                a = draw(kept[j], torch.Generator().manual_seed(seed))
                b = draw(want, torch.Generator().manual_seed(seed))
                assert a == b and int(merged_ids[j][a]) == int(m_ids[b])
    assert narrower <= 2, f"{narrower} rows fell back to the full logits only because of the prefix"
    assert not (ties and bool(prepared[(0, 0)][2][0])), "an all-tied row must take the full logits"
