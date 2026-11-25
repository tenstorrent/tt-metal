# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""tt/sampling.py on the host: sampling from per-chip candidates must give the distribution vLLM's sampler gives from
the full logits, and a decode step must read back only what its requests need."""

import pytest
import torch

from models.demos.qwen38_flash_next.tt.sampling import (
    CANDIDATES_PER_CHIP,
    MAX_CANDIDATE_TOP_K,
    PATH_CANDIDATES,
    PATH_FULL_NEEDS_LOGITS,
    PATH_FULL_TIES,
    PATH_GREEDY,
    SlotRequest,
    TokenSampler,
    UserParams,
    apply_penalties,
    candidates_cover,
    merge_candidates,
    params_per_slot,
    sample_step,
    top_k_top_p,
)

CHIPS = 4
VOCAB = CHIPS * 1024


def _chip_candidates(logits, k=CANDIDATES_PER_CHIP):
    """What the device returns for one user: each chip's top k of its quarter (stable), global ids and values."""
    part = logits.numel() // CHIPS
    ids, vals = [], []
    for c in range(CHIPS):
        x = logits[c * part : (c + 1) * part]
        order = torch.argsort(x, descending=True, stable=True)[:k]
        ids.append(order + c * part)
        vals.append(x[order])
    return torch.stack(ids), torch.stack(vals)  # [chips, k]


def _probs_full(logits, p):
    """vLLM's sampling distribution over the vocabulary."""
    return top_k_top_p(logits / p.temperature, p.top_k, p.top_p).softmax(-1)


def _probs_candidates(logits, p):
    ids, vals = _chip_candidates(logits)
    m_ids, m_vals = merge_candidates(ids.reshape(-1), vals.reshape(-1))
    probs = torch.zeros(logits.numel())
    probs[m_ids] = top_k_top_p(m_vals / p.temperature, p.top_k, p.top_p).softmax(-1)
    return probs


def test_merge_orders_like_argmax():
    g = torch.Generator().manual_seed(0)
    logits = torch.randn(VOCAB, generator=g)
    logits[[7, 3000, 5]] = logits.max() + 1  # a three-way tie at the top: lowest id first
    ids, vals = _chip_candidates(logits)
    m_ids, m_vals = merge_candidates(ids.reshape(-1), vals.reshape(-1))
    assert int(m_ids[0]) == int(logits.argmax()) == 5
    assert m_ids[:3].tolist() == [5, 7, 3000]
    assert torch.equal(m_ids[:MAX_CANDIDATE_TOP_K], torch.argsort(logits, descending=True, stable=True)[:32])


@pytest.mark.parametrize(
    "p",
    [
        UserParams(temperature=1.0, top_k=20, top_p=0.95),  # the model's generation_config
        UserParams(temperature=0.6, top_k=32, top_p=1.0),
        UserParams(temperature=1.3, top_k=5, top_p=0.5),
        UserParams(temperature=0.7, top_k=1, top_p=0.0),  # the plugin's top_k = 1 encoding
    ],
)
def test_candidates_give_the_full_distribution(p):
    g = torch.Generator().manual_seed(1)
    logits = torch.randn(VOCAB, generator=g) * 3
    assert torch.allclose(_probs_candidates(logits, p), _probs_full(logits, p), atol=1e-6)


def test_candidates_draws_follow_the_distribution():
    """The draw itself (exponential noise over the candidates) against the analytic distribution."""
    g = torch.Generator().manual_seed(2)
    logits = torch.randn(VOCAB, generator=g) * 2
    p = UserParams(temperature=1.0, top_k=8, top_p=0.9)
    ids, vals = _chip_candidates(logits)
    m_ids, m_vals = merge_candidates(ids.reshape(-1), vals.reshape(-1))
    sampler = TokenSampler(VOCAB, seed=0)
    n = 20000
    counts = torch.zeros(VOCAB)
    for _ in range(n):
        counts[sampler.from_candidates(0, p, m_ids, m_vals, vals)] += 1
    tv = 0.5 * (counts / n - _probs_full(logits, p)).abs().sum()
    assert tv < 0.02, f"total variation {tv:.4f}"


def test_bf16_ties_at_the_cut_force_the_full_logits():
    """Many logits within bf16 rounding of the k-th: a chip's bf16 top-k may have left one out."""
    logits = torch.zeros(VOCAB)
    logits[: CHIPS * 1024] = 5.0 + torch.arange(VOCAB) * 1e-6  # all within one bf16 step of each other
    ids, vals = _chip_candidates(logits)
    m_ids, m_vals = merge_candidates(ids.reshape(-1), vals.reshape(-1))
    assert not candidates_cover(vals, m_vals[19])
    assert TokenSampler(VOCAB, seed=0).from_candidates(0, UserParams(1.0, 20, 0.95), m_ids, m_vals, vals) is None
    g = torch.Generator().manual_seed(3)
    spread = torch.randn(VOCAB, generator=g) * 3
    ids, vals = _chip_candidates(spread)
    _, m_vals = merge_candidates(ids.reshape(-1), vals.reshape(-1))
    assert candidates_cover(vals, m_vals[19])


def test_penalties_follow_vllm():
    logits = torch.tensor([2.0, -2.0, 1.0, 0.5, 3.0])
    p = UserParams(presence_penalty=0.5, frequency_penalty=0.25, repetition_penalty=2.0)
    out = apply_penalties(logits.clone(), prompt_ids=[0, -1], output_ids=[1, 1, 2, -1], p=p)
    # 0: prompt only -> repetition 2 / 2; 1: output twice -> -2 * 2 - 0.25 * 2 - 0.5; 2: output once -> 1 / 2 - 0.75
    assert torch.allclose(out, torch.tensor([1.0, -4.0 - 0.5 - 0.5, 0.5 - 0.25 - 0.5, 0.5, 3.0]))


def test_seeded_requests_repeat_and_restart():
    g = torch.Generator().manual_seed(4)
    logits = torch.randn(VOCAB, generator=g)
    p = UserParams(temperature=1.0, top_k=0, top_p=1.0, seed=42)
    a, b = TokenSampler(VOCAB), TokenSampler(VOCAB)
    seq_a = [a.from_logits(3, p, logits)[0] for _ in range(8)]
    seq_b = [b.from_logits(5, p, logits)[0] for _ in range(8)]
    assert seq_a == seq_b  # the same seed, another slot and sampler: the same draws
    a.start(3)
    assert [a.from_logits(3, p, logits)[0] for _ in range(8)] == seq_a  # a new request in the slot restarts


def test_logprob_is_the_raw_log_softmax():
    logits = torch.tensor([1.0, 2.0, 3.0, 4.0])
    token, lp = TokenSampler(4, seed=0).from_logits(0, UserParams(temperature=0.0, logprobs=True), logits)
    assert token == 3 and lp == pytest.approx(float(logits.log_softmax(-1)[3]))


def test_needs_logits():
    s = TokenSampler(VOCAB)
    assert not s.needs_logits(UserParams(temperature=0.0))
    assert not s.needs_logits(UserParams(temperature=1.0, top_k=20, top_p=0.95))
    assert s.needs_logits(UserParams(temperature=1.0, top_k=VOCAB))  # the plugin's "top_k off"
    assert s.needs_logits(UserParams(temperature=1.0, top_k=MAX_CANDIDATE_TOP_K + 1))
    assert s.needs_logits(UserParams(temperature=0.0, repetition_penalty=1.1))
    assert s.needs_logits(UserParams(temperature=0.0, logprobs=True))


class _Outputs:
    """A decode step's outputs for 2 x 2 chips, counting what is read back."""

    def __init__(self, logits):
        self.full = logits  # [rows, cols, vocab]
        self.reads = []

    def greedy(self):
        self.reads.append("greedy")
        return self.full.argmax(-1)

    def candidates(self):
        self.reads.append("candidates")
        rows, cols, _ = self.full.shape
        ids = torch.zeros(rows, cols, CHIPS, CANDIDATES_PER_CHIP, dtype=torch.long)
        vals = torch.zeros(rows, cols, CHIPS, CANDIDATES_PER_CHIP)
        for r in range(rows):
            for c in range(cols):
                ids[r, c], vals[r, c] = _chip_candidates(self.full[r, c])
        return ids, vals

    def logits(self):
        self.reads.append("logits")
        return self.full


def test_step_reads_only_what_the_requests_need():
    g = torch.Generator().manual_seed(5)
    logits = torch.randn(2, 2, VOCAB, generator=g) * 3
    sampler = TokenSampler(VOCAB, seed=0)

    out = _Outputs(logits)
    tokens, lps = sample_step(
        out, {(0, 0): SlotRequest(0, UserParams()), (1, 1): SlotRequest(3, UserParams())}, sampler
    )
    assert out.reads == ["greedy"] and tokens == {
        (0, 0): int(logits[0, 0].argmax()),
        (1, 1): int(logits[1, 1].argmax()),
    }
    assert lps == {(0, 0): None, (1, 1): None}

    out = _Outputs(logits)
    top_k = UserParams(temperature=1.0, top_k=20, top_p=0.95)
    tokens, _ = sample_step(out, {(0, 1): SlotRequest(1, top_k), (1, 0): SlotRequest(2, UserParams())}, sampler)
    assert out.reads == ["candidates", "greedy"]
    kept = _probs_full(logits[0, 1], top_k) > 0
    assert kept[tokens[(0, 1)]]

    out = _Outputs(logits)
    plain = UserParams(temperature=0.8, top_k=VOCAB, logprobs=True)
    tokens, lps = sample_step(out, {(0, 0): SlotRequest(0, plain), (1, 1): SlotRequest(3, UserParams())}, sampler)
    assert out.reads == ["greedy", "logits"]
    assert lps[(0, 0)] == pytest.approx(float(logits[0, 0].log_softmax(-1)[tokens[(0, 0)]]))
    # The three steps' tokens by path (the wrapper logs these to show the fallback rate at serving).
    assert sampler.take_path_counts() == {"greedy": 4, "candidates": 1, "full_needs_logits": 1}
    assert not sampler.take_path_counts()


def test_step_paths_are_per_user():
    """sampler.step_paths: each user's path of the last step (not only the counts), including the bf16-tie fallback."""
    g = torch.Generator().manual_seed(6)
    logits = torch.randn(2, 2, VOCAB, generator=g) * 3
    logits[1, 1, :70] = float(logits[1, 1].max()) + 1  # more equal maxima than a chip keeps: ties at the top-k cut
    sampler = TokenSampler(VOCAB, seed=0)
    top_k = UserParams(temperature=1.0, top_k=20, top_p=0.95)
    requests = {
        (0, 0): SlotRequest(0, UserParams()),
        (0, 1): SlotRequest(1, top_k),
        (1, 0): SlotRequest(2, UserParams(temperature=0.8, top_k=VOCAB)),
        (1, 1): SlotRequest(3, top_k),
    }
    sample_step(_Outputs(logits), requests, sampler)
    assert sampler.step_paths == {
        (0, 0): PATH_GREEDY,
        (0, 1): PATH_CANDIDATES,
        (1, 0): PATH_FULL_NEEDS_LOGITS,
        (1, 1): PATH_FULL_TIES,
    }
    sample_step(_Outputs(logits), {(0, 1): requests[(0, 1)]}, sampler)
    assert sampler.step_paths == {(0, 1): PATH_CANDIDATES}, "the last step's users only"


def test_params_per_slot_reads_the_plugin_lists():
    class Params:  # vllm-tt-plugin's TTSamplingParams as decode_forward gets it (lists)
        temperature = [0.0, 1.0]
        top_k = [VOCAB, 20]
        top_p = [1.0, 0.95]
        presence_penalty = [0.0, 0.0]
        frequency_penalty = [0.0, 0.5]
        repetition_penalty = [1.0, 1.0]
        seed = [None, 7]
        num_logprobs = [-2, 0]
        enable_log_probs = [False, True]

    a, b = params_per_slot(Params, 2)
    assert a.greedy and a.seed is None and not a.logprobs
    assert (b.temperature, b.top_k, b.top_p, b.frequency_penalty, b.seed, b.logprobs) == (1.0, 20, 0.95, 0.5, 7, True)
