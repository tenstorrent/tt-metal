# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only (no device): the logprobs payload of an argmax_ids verify (tt/spec_logprobs.py,
vllm-tt-plugin supports_spec_device_logprobs).

* The candidates (each vocabulary shard's stable top-32, gathered in shard order) hold the global top-32 of every row
  under (value descending, id ascending), ties included, so the payload's top-20 is the vocabulary's.
* The log-sum-exp from per-shard float32 sums relative to the global maximum, as the device adds them.
* The payload of a column (logprob, rank and top-N of the token the verify answers there) equals what vLLM's sampler
  computes from the full logits (sampling_reference.vllm_logprobs), for the argmax and for any token of the top-32 (a device draw), the rank included
  when more tokens tie the token's value than one shard's candidates hold.
* PendingVerify reads the logprobs trace's outputs after the ids and draws and before the one-enqueue outputs.
"""

from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.qwen36.tests.sampling_reference import vllm_logprobs
from models.demos.blackhole.qwen36.tt.spec_engine import PendingVerify
from models.demos.blackhole.qwen36.tt.spec_logprobs import (
    TOP_LOGPROBS,
    gather_logprobs_from_candidates,
    lse_from_stats,
    spec_logprobs_payload,
    stable_order,
    stats_from_logits,
)
from models.demos.blackhole.qwen36.tt.spec_sample import SAMPLER_TOP_K


def _logits(g, R, V, scale=3.0, coarse=0.0, peaked=False):
    """bfloat16-valued logits [R, V]; ``coarse`` rounds them to a grid (many exact ties)."""
    x = torch.randn(R, V, generator=g) * scale
    if coarse:
        x = torch.round(x / coarse) * coarse
    if peaked:
        for r in range(R):
            idx = torch.randint(0, V, (5,), generator=g)
            x[r, idx] += torch.tensor([12.0, 10.0, 9.0, 8.0, 7.0])
    return x.to(torch.bfloat16).float()


def _device_outputs(x, shards):
    """What the logprobs trace writes for full logits [R, V]: the candidates (per shard the stable top-32 with global
    ids, in shard order), the float32 per-shard sums of exp(x - M) added over the shards, M the row maximum, and the
    per-shard counts of tokens at or above the floor (the 32nd largest candidate) added over the shards."""
    R, V = x.shape
    per = V // shards
    vals, ids, parts = [], [], []
    m = x.max(dim=1, keepdim=True).values
    for s in range(shards):
        sh = x[:, s * per : (s + 1) * per]
        o = torch.sort(sh, dim=1, descending=True, stable=True).indices[:, :SAMPLER_TOP_K]
        vals.append(sh.gather(1, o))
        ids.append(o + s * per)
        parts.append((sh - m).exp().sum(1))
    vals = torch.cat(vals, 1)
    floor = torch.topk(vals, SAMPLER_TOP_K, dim=1).values[:, -1:]
    counts = torch.stack([(x[:, s * per : (s + 1) * per] >= floor).sum(1) for s in range(shards)]).sum(0)
    sums = torch.stack(parts).to(torch.float32).sum(0)
    return vals.to(torch.bfloat16), torch.cat(ids, 1), sums, counts.to(torch.float32)


def _one_shard_tie(R, shards, per, ties=40, seed=0):
    """Logits [R, shards * per] whose largest ``ties`` values tie in one shard, more than its 32 candidates."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(R, shards * per, generator=g)
    for r in range(R):
        start = (r % shards) * per
        x[r, start : start + ties] = 8.0
    return x.to(torch.bfloat16).float()


@pytest.mark.parametrize("shards", [1, 2, 3, 8])
def test_the_candidates_hold_the_global_top_32_with_ties(shards):
    g = torch.Generator().manual_seed(100 + shards)
    for coarse in (0.0, 0.25, 1.0):
        x = _logits(g, 12, shards * 240, scale=2.0, coarse=coarse)
        vals, ids, _, _ = _device_outputs(x, shards)
        order = stable_order(vals.float(), ids)
        want = torch.sort(x, dim=1, descending=True, stable=True).indices[:, :SAMPLER_TOP_K]
        assert torch.equal(torch.gather(ids, 1, order)[:, :SAMPLER_TOP_K], want), (shards, coarse)


@pytest.mark.parametrize("peaked", [False, True])
def test_the_lse_of_float32_shard_sums_is_the_vocabulary_lse(peaked):
    """At the Qwen3.8 shape (8 shards of 31040), float32 sums relative to the global maximum give the float64
    log-sum-exp to 1e-5."""
    g = torch.Generator().manual_seed(7 + peaked)
    x = _logits(g, 4, 8 * 31040, scale=3.0, peaked=peaked)
    _, _, sums, _ = _device_outputs(x, 8)
    lse = lse_from_stats(x.max(dim=1).values, sums)
    assert (lse - torch.logsumexp(x.double(), dim=-1)).abs().max() <= 1e-5
    m, l_raw, _ = stats_from_logits(x, torch.ones(4))
    assert torch.allclose(lse_from_stats(m, l_raw), torch.logsumexp(x.double(), dim=-1))


@pytest.mark.parametrize("top", [0, 1, 5, TOP_LOGPROBS])
def test_the_payload_equals_vllms_logprobs_of_the_same_logits(top):
    """For the argmax and for tokens deeper in the top-32 (device draws), the payload's logprob is vLLM's raw logprob
    to 2e-5, its rank vLLM's rank, and its top-N ids and logprobs vLLM's, the lowest id first among equal values.
    ``coarse`` grids give many exact ties, and the one-shard tie puts 40 equal maxima in one shard of 32 candidates."""
    g = torch.Generator().manual_seed(300 + top)
    R, shards = 24, 4
    for coarse in (0.0, 0.5, 2.0, "one-shard tie"):
        if coarse == "one-shard tie":
            x = _one_shard_tie(R, shards, 400, seed=top)
        else:
            x = _logits(g, R, shards * 400, scale=2.5, coarse=coarse)
        vals, ids, sums, counts = _device_outputs(x, shards)
        order = torch.sort(x, dim=1, descending=True, stable=True).indices
        depth = torch.randint(0, SAMPLER_TOP_K, (R, 1), generator=g)
        depth[: R // 3] = 0  # argmax rows
        chosen = order.gather(1, depth).reshape(-1)
        lp, rank, top_lp, top_ids = spec_logprobs_payload(vals, ids, sums, counts, chosen, top=top)
        ref = vllm_logprobs(x, top, chosen)
        assert torch.allclose(lp, ref.logprobs[:, 0], atol=2e-5, rtol=0), float((lp - ref.logprobs[:, 0]).abs().max())
        assert torch.equal(rank, ref.selected_token_ranks.to(torch.int32)), coarse
        if top:
            assert torch.equal(top_ids.to(torch.int64), order[:, :top])
            assert torch.allclose(top_lp, ref.logprobs[:, 1:], atol=2e-5, rtol=0)


def test_the_one_shard_tie_of_the_review_has_rank_40():
    """Tokens 0..39 hold logit 8 and every other token 0, over 8 shards of the Qwen3.8 vocabulary: shard 0's 32
    candidates hold 32 of the 40 maxima, and the argmax's rank is the 40 of the whole vocabulary."""
    x = torch.zeros(1, 8 * 31040)
    x[0, :40] = 8.0
    vals, ids, sums, counts = _device_outputs(x, 8)
    _, rank, _, _ = spec_logprobs_payload(vals, ids, sums, counts, torch.tensor([0]))
    assert int(rank[0]) == 40 and int(counts[0]) == 40


def test_a_live_row_whose_token_is_no_candidate_raises(expect_error):
    g = torch.Generator().manual_seed(1)
    x = _logits(g, 2, 2 * 200)
    vals, ids, sums, counts = _device_outputs(x, 2)
    outside = torch.sort(x, dim=1, descending=True, stable=True).indices[:, -1]
    with expect_error(RuntimeError, r"verify rows \[1\]"):
        spec_logprobs_payload(vals, ids, sums, counts, outside, live=torch.tensor([False, True]))
    lp, rank, _, _ = spec_logprobs_payload(vals, ids, sums, counts, outside, live=torch.tensor([False, False]))
    assert int(rank[0]) == 2 * SAMPLER_TOP_K + 1  # a padding row: nothing reads it


def test_a_live_row_whose_count_misses_its_candidates_raises(expect_error):
    x = _one_shard_tie(2, 2, 200)
    vals, ids, sums, counts = _device_outputs(x, 2)
    argmax = torch.sort(x, dim=1, descending=True, stable=True).indices[:, 0]
    with expect_error(RuntimeError, r"verify rows \[1\] count \[31\]"):
        spec_logprobs_payload(vals, ids, sums, torch.tensor([40.0, 31.0]), argmax, live=torch.tensor([True, True]))


def test_the_rank_takes_the_count_only_at_the_floor(expect_error):
    """64 candidates: 31 above 5.0, then 33 of value 5.0 (the floor is the 32nd, 5.0). A token above the floor
    ranks among the candidates; a token at the floor takes the count, which also holds the non-candidates."""
    ids = torch.arange(64).reshape(1, 64)
    vals = torch.cat([torch.arange(40.0, 9.0, -1.0), torch.full((33,), 5.0)]).reshape(1, 64)
    tok, lp, rank, missing, short = gather_logprobs_from_candidates(
        ids, vals, torch.tensor([41.0]), torch.tensor([3]), 2, torch.tensor([100.0])
    )
    assert int(rank[0]) == 4 and not bool(missing[0]) and not bool(short[0])
    tok, lp, rank, missing, short = gather_logprobs_from_candidates(
        ids, vals, torch.tensor([41.0]), torch.tensor([50]), 2, torch.tensor([100.0])
    )
    assert int(rank[0]) == 100 and not bool(short[0])
    tok, lp, rank, missing, short = gather_logprobs_from_candidates(
        ids, vals, torch.tensor([41.0]), torch.tensor([999]), 0, torch.tensor([100.0])
    )
    assert bool(missing[0]) and int(rank[0]) == 65 and float(lp[0, 0]) == -36.0
    with expect_error(ValueError, "num_logprobs 65 outside"):
        gather_logprobs_from_candidates(ids, vals, torch.tensor([6.0]), torch.tensor([1]), 65, torch.tensor([64.0]))


def test_a_pending_verify_reads_the_payload_after_ids_and_draws():
    """Read order of a one-enqueue verify with logprobs: ids, the logprobs trace's (candidates, ids, sums, counts),
    then the drafter pack and the drafts. The payload describes the ids wait() returns, the unmasked ones."""
    B, K = 2, 3
    T = K + 1
    g = torch.Generator().manual_seed(3)
    x = _logits(g, B * T, 2 * 300)
    vals, ids, sums, counts = _device_outputs(x, 2)
    argmax = x.argmax(dim=1)
    lanes = torch.zeros(1, 1, 1, 32, dtype=torch.int64)
    lanes[0, 0, 0, : B * T] = argmax
    pack, drafts = torch.zeros(4, 8), [torch.full((1, 1, 1, 32), 9) for _ in range(K)]
    host = [
        lanes,
        vals.reshape(1, 1, B * T, -1),
        ids.reshape(1, 1, B * T, -1),
        sums.reshape(1, 1, -1, 1),
        counts.reshape(1, 1, -1, 1),
        pack,
        *drafts,
    ]
    reads = SimpleNamespace(event="event", result=lambda: host)
    plan = SimpleNamespace(rows=None, p0=[0, 0], declined=[False, False], keep=[False, False])
    step = PendingVerify(B, K, [1, 3], [True, True], None, 1, set(), plan=plan, reads=reads, logprobs=True)

    lp, rank, top_lp, top_ids = step.logprobs_result()

    assert step.result().tolist() == [
        [int(argmax[0]), int(argmax[1]), -1, -1],
        [int(argmax[4]), int(argmax[5]), int(argmax[6]), int(argmax[7])],
    ]
    assert lp.shape == rank.shape == (B, T) and top_ids.shape == top_lp.shape == (B, T, TOP_LOGPROBS)
    want = torch.log_softmax(x.double(), dim=-1).gather(1, argmax.reshape(-1, 1)).reshape(B, T)
    assert torch.allclose(lp.double(), want, atol=2e-5)
    want_rank = (x >= x.max(dim=1, keepdim=True).values).sum(dim=1).reshape(B, T)
    assert torch.equal(rank.to(torch.int64), want_rank)
    assert torch.equal(step.pack, pack.to(torch.int64)) and step.drafts.shape == (B, K)
    plain = PendingVerify(B, K, [1, 3], [True, True], None, 1, set(), reads=SimpleNamespace(result=lambda: [lanes]))
    assert plain.logprobs_result() is None


def test_only_the_rows_that_asked_must_answer_a_candidate(expect_error):
    """A verify replays the logprobs trace when any row asks (spec_num_logprobs >= 0). A row that did not ask can
    answer a token outside the candidates (its float32 penalized argmax over bfloat16 ties): its payload entries are
    unread, so it must not fail the verify (PendingVerify.logprob_rows). Without the row selection it does."""
    B, K = 2, 3
    T = K + 1
    g = torch.Generator().manual_seed(5)
    x = _logits(g, B * T, 2 * 300)
    vals, ids, sums, counts = _device_outputs(x, 2)
    order = torch.sort(x, dim=1, descending=True, stable=True).indices
    chosen = order[:, 0].clone()
    chosen[:T] = order[:T, -1]  # user 0 answers its smallest logit, no candidate
    lanes = torch.zeros(1, 1, 1, 32, dtype=torch.int64)
    lanes[0, 0, 0, : B * T] = chosen
    host = [lanes, vals.reshape(1, 1, B * T, -1), ids.reshape(1, 1, B * T, -1)]
    host += [sums.reshape(1, 1, -1, 1), counts.reshape(1, 1, -1, 1)]

    def step(rows):
        s = PendingVerify(B, K, [3, 3], [True, True], None, 1, set(), reads=SimpleNamespace(result=lambda: host))
        s.logprobs, s.logprob_rows = True, rows
        return s

    lp, rank, _, _ = step(torch.tensor([False, True])).logprobs_result()
    want = torch.log_softmax(x.double(), dim=-1).gather(1, chosen.reshape(-1, 1)).reshape(B, T)
    assert torch.allclose(lp[1].double(), want[1], atol=2e-5) and rank[1].tolist() == [1] * T
    with expect_error(RuntimeError, r"verify rows \[0, 1, 2, 3\]"):
        step(None).logprobs_result()


def test_a_logprobs_count_per_row_is_checked_before_the_verify(expect_error):
    """spec_num_logprobs is one count per row of the block; another shape raises before any device work."""
    from models.demos.blackhole.qwen36.tt.qwen36_vllm import Qwen36MTPContractForCausalLM

    model = object.__new__(Qwen36MTPContractForCausalLM)
    model._SPEC_K = 3
    B, T = 4, 4
    for asked in (torch.tensor([5], dtype=torch.int32), torch.tensor([5, -2], dtype=torch.int32)):
        with expect_error(ValueError, r"spec_num_logprobs must be \[4\]"):
            model.decode_forward(
                tokens=torch.zeros(B, T, dtype=torch.int32),
                start_pos=torch.zeros(B, T, dtype=torch.int32),
                page_table=torch.zeros(B, 1, dtype=torch.int32),
                mamba_state=SimpleNamespace(),
                spec_mode="argmax_ids",
                num_valid_drafts=torch.zeros(B, dtype=torch.int32),
                accepted_counts=torch.ones(B, dtype=torch.int32),
                spec_num_logprobs=asked,
            )
