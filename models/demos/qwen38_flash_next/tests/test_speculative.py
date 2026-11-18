# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only tests of tt/speculative.py (prompt-lookup drafts, greedy verification, batch bookkeeping) and
perf/spec_acceptance.py. No device."""

import json

import pytest
import torch

from models.demos.qwen38_flash_next.perf import spec_acceptance
from models.demos.qwen38_flash_next.tt.speculative import PromptLookupDrafter, SpeculativeBatch, accept, simulate


def _drafter(tokens, max_ngram=3, min_ngram=1):
    d = PromptLookupDrafter(max_ngram, min_ngram)
    d.extend(tokens)
    return d


def test_draft_copies_the_continuation_of_the_most_recent_match():
    # "1 2" occurs twice before the end; the later occurrence (followed by 7 8) wins.
    d = _drafter([1, 2, 5, 6, 1, 2, 7, 8, 9, 1, 2])
    assert d.draft(2) == [7, 8]
    assert d.draft(5) == [7, 8, 9, 1, 2]


def test_draft_prefers_the_longest_matching_ngram():
    # The last 3 tokens (4 1 2) occur once, followed by 30; the last 1-gram (2) occurs later, followed by 20.
    d = _drafter([4, 1, 2, 30, 9, 2, 20, 4, 1, 2])
    assert d.draft(1) == [30]


def test_no_match_no_draft():
    assert _drafter([1, 2, 3, 4]).draft(3) == []
    assert PromptLookupDrafter().draft(2) == []


def test_draft_never_matches_the_context_end_itself():
    # The final n-gram enters the index only when a token follows it, so the draft comes from an earlier occurrence.
    d = _drafter([5, 6, 5, 6])
    assert d.draft(2) == [5, 6]


@pytest.mark.parametrize("split", [0, 1, 5, 11])
def test_incremental_extend_equals_one_extend(split):
    tokens = [3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 9, 1, 4]
    whole = _drafter(tokens)
    parts = _drafter(tokens[:split])
    parts.extend(tokens[split:])
    assert parts.index == whole.index and parts.draft(4) == whole.draft(4)


@pytest.mark.parametrize(
    "drafts, target, a, emitted",
    [
        ([7, 8, 9], [7, 8, 9, 10], 3, [7, 8, 9, 10]),  # all accepted, plus the model's next token
        ([7, 8, 9], [5, 8, 9, 10], 0, [5]),  # first draft wrong: just the model's token (a plain step)
        ([7, 8, 9], [7, 8, 4, 10], 2, [7, 8, 4]),
        ([7], [7, 3, 3, 3], 1, [7, 3]),  # fewer drafts than k: the padding rows are never accepted
        ([], [6, 3, 3], 0, [6]),
    ],
)
def test_accept(drafts, target, a, emitted):
    assert accept(drafts, target) == (a, emitted)


@pytest.mark.parametrize("k", [1, 2, 4, 7])
@pytest.mark.parametrize("seed", range(4))
def test_speculative_output_equals_the_greedy_continuation(k, seed):
    """Exactness: whatever the drafts, the emitted tokens are the greedy continuation, in at most as many steps."""
    g = torch.Generator().manual_seed(seed)
    vocab = 6 if seed % 2 else 50  # small vocabularies repeat a lot: many partial accepts
    prompt = torch.randint(vocab, (40,), generator=g).tolist()
    out = torch.randint(vocab, (60,), generator=g).tolist()
    emitted, steps, accepted = simulate(prompt, out, k)
    assert emitted == out
    assert steps <= len(out) - 1 and steps == len(accepted)
    assert sum(a + 1 for a in accepted) >= len(out) - 1  # the last step may run past the end
    assert all(0 <= a <= k for a in accepted)


def test_repeated_text_is_drafted_from_the_prompt():
    paragraph = list(range(100, 130))
    _, steps, accepted = simulate(paragraph * 3, paragraph[:31], 4)
    assert sum(accepted) / (4 * steps) > 0.9  # copying the prompt: nearly every draft accepted


def test_batch_verify_inputs_and_advance():
    batch = SpeculativeBatch(n_users=3, k=2)
    batch.start([[1, 2, 3, 1, 2], [9, 9], [4, 5, 6]], first_tokens=[3, 8, 7])
    tokens = batch.verify_inputs()
    # user 0: context 1 2 3 1 2 3 -> "2 3" followed by 1 2; user 1: no 1-gram match of 8; user 2: none.
    assert tokens.tolist() == [[3, 1, 2], [8, 8, 8], [7, 7, 7]]
    target = torch.tensor([[1, 2, 5], [4, 0, 0], [6, 6, 6]])
    result = batch.advance(target, active=torch.tensor([True, True, False]))
    assert result.emitted == [[1, 2, 5], [4], []]
    assert result.kept.tolist() == [3, 1, 0] and result.accepted.tolist() == [2, 0, 0]
    assert batch.last.tolist() == [5, 4, 7]  # the inactive user keeps its last token
    assert batch.drafters[0].tokens[-3:] == [1, 2, 5] and batch.drafters[2].tokens == [4, 5, 6, 7]


def test_advance_checks_the_pick_shape(expect_error):
    batch = SpeculativeBatch(n_users=2, k=3)
    batch.start([[1], [2]], [1, 2])
    batch.verify_inputs()
    with expect_error(AssertionError, "for 2 users, k=3"):
        batch.advance(torch.zeros(2, 3, dtype=torch.long))


def test_acceptance_tool_on_json_and_golden(tmp_path):
    paragraph = list(range(200, 220))
    records = [{"prompt_ids": paragraph * 2, "output_ids": paragraph[:15]}, {"prompt_ids": [1, 2], "output_ids": [3]}]
    jsonl = tmp_path / "t.jsonl"
    jsonl.write_text("\n".join(json.dumps(r) for r in records))
    golden = tmp_path / "g.pt"
    torch.save(
        {"cases": {64: {"input_ids": torch.tensor([paragraph * 2]), "tokens": torch.tensor([paragraph[:15]])}}}, golden
    )
    result = spec_acceptance.measure(spec_acceptance.load_records([jsonl, golden]), ks=[1, 4])
    for r in result.values():
        assert r["tokens"] == 2 * 14  # the 1-token output is skipped; the prefill's token is not counted
        assert r["tokens_per_step"] > 1.5
    assert result[4]["tokens_per_step"] > result[1]["tokens_per_step"]
    out = tmp_path / "r.json"
    spec_acceptance.main([str(jsonl), "--k", "2", "--step-cost", "2=1.25", "--output", str(out)])
    saved = json.loads(out.read_text())["result"]["2"]
    assert saved["speedup"] == pytest.approx(saved["tokens_per_step"] / 1.25)


def test_bench_spec_arguments_and_report(capsys):
    from models.demos.qwen38_flash_next.perf import bench_spec

    a = bench_spec.parse(["--isl", "1024", "--osl", "128", "--k", "1", "4"])
    assert a.max_seq_len == 2048 and a.k == [1, 4]  # isl + osl + max k, rounded up to 1024
    result = {
        "plain": {"step_ms": 100.0, "ms_per_token": 110.0},
        "spec": {
            1: {
                "verify_step_ms": 125.0,
                "step_cost": 1.25,
                "tokens_per_step": 1.6,
                "ms_per_token": 80.0,
                "speedup": 1.375,
                "users_identical": 31,
                "users": 32,
            }
        },
    }
    bench_spec.report(result)
    out = capsys.readouterr().out
    assert "100.0 ms/step" in out and "1.25x" in out and "31/32" in out


class _FakeNgram:
    """forward_host of an n-gram table whose embedding of a token is a function of the token and its context."""

    ctx = 2

    def forward_host(self, ids, previous_context):
        seq = torch.cat([previous_context, ids], dim=1)
        emb = torch.stack(
            [seq[:, t : t + self.ctx + 1].float() @ torch.tensor([1.0, 10.0, 100.0]) for t in range(ids.shape[1])], 1
        )
        return emb[..., None].expand(*emb.shape, 3), seq[:, -self.ctx :].clone()


def test_verify_ngram_equals_sequential_lookups():
    """Qwen38FlashNextModel._verify_ngram (one lookup per user for all n inputs) gives the embeddings and contexts of n
    one-token lookups in order for the active users; inactive users keep their context."""
    from types import SimpleNamespace

    from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel

    rows, users, n = 2, 3, 4
    g = torch.Generator().manual_seed(3)

    def layer():
        states = [SimpleNamespace(token_context=torch.randint(0, 9, (rows, 2), generator=g)) for _ in range(users)]
        return SimpleNamespace(layer_idx=1, ngram=_FakeNgram(), ple_states=states)

    ple = layer()
    model = SimpleNamespace(_ple_layers=lambda: [ple])
    start = [s.token_context.clone() for s in ple.ple_states]
    tokens = torch.randint(0, 9, (rows, users, n), generator=g)
    active = torch.tensor([[True, False, True], [True, True, False]])
    values, contexts = Qwen38FlashNextModel._verify_ngram(model, tokens, active)
    assert values[1].shape == (rows, users, n, 3)
    for c in range(users):
        ctx = start[c].clone()
        for t in range(n):
            emb, after = _FakeNgram().forward_host(tokens[:, c, t : t + 1], ctx)
            on = active[:, c]  # an inactive user's embeddings are unused (the step holds its state)
            assert torch.equal(values[1][on, c, t].float(), emb[on, 0].to(torch.bfloat16).float())
            ctx = torch.where(active[:, c, None], after, ctx)
            if t < n - 1:
                assert torch.equal(contexts[t][(1, c)], ctx), f"context after input {t}, user {c}"
        assert torch.equal(ple.ple_states[c].token_context, ctx), f"final context, user {c}"


def test_bench_spec_mtp_options(expect_error):
    from models.demos.qwen38_flash_next.perf import bench_spec

    a = bench_spec.parse(["--drafter", "mtp", "--k", "1", "--eager"])
    assert a.drafter == "mtp" and a.eager
    with expect_error(AssertionError, "--drafter mtp"):
        bench_spec.parse(["--drafter", "mtp", "--k", "1", "2"])


def test_given_drafter():
    from models.demos.qwen38_flash_next.tt.speculative import GivenDrafter

    d = GivenDrafter()
    assert d.draft(1) == []
    d.next = [7]
    d.extend([1, 2])
    assert d.draft(1) == [7] and d.draft(3) == [7]
