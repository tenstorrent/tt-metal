# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only tests of tt/speculative.py (prompt-lookup drafts, greedy verification, batch bookkeeping) and
perf/spec_acceptance.py. No device."""

import json

import pytest
import torch

from models.demos.qwen38_flash_next.perf import spec_acceptance
from models.demos.qwen38_flash_next.tt.speculative import (
    GivenDrafter,
    PromptLookupDrafter,
    SpeculativeBatch,
    accept,
    simulate,
)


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
    calls = []
    real = ple.ngram.forward_host
    ple.ngram.forward_host = lambda ids, previous_context: calls.append(ids.shape) or real(ids, previous_context)
    values, contexts = Qwen38FlashNextModel._verify_ngram(model, tokens, active)
    assert calls == [(users * rows, n)], "one lookup per PLE layer for every user (the table gather costs per call)"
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
    assert bench_spec.parse(["--drafter", "mtp", "--k", "3"]).k == [3]  # chained drafts: any k
    with expect_error(AssertionError, "--drafter mtp: real weights"):
        bench_spec.parse(["--drafter", "mtp", "--k", "3", "--random-weights"])
    with expect_error(AssertionError, "width >= 2"):  # a step policy needs the chain after every width
        bench_spec.parse(["--drafter", "mtp", "--k", "1", "--policy", "cost"])
    a = bench_spec.parse(["--drafter", "mtp", "--k", "1", "2", "3", "--policy", "measured"])
    assert bench_spec.policy_widths(a) == [2, 3] and a.k == [1, 2, 3]  # fixed runs at every k, the policy at k >= 2


def test_given_drafter():
    from models.demos.qwen38_flash_next.tt.speculative import GivenDrafter

    d = GivenDrafter()
    assert d.draft(1) == []
    d.next = [7]
    d.extend([1, 2])
    assert d.draft(1) == [7] and d.draft(3) == [7]


# ------------------------------------------------------------------ S2: per-user verify inputs, one packed write
def test_draft_limits_and_input_activity():
    """Each user takes its last token and its own drafts only (no lockstep); a limit of 0 is a plain decode step."""
    batch = SpeculativeBatch(n_users=4, k=3)
    batch.start([[1, 2, 3, 4, 1, 2], [1, 2, 3, 4, 1, 2], [9, 9], [1, 2, 3, 4, 1, 2]], first_tokens=[3, 3, 8, 3])
    tokens = batch.verify_inputs(limits=torch.tensor([3, 1, 3, 0]))
    assert tokens.tolist() == [[3, 4, 1, 2], [3, 4, 3, 3], [8, 8, 8, 8], [3, 3, 3, 3]]
    assert batch.draft_counts.tolist() == [3, 1, 0, 0]
    takes = batch.input_activity(torch.tensor([True, True, True, False]))
    assert takes.tolist() == [
        [True, True, True, True],
        [True, True, False, False],
        [True, False, False, False],  # no drafts: input 0 only, a plain decode step
        [False, False, False, False],  # inactive
    ]


@pytest.mark.parametrize("a", [0, 1, 2, 3])
def test_per_user_accept_and_position_for_every_accept_count(a):
    """Rollback point and position per user for a = 0..k accepted drafts: kept = a + 1 inputs, the next step starts
    at p + a + 1; other users' counts are their own."""
    k = 3
    batch = SpeculativeBatch(n_users=2, k=k)
    batch.start([[1, 2, 3, 4, 1, 2], [5, 6, 7, 5, 6]], first_tokens=[3, 7])
    tokens = batch.verify_inputs()  # user 0 drafts 4 1 2; user 1: 5 6 7
    assert tokens[:, 1:].tolist() == [[4, 1, 2], [5, 6, 7]]
    target = torch.tensor([[4, 1, 2, 9], [5, 6, 7, 8]])
    target[0, a] = 0  # user 0's pick after input a disagrees with draft a + 1 (or is the bonus token for a = k)
    result = batch.advance(target)
    assert result.kept.tolist() == [a + 1, k + 1] and result.accepted.tolist() == [a, k]
    assert result.emitted[0] == tokens[0, 1 : a + 1].tolist() + [0]
    start = torch.tensor([100, 200])
    assert (start + result.kept).tolist() == [100 + a + 1, 200 + k + 1]  # the commit's positions (spec_verify)


def test_verify_set_layout_is_tile_aligned():
    from models.demos.qwen38_flash_next.tt.slots import PACK_ALIGN, verify_set_layout

    layout = verify_set_layout(3 * PACK_ALIGN, 2 * PACK_ALIGN, 3)
    assert layout == [(0, 96), (160, 256), (320, 416)]
    assert all(at % PACK_ALIGN == 0 for pair in layout for at in pair)


class _StubVerifyInputs:
    """VerifyInputs without a device: the host views and the written row."""

    def __init__(self, n):
        from types import SimpleNamespace

        self.sets = [SimpleNamespace() for _ in range(n)]
        self.written = []

    def __len__(self):
        return len(self.sets)

    def write(self, mesh, host, position_width, token_width, token_host=None, ngram_host=None, ngram_width=None):
        self.written.append((host, position_width, token_width) + (() if token_host is None else (token_host,)))
        if ngram_host is not None:
            self.ngram = (ngram_host, ngram_width)


def _stub_model(monkeypatch, rows=2, cols=4, start=(10, 20)):
    """A Qwen38FlashNextModel stand-in for verify_inputs / decode inputs on the host: real DecodePacks, simple fields
    (KV row = position, RoPE row, flags; ids), no n-gram layers and no device (packed_host_tensor returns the rows)."""
    from types import SimpleNamespace

    from models.demos.qwen38_flash_next.tt import model as model_module
    from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel
    from models.demos.qwen38_flash_next.tt.slots import DecodePack

    monkeypatch.setattr(model_module, "packed_host_tensor", lambda mesh, rows_int32: rows_int32)
    position_pack = DecodePack({"rows": 1, "rope_pos": 1, "flags": cols})
    token_pack = DecodePack({"ids": cols})
    m = SimpleNamespace(rows=rows, cols=cols, mesh=None, args=SimpleNamespace(max_seq_len=4096))
    m.slots = SimpleNamespace(
        position=torch.tensor(start)[:, None] + torch.arange(cols)[None, :],
        live=torch.ones(rows, cols, dtype=torch.bool),
    )
    m.decode_pack, m.token_pack = (lambda: position_pack), (lambda: token_pack)
    m.verify_token_pack = lambda: token_pack  # the ids are in the verify token row (Qwen38FlashNextModel)
    m.decode_fields = lambda positions, active: {
        "rows": torch.where(active, positions, -1)[..., None],
        "rope_pos": torch.where(active, positions, 0)[..., None],
        "flags": active.float()[:, None, :].expand(rows, cols, cols),
    }
    m.token_fields = lambda tokens, active, ngram=None, with_ids=None: {
        "ids": tokens[:, None, :].expand(rows, cols, cols)
    }
    m.decode_width = lambda active, positions: 0
    m.verify_device_positions = False  # the host position packs (the device-built ones: test_verify_inputs_states_...)
    m._check_tokens = lambda tokens, what: None
    m._verify_ngram = lambda tokens, active: ({}, [{} for _ in range(tokens.shape[-1] - 1)])
    for name in (
        "verify_input_activity",
        "verify_inputs",
        "_verify_position_rows",
        "verify_positions_ahead",
        "_take_positions_ahead",
        "verify_ngram_in_own_row",
        "verify_id_pack",
        "verify_ngram_layout",
        "_verify_row_mode",
        "uses_verify_chip_rows",
        "verify_chip_layout",
        "_verify_chip_rows",
    ):
        setattr(m, name, getattr(Qwen38FlashNextModel, name).__get__(m))
    m._ple_layers = lambda: []
    return m


def _plain_decode_row(m, tokens, active):
    """The two rows a plain decode step writes (decode_position_inputs, decode_token_inputs), side by side."""
    position = m.decode_pack().host(m.decode_fields(m.slots.position, active))
    token = m.token_pack().host(m.token_fields(tokens, active))
    return torch.cat([position, token], dim=-1)


def test_verify_inputs_of_k0_equal_the_plain_decode_inputs(monkeypatch):
    m = _stub_model(monkeypatch)
    tokens = torch.arange(8).reshape(2, 4, 1) + 100
    active = torch.tensor([[True, False, True, True], [True, True, False, True]])
    inputs = _StubVerifyInputs(1)
    m.verify_inputs(tokens, active, inputs)
    assert len(inputs.written) == 1, "one packed write per step"
    host, position_width, token_width = inputs.written[0]
    assert (position_width, token_width) == (m.decode_pack().width, m.token_pack().width)
    assert torch.equal(host, _plain_decode_row(m, tokens[..., 0], active))


def test_verify_inputs_pack_every_set_with_its_own_activity(monkeypatch):
    """k + 1 sets in one write; set t holds each user's input t at p + t when the user takes it, else the user is
    inactive in that set; a user without drafts gets exactly the plain decode inputs in set 0."""
    from models.demos.qwen38_flash_next.tt.slots import verify_set_layout

    m = _stub_model(monkeypatch)
    k = 2
    tokens = torch.arange(2 * 4 * (k + 1)).reshape(2, 4, k + 1) + 100
    drafts = torch.tensor([[2, 0, 1, 2], [0, 2, 2, 1]])
    takes = torch.arange(k + 1)[None, None, :] <= drafts[..., None]
    takes[0, 3] = False  # an inactive user
    inputs = _StubVerifyInputs(k + 1)
    m.verify_inputs(tokens, takes, inputs)
    assert len(inputs.written) == 1
    host, pw, tw = inputs.written[0]
    assert host.shape[-1] == (k + 1) * (pw + tw)
    for t, (position_at, token_at) in enumerate(verify_set_layout(pw, tw, k + 1)):
        view = inputs.sets[t]
        assert torch.equal(view.active, takes[..., t])
        assert torch.equal(view.positions, torch.where(takes[..., t], m.slots.position + t, m.slots.position))
        position = m.decode_pack().host(m.decode_fields(view.positions, takes[..., t]))
        token = m.token_pack().host(m.token_fields(tokens[..., t], takes[..., t]))
        assert torch.equal(host[..., position_at : position_at + pw], position), f"set {t} positions"
        assert torch.equal(host[..., token_at : token_at + tw], token), f"set {t} tokens"
    # set 0 of the batch equals one plain decode step of the active users
    assert torch.equal(host[..., : pw + tw], _plain_decode_row(m, tokens[..., 0], takes[..., 0]))


def test_verify_inputs_states_build_the_host_packs(monkeypatch):
    """With verify_device_positions the row holds each set's state row (tt/decode_pack_device.py state_rows, fp32 bits)
    instead of its position pack; the pack the device builds from it (emulated op for op) is the host's pack of that
    set, on the model's real decode pack and QSA indexer fields."""
    from models.demos.qwen38_flash_next.tests.test_decode_pack_device import _model as pack_model
    from models.demos.qwen38_flash_next.tt.decode_pack_device import STATE_WIDTH, PackLayout, emulate
    from models.demos.qwen38_flash_next.tt.slots import verify_set_layout

    m = _stub_model(monkeypatch)
    real = pack_model(rope_offset=4096)  # the model's decode_fields / decode_pack with a QSA indexer
    m.decode_pack, m.decode_fields = real.decode_pack, real.decode_fields
    m._check_rope_rows = lambda positions, takes: None
    m.verify_device_positions = True
    k = 3
    m.slots.position = torch.tensor([[2045, 2046, 2047, 2048], [4, 7, 100, 3000]])  # across block / dense edges
    tokens = torch.arange(2 * 4 * (k + 1)).reshape(2, 4, k + 1) + 100
    drafts = torch.tensor([[3, 0, 1, 2], [0, 3, 3, 1]])
    takes = torch.arange(k + 1)[None, None, :] <= drafts[..., None]
    takes[1, 0] = False  # an inactive user
    inputs = _StubVerifyInputs(k + 1)
    m.verify_inputs(tokens, takes, inputs)
    host, pw, tw = inputs.written[0]
    assert pw == STATE_WIDTH
    layout = PackLayout.of(real)
    for t, (position_at, token_at) in enumerate(verify_set_layout(pw, tw, k + 1)):
        state = host[..., position_at : position_at + pw][:, :, 0].float()  # the integers (state_row_ints)
        positions = torch.where(takes[..., t], m.slots.position + t, m.slots.position)
        want = real.decode_pack().host(real.decode_fields(positions, takes[..., t]))
        assert torch.equal(emulate(state, layout), want), f"set {t}: the device pack differs from the host's"
        token = m.token_pack().host(m.token_fields(tokens[..., t], takes[..., t]))
        assert torch.equal(host[..., token_at : token_at + tw], token), f"set {t} tokens"


def test_verify_row_tokens_split_holds_the_same_bits(monkeypatch):
    """verify_row_tokens: the position rows alone (set t at t * position width) and the token rows once per mesh row
    (row_host_tensor, set t at t * token width) carry exactly the combined row's bits."""
    from models.demos.qwen38_flash_next.tt import model as model_module
    from models.demos.qwen38_flash_next.tt.slots import verify_set_layout

    m = _stub_model(monkeypatch)
    monkeypatch.setattr(model_module, "row_host_tensor", lambda mesh, rows_int32: rows_int32)
    k = 2
    tokens = torch.arange(2 * 4 * (k + 1)).reshape(2, 4, k + 1) + 100
    takes = torch.arange(k + 1)[None, None, :] <= torch.tensor([[2, 0, 1, 2], [0, 2, 2, 1]])[..., None]
    combined, split = _StubVerifyInputs(k + 1), _StubVerifyInputs(k + 1)
    m.verify_inputs(tokens, takes, combined)
    m.verify_row_tokens = True
    m.verify_inputs(tokens, takes, split)
    host, pw, tw = combined.written[0]
    positions, pw2, tw2, token_rows = split.written[0]
    assert (pw2, tw2) == (pw, tw) and token_rows.shape[1] == 1, "one token row per mesh row"
    for t, (position_at, token_at) in enumerate(verify_set_layout(pw, tw, k + 1)):
        assert torch.equal(positions[..., t * pw : (t + 1) * pw], host[..., position_at : position_at + pw])
        row = token_rows[..., t * tw : (t + 1) * tw].expand(-1, 4, -1, -1)
        assert torch.equal(row, host[..., token_at : token_at + tw]), f"set {t} tokens"


def test_verify_ngram_in_its_own_bf16_row(monkeypatch):
    """verify_ngram_bf16 with row token rows: the token rows hold the ids only (verify_id_pack, the same bits as the
    ids of the full token rows) and every set's n-gram embeddings go as they are into one bf16 row per mesh row (set t
    at t * width, PLE layers in order, each the row's users user-major); without row token rows the switch does
    nothing (the per-chip rows keep the embeddings in the token row)."""
    from types import SimpleNamespace

    import ttnn
    from models.demos.qwen38_flash_next.tt import model as model_module

    m = _stub_model(monkeypatch)
    monkeypatch.setattr(model_module, "row_host_tensor", lambda mesh, rows, dtype=None: (rows, dtype))
    rows, cols, k, dims = 2, 4, 2, {5: 3, 9: 2}  # two PLE layers of embed dims 3 and 2
    m._ple_layers = lambda: [
        SimpleNamespace(layer_idx=i, ngram=SimpleNamespace(cfg=SimpleNamespace(embed_dim=e))) for i, e in dims.items()
    ]
    g = torch.Generator().manual_seed(0)
    looked_up = {i: torch.randn(rows, cols, k + 1, e, generator=g).to(torch.bfloat16) for i, e in dims.items()}
    m._verify_ngram = lambda tokens, active: (looked_up, [{} for _ in range(tokens.shape[-1] - 1)])
    tokens = torch.arange(rows * cols * (k + 1)).reshape(rows, cols, k + 1) + 100
    takes = torch.ones(rows, cols, k + 1, dtype=torch.bool)

    m.verify_row_tokens, m.verify_ngram_bf16 = True, True
    own = _StubVerifyInputs(k + 1)
    m.verify_inputs(tokens, takes, own)
    _, _, token_width, (token_rows, token_dtype) = own.written[0]
    (ngram_rows, ngram_dtype), ngram_width = own.ngram
    assert token_width == m.verify_id_pack().width and token_dtype is None  # the uint32 default
    assert ngram_dtype == ttnn.bfloat16 and ngram_rows.dtype == torch.bfloat16
    layout, width = m.verify_ngram_layout()
    assert ngram_width == width == cols * sum(dims.values()) and ngram_rows.shape == (rows, 1, 1, (k + 1) * width)
    for t in range(k + 1):
        ids = token_rows[..., t * token_width : (t + 1) * token_width]
        assert torch.equal(ids, m.verify_id_pack().host({"ids": tokens[..., t][:, None, :]})), f"set {t} ids"
        for i, (at, w) in layout.items():
            got = ngram_rows[..., t * width + at : t * width + at + w]
            assert torch.equal(got, looked_up[i][:, :, t].reshape(rows, 1, 1, -1)), f"set {t} layer {i}"

    m.verify_row_tokens = False  # per-chip rows: the switch alone changes nothing
    per_chip = _StubVerifyInputs(k + 1)
    m.verify_inputs(tokens, takes, per_chip)
    assert not hasattr(per_chip, "ngram") and per_chip.written[0][2] == m.verify_token_pack().width


@pytest.mark.parametrize("row_tokens", [False, True])
@pytest.mark.parametrize("device_positions", [False, True])
def test_positions_built_ahead_hold_the_same_bits(monkeypatch, row_tokens, device_positions):
    """verify_positions_ahead (under the MTP chain) then verify_inputs writes exactly the row(s) verify_inputs builds
    alone, the accept's state columns included; a prediction that does not hold (other activity, other limits, moved
    positions) is not used, and one prediction serves one step only."""
    from models.demos.qwen38_flash_next.tt import model as model_module

    m = _stub_model(monkeypatch)
    monkeypatch.setattr(model_module, "row_host_tensor", lambda mesh, rows_int32: rows_int32)
    m.verify_row_tokens, m.verify_device_positions, m.spec_accept_on_device = row_tokens, device_positions, True
    m._check_rope_rows = lambda positions, takes: None
    k = 3
    tokens = torch.arange(2 * 4 * (k + 1)).reshape(2, 4, k + 1) + 100
    takes = torch.arange(k + 1)[None, None, :] <= torch.tensor([[3, 0, 1, 2], [0, 3, 3, 1]])[..., None]
    takes[1, 0] = False  # an inactive user
    limits = torch.tensor([[5, 0, 1, 2], [9, 4, 3, 1]])

    def written(ahead=None):
        inputs = _StubVerifyInputs(k + 1)
        if ahead is not None:
            m.verify_positions_ahead(*ahead)
        m.verify_inputs(tokens, takes, inputs, limits=limits)
        return inputs.written[0], inputs.last_times["inputs_ahead_hit"]

    alone, hit = written()
    assert hit == 0.0
    ahead, hit = written((takes, limits))
    assert hit == 1.0 and len(ahead) == len(alone)
    for a, b in zip(ahead, alone):
        assert a == b if isinstance(a, int) else torch.equal(a, b)
    other = takes.clone()
    other[0, 0, 3] = False
    for prediction in ((other, limits), (takes, limits + 1), (takes, None)):
        got, hit = written(prediction)
        assert hit == 0.0 and torch.equal(got[0], alone[0])
    m.verify_positions_ahead(takes, limits)
    m.slots.position = m.slots.position + 1  # a commit after the prediction
    got, hit = written()
    assert hit == 0.0
    m.slots.position = m.slots.position - 1
    m.verify_positions_ahead(takes, limits)
    written()
    assert written()[1] == 0.0, "one prediction, one step"


class _ChipRowInputs:
    """slots.VerifyInputs with chip rows, its writes recorded on the host (each one a copy of the persistent buffer)."""

    def __new__(cls, n):
        from models.demos.qwen38_flash_next.tt.slots import VerifyInputs

        class Recording(VerifyInputs):
            def write_chip_rows(self, mesh):
                self.writes += 1
                self.written = getattr(self, "written", []) + [self.chip_host.buffer.clone()]

        return Recording(n)


def _chip_row_model(monkeypatch, k, embed_dim=64, seed=0):
    """_stub_model with the device-built position packs (real decode pack and QSA fields), the accept's state columns,
    one PLE layer of embed_dim and fixed bf16 n-gram embeddings per (user, input)."""
    from types import SimpleNamespace

    from models.demos.qwen38_flash_next.tests.test_decode_pack_device import _model as pack_model
    from models.demos.qwen38_flash_next.tt import model as model_module

    m = _stub_model(monkeypatch)
    monkeypatch.setattr(model_module, "row_host_tensor", lambda mesh, rows_int32: rows_int32)
    real = pack_model(rope_offset=4096)
    m.decode_pack, m.decode_fields = real.decode_pack, real.decode_fields
    m._check_rope_rows = lambda positions, takes: None
    m.verify_device_positions, m.spec_accept_on_device = True, True
    m.slots.position = torch.tensor([[2045, 2046, 2047, 2048], [4, 7, 100, 3000]])
    layer = SimpleNamespace(layer_idx=1, ngram=SimpleNamespace(cfg=SimpleNamespace(embed_dim=embed_dim), dtype=None))
    m._ple_layers = lambda: [layer]
    m.verify_token_pack = lambda: model_module.token_pack_of(m, with_ids=True)  # ids + the n-gram field
    g = torch.Generator().manual_seed(seed)
    looked_up = {1: torch.randn(2, 4, k + 1, embed_dim, generator=g).to(torch.bfloat16)}
    looked_up[1][0, 0, 0, :3] = torch.tensor([-0.0, float("inf"), 1e-40])  # sign, inf, a subnormal: bits, not values
    m._verify_ngram = lambda tokens, active: (looked_up, [{} for _ in range(tokens.shape[-1] - 1)])
    m.token_fields = model_module.Qwen38FlashNextModel.token_fields.__get__(m)
    m.device_token_feedback = True
    return m, looked_up


def _takes(k):
    takes = torch.arange(k + 1)[None, None, :] <= torch.tensor([[3, 0, 1, 2], [0, 3, 3, 1]])[..., None].clamp(max=k)
    takes[1, 0] = False  # an inactive user
    return takes


@pytest.mark.parametrize("k", [0, 1, 3])
def test_verify_chip_rows_unpack_to_the_row_token_bits(monkeypatch, k):
    """TEN-150: the one per-chip row (slots.VerifyChipRowLayout) read as the device reads it (slots.emulate_chip_rows:
    slices, the row's all_gather of each chip's own n-gram chunk) gives every set exactly the bits of the old layout
    (per-chip state rows + the row token rows with ids and the n-gram embeddings as fp32 bits): the state row, the ids
    field and every user's n-gram embeddings. One write per step."""
    from models.demos.qwen38_flash_next.tt.slots import emulate_chip_rows

    m, _ = _chip_row_model(monkeypatch, k)
    tokens = torch.arange(2 * 4 * (k + 1)).reshape(2, 4, k + 1) + 151000  # ids past 2^16
    takes, limits = _takes(k), torch.tensor([[5, 0, 1, 2], [9, 4, 3, 1]])

    m.verify_row_tokens, m.verify_chip_rows = True, False
    old = _StubVerifyInputs(k + 1)
    m.verify_inputs(tokens, takes, old, limits=limits)
    positions, pw, tw, token_rows = old.written[0]

    m.verify_chip_rows = True
    new = _ChipRowInputs(k + 1)
    m.verify_inputs(tokens, takes, new, limits=limits)
    assert new.writes == 1 and len(new.written) == 1, "one write per step"
    for t in range(k + 1):  # the host views are the old path's
        assert torch.equal(new.sets[t].active, takes[..., t]) and torch.equal(new.sets[t].tokens, tokens[..., t])
    layout = new.chip_layout
    sets = emulate_chip_rows(new.written[0], layout)
    pack = m.verify_token_pack()
    ids_at, ids_w = pack.fields["ids"]
    ng_at, ng_w = pack.fields["ngram.1"]
    for t, got in enumerate(sets):
        assert torch.equal(got["state"], positions[..., t * pw : (t + 1) * pw]), f"set {t} state row"
        row = token_rows[..., t * tw : (t + 1) * tw].expand(-1, 4, -1, -1)  # every chip of the row
        assert torch.equal(got["ids"][..., :ids_w], row[..., ids_at : ids_at + ids_w]), f"set {t} ids"
        assert not got["ids"][..., ids_w:].any(), f"set {t}: the ids' pad columns are zeros"
        want = row[:, :, 0, ng_at : ng_at + ng_w].reshape(2, 4, 4, -1)  # the old field reshaped (users, E)
        assert torch.equal(got["ngram"][1], want), f"set {t} n-gram bits"
    assert new.chip_layout.width * 4 < (pw + tw) * (k + 1) * 4, "fewer bytes per chip"


def test_verify_chip_rows_fill_in_place_and_need_the_device_positions(monkeypatch):
    """The persistent buffer is filled in place step after step (no new buffer, a step's values only: the next step's
    bits equal a fresh fill), and without the device-built position packs the switch falls back to the old rows."""
    from models.demos.qwen38_flash_next.tt.slots import emulate_chip_rows

    k = 2
    m, looked_up = _chip_row_model(monkeypatch, k)
    m.verify_chip_rows = True
    tokens = torch.arange(2 * 4 * (k + 1)).reshape(2, 4, k + 1) + 7
    inputs = _ChipRowInputs(k + 1)
    m.verify_inputs(tokens, _takes(k), inputs)
    buffer = inputs.chip_host.buffer
    looked_up[1].copy_(torch.randn(looked_up[1].shape).to(torch.bfloat16))
    m.verify_inputs(tokens + 1000, torch.ones(2, 4, k + 1, dtype=torch.bool), inputs)
    assert inputs.chip_host.buffer is buffer and inputs.writes == 2
    fresh = _ChipRowInputs(k + 1)
    m.verify_inputs(tokens + 1000, torch.ones(2, 4, k + 1, dtype=torch.bool), fresh)
    assert torch.equal(inputs.written[1], fresh.written[0])
    assert emulate_chip_rows(inputs.written[1], inputs.chip_layout)[0]["ngram"][1].shape == (2, 4, 4, 64)

    m.verify_device_positions = False  # the host position packs: the chip rows need the state rows
    old = _StubVerifyInputs(k + 1)
    m.verify_inputs(tokens, _takes(k), old)
    assert old.written and m._verify_row_mode() == "one"


def test_verify_chip_rows_with_positions_built_ahead(monkeypatch):
    """verify_positions_ahead's state rows land in the chip rows bit for bit as verify_inputs' own; a prediction made
    for another layout (row tokens) is not used."""
    k = 3
    m, _ = _chip_row_model(monkeypatch, k)
    m.verify_chip_rows = True
    tokens = torch.arange(2 * 4 * (k + 1)).reshape(2, 4, k + 1) + 100
    takes, limits = _takes(k), torch.tensor([[5, 0, 1, 2], [9, 4, 3, 1]])
    alone = _ChipRowInputs(k + 1)
    m.verify_inputs(tokens, takes, alone, limits=limits)
    assert alone.last_times["inputs_ahead_hit"] == 0.0
    ahead = _ChipRowInputs(k + 1)
    m.verify_positions_ahead(takes, limits)
    m.verify_inputs(tokens, takes, ahead, limits=limits)
    assert ahead.last_times["inputs_ahead_hit"] == 1.0
    assert torch.equal(ahead.written[0], alone.written[0])
    m.verify_chip_rows = False
    m.verify_positions_ahead(takes, limits)  # a row-token prediction
    m.verify_chip_rows = True
    other = _ChipRowInputs(k + 1)
    m.verify_inputs(tokens, takes, other, limits=limits)
    assert other.last_times["inputs_ahead_hit"] == 0.0 and torch.equal(other.written[0], alone.written[0])


class _Chips:
    """A mesh tensor on the host: every chip's tensor stacked on two leading dims [rows, cols, *chip shape]."""

    def __init__(self, t):
        self.t = t

    @property
    def shape(self):
        return tuple(self.t.shape[2:])

    def buffer_address(self):
        return id(self)


def _fake_chip_ttnn(monkeypatch):
    """The ttnn ops verify_ngram_rows / VerifySetRows / VerifyInputs._chip_sets run, on _Chips: slices, reshapes and
    layout changes per chip, the all_gather along the mesh row (cluster axis 1) on the last dim, bit casts."""
    import ttnn

    def slice_(x, start, end, **kwargs):
        index = (slice(None), slice(None)) + tuple(slice(a, b) for a, b in zip(start, end))
        return _Chips(x.t[index].clone())

    def reshape(x, shape, **kwargs):
        return _Chips(x.t.reshape(*x.t.shape[:2], *shape))

    def all_gather(x, dim, cluster_axis, memory_config=None):
        assert cluster_axis == 1 and dim in (2, 3), "along the mesh row, on the last dim or the rows"
        rows, cols = x.t.shape[:2]
        joined = torch.cat([x.t[:, c] for c in range(cols)], dim=dim - 4)  # [rows, *chip shape]: chips in order
        return _Chips(joined[:, None].expand(rows, cols, *joined.shape[1:]).clone())

    monkeypatch.setattr(ttnn, "slice", slice_)
    monkeypatch.setattr(ttnn, "reshape", reshape)
    monkeypatch.setattr(ttnn, "all_gather", all_gather)
    monkeypatch.setattr(ttnn, "to_layout", lambda x, layout, **kw: _Chips(x.t.clone()))
    monkeypatch.setattr(ttnn, "bitcast", lambda x, dtype: _Chips(x.t.view(torch.float32)))
    monkeypatch.setattr(ttnn, "typecast", lambda x, dtype: _Chips(x.t.to(torch.bfloat16)))


@pytest.mark.parametrize("row_words", [None, 32], ids=["rows fit a packet", "rows split in pieces"])
@pytest.mark.parametrize("k", [0, 3])
def test_verify_ngram_rows_gather_every_users_embeddings(monkeypatch, k, row_words):
    """TEN-150: the device ops of the chip rows' n-gram unpack (verify_ngram_rows: one slice, one row
    all_gather, one conversion for every set), run on a per-chip host stand-in, give every chip of a row the row's
    users' bf16 embeddings token-major ([1, 1, n * users, E], row t * users + u = user u's input t), bit for bit;
    set t's SlotPass.ngram (VerifySetRows) slices its users' rows on first use only, and _chip_sets slices the state /
    ids."""
    from types import SimpleNamespace

    import models.demos.qwen38_flash_next.tt.model as model_module
    from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel, VerifySetRows

    if row_words is not None:  # the gather's row limit below the 64-word embedding: 2 pieces per row, gathered on dim 2
        monkeypatch.setattr(model_module, "MAX_GATHER_ROW_WORDS", row_words)
    m, looked_up = _chip_row_model(monkeypatch, k)
    m.verify_chip_rows = True
    tokens = torch.arange(2 * 4 * (k + 1)).reshape(2, 4, k + 1) + 100
    inputs = _ChipRowInputs(k + 1)
    m.verify_inputs(tokens, _takes(k), inputs)
    _fake_chip_ttnn(monkeypatch)
    row = _Chips(inputs.written[0][:, :, None, None].clone())  # chip (r, c): [1, 1, 1, width]
    m.args = SimpleNamespace(tp_axis=1)
    owned = []
    stacked = Qwen38FlashNextModel.verify_ngram_rows(m, row, inputs.chip_layout, owned)
    want = looked_up[1].permute(0, 2, 1, 3).reshape(2, 1, (k + 1) * 4, 64)  # token-major rows per mesh row
    got = stacked[1].t[:, :, 0, 0]
    assert got.dtype == torch.bfloat16
    assert torch.equal(got.view(torch.int16), want.expand(2, 4, -1, -1).view(torch.int16)), "every chip, bit for bit"
    made = len(owned)
    one = VerifySetRows(stacked, k, 4, owned)
    assert len(owned) == made and len(one) == 1 and list(one) == [1], "no slice before use"
    rows_k = one[1].t[:, :, 0, 0]
    assert torch.equal(rows_k.view(torch.int16), looked_up[1][:, None, :, k].expand(2, 4, 4, 64).view(torch.int16))
    assert one[1] is one[1] and len(owned) == made + 1, "one slice, kept"

    inputs.tensor = row
    sets = inputs.device_sets(owned)
    for t, step in enumerate(sets):
        s0 = inputs.chip_layout.state_at(t)
        assert torch.equal(step.packed.t[:, :, 0, 0, 0], inputs.written[0][:, :, 0, s0 : s0 + 64])
        assert torch.equal(step.token_packed.t[:, :, 0, 0, 0, :4], tokens[..., t][:, None, :].expand(2, 4, 4).int())
        assert step.ids_in_token_pack and torch.equal(step.active, _takes(k)[..., t])


@pytest.mark.parametrize("borrows", [True, False])
def test_persistent_chip_rows_build_the_host_tensor_once_when_borrowed(monkeypatch, borrows):
    """PersistentChipRows: the host tensor is made once when ttnn borrows the buffer (a sentinel shows through it) and
    the buffer is left as it was by the check; otherwise it is made from the buffer at every step."""
    from models.demos.qwen38_flash_next.tt import slots as slots_module
    from models.demos.qwen38_flash_next.tt.slots import PersistentChipRows

    made = []

    def from_torch(t, **kwargs):
        assert t.dtype == torch.uint32 and t.shape == (8, 1, 1, 64) and kwargs["dtype"] == slots_module.ttnn.uint32
        made.append(t if borrows else t.clone())
        return made[-1]

    monkeypatch.setattr(slots_module.ttnn, "from_torch", from_torch)
    monkeypatch.setattr(slots_module.ttnn, "shard_tensor_to_mesh_mapper", lambda mesh, dim: ("shard", dim))
    monkeypatch.setattr(slots_module.ttnn, "concat_mesh_to_tensor_composer", lambda mesh, dim: ("concat", dim))
    monkeypatch.setattr(slots_module.ttnn, "to_torch", lambda t, mesh_composer: t.view(torch.int32))
    rows = PersistentChipRows(2, 4, 64)
    rows.buffer[1, 3, 0, 63] = 77
    first = rows.host_tensor(None)
    assert rows.borrowed is borrows and int(rows.buffer[1, 3, 0, 63]) == 77, "the check leaves the buffer as it was"
    for step in range(3):
        rows.buffer.fill_(step)
        host = rows.host_tensor(None)
        assert int(host.view(torch.int32)[0, 0, 0, 0]) == step, "the host tensor reads this step's values"
    assert rows.builds == (1 if borrows else 4) and (host is first) is borrows


def test_chip_row_layout_offsets_are_aligned():
    from models.demos.qwen38_flash_next.tt.slots import PACK_ALIGN, VerifyChipRowLayout

    layout = VerifyChipRowLayout(4, 4, 64, ((1, 2560),))
    assert layout.ids_width == PACK_ALIGN and layout.ngram_start == 4 * (64 + 32)
    assert [layout.ngram_at(0, t) for t in range(4)] == [384 + t * 2560 for t in range(4)]
    assert layout.width == 384 + 4 * 2560  # 41.5 KiB per chip at k = 3 (the row tokens: ~161 KiB)
    assert all(x % PACK_ALIGN == 0 for x in (layout.ids_at(3), layout.ngram_start, layout.width))
    assert VerifyChipRowLayout(2, 4, 64, ()).width == 2 * 96  # no PLE layer: no n-gram chunks


@pytest.mark.parametrize("width", [1, 2, 3])
def test_ahead_activity_is_the_batchs_with_chain_drafts(width):
    """SlotVerifyTrace._build_ahead predicts the inputs each user's next step takes from (active, limits, width): equal
    to SpeculativeBatch.input_activity after verify_inputs with the MTP chain's drafts (width of them per user)."""
    from types import SimpleNamespace

    from models.demos.qwen38_flash_next.tt.spec_trace import SlotVerifyTrace

    users, k = 8, 3
    limits = torch.tensor([5, 0, 1, 2, 3, -1, 9, 2])
    active = torch.tensor([True, True, True, False, True, True, True, True])
    batch = SpeculativeBatch(users, k)
    batch.drafters = [GivenDrafter() for _ in range(users)]
    batch.start([[1, 2, 3]] * users, list(range(users)))
    for d in batch.drafters:
        d.next = list(range(50, 50 + width))
    batch.verify_inputs(limits=limits, width=width)
    want = batch.input_activity(active).reshape(2, 4, width + 1)
    seen = {}
    fake = SimpleNamespace(
        k=k,
        accept_on_device=True,
        model=SimpleNamespace(verify_positions_ahead=lambda takes, lim: seen.update(takes=takes, limits=lim)),
    )
    fake._ahead = (active.reshape(2, 4), limits.reshape(2, 4), width)
    SlotVerifyTrace._build_ahead(fake)
    assert torch.equal(seen["takes"], want) and torch.equal(seen["limits"], limits.reshape(2, 4))
    assert fake._ahead is None


def test_input_activity_must_be_a_prefix(monkeypatch, expect_error):
    m = _stub_model(monkeypatch)
    takes = torch.zeros(2, 4, 3, dtype=torch.bool)
    takes[0, 0, 1] = True  # input 1 without input 0
    with expect_error(AssertionError, "prefix"):
        m.verify_input_activity(takes, 3)
    broadcast = m.verify_input_activity(torch.ones(2, 4, dtype=torch.bool), 3)
    assert broadcast.shape == (2, 4, 3) and bool(broadcast.all())


def test_bench_spec_reports_the_mean_users_rate():
    """The bench's batch steps until its slowest user is done; the mean user's rate (per-user progress, as serving
    and M0's per-user TPOT see it) is the full step time over the mean user's tokens per step."""
    from types import SimpleNamespace

    from models.demos.qwen38_flash_next.perf.bench_spec import mean_user_rate

    gen = SimpleNamespace(last_spec_stats={"tokens_per_step_mean": 2.5})
    spec = SimpleNamespace(decode_s=2.0, decode_steps=10)  # 200 ms per step
    r = mean_user_rate(gen, spec, plain_ms_per_token=100.0)
    assert r["step_ms_full"] == pytest.approx(200.0)
    assert r["ms_per_token_mean_user"] == pytest.approx(80.0)
    assert r["speedup_mean_user"] == pytest.approx(1.25)


def test_gather_pieces_keep_every_row_below_a_fabric_packet():
    from models.demos.qwen38_flash_next.tt.model import MAX_GATHER_ROW_WORDS, gather_pieces

    assert gather_pieces(64) == 1 and gather_pieces(MAX_GATHER_ROW_WORDS) == 1
    assert gather_pieces(2560) == 2, "the real PLE width: 2 rows of 1280 words (5120 B) instead of 10240 B"
    for words in (2049, 2560, 4096, 6144):
        p = gather_pieces(words)
        assert words % p == 0 and words // p <= MAX_GATHER_ROW_WORDS and words // p * 4 < 8704
