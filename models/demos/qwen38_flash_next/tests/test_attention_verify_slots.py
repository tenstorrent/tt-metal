# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""The attention of a verify pass with the whole block over all k + 1 rows (P4, QWEN38_SPEC_GDN_SCAN with the QSA block
sum in prefix slots: Qwen38SlotAttention.forward_verify_slots) on the host, against the per-input path (k + 1 calls of
forward_decode_slots with the block sum snapshotted after each input and the snapshot of the kept inputs selected
after the pass, as commit_device does), on the torch stand-in of tests/slot_attention_standin.py: the real QSA block
sums, block stores, index rows (dense and sparse), norms, gate, prefix slots and row bookkeeping.

Multi-pass with random accepts, held users (no input), users with fewer drafts than k (padding inputs), positions
crossing QSA block boundaries, a plain decode step in between (after the settle), dense and sparse index rows: every
output row bitwise (torch.equal), and the caches / block sums after the passes.
"""

from types import SimpleNamespace

import pytest
import torch

from models.demos.qwen38_flash_next.tests import slot_attention_standin as st
from models.demos.qwen38_flash_next.tests.slot_attention_standin import COLS, DIM, MAX_SEQ, RATIO, Dist
from models.demos.qwen38_flash_next.tt.decoder_layer import Qwen38FlashNextDecoderLayer
from models.demos.qwen38_flash_next.tt.gdn_slots import own_selection_host
from models.demos.qwen38_flash_next.tt.ple_slots import slot_masks
from models.demos.qwen38_flash_next.tt.slot_attention import VERIFY_KV_HEADROOM, verify_attention_rows
from models.demos.qwen38_flash_next.tt.spec_verify import verify_recorded_states

DENSE_WIDTH = st.BUDGET // RATIO  # block_topk: every row dense, scores skipped
SPARSE_WIDTH = MAX_SEQ // RATIO  # every block scored: the rows of users past dense_rows are sparse


def _x_rows(n, seed):
    """[1, 1, n * COLS, DIM] token-major, replicated over the row."""
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(-4, 5, (1, 1, n * COLS, DIM), generator=g).float() / 4
    return Dist(x[None].expand(COLS, *x.shape).clone())


def _steps(indexer, start, takes, width):
    """The n input sets of a pass (Qwen38FlashNextModel.verify_inputs): input t at start + t where the user takes it."""
    return [
        st.decode_step(indexer, torch.where(takes[:, t], start + t, start), takes[:, t], width)
        for t in range(takes.shape[1])
    ]


def _token_rows(tt, x, t):
    return tt.slice(x, (0, 0, t * COLS, 0), (1, 1, (t + 1) * COLS, DIM))


def _per_input_pass(tt, att, x, steps, kept, took):
    """The per-input path and its commit: outputs [COLS, 1, 1, n * COLS, DIM]."""
    outs, sums = [], []
    for t, step in enumerate(steps):
        outs.append(
            att.forward_decode_slots(
                _token_rows(tt, x, t), step.cos, step.sin, step.rows, step.positions, step.active, qsa=step.qsa
            ).data
        )
        sums.append(att.indexer._acc.data.clone())
    for c in range(COLS):
        if took[c]:
            att.indexer._acc.data[c] = sums[int(kept[c]) - 1][c]
    return torch.cat(outs, dim=3)


def _rows_pass(att, x, steps, kept, took, selection, tt=None):
    """tt: the pass's slot masks made once (Qwen38FlashNextModel._verify_slot_masks) on rows.start_masks; None: the
    layer makes its own."""
    owned = []
    rows = verify_attention_rows(steps, owned, MAX_SEQ)
    if tt is not None:
        rows.start_masks = slot_masks(tt, selection.own_sel, selection.slots, tt.float32)
    out = att.forward_verify_slots(x, rows).data
    selection.own_sel.data[:] = own_selection_host(torch.where(took, kept - 1, 0)[None])[0]
    return out


def _pair(monkeypatch, k, seed):
    tt = st.TorchTT()
    st.patch_modules(monkeypatch, tt)
    ref, new = st.make_attention(seed), st.make_attention(seed)
    selection = SimpleNamespace(own_sel=Dist(torch.zeros(COLS, 1, 1, 1, 1)), slots=k + 1)
    new.indexer.enable_prefix_slots(selection, k)
    return tt, ref, new, selection


def _assert_same_state(ref, new, position):
    for a, b in zip(ref.kv_caches, new.kv_caches):  # rows a query can still read: below each user's position
        for c in range(COLS):
            p = int(position[c])
            assert torch.equal(a.k[c, :p], b.k[c, :p]) and torch.equal(a.v[c, :p], b.v[c, :p]), f"chip {c} KV rows"
    for c in range(COLS):
        done = int(position[c]) // RATIO
        assert torch.equal(ref.indexer._block_cache.data[c, 0, 0, :done], new.indexer._block_cache.data[c, 0, 0, :done])


@pytest.mark.parametrize("k", [1, 3, 4])
@pytest.mark.parametrize("regime", ["dense", "sparse"])
@pytest.mark.parametrize("shared_masks", [False, True])
def test_rows_equal_per_input_over_passes(k, regime, shared_masks, monkeypatch):
    """Passes with random drafts / accepts / held users, a plain decode step after the settle halfway: every output
    row, the readable KV and block rows and the block sum (after the final settle) bitwise; with the start select's
    slot masks made per layer or once per pass (shared_masks)."""
    tt, ref, new, selection = _pair(monkeypatch, k, seed=k)
    g = torch.Generator().manual_seed(100 + k)
    width = DENSE_WIDTH if regime == "dense" else SPARSE_WIDTH
    # Dense: every user stays below block_topk complete blocks; sparse: users run past dense_rows (43).
    position = torch.tensor([1, 6, 3, 2]) if regime == "dense" else torch.tensor([36, 41, 44, 38])
    limit = 4 * RATIO * 2 if regime == "dense" else MAX_SEQ - 2 * (k + 1)
    n = k + 1
    for step in range(6):
        if step == 3:  # a plain decode step: the prefix slots settle into the live sum first
            new.indexer.settle_slots()
            selection.own_sel.data.zero_()
            active = torch.ones(COLS, dtype=torch.bool)
            plain = st.decode_step(ref.indexer, position, active, width)
            x = _x_rows(1, seed=500 + step)
            want = ref.forward_decode_slots(
                x, plain.cos, plain.sin, plain.rows, plain.positions, plain.active, qsa=plain.qsa
            )
            got = new.forward_decode_slots(
                x, plain.cos, plain.sin, plain.rows, plain.positions, plain.active, qsa=plain.qsa
            )
            assert torch.equal(want.data, got.data), "plain decode after the settle"
            position = position + 1
            continue
        drafts = torch.randint(0, k + 1, (COLS,), generator=g)  # inputs 0 .. drafts[c]
        took = torch.rand(COLS, generator=g) > 0.2
        took[step % COLS] = False if step else took[step % COLS]  # a held user on most passes
        takes = (torch.arange(n)[None, :] <= drafts[:, None]) & took[:, None]
        kept = torch.minimum(torch.randint(1, n + 1, (COLS,), generator=g), drafts + 1)
        steps = _steps(ref.indexer, position, takes, width)
        x = _x_rows(n, seed=200 + step)
        want = _per_input_pass(tt, ref, x, steps, kept, took)
        got = _rows_pass(new, x, steps, kept, took, selection, tt if shared_masks else None)
        assert got.shape == want.shape == (COLS, 1, 1, n * COLS, DIM)
        assert torch.equal(got, want), f"pass {step}: rows differ"
        position = torch.where(took, position + kept, position)
        assert int(position.max()) < limit
        _assert_same_state(ref, new, position)
    new.indexer.settle_slots()
    assert torch.equal(ref.indexer._acc.data, new.indexer._acc.data), "block sums after the settle"


def test_shared_slot_masks_drop_the_layers_eqs(monkeypatch):
    """With the pass's slot masks on the rows inputs (made once for all attention layers), a layer's start select runs
    no eq: slots fewer ops per layer, the masks not freed (the next layer reads them)."""
    k = 3
    tt, ref, new, selection = _pair(monkeypatch, k, seed=2)
    position = torch.tensor([5, 9, 2, 13])
    steps = _steps(ref.indexer, position, torch.ones(COLS, k + 1, dtype=torch.bool), DENSE_WIDTH)
    x = _x_rows(k + 1, seed=3)
    counts = []
    for shared in (False, True):
        rows = verify_attention_rows(steps, [], MAX_SEQ)
        masks = slot_masks(tt, selection.own_sel, selection.slots, tt.float32) if shared else None
        rows.start_masks = masks
        tt.counts = {}
        new.forward_verify_slots(x, rows)
        counts.append(tt.counts.get("eq", 0))
        if shared:
            assert not any(getattr(m, "freed", False) for m in masks)
    assert counts[0] - counts[1] == k + 1, counts


def test_the_model_makes_the_pass_masks_once(monkeypatch):
    """Qwen38FlashNextModel._verify_slot_masks: one set of own_sel masks on the attention rows, one set of ple_sel masks
    on the VerifyPass (only with a PLE scan layer), all in owned (freed after the pass); nothing without the selection.
    """
    from models.demos.qwen38_flash_next.tt import model as model_module
    from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel

    calls = []
    fake = SimpleNamespace(float32="f32", eq=lambda x, v, dtype=None: calls.append((x, v, dtype)) or (x, v))
    monkeypatch.setattr(model_module, "ttnn", fake)
    selection = SimpleNamespace(own_sel="own", ple_sel="ple", slots=3)
    model = SimpleNamespace(
        gdn_selection=selection, layers=[SimpleNamespace(ple_scan_ready=True)], _gdn_mixers=lambda: []
    )
    vpass, owned = SimpleNamespace(attention_rows=SimpleNamespace(start_masks=None), ple_masks=None), []
    Qwen38FlashNextModel._verify_slot_masks(model, vpass, owned)
    assert vpass.attention_rows.start_masks == [("own", 0.0), ("own", 1.0), ("own", 2.0)]
    assert vpass.ple_masks == [("ple", 0.0), ("ple", 1.0), ("ple", 2.0)]
    assert owned == vpass.attention_rows.start_masks + vpass.ple_masks
    assert {dtype for _, _, dtype in calls} == {"f32"}
    model.layers = [SimpleNamespace(ple_scan_ready=False)]
    vpass, owned = SimpleNamespace(attention_rows=None, ple_masks=None), []
    Qwen38FlashNextModel._verify_slot_masks(model, vpass, owned)
    assert vpass.ple_masks is None and owned == []
    # With a GDN scan layer: its held-user masks over the pass's rows (gdn.verify_keep_rows) once, on the step's keep.
    fake.concat = lambda parts, dim: ("concat", parts[0], len(parts), dim)
    keep = SimpleNamespace(conv="conv", conv_hold="hold", gate="gate", verify_rows=None)
    model._gdn_mixers = lambda: [SimpleNamespace(scan_ready=False, K=9), SimpleNamespace(scan_ready=True, K=4)]
    vpass = SimpleNamespace(attention_rows=None, ple_masks=None, steps=[SimpleNamespace(keep=keep)], n_tokens=3)
    Qwen38FlashNextModel._verify_slot_masks(model, vpass, owned)
    rows = keep.verify_rows
    assert (rows.conv, rows.conv_hold, rows.gate) == (
        ("concat", "conv", 4, 0),
        ("concat", "hold", 4, 0),
        ("concat", "gate", 3, 0),
    )
    assert owned == [rows.conv, rows.conv_hold, rows.gate]
    model.gdn_selection, owned = None, []
    Qwen38FlashNextModel._verify_slot_masks(model, vpass, owned)
    assert owned == []


def test_blocks_closed_inside_a_pass(monkeypatch):
    """Positions 2 .. 6 of one pass close block 0 (at 3) and are seen by the later queries only; the sparse rows of a
    user past dense_rows pick from blocks the pass itself stored."""
    k = 4
    tt, ref, new, selection = _pair(monkeypatch, k, seed=11)
    position = torch.tensor([2, 45, 46, 47])
    takes = torch.ones(COLS, k + 1, dtype=torch.bool)
    kept = torch.full((COLS,), k + 1)
    took = torch.ones(COLS, dtype=torch.bool)
    steps = _steps(ref.indexer, position, takes, SPARSE_WIDTH)
    x = _x_rows(k + 1, seed=7)
    want = _per_input_pass(tt, ref, x, steps, kept, took)
    got = _rows_pass(new, x, steps, kept, took, selection)
    assert torch.equal(got, want)
    assert new.indexer._block_cache.data[0, 0, 0, 0].abs().sum() > 0, "block 0 closed at position 3"
    _assert_same_state(ref, new, position + k + 1)


def test_one_input_is_plain_decode(monkeypatch):
    """k = 0 (n = 1): the rows path equals forward_decode_slots, the sum lands in the live slot."""
    tt, ref, new, selection = _pair(monkeypatch, 1, seed=3)
    position = torch.tensor([3, 4, 7, 0])
    active = torch.tensor([True, True, False, True])
    step = st.decode_step(ref.indexer, position, active, DENSE_WIDTH)
    x = _x_rows(1, seed=9)
    want = ref.forward_decode_slots(x, step.cos, step.sin, step.rows, step.positions, step.active, qsa=step.qsa)
    got = new.forward_verify_slots(x, verify_attention_rows([step], [], MAX_SEQ))
    assert torch.equal(want.data, got.data)
    assert torch.equal(ref.indexer._acc.data, new.indexer._acc.data)


def test_a_user_at_its_last_positions_verifies_its_real_inputs(monkeypatch):
    """Its real inputs inside max_seq_len, the stale rows past it (the pass writes rows p .. p + 3 from input 0's
    position) inside the cache's headroom: accepted."""
    tt, ref, new, selection = _pair(monkeypatch, 3, seed=5)
    # (user 0's position, inputs it takes): its last token alone at the last position; a token and one draft
    for start, taken in ((MAX_SEQ - 1, 1), (MAX_SEQ - 2, 2)):
        position = torch.tensor([start, 0, 0, 0])
        takes = torch.zeros(COLS, 4, dtype=torch.bool)
        takes[0, :taken] = True
        takes[1:, 0] = True
        verify_attention_rows(_steps(ref.indexer, position, takes, DENSE_WIDTH), [], MAX_SEQ)


def test_a_real_input_past_the_context_refused(monkeypatch, expect_error):
    tt, ref, new, selection = _pair(monkeypatch, 3, seed=5)
    position = torch.tensor([MAX_SEQ - 2, 0, 0, 0])
    takes = torch.zeros(COLS, 4, dtype=torch.bool)
    takes[0, :3] = True  # input 2 at MAX_SEQ
    with expect_error(AssertionError, "past max_seq_len"):
        verify_attention_rows(_steps(ref.indexer, position, takes, DENSE_WIDTH), [], MAX_SEQ)


def test_rows_past_the_headroom_refused(monkeypatch, expect_error):
    tt, ref, new, selection = _pair(monkeypatch, 3, seed=5)
    n = VERIFY_KV_HEADROOM + 2  # more stale rows than the headroom holds (no verify pass has that many inputs)
    position = torch.tensor([MAX_SEQ - 1, 0, 0, 0])
    takes = torch.zeros(COLS, n, dtype=torch.bool)
    takes[0, 0] = True
    with expect_error(AssertionError, "outside the KV cache"):
        verify_attention_rows(_steps(ref.indexer, position, takes, DENSE_WIDTH), [], MAX_SEQ)


def _ops(monkeypatch, path, n):
    tt, ref, new, selection = _pair(monkeypatch, 4, seed=1)
    position = torch.tensor([5, 9, 2, 13])
    takes = torch.ones(COLS, n, dtype=torch.bool)
    steps = _steps(ref.indexer, position, takes, DENSE_WIDTH)
    x = _x_rows(n, seed=3)
    tt.ops = 0
    if path == "per_input":
        tt.counts = {}
        for t, step in enumerate(steps):
            ref.forward_decode_slots(
                _token_rows(tt, x, t), step.cos, step.sin, step.rows, step.positions, step.active, qsa=step.qsa
            )
        _ops.last_counts = dict(tt.counts)
        return tt.ops + 2 * n  # + VerifyPass.token_rows' slice is counted; + the snapshot clone and output concat
    owned = []
    rows = verify_attention_rows(steps, owned, MAX_SEQ)
    tt.ops, tt.counts = 0, {}  # the rows inputs: once per pass for all attention layers
    new.forward_verify_slots(x, rows)
    _ops.last_counts = dict(tt.counts)
    return tt.ops


def test_op_count_per_extra_input(monkeypatch):
    """The ops of the real code per attention layer (the stand-in methods' own ops, projections, head split / concat,
    RoPE and cache ops inside, count once each), dense regime: per extra input the per-input path repeats its whole
    chain, the rows path adds only the block sum's slice + multiply + add (the block store writes every row in one
    transpose + reshard + write, _store_block_rows)."""
    sizes = (2, 3, 5)  # from 2 inputs: n = 1 slices whole tensors, which the device returns as they are
    per_input = [_ops(monkeypatch, "per_input", n) for n in sizes]
    rows = [_ops(monkeypatch, "rows", n) for n in sizes]
    print(f"ops per attention layer at n = {sizes}: per input {per_input}, rows {rows}")
    per_input_delta, rows_delta = per_input[1] - per_input[0], rows[1] - rows[0]
    assert per_input[2] - per_input[0] == 3 * per_input_delta
    assert rows_delta == 3, rows
    # n = 5 = k + 1 fills every ahead slot: the slot write is one slice of the stacked sums straight into the slots (no
    # slice of the slots past the pass, no concat and copy).
    assert rows[2] - rows[0] == 3 * rows_delta - 2, rows
    assert per_input_delta > 5 * rows_delta, (per_input, rows)
    # No op of the rows path runs through ttnn's row-major fallbacks (a TILE slice at a row inside a tile, a concat or
    # an all_gather on a padded tile dim): the key rows and sums are on dim 0, the gather is row-major. Until
    # 2026-11-27 they were (74, 80, 91) ops at these n.
    assert rows == [65, 68, 72], rows
    assert not {"slice_rm_path", "concat_rm_path", "all_gather_composite"} & set(_ops.last_counts), _ops.last_counts


def test_plain_decode_gathers_row_major(monkeypatch):
    """A plain decode step's attention (forward_decode_slots, one row per chip) gathers its output row-major
    (_gather_row): ttnn's native all_gather, not the composite one of a tiled gather on a padded dim. 37 ops per
    layer (41 with the composite gather, until 2026-11-27)."""
    ops = _ops(monkeypatch, "per_input", 1) - 2  # the per-input path's own bookkeeping (+ 2 n) is not the decode's
    assert ops == 37, ops
    assert "all_gather_composite" not in _ops.last_counts, _ops.last_counts
    assert _ops.last_counts["all_gather"] == 1


@pytest.mark.parametrize("k", [1, 3, 4])
def test_block_store_one_write_per_pass(k, monkeypatch):
    """The block store of a pass is one paged_update_cache of its n rows (share_cache, one user per row), whichever
    inputs close a block (none, one, or two at n = 5 > compress_ratio), at the per-chip indices of verify_store_rows;
    a decode (n = 1) keeps its own write of one row. The rows and caches equal the per-input path's (bitwise)."""
    tt, ref, new, selection = _pair(monkeypatch, k, seed=20 + k)
    n = k + 1
    position = torch.tensor([3, 47, 8, 46])  # chip 0 closes block 0 at input 0; chip 1 at 47 (and 51 when n = 5)
    takes = torch.ones(COLS, n, dtype=torch.bool)
    takes[2] = False  # a held user: every row skips
    takes[3, 1:] = False  # one real input, closing nothing
    took = takes[:, 0]
    kept = torch.ones(COLS, dtype=torch.long)
    steps = _steps(ref.indexer, position, takes, SPARSE_WIDTH)
    owned = []
    rows = verify_attention_rows(steps, owned, MAX_SEQ)
    assert rows.store_rows.shape == (n,)
    want_rows = torch.stack([s.qsa.store_index.data.flatten() for s in steps], dim=1)  # [COLS, n]
    assert torch.equal(rows.store_rows.data, want_rows)
    assert int(want_rows[0, 0]) == 0 and int(want_rows[1, 0]) == 11 and bool((want_rows[2] == -1).all())
    x = _x_rows(n, seed=31)
    tt.cache_writes.clear()
    got = new.forward_verify_slots(x, rows).data
    assert tt.cache_writes == [(n, True)], tt.cache_writes
    tt.cache_writes.clear()
    want = _per_input_pass(tt, ref, x, steps, kept, took)
    assert tt.cache_writes == [(1, False)] * n
    assert torch.equal(got, want)
    assert torch.equal(ref.indexer._block_cache.data, new.indexer._block_cache.data)
    if n > RATIO:
        assert new.indexer._block_cache.data[1, 0, 0, 12].abs().sum() > 0, "the second block chip 1 closes (at 51)"


def test_one_input_has_no_store_rows(monkeypatch):
    tt, ref, new, selection = _pair(monkeypatch, 1, seed=2)
    step = st.decode_step(ref.indexer, torch.tensor([3, 4, 7, 0]), torch.ones(COLS, dtype=torch.bool), DENSE_WIDTH)
    owned = []
    assert verify_attention_rows([step], owned, MAX_SEQ).store_rows is None and owned == []


# --------------------------------------------- wiring
def _layer(scan_ready):
    layer = object.__new__(Qwen38FlashNextDecoderLayer)
    layer.is_linear = False
    layer.layer_idx = 3
    layer.attention_verify_rows = True
    calls = []
    indexer = SimpleNamespace(prefix_ready=scan_ready, _acc="acc")
    layer.attention = SimpleNamespace(
        indexer=indexer,
        forward_verify_slots=lambda x, rows: calls.append(("slots", x, rows)) or "out",
        forward_verify_rows=lambda x, steps, after: calls.append(("rows", x)) or "rows_out",
    )
    return layer, calls


def test_layer_dispatch_and_nothing_recorded():
    """With the block sum's prefix slots: forward_verify_slots on the pass's shared rows inputs, nothing recorded for
    the rollback; without them (the MTP head's layer, or before prepare): the P3 path."""
    layer, calls = _layer(scan_ready=True)
    slots = SimpleNamespace(attention_rows="rows", record=lambda t, s: calls.append(("record", t)))
    assert layer._attend_verify("x", slots) == "out"
    assert calls == [("slots", "x", "rows")]
    assert verify_recorded_states(layer) == []
    layer, calls = _layer(scan_ready=False)
    slots = SimpleNamespace(steps=[1, 2], attention_rows=None)
    assert layer._attend_verify("x", slots) == "rows_out" and calls == [("rows", "x")]
    assert [name for name, _, _ in verify_recorded_states(layer)] == ["layer 3 qsa block sum"]


def test_own_selection_values():
    sel = torch.tensor([[0, 2, 1], [3, 0, 1]])
    host = own_selection_host(sel)
    assert host.shape == (2, 3, 1, 1, 1, 1) and host.dtype == torch.float32
    assert torch.equal(host.flatten(), sel.float().flatten())


def test_mtp_layer_scan_layers():
    """The main model's P4 layers are its own attention layers with the switch; the MTP head's layer joins the block-sum
    layers (prefix slots, settled before its chain) when it has the switch too, and none without a head."""
    from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel

    a = SimpleNamespace(is_linear=False, attention_verify_rows=True)
    b = SimpleNamespace(is_linear=False, attention_verify_rows=False)
    g = SimpleNamespace(is_linear=True)
    head = SimpleNamespace(is_linear=False, attention_verify_rows=True)
    model = SimpleNamespace(layers=[g, a, b], mtp=SimpleNamespace(layer=head))
    for name in ("_attention_scan_layers", "_mtp_scan_layers"):
        setattr(model, name, getattr(Qwen38FlashNextModel, name).__get__(model))
    assert Qwen38FlashNextModel._attention_scan_layers(model) == [a]
    assert Qwen38FlashNextModel._mtp_scan_layers(model) == [head]
    assert Qwen38FlashNextModel._block_sum_scan_layers(model) == [a, head]
    head.attention_verify_rows = False
    assert Qwen38FlashNextModel._block_sum_scan_layers(model) == [a]
    model.mtp = None
    assert Qwen38FlashNextModel._mtp_scan_layers(model) == []


def test_the_head_settle_replays_its_trace_once_captured(monkeypatch):
    from models.demos.qwen38_flash_next.tt import model as model_module
    from models.demos.qwen38_flash_next.tt.model import Qwen38FlashNextModel

    log = []
    indexer = SimpleNamespace(settle_slots=lambda: log.append("eager"))
    head = SimpleNamespace(is_linear=False, attention_verify_rows=True, attention=SimpleNamespace(indexer=indexer))
    model = SimpleNamespace(mtp=SimpleNamespace(layer=head), mesh="mesh", _mtp_settle_trace=None)
    model._mtp_scan_layers = Qwen38FlashNextModel._mtp_scan_layers.__get__(model)
    monkeypatch.setattr(
        model_module.ttnn, "execute_trace", lambda mesh, tid, cq_id, blocking: log.append(("replay", tid))
    )
    Qwen38FlashNextModel.settle_mtp_block_sum(model)
    model._mtp_settle_trace = 7
    Qwen38FlashNextModel.settle_mtp_block_sum(model)
    assert log == ["eager", ("replay", 7)]
    head.attention_verify_rows = False  # no prefix slots: nothing to settle
    Qwen38FlashNextModel.settle_mtp_block_sum(model)
    assert log == ["eager", ("replay", 7)]
