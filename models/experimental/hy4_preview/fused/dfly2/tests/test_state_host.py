# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host checks of the drafter's state between passes (fused/dfly2/state.py; the WP3 row of
hy4_specs/dfly2_device_spec.md, R1 to R3 of section 3.4):

* Validity (R3): a conversation drafts only if it ran in the immediately preceding decode pass, from the source row
  (its first row there) + (drafts accepted there); prefill passes and KV copies leave the state (R1); a decode pass
  replaces all of it; a dropped pass invalidates all of it; a layout change between two passes keeps the source the
  host computes from the pass before (the host-written pass of spec 3.6); the check of a layout's blocks.
  Against fused/model walk.py's own rule: the source the walk gives a device pass is first + accepted.
* The positions of a snapshot's stripe rows (the arithmetic of DecodeModel.read_selection) invert the stripe map.
* The keep's host control: r(h) (h H''^T) summed over the chips' operands equals reference/dfly2.py Folded's fusion
  half with the row's own scalar, and the fused first row of a block minus its table row.

    pytest models/experimental/hy4_preview/fused/dfly2/tests/test_state_host.py
"""

import pytest
import torch

from models.experimental.hy4_preview.fused.dfly2 import state as S
from models.experimental.hy4_preview.fused.dfly2 import weights as WT
from models.experimental.hy4_preview.fused.kv_store import frames as kv_frames
from models.experimental.hy4_preview.fused.model import walk as W
from models.experimental.hy4_preview.reference import dfly2 as D


# ---------------------------------------------------------------------------------------------- validity
def test_validity_device_passes():
    v = S.Validity()
    assert v.src("a") == S.NONE and v.width("a", 6) == 1  # nothing before the first decode pass
    # pass 1: a on rows 0..5 (5 drafts, 3 accepted), b on row 6 alone, c on row 7 alone
    v.decode_pass([("a", 0, 6, 3), ("b", 6, 1, 0), ("c", 7, 1, 0)])
    assert (v.src("a"), v.src("b"), v.src("c")) == (3, 6, 7)
    assert v.width("a", 6) == 6 and v.width("b", 2) == 2 and v.width("z", 4) == 1
    # pass 2, the same layout: the sources follow the new acceptance
    v.decode_pass([("a", 0, 6, 5), ("b", 6, 1, 0), ("c", 7, 1, 0)])
    assert (v.src("a"), v.src("b"), v.src("c")) == (5, 6, 7)


def test_validity_survives_prefill_and_copies():
    """R1: a prefill pass or a KV copy between two decode passes costs no conversation its drafts."""
    v = S.Validity()
    v.decode_pass([("a", 0, 4, 2), ("b", 4, 4, 0)])
    for _ in range(3):
        v.other_pass()
    assert (v.src("a"), v.src("b")) == (2, 4)


def test_validity_skipped_pass_and_dropped_pass():
    v = S.Validity()
    v.decode_pass([("a", 0, 4, 1), ("b", 4, 4, 3)])
    # b does not run in the next decode pass: its rows' state is rewritten by a's and d's rows
    v.decode_pass([("a", 0, 4, 0), ("d", 4, 1, 0)])
    assert v.src("b") == S.NONE and v.width("b", 4) == 1 and v.src("a") == 0 and v.src("d") == 4
    # a pass the host did not use (a walk mismatch's fallback) rewrote every row: nobody drafts from it
    v.dropped_pass()
    assert v.src("a") == S.NONE and v.src("d") == S.NONE


def test_validity_layout_change_and_forced():
    """A new layout (host-written pass): each block's source is the row of the pass BEFORE, whatever rows the
    block takes now. A prompt-forced block leaves the state of its last row (every token was the host's)."""
    v = S.Validity()
    v.decode_pass([("a", 0, 2, 1), ("b", 2, 2, 0), ("p", 4, 4, 3)])  # p: a prompt's last 4 tokens, forced
    layout = [("b", 0, 4), ("a", 4, 3), ("p", 7, 1)]  # the new layout's rows
    srcs = {conv: v.src(conv) for conv, _, _ in layout}
    assert srcs == {"a": 1, "b": 2, "p": 7}
    v.check([(conv, srcs[conv], rows) for conv, _, rows in layout])
    with pytest.raises(AssertionError):  # allow-pytest.raises: a host assertion, no device
        v.check([("a", 0, 3)])  # a source that is not the last pass's
    with pytest.raises(AssertionError):  # allow-pytest.raises: a host assertion, no device
        v.check([("new", S.NONE, 2)])  # a block without state wider than one row
    v.check([("new", None, 1)])


def test_validity_refuses_bad_passes():
    v = S.Validity()
    with pytest.raises(AssertionError):  # allow-pytest.raises: a host assertion, no device
        v.decode_pass([("a", 0, 4, 1), ("a", 4, 1, 0)])
    with pytest.raises(AssertionError):  # allow-pytest.raises: a host assertion, no device
        v.decode_pass([("a", 0, 4, 1), ("b", 3, 2, 0)])
    with pytest.raises(AssertionError):  # allow-pytest.raises: a host assertion, no device
        v.decode_pass([("a", 6, 4, 0)])
    with pytest.raises(AssertionError):  # allow-pytest.raises: a host assertion, no device
        v.decode_pass([("a", 0, 2, 2)])


def test_validity_is_the_walks_rule():
    """In a device pass the walk writes src = first + a (fused/model walk.py dfly_walk): the same row Validity
    gives the host from the pass before's results, for every acceptance count."""
    rows = 6
    for accepted in range(rows):
        page = [0] * 32
        fed = [10 + k for k in range(rows)] + [0, 0]
        for r in range(8):
            page[r] = fed[r]
            page[8 + r] = 100 + r if r < rows else W.IDLE
            page[16 + r] = (0 | (r << 8) | (rows << 16)) if r < rows else 0
            page[24 + r] = 1 << 20
        # HEAD's ids: rows 0 .. accepted - 1 confirm the next row's fed token, then a mismatch
        ids = [fed[r + 1] if r < accepted else 999 for r in range(8)]
        _, _, kinds, src = W.dfly_walk(page, ids, [0] * 16, [W.NONE] * 16)
        v = S.Validity()
        v.decode_pass([("a", 0, rows, accepted), ("b", 6, 1, 0), ("c", 7, 1, 0)])
        assert all(src[r] == v.src("a") for r in range(rows) if kinds[r] != W.KIND_IDLE), (accepted, src)


# ---------------------------------------------------------------------------------------------- snapshots
def test_stripe_positions_invert_the_stripe_map():
    g = torch.Generator().manual_seed(1)
    positions = torch.randint(0, 1 << 20, (4096,), generator=g)
    chip = (positions // kv_frames.STRIPE_BLOCK) % kv_frames.CHIPS
    row = positions // (kv_frames.STRIPE_BLOCK * kv_frames.CHIPS) * kv_frames.STRIPE_BLOCK
    row = row + positions % kv_frames.STRIPE_BLOCK
    for c in range(kv_frames.CHIPS):
        sel = chip == c
        assert torch.equal(S.stripe_positions(row[sel], c), positions[sel])


def test_snapshot_bytes(monkeypatch):
    """Spec 3.3: the draft state about 0.5 MB a chip, as state.py allocates it: Snapshots' five tables (the cut's
    selection table: [1 + 8, TOPK] uint32) and the keep's kept rows (the root site's rows_dram, BF16), each tensor
    made by ttnn.from_torch here recorded instead of put on a device."""
    from types import SimpleNamespace

    import ttnn
    from models.experimental.hy4_preview.fused.ihc_site.op import IhcSite

    made = []

    def from_torch(t, dtype=None, **kw):
        made.append(SimpleNamespace(shape=tuple(t.shape), dtype=dtype))
        return made[-1]

    monkeypatch.setattr(ttnn, "from_torch", from_torch)
    snaps = S.Snapshots(None)
    assert [tuple(t.shape) for t in snaps.tables] == [(1, 1, 1 + S.ROWS, S.TOPK)] * len(S.PAIRED)
    assert all(t.dtype == ttnn.uint32 for t in snaps.tables)
    kept = IhcSite.rows_dram(SimpleNamespace(C=6144, device=None), ttnn.bfloat16)
    ds = object.__new__(S.DraftState)
    ds.snapshots, ds.keep = snaps, SimpleNamespace(kept=kept)
    got = ds.nbytes()
    assert got == {"snapshots": 5 * 9 * S.TOPK * 4, "kept": 32 * (6144 // 4) * 2}, got
    per_chip = sum(got.values())
    assert per_chip == 466_944 and per_chip < 512 * 1024
    ds.keep = None
    assert ds.nbytes() == {"snapshots": 5 * 9 * S.TOPK * 4, "kept": 0}


# ---------------------------------------------------------------------------------------------- L1 of the keep
def test_board_mesh_leaves_the_keep_its_l1():
    """The board proofs (tests/test_state_board.py) build a whole pass with the keep: the mesh they open must leave the
    keep's KEEP_L1 a core beside the decode model's tensors and its programs' buffers. On the RING_EXTRA ring the
    model leaves MODEL_L1_LEFT (1,536 B, mock: 64 B short); each 64 B the ring is shorter leaves 64 B more."""
    from models.experimental.hy4_preview.fused.dfly2.tests import test_state_board as B
    from models.experimental.hy4_preview.fused.model.program import DEFAULT_WORKER_L1, RING_EXTRA

    assert S.KEEP_L1 == 1600
    ((params, shape),) = B.galaxy.args[1]
    worker = params["worker_l1_size"]
    left = S.MODEL_L1_LEFT + worker - (DEFAULT_WORKER_L1 - RING_EXTRA)
    assert left >= S.KEEP_L1, f"the board tests' mesh (worker_l1_size {worker}) leaves {left} B, the keep {S.KEEP_L1}"
    assert worker == S.worker_l1()


# ---------------------------------------------------------------------------------------------- the keep
def test_host_kept_is_the_fusion_half():
    from models.experimental.hy4_preview.reference.test_dfly2_host import VOCAB, small_model

    model = small_model()
    g = torch.Generator().manual_seed(4)
    embedding = torch.randn(VOCAB, model.cfg.hidden_size, generator=g)
    folded = D.Folded(model, embedding)
    hidden = torch.randn(8, model.cfg.hidden_size, generator=g) * torch.linspace(0.1, 10.0, 8)[:, None]
    chips = 4
    halves = [WT.half_operand(folded.H2, c, chips) for c in range(chips)]
    got = S.host_kept(hidden, halves, model.cfg.norm_eps)
    want = D.row_scale(hidden, model.cfg.norm_eps)[:, None] * folded.fusion_hidden(hidden)
    assert torch.allclose(got, want, rtol=1e-5, atol=1e-5)
    bonus = 7
    x = folded.block_input(bonus, hidden[2], 3)
    assert torch.allclose(x[0] - folded.fusion_rows([bonus])[0], got[2], rtol=1e-4, atol=1e-4)
