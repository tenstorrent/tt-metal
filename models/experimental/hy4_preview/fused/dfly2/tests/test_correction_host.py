# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""WP7's host proofs (hy4_specs/dfly2_device_spec.md 1.6, 3.4 rows "Z" and "step", the WP7 row of section 6): the
correction's step in the device's form (fused/dfly2 control.py device_halves / device_step) against the reference
(reference/dfly2.py Hy4Dfly2.correct and Folded), the prev wiring (fused/model walk.py dfly_prev) over a pass's rows,
and the draft head's format. Host only: no device (run with the mock cluster variable set, as every test of this
work).

  test_exact_step_is_the_reference   device_step(exact=True) (no rounding, no norm) == Folded.step == correct() on
        random z and prev ids at small dims, c within fp32 rounding; the ids equal the reference's argmax
  test_norm_is_invisible_to_the_argmax   the step head's form (a norm of weight ones in front of the LM head) gives
        the head's argmax on c, in float64 on random rows with near ties made (the deviation of correction.py)
  test_device_form_against_fp32      the device's form (BFP8 halves, BF16 tables, BF16 A / B / m / D m, the head
        site's BF16 x, BF16 or BFP8 head) against the fp32 reference: c PCC >= 0.999 on every row; every differing
        id explained by the reference's top-1 / top-2 gap below twice the logit error (WP2's rule)
  test_steps_rows_final              S steps over all 8 rows of passes of several layouts with the prev wiring of
        form 5: row first + j holds its final draft from step j on, and the final drafts of every block are the
        reference's serial chain (d_0 = t_a, d_j = argmax head(c(z[first + j], prev = d_(j - 1))))
  test_board_loops                   test_correction_board.py's walk_loop (test_correction, test_fallback, test_e1)
        on the emulated device of model/tests/test_walk_dfly_host.py with the device's own drafts, k of a block's 6
        right (k = 0 .. 6): no mismatch with 200 blocks; with HY4_WALK_FAULT=last:1 one mismatch and one fallback; the
        committed tokens the text's; E1's replay (PassRecord.drafts) runs the same passes with host-written drafts
  test_head_values                   the BFP8 draft head's values: runs of 16 ids sharing an exponent, BF16 kept
        for "bf16", and the BFP8 error bound (2^-6 of the run's largest: the shift drops bits before the rounding)

Lines start with HY4_DF7.
"""

import pytest
import torch

from models.experimental.hy4_preview.fused.dfly2 import control as C
from models.experimental.hy4_preview.fused.dfly2.tests import test_weights_host as TW
from models.experimental.hy4_preview.fused.model import walk as W
from models.experimental.hy4_preview.reference import dfly2 as D

ROWS = 8


def folded_fp32():
    model = TW.small_model()
    emb = TW.tables()[0]
    return model, emb, D.Folded(model, emb)


def test_exact_step_is_the_reference():
    model, emb, fd = folded_fp32()
    g = torch.Generator().manual_seed(71)
    head = TW.tables(5)[1]
    worst, ids_equal = 0.0, 0
    for _ in range(20):
        z = torch.randn(ROWS, TW.HIDDEN, generator=g) * 2
        prev = torch.randint(0, TW.VOCAB, (ROWS,), generator=g)
        ref = model.correct(z, emb[prev])
        A, B = fd.halves(z)
        folded = fd.step(z, A, B, prev)
        tg, tu = fd.correction_rows(prev)
        dev = C.device_step(z, A, B, tg, tu, fd.D, head, exact=True)
        scale = ref.abs().max()
        worst = max(worst, float((dev["c"] - ref).abs().max() / scale), float((folded - ref).abs().max() / scale))
        ids_equal += dev["ids"] == [int(v) for v in (ref @ head.t()).argmax(-1)]
    assert worst < 1e-5 and ids_equal == 20, (worst, ids_equal)
    print(f"HY4_DF7 the device's step (exact) == Folded.step == correct(): max rel {worst:.2e}, ids equal 20 of 20")


def test_norm_is_invisible_to_the_argmax():
    g = torch.Generator().manual_seed(72)
    head = torch.randn(300, 64, generator=g, dtype=torch.float64)
    n = 0
    for _ in range(200):
        c = (
            torch.randn(ROWS, 64, generator=g, dtype=torch.float64)
            * torch.rand(ROWS, 1, generator=g, dtype=torch.float64)
            * 30
        )
        # (near ties: rows that sit between two ids' directions)
        c[0] = head[3] + head[4] + 1e-9 * torch.randn(64, generator=g, dtype=torch.float64)
        x = c * torch.rsqrt(c.pow(2).mean(-1, keepdim=True) + 1e-5)
        n += int(torch.equal((x @ head.t()).argmax(-1), (c @ head.t()).argmax(-1)))
    assert n == 200, n


def test_device_form_against_fp32():
    model, emb, fd = folded_fp32()
    sd = C.control_folded(model, emb)
    g = torch.Generator().manual_seed(73)
    head = TW.tables(5)[1]
    pccs, differ, unexplained = [], 0, []
    for _ in range(40):
        z = C.bf16(torch.randn(ROWS, TW.HIDDEN, generator=g) * 2)
        prev = torch.randint(0, TW.VOCAB, (ROWS,), generator=g)
        ref_c = model.correct(z, emb[prev])
        ref_logits = ref_c @ head.t()
        A, B, _ = C.device_halves(z, sd.Gh, sd.Uh)
        tg, tu = sd.correction_rows(prev)
        dev = C.device_step(z, A, B, tg, tu, sd.D, C.head_values(head, "bf16"))
        for r in range(ROWS):
            pccs.append(C._pcc(dev["c"][r], ref_c[r]))
        # (the device's logits are those of x = c r(c): compared on the same scale)
        scaled = ref_logits * torch.rsqrt(ref_c.pow(2).mean(-1, keepdim=True) + 1e-5)
        bad = C.explained(dev["ids"], [int(v) for v in ref_logits.argmax(-1)], dev["logits"], scaled, factor=2.0)
        differ += sum(int(a != b) for a, b in zip(dev["ids"], ref_logits.argmax(-1).tolist()))
        unexplained += bad
    assert min(pccs) >= 0.999 and not unexplained, (min(pccs), unexplained[:4])
    print(f"HY4_DF7 the device's step against fp32: c PCC min {min(pccs):.6f}; {differ} differing ids, all explained")


def chain(rows_z, t_a, width, step):
    """The reference's serial chain of one block: [d_1 .. d_(width - 1)] with d_0 = t_a."""
    out, prev = [], int(t_a)
    for j in range(1, width):
        prev = step(j, prev)
        out.append(prev)
    return out


LAYOUTS = [(7,), (3, 1, 4), (2, 2, 2, 2), (1, 6), (4, 3), (1, 1, 1, 1, 1, 1, 1, 1), (5,)]


@pytest.mark.parametrize("layout", LAYOUTS, ids=["+".join(map(str, w)) for w in LAYOUTS])
def test_steps_rows_final(layout):
    """The pass's rows through S steps of the prev wiring (form 5 on FED as D-in leaves it, the DRAFT page as each
    step leaves it), every row each step."""
    model, emb, fd = folded_fp32()
    sd = C.control_folded(model, emb)
    g = torch.Generator().manual_seed(74 + len(layout))
    head = C.head_values(TW.tables(5)[1], "bf16")
    z = C.bf16(torch.randn(ROWS, TW.HIDDEN, generator=g) * 2)
    A, B, _ = C.device_halves(z, sd.Gh, sd.Uh)
    # FED as form 3 leaves it: a block's first row its token (t_a), its other rows the DRAFT marker; idle rows 0
    fed, blocks, r = [0] * 16, [], 0
    for w in layout:
        t_a = int(torch.randint(0, TW.VOCAB, (1,), generator=g))
        blocks.append((r, w, t_a))
        fed[r] = t_a
        for k in range(1, w):
            fed[r + k] = W.DRAFT
        r += w
    S = max(layout) - 1
    drafts = [int(v) for v in torch.randint(0, TW.VOCAB, (ROWS,), generator=g)]  # (the page as a pass finds it)
    history = []

    def run(prev):
        tg, tu = sd.correction_rows(torch.tensor(prev[:ROWS]))
        return C.device_step(z, A, B, tg, tu, sd.D, head)["ids"]

    for _ in range(S):
        prev = W.dfly_prev(fed, drafts, TW.VOCAB)
        drafts = run(prev)
        history.append(list(drafts))
    for first, w, t_a in blocks:
        for j in range(1, w):
            r = first + j
            assert all(h[r] == drafts[r] for h in history[j - 1 :]), (layout, r, j, [h[r] for h in history])

        def step(j, prev, first=first):
            ids = [0] * ROWS
            ids[first + j] = prev  # (the row's own prev; the batch's other rows are not this row's business)
            return run(ids)[first + j]

        assert chain(z, t_a, w, step) == [drafts[first + j] for j in range(1, w)], (layout, first)
    print(f"HY4_DF7 layout {layout}: {S} steps; every row final from its step on; the blocks' chains equal")


def test_head_values():
    g = torch.Generator().manual_seed(75)
    w = C.bf16(torch.randn(128, 64, generator=g))
    assert torch.equal(C.head_values(w, "bf16"), w)
    q = C.head_values(w, "bfp8")
    runs = w.t().reshape(64, -1, 16).abs().amax(-1, keepdim=True)
    err = (q - w).t().reshape(64, -1, 16).abs()
    assert bool((err <= runs * 2.0**-6 + 1e-12).all()), float((err / runs).max())
    assert not torch.equal(q, w)


# ---------------------------------------------------------------------------------------------------------------
# the board tests' loops on the emulated device
# ---------------------------------------------------------------------------------------------------------------
def _emulated(right, last):
    """DflyChips (model/tests/test_walk_dfly_host.py) whose pass makes its own drafts in front of the walk when the
    host wrote none (WP7: the steps write the DRAFT page): draft j of a block right when right(j); conversation 0,
    last position ``last``."""
    from models.experimental.hy4_preview.fused.model.tests import test_walk_dfly_host as T

    class Chips(T.DflyChips):
        own = True

        def walk_drafts(self, words):
            self.own = False
            super().walk_drafts(words)

        def _run(self):
            if self.own:
                tokens, positions, kinds, src = W.dfly_walk(self.page, self.read.ids, self.forced, self.source)
                d = [0] * 16
                for r in range(ROWS):
                    if kinds[r] == W.KIND_DRAFT:
                        j = positions[r] - positions[self.page[16 + r] & 0xFF]
                        d[r] = T.text(0, positions[r]) if right(j) else T.WRONG + 1
                self.drafts = d
            return super()._run()

    chips = Chips()
    chips.last[0] = last
    return chips, T


class _Model:
    """decode_blocks_walk / in_flight / drop_flight of DecodeModel over a DflyWalkDriver."""

    def __init__(self, wd):
        self.wd = wd

    def decode_blocks_walk(self, blocks, ahead=False):
        return self.wd.decode_blocks(blocks, ahead)

    @property
    def in_flight(self):
        return self.wd.in_flight

    def drop_flight(self):
        return self.wd.drop()


def _driver(chips, drafter=None):
    log = []
    return W.DflyWalkDriver(chips, log=log.append, drafter=drafter), log


@pytest.mark.parametrize("k", range(7))
def test_board_loops(k):
    from models.experimental.hy4_preview.fused.dfly2.tests import test_correction_board as B

    right = lambda j: j <= k
    # test_correction: 3 x 200 tokens, at most 200 drafted blocks
    n = 3 * 200
    chips, T = _emulated(right, n - 1)
    wd, log = _driver(chips)
    out, blocks, _ = B.walk_loop(_Model(wd), T.text(0, 0), n, max_blocks=200)
    assert out == [T.text(0, q) for q in range(1, len(out) + 1)] and 0 < len(out) <= n
    assert wd.c["mismatch"] == 0 and wd.c["fallback"] == 0 and wd.c["device"] > 0, (wd.c, log[:2])
    assert blocks == 200 or len(out) == n, (blocks, len(out))
    # test_fallback: 30 tokens, the fault at the first host-written pass
    n = 30
    chips, T = _emulated(right, n - 1)
    wd, log = _driver(chips)
    wd.fault_at = ("last", 1)
    out, _, _ = B.walk_loop(_Model(wd), T.text(0, 0), n, max_passes=4 * n)
    assert out == [T.text(0, q) for q in range(1, n + 1)]
    assert (wd.c["faults"], wd.c["mismatch"], wd.c["fallback"]) == (1, 1, 1) and wd.c["device"] > 0, wd.c
    # test_e1: the run with the device's drafts recorded, the replay with the host writing them
    n = 64
    runs = []
    drafter = None
    for own in (True, False):
        chips, T = _emulated(right, n - 1)
        wd, log = _driver(chips, drafter=drafter)
        record = B.PassRecord(wd)
        out, _, _ = B.walk_loop(_Model(wd), T.text(0, 0), n)
        assert wd.c["mismatch"] == 0 and wd.c["fallback"] == 0, wd.c
        runs.append((out, record.passes))
        drafter = record.drafts()
    (out1, p1), (out2, p2) = runs
    assert out1 == out2 == [T.text(0, q) for q in range(1, n + 1)]
    assert p1 == p2 and any(W.KIND_DRAFT in kinds for _, kinds, _ in p1)
