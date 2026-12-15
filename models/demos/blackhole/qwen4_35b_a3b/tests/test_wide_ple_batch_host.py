# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H (D-732): ``QWEN4_WIDE_PLE_BATCH`` on the host.

* the numpy models of the batched taps / stash (``wide_feed.batched_*``, the device math of ``wide_ple_batch.PleBatch``) reproduce the per-call path of ``ple_vk`` + ``PleLaneRingW`` exactly: the per-row PLE result, the stash
  buffers and the RING AFTER THE COMMIT, for every width, B, position pattern, advance pattern and slot offset (a row-wise stand-in for the row-wise ops of ``PleDevice.step``: the same function on both sides);
* the model flow: one slot row + one compact PLE upload per round, no per-call PLE buffers, the commit side unchanged, the greedy ids unchanged.
The device ops (batched matmul, ``eq``, ``multiply``, ``sum``) run in ``tests/perf/wide/ple_batch_sim.py`` (ttsim) and the G1 v5 window."""
import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.tests.test_mtp_wide_host import greedy, make_model, oracle, prompts_of
from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_wide
from models.demos.blackhole.qwen4_35b_a3b.ttnn import wide_feed as WF
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface as I
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import wide_plan as WP

H = 12  # the stand-in hidden size (the real one is 2048: nothing below depends on it)
CONFIGS = [(4, w) for w in (2, 3, 4, 5, 6, 7, 8)] + [(8, 4), (8, 3), (2, 8), (1, 8), (3, 8), (16, 2)]


def rowwise(P, h):
    """A stand-in for the row-wise ops of ``PleDevice.step`` (key / query / gate / xn): any function of ONE row's PLE row and residual row."""
    gate = torch.sigmoid((h * P[None]).sum(-1, keepdim=True) / 7.0)
    return torch.tanh(h * 0.7 + P[None] * gate)  # xn [4, 32, H]


def finish(xn, h, taps, w3, ws):
    acc = xn * w3
    for t, wt in zip(taps, ws):
        acc = acc + t * wt
    return h + xn + torch.nn.functional.silu(acc)  # h_new


def per_call(P_rows, h, ring, pos, adv, w, B, so=0):
    """``ple_vk`` + ``PleLaneRingW.tap / stash / commit`` on lane-layout copies: returns (h_new in the compact layout, stash list, ring after the commit)."""
    kinds, plan = WP.ple_tap_kinds(w), I.ple_tap_plan(w, pos)
    stash, out = [None] * w, torch.zeros_like(h)
    ws = [torch.randn(1, 1, H, generator=torch.Generator().manual_seed(7 + i)) for i in range(4)]
    for c in range(w):
        hs = torch.zeros_like(h)
        hs[:, :B] = h[:, c * B : (c + 1) * B]  # RowShiftK.up (c = 0: the lanes 0 .. B - 1 of h as is)
        Pr = torch.zeros(ROWS, H)
        Pr[:B] = P_rows[c * B : (c + 1) * B]
        xn = rowwise(Pr, hs)
        taps = []
        for i in range(3):
            if kinds[c][i][0] == "stash":
                taps.append(stash[kinds[c][i][1]])
            else:
                src = (plan[c][i][1] + so) % 9
                t = torch.zeros(4, ROWS, H)
                for u in range(B):
                    t[:, u] = ring[src[u], :, u]
                taps.append(t)
        stash[c] = xn
        out[:, c * B : (c + 1) * B] = finish(xn, hs, taps, ws[3], ws[:3])[:, :B]  # RowShiftK.down + the sum
    new = ring.clone()
    for c in range(w):
        for u in range(B):
            if adv[u] >= c + 1:
                new[(pos[u] + c) % 9, :, u] = stash[c][:, u]
    return out, stash, new


def batched(P_rows, h, ring, pos, adv, w, B, so=0):
    """The device math of ``PleBatch`` (numpy models of ``wide_feed.batched_*``): ONE row-wise pass over the 32 compact rows."""
    Pc = torch.zeros(ROWS, H)
    Pc[: w * B] = P_rows[: w * B]
    xn = rowwise(Pc, h)
    slot9c = WF.slot9_carrier_host(pos, w, so).float()
    taps = WF.batched_taps(ring, slot9c, xn, B, w)
    ws = [torch.randn(1, 1, H, generator=torch.Generator().manual_seed(7 + i)) for i in range(4)]
    out = finish(xn, h, taps, ws[3], ws[:3])
    out[:, w * B :] = 0  # PleBatch.finish: the dead rows
    stash = [WF.batched_stash(xn, c, B) for c in range(w)]
    new = ring.clone()
    for c in range(w):
        for u in range(B):
            if adv[u] >= c + 1:
                new[(pos[u] + c) % 9, :, u] = stash[c][:, u]
    return out, stash, new


ROWS = WF.ROWS


@pytest.mark.parametrize("B,w", CONFIGS)
@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("so", [0, 4])
def test_batched_pass_equals_the_per_call_path(B, w, seed, so):
    g = torch.Generator().manual_seed(100 * seed + 10 * B + w)
    h = torch.randn(4, ROWS, H, generator=g)
    h[:, w * B :] = torch.randn(4, ROWS - w * B, H, generator=g)  # the dead rows carry garbage before the PLE
    ring = torch.randn(9, 4, ROWS, H, generator=g)
    P_rows = torch.randn(ROWS, H, generator=g)
    rng = np.random.default_rng(seed)
    pos = rng.integers(0, 2000, size=B)
    adv = rng.integers(1, w + 1, size=B) if w > 1 else np.ones(B, dtype=np.int64)
    out_a, stash_a, ring_a = per_call(P_rows, h, ring, pos, adv, w, B, so)
    out_b, stash_b, ring_b = batched(P_rows, h, ring, pos, adv, w, B, so)
    assert torch.equal(out_a, out_b)  # every row of the PLE result, the dead rows zero on both sides
    assert torch.equal(ring_a, ring_b)  # the ring after the commit
    for c in range(w):
        assert torch.equal(
            stash_a[c][:, :B], stash_b[c][:, :B]
        )  # the stash the commit's where chain reads (lanes < B: the rest is masked off)


@pytest.mark.parametrize("B,w", CONFIGS)
def test_the_carrier_masks_equal_the_per_call_masks(B, w):
    pos = np.random.default_rng(w).integers(0, 500, size=B)
    s9c = WF.slot9_carrier_host(pos, w).float()
    plan = I.ple_tap_plan(w, pos)
    for i in range(3):
        mask = (s9c == WF.tap_const(i, B).float()).float()  # [9, 1, 32, 1]
        for c in range(w):
            for u in range(B):
                col = mask[:, 0, c * B + u, 0]
                kind, src = plan[c][i]
                want = torch.zeros(9)
                if kind == "ring":
                    want[int(src[u]) % 9] = 1
                assert torch.equal(col, want), (i, c, u)
        assert not mask[:, :, w * B :].any()  # the dead rows select nothing


@pytest.mark.parametrize("w", range(2, 9))
def test_same_round_taps_are_the_taps_with_a_stash_row(w):
    kinds = WP.ple_tap_kinds(w)
    have = tuple(i for i in range(3) if any(row[i][0] == "stash" for row in kinds))
    assert WF.same_round_taps(w) == have


def test_ple_batch_flag(expect_error):
    assert (
        WF.ple_batch({}) is True and WF.ple_batch({WF.ENV_PLE_BATCH: ""}) is True
    )  # the wide default since the G1 v5 window
    assert WF.ple_batch({WF.ENV_PLE_BATCH: "0"}) is False and WF.ple_batch({WF.ENV_PLE_BATCH: "off"}) is False
    assert WF.ple_batch({WF.ENV_PLE_BATCH: "1"}) is True and WF.ple_batch({WF.ENV_PLE_BATCH: "ON"}) is True
    with expect_error(ValueError, match="0 or 1"):
        WF.ple_batch({WF.ENV_PLE_BATCH: "2"})


def test_carrier_slots_refuse_more_than_32_rows(expect_error):
    with expect_error(ValueError, match="exceed"):
        WF.slot9_carrier_host(np.zeros(5), 7)


# ---- the model flow ----------------------------------------------------------------------------------------------------------------------------------
class FakeBatch:
    def __init__(self):
        self.calls = []

    def set_slots(self, pos, w):
        self.calls.append(("slots", np.asarray(pos).tolist(), w))


class FakeRing:
    def __init__(self, W):
        self.calls, self.committed = [], []

    def set_slots(self, pos):
        self.calls.append(("slots", np.asarray(pos).tolist()))

    def set_adv32(self, adv):
        self.calls.append(("adv32", np.asarray(adv).tolist()))

    def derive_taps(self):
        self.calls.append(("derive",))

    def set_write0(self, pos):
        self.calls.append(("write0", np.asarray(pos).tolist()))

    def set_write(self, c, pos, adv):
        self.calls.append(("write", c, np.asarray(adv).tolist()))

    def set_write_rows(self, pos, adv, w):
        self.calls.append(("write_rows", np.asarray(adv).tolist(), w))

    def commit(self, w=None):
        self.committed.append(w)


class FakePack:
    def __init__(self):
        self.uploads = []
        self.packed = "packed"

    def upload(self, rows):
        self.uploads.append(rows.shape)


def batch_model(mode, B=4, W=8, **kw):
    m = make_model(B, W, **kw)
    m.feed_mode = mode
    m.opts.users = 32
    m.ple_lane, m.ple_pack, m.ple_batch = FakeRing(W), FakePack(), FakeBatch()
    return m


@pytest.mark.parametrize("mode", ["off", "host", "dev"])
@pytest.mark.parametrize("B,W", [(4, 4), (4, 8), (8, 4)])
def test_tokens_are_the_plain_greedy_ids_with_the_batched_pass(mode, B, W):
    m = batch_model(mode, B, W)
    prompts = prompts_of(B, 7, seed=W)
    n, K = 17, W - 1
    ref = [greedy(p, n + W + 2) for p in prompts]
    res = m.generate_wide(prompts, n, draft_hook=oracle(ref, K, corrupt="random", rng=np.random.default_rng(W)))
    assert res.tokens == [r[:n] for r in ref]


@pytest.mark.parametrize("mode", ["off", "host", "dev"])
def test_the_batched_round_feeds_one_slot_row_and_one_compact_ple_tensor(mode):
    m = batch_model(mode)
    m.generate_wide(prompts_of(4, 9), 10)
    rounds = m.stats["steps"]
    assert [c[0] for c in m.ple_batch.calls] == ["slots"] * rounds and all(c[2] == 8 for c in m.ple_batch.calls)
    assert len(m.ple_pack.uploads) == rounds and all(s[1] == 8 for s in m.ple_pack.uploads)  # [B, w, C]
    assert m.parts.ple_uploads == []  # no per-call PLE row buffer
    kinds = [c[0] for c in m.ple_lane.calls]
    assert "derive" not in kinds  # the derive ops are in the traces
    if mode == "dev":  # the lane slot row + the advance column the commit's rotated write masks need
        assert kinds.count("slots") == rounds and kinds.count("adv32") == rounds and "write0" not in kinds
    else:  # the write mask of row 0 at the launch, rows 1 .. w - 1 at the commit: the D-720 / D-724 calls, unchanged
        assert kinds.count("write0") == rounds and "slots" not in kinds
        assert kinds.count("write" if mode == "off" else "write_rows") == (7 if mode == "off" else 1) * rounds
    assert set(m.ple_lane.committed) == {8}


def test_ple_routes_to_the_batched_pass(monkeypatch):
    import models.demos.blackhole.qwen4_35b_a3b.ttnn.wide_ple_batch as PB

    m = batch_model("dev")
    m.vk.w = 6
    m.parts.ple = "ple"
    seen = []
    monkeypatch.setattr(
        PB, "ple_batched", lambda ple, hook, packed, R, w: seen.append((ple, hook, packed, R, w)) or "out"
    )
    assert m._ple("R") == "out" and seen == [("ple", m.ple_batch, "packed", "R", 6)]
    assert [c[0] for c in m.ple_lane.calls] == [
        "derive"
    ]  # dev: the rotated masks the commit reads, once per stage trace
    m._ple("R")
    assert [c[0] for c in m.ple_lane.calls] == ["derive"]
    m.feed_mode, m._rot_derived = "off", False
    m.ple_lane.calls.clear()
    assert m._ple("R") == "out" and m.ple_lane.calls == []  # off / host: nothing to derive


def test_a_model_built_with_new_has_no_batch_hook_until_init_sets_it():
    assert (
        mtp_wide.MtpWideModel.ple_batch is None
    )  # __init__ sets it from WF.ple_batch() (default on); the fake-model tests above set it by hand


# ---- QWEN4_WIDE_COMMIT_BATCH (D-734): the commit's ring write as one gather matmul + one where -------------------------------------------------------------------
def compact_xn(P_rows, h, w, B):
    Pc = torch.zeros(ROWS, H)
    Pc[: w * B] = P_rows[: w * B]
    return rowwise(Pc, h)


@pytest.mark.parametrize("B,w", CONFIGS)
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_gather_commit_equals_the_where_chain(B, w, seed):
    g = torch.Generator().manual_seed(200 * seed + 10 * B + w)
    h = torch.randn(4, ROWS, H, generator=g)
    ring = torch.randn(9, 4, ROWS, H, generator=g)
    ring[:, :, B:] = 0  # the model's ring: lanes >= B are never written
    P_rows = torch.randn(ROWS, H, generator=g)
    rng = np.random.default_rng(seed)
    pos = rng.integers(0, 2000, size=B)
    adv = rng.integers(1, w + 1, size=B)
    adv[0] = w  # a full advance in every case, and one lane that commits only row 0
    if B > 1:
        adv[1] = 1
    _, _, want = per_call(P_rows, h, ring, pos, adv, w, B)  # the where chain
    wrow, anyc = WF.commit_masks_host(pos, adv, w)
    got = WF.batched_commit(ring, compact_xn(P_rows, h, w, B), wrow, anyc, B)
    assert torch.equal(got, want)  # every slot / stream / lane of the ring after the commit


@pytest.mark.parametrize("B,w", CONFIGS)
def test_the_commit_masks_are_the_union_and_the_row_form_of_the_write_masks(B, w):
    rng = np.random.default_rng(B * 10 + w)
    pos, adv = rng.integers(0, 500, size=B), rng.integers(1, w + 1, size=B)
    wrow, anyc = WF.commit_masks_host(pos, adv, w)
    old = WF.onehot_batch(WF.write_slots(w, pos, adv)).float()  # [w, 9, 1, 32, 1]: the masks the where chain reads
    assert wrow.shape == (9, 1, 1, 32) and anyc.shape == (9, 1, 32, 1)
    assert torch.equal(
        anyc.float(), old.sum(0).clamp(max=1)
    )  # the slots of one lane are distinct: the union is the sum
    assert old.sum(0).max() <= 1
    for c in range(w):
        assert torch.equal(
            wrow.float()[:, 0, 0, c * B : (c + 1) * B], old[c][:, 0, :B, 0]
        )  # row j B + u = call j of lane u
    assert not wrow.float()[..., w * B :].any()  # the dead compact rows gather nothing


def test_commit_masks_refuse_more_than_32_rows(expect_error):
    with expect_error(ValueError, match="exceed"):
        WF.commit_masks_host(np.zeros(5, dtype=np.int64), np.ones(5, dtype=np.int64), 7)


def test_commit_batch_flag(expect_error):
    # D-737: ON by default (the G1 v6 window, D-736); =0 / off is the escape hatch
    assert WF.COMMIT_BATCH_DEFAULT is True
    assert WF.commit_batch({}) is True and WF.commit_batch({WF.ENV_COMMIT_BATCH: ""}) is True
    assert (
        WF.commit_batch({WF.ENV_COMMIT_BATCH: "0"}) is False and WF.commit_batch({WF.ENV_COMMIT_BATCH: "off"}) is False
    )
    assert WF.commit_batch({WF.ENV_COMMIT_BATCH: "1"}) is True and WF.commit_batch({WF.ENV_COMMIT_BATCH: "on"}) is True
    with expect_error(ValueError, match="0 or 1"):
        WF.commit_batch({WF.ENV_COMMIT_BATCH: "yes"})


def test_only_an_explicit_commit_batch_request_is_refused_without_the_ple_batch():
    # MtpWideModel.__init__ raises on commit_batch_explicit() with the PLE batch off: unset must NOT (QWEN4_WIDE_PLE_BATCH=0 alone is the old per-call path)
    assert WF.commit_batch_explicit({}) is False and WF.commit_batch_explicit({WF.ENV_COMMIT_BATCH: ""}) is False
    assert WF.commit_batch_explicit({WF.ENV_COMMIT_BATCH: "0"}) is False
    assert (
        WF.commit_batch_explicit({WF.ENV_COMMIT_BATCH: "1"}) is True
        and WF.commit_batch_explicit({WF.ENV_COMMIT_BATCH: "on"}) is True
    )
    assert (
        WF.ple_batch({WF.ENV_PLE_BATCH: "0"}) is False
    )  # the escape hatch of the PLE batch alone leaves the commit flag unset


class FakeCommit:
    def __init__(self):
        self.calls = []

    def set_masks(self, pos, adv, w):
        self.calls.append(("masks", np.asarray(pos).tolist(), np.asarray(adv).tolist(), w))

    def commit(self, w=None):
        self.calls.append(("commit", w))


@pytest.mark.parametrize("mode", ["off", "host", "dev"])
def test_the_commit_batch_round_feeds_two_masks_and_runs_one_commit(mode):
    m = batch_model(mode)
    m.commit_batch = FakeCommit()
    m._commit_body = lambda w: m.commit_batch.commit(
        w
    )  # (the real body also runs the GDN committer: K-A's seam, tested there)
    prompts = prompts_of(4, 9)
    n, K = 12, 7
    ref = [greedy(p, n + 10) for p in prompts]
    res = m.generate_wide(prompts, n, draft_hook=oracle(ref, K, corrupt="random", rng=np.random.default_rng(5)))
    assert res.tokens == [r[:n] for r in ref]  # the ids do not depend on the commit form
    rounds = m.stats["steps"]
    kinds = [c[0] for c in m.commit_batch.calls]
    assert kinds.count("masks") == rounds and kinds.count("commit") == rounds
    assert m.ple_lane.calls == []  # none of the where-chain's feeds: no slot row, adv32, write masks, derive
    assert m.ple_lane.committed == []  # the chain's commit is not run
    assert [c[0] for c in m.ple_batch.calls] == [
        "slots"
    ] * rounds  # the PLE pass's carrier slot row, as without the flag


def test_commit_batch_does_not_derive_the_rotated_masks_in_the_dev_stage(monkeypatch):
    import models.demos.blackhole.qwen4_35b_a3b.ttnn.wide_ple_batch as PB

    m = batch_model("dev")
    m.commit_batch = FakeCommit()
    m.vk.w, m.parts.ple = 6, "ple"
    monkeypatch.setattr(PB, "ple_batched", lambda *a: "out")
    assert m._ple("R") == "out" and m.ple_lane.calls == []


def test_a_model_built_with_new_has_no_commit_batch_until_init_sets_it():
    assert mtp_wide.MtpWideModel.commit_batch is None
