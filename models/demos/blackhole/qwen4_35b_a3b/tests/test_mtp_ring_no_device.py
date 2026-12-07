# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""WP4 host checks (no device): what the V2 round needs on the 1x4 ring (canonical rows, equal live lanes per pair, per-device pair data, the chip-identity assertion,
the per-chip active-expert log).

    env -u TT_VISIBLE_DEVICES python -m pytest --noconftest tests/test_mtp_ring_no_device.py
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L
from models.demos.blackhole.qwen4_35b_a3b.ttnn import qsa_stock as qs
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_rows import shift_matrices
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_v2 import (
    DEAD_ROW_MODES,
    ChipMismatch,
    ExpertLog,
    MtpV2Model,
    dead_fill_matrices,
    effective_dead_rows,
    lane_perm_matrix,
    lane_positions,
    lane_row,
    users_of_pair,
)

CTX = 8320
ROW_TABLES = ("cos", "sin", "cosb32", "sinb32", "neg_mask", "keep_bits", "fill", "row_mask")
LANE_VECTORS = ("it_pos", "mt_start", "mt_row", "ring_slot")


# ---- the permutations ------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("B,h", [(4, 2), (8, 4), (16, 8), (2, 1)])
def test_canonical_composite_is_chain_perm_after_slice_perm(B, h):
    """compact -> canonical lane rows (one matmul on the mesh) == compact -> slice lane rows (``lane_perm_matrix``) then the layer's canonical row permutation."""
    for pair in (0, 1):
        slice_p = lane_perm_matrix(B, h, pair)
        canon = L.canonical_row_perm(16 * pair, 16)
        comp = lane_perm_matrix(B, h, pair, canonical=True)
        assert torch.equal(canon @ slice_p, comp)
        # the composite is a partial permutation: the transpose brings the canonical rows back to the compact rows of THIS pair's users, nothing else
        x = torch.randn(32, 3)
        y = comp @ x
        back = comp.t() @ y
        us = users_of_pair(pair, B, h)
        for u in range(B):
            for r in (0, 1):
                want = x[u + r * B] if u in us else torch.zeros(3)
                assert torch.equal(back[u + r * B], want)
        assert not y[2 * len(us) :].any()  # dead lanes exactly 0
        for k, u in enumerate(us):
            assert torch.equal(y[lane_row(pair, k, 0, canonical=True)], x[u])
            assert torch.equal(y[lane_row(pair, k, 1, canonical=True)], x[u + B])


def test_pairs_differ_only_in_their_users():
    a, b = lane_perm_matrix(4, 2, 0, canonical=True), lane_perm_matrix(4, 2, 1, canonical=True)
    assert not torch.equal(a, b)  # the per-device upload is NOT replicable
    assert torch.equal(a[:4].sum(1), b[:4].sum(1))  # both pairs fill the same canonical rows 0..3 (equal live lanes)


# ---- equal live lanes per pair -----------------------------------------------------------------------------------------------------------------
def test_guard_equal_live_lanes():
    L.QsaShard.check_equal_live(16, 32, None)  # B = 32 plain: 16 / 16
    L.QsaShard.check_equal_live(16, None, None)  # every lane live
    L.QsaShard.check_equal_live(8, None, 2)  # V2 balanced: live_users given for every pair
    L.QsaShard.check_equal_live(16, None, 4)  # plain on the mesh: equal junk lanes on pair 1
    for B in (4, 8, 16, 24):  # live_total packs pair 0 first: unequal -> the mesh cannot run it
        with pytest.raises(NotImplementedError, match="equal live lanes"):  # allow-pytest.raises: run with --noconftest
            L.QsaShard.check_equal_live(16, B, None)


# ---- per-pair lane inputs: the canonical chain sees exactly its pair's block ------------------------------------------------------------------
def _si(row0, live=2, rpu=2):
    s = qs.QsaShape(2048, 8, 1, 256, 64, 4, 128, 4, 2048, 8, CTX)
    g = torch.Generator().manual_seed(0)
    cos, sin = torch.randn(CTX, 64, generator=g), torch.randn(CTX, 64, generator=g)
    return qs.StepInputs(s, row0, cos, sin, live, rpu)


@pytest.mark.parametrize("B,h", [(4, 2), (8, 4), (16, 8)])
def test_canonical_lane_inputs_equal_the_slice_block(B, h):
    """Device d (pair p) is fed ``host_lanes(lane_pos[16 p : 16 p + n])`` on row0 = 0; the slice-mode chip of pair p gets ``host_lanes`` on row0 = 16 p of the same positions:
    rows 0..15 of every row-structured table must equal rows 16 p .. 16 p + 15 of the slice tables."""
    rng = np.random.default_rng(B)
    pos = rng.integers(40, 3000, size=B)
    lp = lane_positions(pos, B, h)
    n = 2 * h
    for pair in (0, 1):
        slice_h = _si(16 * pair, h).host_lanes(lp[16 * pair : 16 * pair + n])
        canon_h = _si(0, h).host_lanes(lp[16 * pair : 16 * pair + n])
        for name, (t, dt, lay) in canon_h.items():
            ts = slice_h[name][0]
            if name in ROW_TABLES:  # [1,1,32,X]: the pair's 16 tile rows
                assert torch.equal(t[0, 0, :16].float(), ts[0, 0, 16 * pair : 16 * pair + 16].float()), name
            elif name in LANE_VECTORS:  # [1,1,1,32]
                assert torch.equal(t.reshape(-1)[:16].float(), ts.reshape(-1)[16 * pair : 16 * pair + 16].float()), name
            elif name not in (
                "cosb",
                "sinb",
            ):  # legacy single-position inputs follow the pair's lane 0 (cosb / sinb: tile row 0, unused by the fused chain)
                assert torch.equal(t.float(), ts.float()), name


def test_pairs_get_different_inputs_when_users_diverge():
    pos = [100, 200, 300, 400]
    lp = lane_positions(pos, 4, 2)
    a = _si(0, 2).host_lanes(lp[0:4])["it_pos"][0]
    b = _si(0, 2).host_lanes(lp[16:20])["it_pos"][0]
    assert not torch.equal(a, b)  # a replicated (broadcast) feed would give pair 1 the positions of pair 0


# ---- the chip-identity assertion --------------------------------------------------------------------------------------------------------------
def _model(rows_verdict, rows_draft):
    m = MtpV2Model.__new__(MtpV2Model)
    tab = {"verdict": torch.as_tensor(rows_verdict), "draft": torch.as_tensor(rows_draft)}
    m.parts = SimpleNamespace(read_tokens_all=lambda row: tab[row])
    m.token_row, m.draft = "verdict", SimpleNamespace(
        draft_row="draft", ids_of=lambda rows: rows
    )  # (no K5 pruned head: ids_of is the identity)
    m.B, m.stats = 2, dict(steps=7)
    return m


def _async_model(rows_verdict, rows_draft):
    """The same model with ``parts.read_all_finish`` (WP7a: one async read of both rows) instead of ``read_tokens_all`` per row; the blocking reader must stay unused."""
    m = _model(rows_verdict, rows_draft)
    tab = {"verdict": torch.as_tensor(rows_verdict), "draft": torch.as_tensor(rows_draft)}

    def boom(row):
        raise AssertionError("the blocking read must not run when the async read is pending")

    m.parts = SimpleNamespace(read_tokens_all=boom, read_all_finish=lambda pending: [tab["verdict"], tab["draft"]])
    return m


def test_async_read_same_result_and_same_checks():
    v = torch.arange(32).repeat(4, 1)
    y, d = _async_model(v, v + 1)._read_rows_checked(pending=object())
    assert torch.equal(y, v[0]) and torch.equal(d, v[0] + 1)
    bad = v.clone()
    bad[1, 4] += 1
    with pytest.raises(ChipMismatch, match="draft row differs on device"):  # allow-pytest.raises: run with --noconftest
        _async_model(v, bad)._read_rows_checked(pending=object())


def test_identical_rows_pass():
    v = torch.arange(32).repeat(4, 1)
    y, d = _model(v, v + 1)._read_rows_checked()
    assert torch.equal(y, v[0]) and torch.equal(d, v[0] + 1)


@pytest.mark.parametrize("which", ["verdict", "draft"])
def test_one_chip_off_fails_loudly(which):
    v = torch.arange(32).repeat(4, 1)
    bad = v.clone()
    bad[2, 1] += 1  # device 2 disagrees on one user's token
    args = (bad, v) if which == "verdict" else (v, bad)
    msg = f"{which} row differs on device"
    with pytest.raises(ChipMismatch, match=msg):  # allow-pytest.raises: run with --noconftest
        _model(*args)._read_rows_checked()


def test_a_difference_in_a_dead_lane_is_ignored_only_beyond_users():
    # the token rows are users (32) wide; lanes beyond 2 B hold dead-row tokens that are still gathered identically: any difference is a failure
    v = torch.arange(32).repeat(4, 1)
    bad = v.clone()
    bad[3, 31] += 1
    with pytest.raises(ChipMismatch):  # allow-pytest.raises: run with --noconftest
        _model(bad, v)._read_rows_checked()


# ---- the active-expert log ---------------------------------------------------------------------------------------------------------------------
def _layer(ids):
    front = SimpleNamespace(idx=ids)
    return SimpleNamespace(moe_shard=SimpleNamespace(blk=SimpleNamespace(front=front)))


def test_expert_log_counts_per_chip_range():
    parts = SimpleNamespace(read_all=lambda t: t.unsqueeze(0).repeat(4, 1, 1, 1, 1))  # identical on 4 devices
    log = ExpertLog(parts, [(0, 64), (64, 128), (128, 192), (192, 256)], live_rows=2)
    ids = torch.zeros(32, 8, dtype=torch.int64)
    ids[0] = torch.tensor([0, 1, 2, 70, 71, 130, 200, 255])  # live row 0
    ids[1] = torch.tensor([0, 1, 3, 70, 72, 131, 201, 254])  # live row 1
    ids[2:] = torch.tensor([5, 6, 7, 8, 9, 10, 11, 12])  # dead rows: 8 more experts, all in chip 0's range
    log.record(3, _layer(ids.reshape(1, 1, 32, 8)))
    s = log.summary()
    assert s["mean_active_per_layer_live_rows"] == [
        4.0,
        3.0,
        2.0,
        4.0,
    ]  # {0,1,2,3} / {70,71,72} / {130,131} / {200,201,254,255}
    assert s["mean_active_per_layer_all_rows"][0] == 4.0 + 8  # dead rows add 8 active experts to chip 0 only


def test_expert_log_device_disagreement_fails():
    def read_all(t):
        r = t.unsqueeze(0).repeat(4, 1, 1, 1, 1)
        r[1, 0, 0, 0, 0] += 1
        return r

    log = ExpertLog(SimpleNamespace(read_all=read_all), [(0, 64)] * 4, live_rows=2)
    with pytest.raises(ChipMismatch, match="router ids differ"):  # allow-pytest.raises: run with --noconftest
        log.record(0, _layer(torch.zeros(1, 1, 32, 8, dtype=torch.int64)))


# ---- WP5: dead rows that route like a live row ------------------------------------------------------------------------------------------------
def test_dead_row_mode_validation_and_default(monkeypatch):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn.model import ModelOptions

    assert DEAD_ROW_MODES == ("off", "ple", "moe")
    assert [effective_dead_rows(m, 4) for m in DEAD_ROW_MODES] == ["off", "ple", "moe"]
    assert [effective_dead_rows(m, 16) for m in DEAD_ROW_MODES] == [
        "off"
    ] * 3  # B = 16: no dead rows, the lever is a no-op
    with pytest.raises(ValueError, match="v2_dead_rows"):  # allow-pytest.raises: run with --noconftest
        effective_dead_rows("tok", 4)
    monkeypatch.delenv("QWEN4_V2_DEAD_ROWS", raising=False)
    assert ModelOptions().v2_dead_rows == "moe"  # default moe (D-75), no-op at B = 16
    monkeypatch.setenv("QWEN4_V2_DEAD_ROWS", "off")
    assert ModelOptions().v2_dead_rows == "off"  # opt-out
    assert ModelOptions(v2_dead_rows="ple").v2_dead_rows == "ple"


@pytest.mark.parametrize("B", [1, 2, 4, 8, 15])
def test_dead_fill_matrices(B):
    fill, down_fill = dead_fill_matrices(B)
    x = torch.randn(32, 5)
    y, d = fill @ x, down_fill @ x
    assert torch.equal(y[: 2 * B], x[: 2 * B])  # live rows (x rows and d rows): identity
    assert all(torch.equal(y[r], x[0]) for r in range(2 * B, 32))  # dead rows = live row 0
    dn = shift_matrices(B)[1] @ x
    assert torch.equal(d[: 2 * B], dn[: 2 * B])  # the PLE ``down``: unchanged on the live rows
    assert all(torch.equal(d[r], x[0]) for r in range(2 * B, 32))
    assert set(fill.unique().tolist()) <= {0.0, 1.0} and set(down_fill.unique().tolist()) <= {0.0, 1.0}
    with pytest.raises(ValueError, match="B < 16"):  # allow-pytest.raises: run with --noconftest
        dead_fill_matrices(16)


@pytest.mark.parametrize("B,h", [(4, 2), (8, 4), (2, 1)])
def test_dead_rows_never_feed_live_rows(B, h):
    """Every constant matmul of the V2 round that reads the compact carrier reads only its live rows (< 2 B) for the live destination rows, so a dead row (a copy of a live row, or
    any finite value) cannot reach a live row; the lane permutations back to the compact rows write nothing into the dead rows.
    """
    up, dn, _ = shift_matrices(B)
    fill, down_fill = dead_fill_matrices(B)
    perms = [lane_perm_matrix(B, h, p, canonical=True) for p in (0, 1)]
    x = torch.randn(32, 7)
    y = x.clone()
    y[2 * B :] = torch.randn(32 - 2 * B, 7) * 100  # any other dead rows
    for name, m in {
        "up": up,
        "down": dn,
        "down_fill": down_fill,
        "fill": fill,
        "perm0": perms[0],
        "perm1": perms[1],
    }.items():
        assert not m[: 2 * B, 2 * B :].any(), name
        assert torch.equal((m @ x)[: 2 * B], (m @ y)[: 2 * B]), name
    for m in perms:  # canonical lanes -> compact rows: nothing lands on a dead compact row
        assert not m.t()[2 * B :].any()


def test_router_input_copy_activates_no_extra_expert():
    """Toy router: zero rows (the dead rows after the PLE) all select the SAME top-k (ties -> lowest ids); a copy of live row 0 selects row 0's experts, so the union over the 32 rows is the live rows'."""
    torch.manual_seed(0)
    E, K, B = 256, 8, 4
    w = torch.randn(2048, E)
    block = torch.randn(32, 2048)
    block[2 * B :] = 0  # dead rows today
    fill, _ = dead_fill_matrices(B)

    def union(b, rows):
        top = (b @ w).topk(K, dim=1).indices[rows]
        return set(top.flatten().tolist())

    live_rows = slice(0, 2 * B)
    assert len(union(block, slice(None))) > len(union(block, live_rows))  # the dead rows add experts
    filled = fill @ block
    assert union(filled, slice(None)) == union(filled, live_rows) == union(block, live_rows)
    assert torch.equal(filled[: 2 * B], block[: 2 * B])


def test_expert_log_busiest_chip():
    parts = SimpleNamespace(read_all=lambda t: t.unsqueeze(0).repeat(4, 1, 1, 1, 1))
    log = ExpertLog(parts, [(0, 64), (64, 128), (128, 192), (192, 256)], live_rows=2)
    ids = torch.zeros(32, 8, dtype=torch.int64)
    ids[0] = torch.tensor([0, 1, 2, 70, 71, 130, 200, 255])
    ids[1] = torch.tensor([0, 1, 3, 70, 72, 131, 201, 254])
    ids[2:] = torch.tensor([5, 6, 7, 8, 9, 10, 11, 12])
    log.record(3, _layer(ids.reshape(1, 1, 32, 8)))
    s = log.summary()
    assert s["mean_busiest_chip_live_rows"] == 4.0 and s["mean_busiest_chip_all_rows"] == 12.0


# ---- WP7a: the PLE write mask of row 0 is fed with the taps (positions only), the one of row 1 after the verdict ---------------------------------------
def _ring_recording():
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_v2 as V

    ring = V.PleLaneRing.__new__(V.PleLaneRing)
    ring.write_masks = ["w0", "w1"]
    ring.uploads = []
    return V, ring


def test_write_masks_split_matches_the_old_pair(monkeypatch):
    V, ring = _ring_recording()
    monkeypatch.setattr(V, "_upload", lambda t, buf: ring.uploads.append((buf, t.clone())))
    pos, acc = np.array([5, 9, 100, 2047]), np.array([True, False, True, False])
    ring.set_writes(pos, acc)
    (b0, m0), (b1, m1) = ring.uploads
    assert (b0, b1) == ("w0", "w1")
    ref0 = torch.zeros(9, 1, 32, 1)
    ref1 = torch.zeros(9, 1, 32, 1)
    for lane, (p, a) in enumerate(zip(pos, acc)):
        ref0[int(p) % 9, 0, lane, 0] = 1
        if a:
            ref1[(int(p) + 1) % 9, 0, lane, 0] = 1
    assert torch.equal(m0, ref0) and torch.equal(m1, ref1)
    ring.uploads.clear()
    ring.set_write0(pos)  # the round feeds only row 0's mask early
    assert [b for b, _ in ring.uploads] == ["w0"] and torch.equal(ring.uploads[0][1], ref0)


# ---- QWEN4_V2_READ0: device 0's rows only, the identity check every N-th round ------------------------------------------------------------------
def _read0_model(cadence, rows_verdict, rows_draft, steps=0):
    m = _model(rows_verdict, rows_draft)
    calls = []
    v0, d0 = torch.as_tensor(rows_verdict)[0], torch.as_tensor(rows_draft)[0]
    m.parts = SimpleNamespace(
        read_tokens_all=lambda row: (
            calls.append("all"),
            torch.as_tensor(rows_verdict if row == "verdict" else rows_draft),
        )[1],
        read_dev0_async=lambda ts: (calls.append("dev0"), ts)[1],
        read_dev0_finish=lambda p: [v0, d0],
    )
    m.check_chips, m.async_read, m.read0, m.stats = True, False, cadence, dict(steps=steps)
    return m, calls


def test_read0_off_is_the_full_check_every_round():
    v = torch.arange(32).repeat(4, 1)
    for steps in (0, 3, 4, 17):
        m, calls = _read0_model(0, v, v + 1, steps)
        y, d = m._read_verdict_rows()
        assert calls == ["all", "all"] and torch.equal(y, v[0]) and torch.equal(d, v[0] + 1)


def test_read0_cadence_first_three_and_every_nth_round():
    v = torch.arange(32).repeat(4, 1)
    full = [s for s in range(40) if _read0_model(8, v, v + 1, s)[0]._full_check_round()]
    assert full == [0, 1, 2, 8, 16, 24, 32]
    m, calls = _read0_model(8, v, v + 1, steps=5)
    y, d = m._read_verdict_rows()
    assert (
        calls == ["dev0"] and torch.equal(y, v[0]) and torch.equal(d, v[0] + 1)
    )  # no device-wise read at all in between


def test_read0_a_divergent_chip_is_caught_on_a_full_round_and_at_the_end():
    v = torch.arange(32).repeat(4, 1)
    bad = v.clone()
    bad[3, 5] += 1
    m, _ = _read0_model(8, bad, v, steps=5)
    m._read_verdict_rows()  # in between: device 0's rows only, the divergence is not looked for
    m.stats["steps"] = 8
    with pytest.raises(ChipMismatch):  # allow-pytest.raises: run with --noconftest
        m._read_verdict_rows()
    m.stats["steps"] = 9
    with pytest.raises(ChipMismatch):  # allow-pytest.raises: run with --noconftest
        m.final_chip_check()


def test_read0_falls_back_to_full_reads_when_the_device_0_read_fails():
    v = torch.arange(32).repeat(4, 1)
    m, calls = _read0_model(8, v, v + 1, steps=5)

    def boom(ts):
        raise RuntimeError("no single-device D2H")

    m.parts.read_dev0_async = boom
    y, d = m._read_verdict_rows()
    assert m.read0 == 0 and calls == ["all", "all"] and torch.equal(y, v[0])


def test_read0_env_parsing(monkeypatch):
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_v2

    monkeypatch.delenv("QWEN4_V2_READ0", raising=False)
    assert mtp_v2.read0_cadence() == 0
    monkeypatch.setenv("QWEN4_V2_READ0", "16")
    assert mtp_v2.read0_cadence() == 16
    monkeypatch.setenv("QWEN4_V2_READ0", "-1")
    with pytest.raises(ValueError):  # allow-pytest.raises: run with --noconftest
        mtp_v2.read0_cadence()
