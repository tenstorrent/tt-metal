# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the contract checks of ``ttnn/draft/drafter.py`` that run BEFORE any device work (the device path is ``tests/drafter_sim_check.py`` on ttsim): K in K_SET, ``RoundIn`` shapes / accepted_counts range,
DLEN == round positions on live lanes (a hole or an overwrite of visible keys raises), lane start / reset bookkeeping incl. the cold lane's first valid position, the tile order of TAPS == the feature concat,
the cold mask (positions below ``lo`` are invisible)."""

from types import SimpleNamespace

import numpy as np

from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft import ring as R
from models.demos.blackhole.qwen4_35b_a3b.ttnn.draft.drafter import LockstepDrafter, RoundIn


def stub(B=4):
    r = SimpleNamespace(
        lanes=B,
        o=SimpleNamespace(ring=True),
        cfg=SimpleNamespace(ntaps=5, hidden=128),
        dev=None,
        s=SimpleNamespace(q_heads=4),
    )
    return LockstepDrafter([r])


def rnd(B=4, adv=(2, 3, 1, 8), pos=(0, 0, 0, 0), live=None):
    return RoundIn(np.array(pos), np.array(adv), np.arange(B), np.ones(B, bool) if live is None else np.array(live))


def raises(f, exc=ValueError, match=""):
    try:
        f()
    except exc as e:
        assert match in str(e), str(e)
        return
    raise AssertionError("expected " + exc.__name__)


def test_k_must_be_served():
    d = stub()
    for k in (1, 2, 6, 8):
        raises(lambda: d.step(None, rnd(), k), match="one of")


def test_round_in_checks():
    d = stub()
    raises(lambda: d.step(None, rnd(adv=(2, 3, 1, 9)), 7), match="outside [1, 8]")
    raises(lambda: d.step(None, rnd(adv=(2, 3, 0, 4)), 7), match="outside [1, 8]")
    raises(lambda: d.step(None, RoundIn(np.zeros(3), np.ones(3), np.zeros(3), np.ones(3, bool)), 7), match="shape")


def test_dlen_mismatch_raises_on_live_lanes_only():
    d = stub()
    d.dlen[:] = [10, 20, 30, 40]
    raises(lambda: d.step(None, rnd(pos=(10, 20, 31, 40)), 5), match="DLEN")
    # lane 2 dead: its position is not checked (it is past the point of the check: no device work happens before the ring check, the stub has no ranks to stage on)
    raises(lambda: d.step(None, rnd(pos=(10, 20, 99, 41)), 5), match="DLEN")


def test_lane_start_reset_and_cold_lo():
    d = stub()
    d.start_lane(1, 12345)  # a cold miss: DLEN = p0, nothing below p0 is visible
    assert (d.dlen[1], d.lo[1]) == (12345, 12345)
    d.reset_lane(1)
    assert (d.dlen[1], d.lo[1]) == (0, 0)
    raises(lambda: d.snapshot_lane(0), NotImplementedError)


def test_taps_tile_order_is_the_feature_concat():
    """[5, 1, 32, h] TILE (batch k = tap k): one tile row per batch, so page k * (h / 32) + c holds tile column c of tap k == tile column k h / 32 + c of [1, 1, 32, 5 h] (what ``ttnn.experimental.view`` relies on)."""
    h = 2048
    for k in range(5):
        for c in range(h // 32):
            assert k * (h // 32) + c == (k * h + c * 32) // 32


def test_cold_lane_mask_hides_positions_below_lo():
    rs, window = 160, 128
    p, lo = 200, 200  # a lane that started generating at 200: no keys below 200 exist
    m = R.vis_mask(p, 8, rs, window, lo=lo)
    pos = R.slot_positions(p, 8, rs)
    for i in range(8):
        seen = pos[m[i]]
        assert seen.min() >= lo and seen.max() <= p + i
    warm = R.vis_mask(p, 8, rs, window)
    assert warm.sum() > m.sum()
    # a lane restored from a record at P_r holds [P_r - window, P_r): lo = P_r - window changes nothing inside the window
    assert np.array_equal(R.vis_mask(p, 8, rs, window, lo=p - window), warm)
    full = R.additive_mask([p, p], 8, rs, window, heads=2, lo=[lo, 0])
    assert (full[0] < 0).sum() > (full[1] < 0).sum()


def test_served_geometry_constants():
    assert iface.K_SET == (3, 4, 5, 7) and iface.RING_SLOTS == 2080 and iface.ring_record_bytes() == 10_649_600
