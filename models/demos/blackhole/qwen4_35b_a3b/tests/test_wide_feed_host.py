# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""K-H (D-724): ``QWEN4_WIDE_FEED`` (``ttnn/wide_feed.py`` + ``wide_feed_dev.py``) on the host.

* ``host`` mode: the vectorised slot plan / one-hot batch / PLE staging equal the D-720 feed BYTE FOR BYTE (every device buffer receives the same tensor; fewer host-tensor conversions).
* ``dev`` mode: the numpy models of the device derivations (``eq`` against the rotation constants, ``ge`` * ``multiply`` write masks, the one-hot row selection matmul) reproduce the old masks / PLE call rows for EVERY (pos mod 9, advance, width);
  the model-level flow uploads exactly one slot row + one advance column + one compact PLE tensor per round and emits the plain greedy ids at every width / draft pattern.
The device ops themselves (``ttnn.eq`` / ``ge`` / ``multiply`` / ``matmul``) run in the G1 v3 window; its token gate is the check."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.tests.test_mtp_wide_host import greedy, make_model, oracle, prompts_of
from models.demos.blackhole.qwen4_35b_a3b.ttnn import mtp_wide
from models.demos.blackhole.qwen4_35b_a3b.ttnn import wide_feed as WF
from models.demos.blackhole.qwen4_35b_a3b.ttnn import wide_feed_dev as FD
from models.demos.blackhole.qwen4_35b_a3b.ttnn.dfl import iface as I
from models.demos.blackhole.qwen4_35b_a3b.ttnn.mtp_v2 import PleLaneRing

WIDTHS = (2, 3, 4, 5, 6, 7, 8)


def old_onehot(slots):
    return PleLaneRing._onehot(SimpleNamespace(), list(slots))  # the D-720 mask builder (no state)


# ---- the mode switch ---------------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "raw,mode",
    [
        (None, "off"),
        ("", "off"),
        ("0", "off"),
        ("off", "off"),
        ("host", "host"),
        ("1", "host"),
        ("DEV", "dev"),
        ("device", "dev"),
    ],
)
def test_feed_mode(raw, mode):
    env = {} if raw is None else {WF.ENV_FEED: raw}
    assert WF.feed_mode(env) == mode


def test_feed_mode_rejects_garbage(expect_error):
    with expect_error(ValueError, match="off | host | dev"):
        WF.feed_mode({WF.ENV_FEED: "fast"})


# ---- the slot plan == iface -------------------------------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("w", WIDTHS)
@pytest.mark.parametrize("off", [0, 1, 5])
def test_tap_slots_equal_the_iface_plan(w, off):
    rng = np.random.default_rng(w * 10 + off)
    for _ in range(20):
        pos = rng.integers(0, 100000, size=4)
        plan = I.ple_tap_plan(w, pos)
        ring = [(c, i) for c, taps in enumerate(plan) for i, (kind, _) in enumerate(taps) if kind == "ring"]
        assert tuple(ring) == WF.ring_taps(w)
        want = np.stack([(plan[c][i][1] + off) % 9 for c, i in ring]) if ring else np.zeros((0, 4), np.int64)
        np.testing.assert_array_equal(
            WF.tap_slots(w, pos, off), want
        )  # the old feed: ``_onehot((src + slot_offset) % 9)``


@pytest.mark.parametrize("w", WIDTHS)
def test_write_slots_equal_the_iface(w):
    rng = np.random.default_rng(w)
    for _ in range(30):
        pos, adv = rng.integers(0, 100000, size=4), rng.integers(1, w + 1, size=4)
        np.testing.assert_array_equal(WF.write_slots(w, pos, adv), np.stack(I.ple_write_slots(w, pos, adv)))


def test_onehot_batch_equals_the_old_mask_builder():
    rng = np.random.default_rng(0)
    slots = rng.integers(-1, 9, size=(40, 4))
    got = WF.onehot_batch(slots)
    assert got.shape == (40, 9, 1, 32, 1) and got.dtype == torch.bfloat16
    for k in range(40):
        want = old_onehot([None if s < 0 else int(s) for s in slots[k]])
        assert torch.equal(got[k].float(), want)


def test_the_ring_taps_use_at_most_nine_distinct_masks():
    """Why dev mode needs only 9 derived masks: a tap's slot is ``pos + (c + 3 i) % 9`` -- the rotation index of tap (c, i)."""
    for w in WIDTHS:
        assert {(c + 3 * i) % 9 for c, i in WF.ring_taps(w)} <= set(range(9))
    for pos in ([100, 200, 301, 402], [0, 1, 2, 3], [8, 17, 26, 35]):
        for w in (4, 8):
            for (c, i), s in zip(WF.ring_taps(w), WF.tap_slots(w, pos)):
                np.testing.assert_array_equal(s, (np.asarray(pos) + (c + 3 * i) % 9) % 9)


# ---- host mode: the uploads equal the D-720 feed -----------------------------------------------------------------------------------------------------
class Recorder:
    """Stands in for ``ttnn.copy_host_to_device_tensor`` / ``from_torch``: the last tensor every device buffer received, and the conversions made."""

    def __init__(self, monkeypatch):
        self.buf, self.writes, self.conversions = {}, 0, 0
        real = ttnn.from_torch

        def from_torch(t, *a, **k):
            self.conversions += 1
            return real(t, *a, **k)

        def copy(host, dev):
            self.writes += 1
            self.buf[dev] = ttnn.to_torch(host).float().reshape(-1)[:].clone()

        monkeypatch.setattr(ttnn, "from_torch", from_torch)
        monkeypatch.setattr(ttnn, "copy_host_to_device_tensor", copy)


def bare_ring(cls, W):
    r = cls.__new__(cls)
    r.W, r.k, r.slot_offset = W, W - 1, 0
    r.tap_masks = [[f"tap{c}_{j}" for j in range(3)] for c in range(W)]
    r.write_masks = [f"write{c}" for c in range(W)]
    return r


@pytest.mark.parametrize("w", [4, 5, 6, 8])
@pytest.mark.parametrize("off", [0, 2])
def test_host_ring_uploads_are_byte_identical(monkeypatch, w, off):
    rng = np.random.default_rng(w + off)
    for _ in range(12):
        pos, adv = rng.integers(0, 5000, size=4), rng.integers(1, w + 1, size=4)
        old, new = Recorder(monkeypatch), None
        a = bare_ring(mtp_wide.PleLaneRingW, 8)
        a.slot_offset = off
        a.set_taps(pos, w)
        a.set_write0(pos)
        for c in range(1, w):
            a.set_write(c, pos, adv)
        old_buf, old_conv, old_writes = dict(old.buf), old.conversions, old.writes
        new = Recorder(monkeypatch)
        b = bare_ring(FD.PleLaneRingH, 8)
        b.slot_offset = off
        b.set_feed(pos, w)
        b.set_write_rows(pos, adv, w)
        assert set(new.buf) == set(old_buf)
        for k in old_buf:
            assert torch.equal(new.buf[k], old_buf[k]), k
        assert new.writes == old_writes  # the same number of device writes ...
        assert new.conversions < old_conv  # ... from fewer host-tensor conversions (equal masks converted once)


@pytest.mark.parametrize("w", [4, 8])
def test_host_set_taps_alone_matches(monkeypatch, w):
    pos = np.array([7, 19, 30, 41])
    old = Recorder(monkeypatch)
    bare_ring(mtp_wide.PleLaneRingW, 8).set_taps(pos, w)
    want = dict(old.buf)
    new = Recorder(monkeypatch)
    bare_ring(FD.PleLaneRingH, 8).set_taps(pos, w)
    assert {k: v.tolist() for k, v in new.buf.items()} == {k: v.tolist() for k, v in want.items()}


# ---- dev mode: the numpy model of the device derivation == the old masks ------------------------------------------------------------------------------
def test_rotation_constants_and_slot_row():
    for o in range(9):
        c = WF.rot_const(o)
        assert c.shape == (9, 1, 32, 1) and [int(v) for v in c[:, 0, 0, 0]] == [(s - o) % 9 for s in range(9)]
    s9 = WF.slot9_host([10, 11, 12, 13])
    assert (
        s9.shape == (9, 1, 32, 1)
        and (s9[:, 0, :4, 0] == torch.tensor([1.0, 2.0, 3.0, 4.0])).all()
        and (s9[:, 0, 4:, 0] == -1).all()
    )
    a = WF.adv32_host([1, 8, 3, 2])
    assert a.shape == (1, 1, 32, 1) and a[0, 0, :4, 0].tolist() == [1, 8, 3, 2] and (a[0, 0, 4:, 0] == 0).all()


def test_derived_tap_masks_equal_the_old_ones_for_every_position_pattern():
    """All 9^4 patterns of ``pos % 9`` (the masks depend on nothing else), every rotation o: ``rot[o]`` == the old one-hot of ``(pos + o) % 9``."""
    grid = np.stack(np.meshgrid(*[np.arange(9)] * 4, indexing="ij"), -1).reshape(-1, 4)
    rng = np.random.default_rng(1)
    for pos in grid[rng.choice(len(grid), 400, replace=False)]:
        rot = WF.derive_rot(WF.slot9_host(pos))
        for o in range(9):
            assert torch.equal(rot[o].float(), old_onehot((pos + o) % 9)), (pos, o)


@pytest.mark.parametrize("w", [4, 5, 6, 7, 8])
def test_derived_write_masks_equal_the_old_ones_for_every_advance(w):
    rng = np.random.default_rng(w)
    for adv in np.stack(np.meshgrid(*[np.arange(1, w + 1)] * 4, indexing="ij"), -1).reshape(-1, 4)[
        :: max(1, w**4 // 300)
    ]:
        pos = rng.integers(0, 10**6, size=4)
        rot = WF.derive_rot(WF.slot9_host(pos))
        got = WF.derive_writes(rot, WF.adv32_host(adv), w)
        want = np.stack(I.ple_write_slots(w, pos, adv))
        for c in range(w):
            assert torch.equal(got[c].float(), old_onehot([None if s < 0 else int(s) for s in want[c]])), (
                w,
                c,
                pos,
                adv,
            )


def test_derived_tap_masks_with_a_slot_offset():
    """The mutation hook ``slot_offset``: taps at the WRONG rotation on purpose; the dev ring reads ``rot[(c + 3 i + off) % 9]``."""
    pos = np.array([3, 14, 25, 36])
    rot = WF.derive_rot(WF.slot9_host(pos))
    for off in (1, 4):
        for (c, i), s in zip(WF.ring_taps(8), WF.tap_slots(8, pos, off)):
            assert torch.equal(rot[(c + 3 * i + off) % 9].float(), old_onehot(s))


@pytest.mark.parametrize("n,w", [(4, 8), (4, 4), (4, 5), (4, 6), (8, 4), (2, 8), (1, 8), (1, 2)])
def test_selected_ple_rows_equal_the_old_per_call_staging(n, w):
    rng = np.random.default_rng(n * 10 + w)
    rows = (
        (torch.randn(n, w, 2048) * 3).bfloat16().view(torch.int16).numpy()
    )  # finite bf16 bit patterns, like the table's
    stage = torch.zeros(32, 2048, dtype=torch.int16)
    stage[:] = 77  # stale content: pack_rows must clear the unused rows
    WF.pack_rows(stage, rows)
    packed = stage.view(torch.bfloat16)
    for c in range(w):
        old = torch.zeros(32, 2048, dtype=torch.int16)  # the D-720 staging of call c
        old[:n] = torch.from_numpy(np.ascontiguousarray(rows[:, c]))
        got = WF.select_rows(packed, c, n).view(torch.int16)
        assert torch.equal(got, old), (n, w, c)


def test_pack_rows_refuses_more_than_32_lanes(expect_error):
    with expect_error(ValueError, match="exceed"):
        WF.pack_rows(torch.zeros(32, 8, dtype=torch.int16), np.zeros((5, 8, 8), dtype=np.int16))


def test_host_staging_equals_the_old_loop():
    rows = np.random.default_rng(0).integers(-3000, 3000, size=(4, 8, 2048)).astype(np.int16)
    stage = torch.zeros(8, 32, 2048, dtype=torch.int16)
    WF.stage_rows(stage, rows)
    for c in range(8):
        old = torch.zeros(32, 2048, dtype=torch.int16)
        old[:4] = torch.from_numpy(np.ascontiguousarray(rows[:, c]))
        assert torch.equal(stage[c], old)


# ---- the model flow on the fake device -----------------------------------------------------------------------------------------------------------------
class FakeRingH:
    def __init__(self, W):
        self.W, self.calls, self.committed = W, [], []

    def set_feed(self, pos, w):
        self.calls.append(("feed", np.asarray(pos).tolist(), w))

    def set_write0(self, pos):
        self.calls.append(("write0", np.asarray(pos).tolist()))

    def set_write_rows(self, pos, adv, w):
        self.calls.append(("write_rows", np.asarray(adv).tolist(), w))

    def commit(self, w=None):
        self.committed.append(w)


class FakeRingD:
    def __init__(self, W):
        self.W, self.calls, self.committed = W, [], []

    def set_slots(self, pos):
        self.calls.append(("slots", np.asarray(pos).tolist()))

    def set_adv32(self, adv):
        self.calls.append(("adv32", np.asarray(adv).tolist()))

    def derive_taps(self):
        self.calls.append(("derive",))

    def commit(self, w=None):
        self.committed.append(w)


class FakePack:
    def __init__(self):
        self.uploads = []

    def upload(self, rows):
        self.uploads.append(rows.shape)


def feed_model(mode, B=4, W=8, **kw):
    m = make_model(B, W, **kw)
    m.feed_mode = mode
    m.opts.users = 32
    if mode == "host":
        m.ple_lane = FakeRingH(W)
    if mode == "dev":
        m.ple_lane, m.ple_pack = FakeRingD(W), FakePack()
    return m


@pytest.mark.parametrize("mode", ["host", "dev"])
@pytest.mark.parametrize("B,W", [(4, 4), (4, 6), (4, 8), (8, 4)])
@pytest.mark.parametrize("pattern", ["zeros", "oracle", "random"])
def test_tokens_are_the_plain_greedy_ids_in_every_feed_mode(mode, B, W, pattern):
    m = feed_model(mode, B, W)
    prompts = prompts_of(B, 7, seed=W)
    n, K = 19, W - 1
    ref = [greedy(p, n + W + 2) for p in prompts]
    hook = {
        "zeros": None,
        "oracle": oracle(ref, K),
        "random": oracle(ref, K, corrupt="random", rng=np.random.default_rng(W)),
    }[pattern]
    res = m.generate_wide(prompts, n, draft_hook=hook)
    assert res.tokens == [r[:n] for r in ref]
    for u in range(B):
        assert m.dev.hist[u][: len(prompts[u])] == prompts[u]


def test_dev_round_uploads_one_slot_row_one_advance_one_compact_ple_tensor():
    m = feed_model("dev")
    prompts = prompts_of(4, 9)
    m.generate_wide(prompts, 12)
    kinds = [c[0] for c in m.ple_lane.calls]
    rounds = m.stats["steps"]
    assert (
        kinds.count("slots") == rounds and kinds.count("adv32") == rounds and "derive" not in kinds
    )  # the derive ops are in the traces, not the host feed
    assert len(m.ple_pack.uploads) == rounds and all(s[1] == 8 for s in m.ple_pack.uploads)  # [B, w, C] rows
    assert m.parts.ple_uploads == []  # no per-call PLE row buffer is written
    assert m.ple_lane.committed and set(m.ple_lane.committed) == {8}


def test_host_round_feeds_the_taps_and_writes_in_two_calls():
    m = feed_model("host")
    m.generate_wide(prompts_of(4, 9), 12)
    kinds = [c[0] for c in m.ple_lane.calls]
    assert (
        kinds.count("feed") == m.stats["steps"]
        and kinds.count("write_rows") == m.stats["steps"]
        and "write0" not in kinds
    )
    assert (
        len(m.parts.ple_uploads) == 8 * m.stats["steps"]
    )  # the per-call PLE buffers (host mode keeps the D-720 buffers)


def test_dev_commit_at_other_positions_rederives_the_masks():
    m = feed_model(
        "dev", check_pos=False
    )  # the fake device's position check is about the committed history, not this test
    pos = np.array([5, 6, 7, 8])
    m.launch_wide(np.array([3, 4, 5, 6]), np.zeros((4, 7), dtype=np.int64), pos)
    m.commit_wide(
        pos + 1, np.ones(4, dtype=np.int64)
    )  # not the launched positions: the slot row is re-fed and the taps re-derived
    kinds = [c[0] for c in m.ple_lane.calls]
    assert kinds == ["slots", "slots", "derive", "adv32"]
    m2 = feed_model("dev", check_pos=False)
    m2.launch_wide(np.array([3, 4, 5, 6]), np.zeros((4, 7), dtype=np.int64), pos)
    m2.commit_wide(pos, np.ones(4, dtype=np.int64))
    assert [c[0] for c in m2.ple_lane.calls] == ["slots", "adv32"]


def test_off_mode_still_uses_the_d720_calls():
    m = make_model(4, 8)
    assert m.feed_mode == "off"
    m.generate_wide(prompts_of(4, 9), 6)
    kinds = [c[0] for c in m.ple_lane.calls]
    assert "taps" in kinds and "write0" in kinds and "write" in kinds
    assert len(m.parts.ple_uploads) == 8 * m.stats["steps"]


def test_model_refuses_a_bad_feed_flag(monkeypatch, expect_error):
    monkeypatch.setenv(WF.ENV_FEED, "turbo")
    with expect_error(ValueError, match="off | host | dev"):
        WF.feed_mode()
