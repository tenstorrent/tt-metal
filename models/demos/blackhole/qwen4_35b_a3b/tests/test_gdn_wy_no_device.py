# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""R1b (K1 host side, ``ttnn/gdn_wy.py`` + ``GdnShard.mixer_wy``): ONE ``gdn_step`` launch per layer for all k + 1 rows, with a recording fake kernel (no device).

Checked: the argument list against b2-gdn's interface for B in {4, 8, 16} x k in {1, 2, 3} (roles, snapshots, rows / rpu, in-place state, no shift / copy / add programs),
the mixer_v2 / mixer_vk dispatch, the row limits, the capability probe, the commit's inputs (the same roles / snapshots lists), the flag read at call time."""
import pytest

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import gdn_wy
from models.demos.blackhole.qwen4_35b_a3b.ttnn import layer as L
from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step as gs

API = {"version": 1, "kwargs": ("rpu", "wextra", "snaps"), "max_rpu": 4, "enabled": True}


class N:
    def __init__(self, name):
        self.name = name


class Proj:
    shape = (1, 1, L.ROWS, 3136)

    def __init__(self, name="proj"):
        self.name = name


def _shard(rows, k, *, packed=None):
    """A GdnShard with the V2 (k = 1: ring + w2 + snap) or the Vk (k >= 2: ring + wk + snaps) role set, all fake tensors."""
    g = L.GdnShard.__new__(L.GdnShard)
    g.rows, g.ring = rows, [N("a"), N("b"), N("c"), N("w1")]
    g.state, g.snap, g.out, g.out2 = N("state"), N("S1"), N("out"), N("out2")
    g.taps, g.constants, g.norm, g.packed_taps = [], None, None, packed
    g.out_direct, g.out_mc = True, None
    if k == 1:
        g.w2 = N("w2")
    else:
        g.vk, g.k = object(), k
        g.wk = [N(f"w{j + 2}") for j in range(k)]
        g.snaps = [g.snap] + [N(f"S{j + 2}") for j in range(k - 1)]
    g.project = lambda block, *a, **kw: Proj()
    g.out_project = lambda *a, **kw: ("res", a, tuple(kw))
    return g


@pytest.fixture
def rec(monkeypatch):
    calls, other = [], []
    monkeypatch.setenv(gdn_wy.ENV, "1")
    monkeypatch.delenv(gs.ROWBASE_ENV, raising=False)
    monkeypatch.setattr(gs, "wy_api", lambda: API, raising=False)
    monkeypatch.setattr(
        gs,
        "run",
        lambda proj, hist, write, taps, consts, norm, state, out, **kw: calls.append(
            (proj, hist, write, state, out, kw)
        ),
    )
    monkeypatch.setattr(ttnn, "reshape", lambda t, shape, padded: ("view", t, tuple(shape), tuple(padded)))
    monkeypatch.setattr(ttnn, "copy", lambda *a, **k: other.append("copy"))
    monkeypatch.setattr(ttnn, "add", lambda *a, **k: other.append("add"))
    monkeypatch.setattr(ttnn, "deallocate", lambda *a, **k: other.append("dealloc"))
    return calls, other


CASES = [(b, k) for b in (4, 8, 16) for k in (1, 2, 3) if b * (k + 1) <= 32]


@pytest.mark.parametrize("B,k", CASES)
def test_one_launch_with_the_interface_of_b2_gdn(rec, B, k):
    calls, other = rec
    g = _shard(B, k)
    out = g.mixer_wy(object(), k + 1)
    assert len(calls) == 1 and other == ["dealloc"]  # ONE gdn_step launch; no shift / copy / add program
    (proj, hist, write, state, o, kw) = calls[0]
    assert (
        proj[0] == "view" and proj[2] == (1, 1, B * (k + 1), 3136) and proj[3] == (1, 1, L.ROWS, 3136)
    )  # logical rows B * r over the 32-row tile
    assert [h.name for h in hist] == [
        "a",
        "b",
        "c",
    ] and write.name == "w1"  # history read only, W1 the first write role
    assert state.name == "state" and o.name == "out"  # in place, gated rows to lane s * B + u of the shard's own out
    assert kw["rows"] == B and kw["rpu"] == k + 1
    assert [w.name for w in kw["wextra"]] == [f"w{j}" for j in range(2, k + 2)]  # w2 .. w_r
    assert [s.name for s in kw["snaps"]] == [f"S{j}" for j in range(1, k + 1)]  # S_1 .. S_{r-1}
    assert out == ("res", (), ())  # straight into out_project, no merged tensor


def test_packed_taps_pass_through(rec):
    calls, _ = rec
    _shard(4, 2, packed=N("packed")).mixer_wy(object(), 3)
    assert calls[0][5]["packed_taps"].name == "packed"
    calls.clear()
    _shard(4, 2).mixer_wy(object(), 3)
    assert "packed_taps" not in calls[0][5]


def test_mixer_v2_and_mixer_vk_dispatch_to_the_launch_only_when_the_flag_is_on(rec, monkeypatch, expect_error):
    calls, _ = rec
    _shard(4, 1).mixer_v2(object())
    _shard(4, 2).mixer_vk(object())
    assert [c[5]["rpu"] for c in calls] == [2, 3]
    monkeypatch.setenv(
        gdn_wy.ENV, "0"
    )  # read at CALL time: the same code now takes the old chain (its first op is shift.up)

    class OldChain(Exception):
        pass

    def up(p):
        raise OldChain

    g = _shard(4, 1)
    g.shift = type("S", (), {"up": staticmethod(up)})()
    g._run = lambda *a, **k: None
    with expect_error(OldChain):
        g.mixer_v2(object())
    assert len(calls) == 2  # and no new launch was recorded


@pytest.mark.parametrize("B,r", [(16, 3), (8, 5), (4, 1), (32, 2), (11, 3)])
def test_row_limits_are_loud(rec, B, r, expect_error):
    with expect_error(ValueError):
        _shard(B, 1 if r == 2 else 2).mixer_wy(object(), r)


def test_capability_probe(rec, monkeypatch, expect_error):
    calls, _ = rec
    monkeypatch.delattr(gs, "wy_api")  # the kernel is not in the tree
    with expect_error(NotImplementedError, match="QWEN4_GDN_WY"):
        _shard(4, 1).mixer_wy(object(), 2)
    monkeypatch.setattr(gs, "wy_api", lambda: dict(API, kwargs=("rpu", "wextra")), raising=False)  # snaps missing
    with expect_error(NotImplementedError, match="snaps"):
        _shard(4, 1).mixer_wy(object(), 2)
    monkeypatch.setattr(gs, "wy_api", lambda: dict(API, max_rpu=2), raising=False)  # r above the kernel's max
    with expect_error(NotImplementedError):
        _shard(4, 2).mixer_wy(object(), 3)
    assert calls == []  # nothing launched


def test_flag_values_and_rowbase_conflict(rec, monkeypatch, expect_error):
    monkeypatch.setenv(gdn_wy.ENV, "2")
    with expect_error(ValueError, match="0 or 1"):
        gdn_wy.enabled()
    monkeypatch.setenv(gdn_wy.ENV, "1")
    monkeypatch.setenv(gs.ROWBASE_ENV, "1")
    with expect_error(ValueError, match="ROWBASE"):
        _shard(4, 1).mixer_wy(object(), 2)


def test_role_and_snapshot_counts_must_match_r(rec, expect_error):
    with expect_error(ValueError, match="extra write roles"):
        _shard(4, 2).mixer_wy(object(), 2)  # a k = 2 shard asked for r = 2


def test_commit_inputs_are_the_lists_the_launch_filled(rec):
    """The where-chain commit reads ``snaps[m - 1]`` for advance m: exactly the S_m the launch's ``snaps`` list receives (same objects)."""
    calls, _ = rec
    g = _shard(4, 3)
    g.mixer_wy(object(), 4)
    assert all(a is b for a, b in zip(calls[0][5]["snaps"], g.snaps)) and calls[0][5]["wextra"] == g.wk
