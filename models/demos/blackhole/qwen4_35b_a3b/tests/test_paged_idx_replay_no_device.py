# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: ``PagedIdx`` under the 4-slice build (``mesh_slices.MeshSlices.built_unit``): every layer unit is built K times (K - 1 throw-away COLLECT passes, then the REAL pass) with ONE shared ``PagedIdx``.  The device uploads must be
the same call for call in every pass (``UploadMismatch`` otherwise): a collect pass uploads the pool and the S1 score buffer exactly as the real pass does, but registers no pool and memoizes nothing; ``check_replay`` (at ``freeze``)
compares the allocation log of every pass.  The model build with the flag on died on the mock mesh with ``UploadMismatch: upload #21: slice 0 (KV pool) != slice 1 (score buffer)`` before this (the first collect pass made the score upload
and memoized, every later pass skipped it) and would have died in ``alloc_pool`` ("12 pools requested") next.

    env -u TT_VISIBLE_DEVICES TT_METAL_MOCK_CLUSTER_DESC_PATH=<umd descriptors>/blackhole_P150.yaml python -m pytest --confcutdir=tests tests/test_paged_idx_replay_no_device.py
"""

import re
from types import SimpleNamespace

import pytest

import ttnn
from models.demos.blackhole.qwen4_35b_a3b.ttnn import mesh_slices as ms
from models.demos.blackhole.qwen4_35b_a3b.ttnn import paged_idx as pi

LAYERS, LANES, WIDTH = 11, 8, 4096
PASSES = (("collect", 1), ("collect", 2), ("collect", 3), ("build",))


class Fake:
    """What ``paged_idx`` reads of the installed ``MeshSlices`` (``.mode`` / ``.k``) and a recorder for ``ttnn.from_torch``."""

    def __init__(self):
        self.mode, self.k, self.uploads = None, 0, {}

    def enter(self, p):
        self.mode, self.k = p[0], (p[1] if len(p) > 1 else 0)
        return p

    def from_torch(self, t, **kw):
        p = ("collect", self.k) if self.mode == "collect" else (self.mode,)
        self.uploads.setdefault(p, []).append(tuple(t.shape))
        return SimpleNamespace(tag=p, shape=tuple(t.shape), n=len(self.uploads[p]))


def expect(exc, match):
    return pytest.raises(exc, match=match)  # allow-pytest.raises: no repo-level fixture under --confcutdir


@pytest.fixture
def replay(monkeypatch):
    f = Fake()
    monkeypatch.setattr(ttnn, "from_torch", f.from_torch)
    monkeypatch.setattr(ms, "ACTIVE", f)
    return f


def mk(layers=LAYERS):
    return pi.PagedIdx(SimpleNamespace(n_pages=762), layers=layers)


def build_unit(pidx, f, passes=PASSES, lanes=LANES, width=WIDTH):
    """One layer unit built the 4-slice way (mesh_slices.built_unit): the collect passes first, the real pass last; returns the real pass's (pool, score)."""
    out = None
    for p in passes:
        f.enter(p)
        pool, score = pidx.alloc_pool("mesh"), pidx.score_buf("mesh", lanes, width)
        out = (pool, score)
    f.mode = None
    return out


def build_model(pidx, f, **kw):
    return [build_unit(pidx, f, **kw) for _ in range(pidx.layers)]


def test_collect_passes_register_nothing_and_the_real_pass_keeps_the_registry_and_the_memo(replay):
    pidx = mk()
    units = build_model(pidx, replay)
    assert len(pidx.pools) == LAYERS and all(
        t.tag == ("build",) for t in pidx.pools
    )  # only real pools; no throw-away pool is kept alive
    assert [id(a) for a in pidx.pools] == [id(u[0]) for u in units]
    assert (
        pidx._score[1].tag == ("build",) and pidx._score[1] is units[0][1]
    )  # the memo is the real pass's tensor of the FIRST unit
    assert all(u[1] is pidx._score[1] for u in units[1:])  # every later unit's real pass reuses it
    pidx.check_replay()


def test_every_pass_issues_the_same_upload_sequence(replay):
    pidx = mk()
    build_model(pidx, replay)
    seq = replay.uploads
    assert set(seq) == set(PASSES)
    real = seq[("build",)]
    assert real == [(762, 1, 32, 128), (LANES, 1, 1, WIDTH)] + [(762, 1, 32, 128)] * (
        LAYERS - 1
    )  # the score buffer once, at the first unit
    for p in PASSES[:3]:
        assert seq[p] == real, p  # call for call (what mesh_slices checks as UploadMismatch)


def test_the_replay_log_has_one_event_per_allocation_in_every_pass(replay):
    pidx = mk()
    build_model(pidx, replay)
    assert set(pidx._replay) == set(PASSES)
    real = pidx._replay[("build",)]
    assert (
        len(real) == 2 * LAYERS
        and real[0] == ("pool", 762)
        and real[1] == ("score", (LANES, WIDTH), "upload")
        and real[3] == ("score", (LANES, WIDTH), "memo")
    )
    assert all(pidx._replay[p] == real for p in PASSES[:3])


def test_a_collect_pass_never_hits_the_pool_limit_the_real_pass_still_does(replay):
    pidx = mk(layers=2)
    build_model(pidx, replay)
    assert len(pidx.pools) == 2
    replay.enter(("collect", 1))
    pidx.alloc_pool("mesh")  # a collect pass of a third unit: fine (nothing registered)
    replay.enter(("build",))
    with expect(RuntimeError, match="3 pools requested, the model has 2 QSA layers"):
        pidx.alloc_pool("mesh")


def test_a_collect_pass_with_an_empty_memo_uploads_and_drops_it(replay):
    pidx = mk()
    replay.enter(("collect", 1))
    t = pidx.score_buf("mesh", LANES, WIDTH)
    assert t.tag == ("collect", 1) and pidx._score is None and replay.uploads[("collect", 1)] == [(LANES, 1, 1, WIDTH)]
    replay.enter(("build",))
    r = pidx.score_buf("mesh", LANES, WIDTH)
    assert pidx._score[1] is r and r.tag == ("build",)


def test_a_wrong_score_shape_is_still_refused_in_every_pass(replay):
    pidx = mk()
    build_unit(pidx, replay)
    for p in PASSES:
        replay.enter(p)
        with expect(RuntimeError, match="score buffer is"):
            pidx.score_buf("mesh", LANES + 1, WIDTH)


@pytest.mark.parametrize("p", PASSES[:3])
@pytest.mark.parametrize("unit,field", [(0, 1), (3, 1), (5, 0), (10, 1)])
def test_check_replay_raises_with_the_layer_and_the_allocation_index_when_a_pass_diverges(replay, p, unit, field):
    pidx = mk()
    build_model(pidx, replay)
    i = 2 * unit + field
    real = pidx._replay[("build",)]
    pidx._replay[p][i] = ("pool", 1) if real[i][0] == "score" else ("score", (LANES, WIDTH), "memo")
    with expect(RuntimeError, match=re.escape(f"replay pass {p!r}") + rf".*allocation #{i} \(QSA layer {unit}\)"):
        pidx.check_replay()


def test_check_replay_raises_when_a_pass_made_fewer_allocations(replay):
    pidx = mk()
    build_model(pidx, replay)
    del pidx._replay[("collect", 2)][-2:]
    with expect(RuntimeError, match=r"replay pass \('collect', 2\) made 20 allocations, the real pass 22"):
        pidx.check_replay()


def test_freeze_runs_the_replay_check(replay):
    pidx = mk()
    build_model(pidx, replay)
    pidx._replay[("collect", 3)].append(("pool", 762))
    pidx.table, pidx.chains = object(), [object()] * LAYERS
    with expect(RuntimeError, match="replay pass"):
        pidx.freeze()
    assert not pidx.frozen


def test_without_a_replay_nothing_is_logged_and_the_flag_path_is_unchanged(monkeypatch):
    f = Fake()
    monkeypatch.setattr(ttnn, "from_torch", f.from_torch)
    monkeypatch.setattr(ms, "ACTIVE", None)
    f.mode = "build"  # an unrelated mode attribute: no ACTIVE replay, no pass
    pidx = mk(layers=2)
    a, b = pidx.alloc_pool("mesh"), pidx.alloc_pool("mesh")
    assert pidx.pools == [a, b] and pidx._replay == {}
    with expect(RuntimeError, match="3 pools requested"):
        pidx.alloc_pool("mesh")
    s = pidx.score_buf("mesh", LANES, WIDTH)
    assert pidx.score_buf("mesh", LANES, WIDTH) is s and pidx._score[1] is s
    pidx.check_replay()  # no-op


def test_between_passes_the_replay_is_not_a_pass(replay):
    pidx = mk()
    replay.mode = None
    pidx.alloc_pool("mesh")
    assert len(pidx.pools) == 1 and pidx._replay == {}


def test_mesh_slices_names_the_running_pass_and_install_publishes_itself(monkeypatch):
    assert ms.ACTIVE is None and ms.current_pass() is None
    obj = object.__new__(ms.MeshSlices)
    obj.chips, obj.mode, obj.k, obj._o_from_torch, obj._o_to_device = (0,), None, 0, None, None
    orig = (ttnn.from_torch, ttnn.to_device)
    try:
        obj.install()
        assert ms.ACTIVE is obj and ms.current_pass() is None
        obj.mode, obj.k = "collect", 2
        assert ms.current_pass() == ("collect", 2)
        obj.mode = "build"
        assert ms.current_pass() == ("build",)
    finally:
        obj.uninstall()
        ttnn.from_torch, ttnn.to_device = orig
    assert ms.ACTIVE is None and ms.current_pass() is None
