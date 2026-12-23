# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""lane rf-phost L2, DSV41_PH_VLIN (default off; with PONE_STORE_VIEW_PREFIX=1): the views' content remembers the APC chain its rows came
from, so a resume whose src shares an ancestor with the views' request keeps the common rows (a sibling: the same parent's prefix, as a
repeated prefix of a P-only bench, or two turns branching from one record). Every case: the views after the bind equal a full rebuild's,
bit for bit (the store CPU harness: rows are a function of the tokens and the computation). Off: the sibling rebuilds in full."""

import pytest
import torch

from models.demos.blackhole.deepseek_v41_flash.tests.test_p_store_cpu import (  # noqa: F401 (fk: the fixture)
    _keys,
    _vp_differ,
    _vp_full_rebuild,
    _vp_request,
    _vp_store,
    _vp_views,
    fk,
)

S = 1024


def _setup(fk, monkeypatch, vlin, batch="1"):
    monkeypatch.setenv("PONE_STORE_VIEW_PREFIX", "1")
    monkeypatch.setenv("DSV41_PH_VLIN", "1" if vlin else "0")
    st, kvc, kbs = _vp_store(fk, monkeypatch, batch)
    return st, kvc, kbs[1024]


def _ref(fk, monkeypatch, st, kvc, kb, user, keys, h):
    got = _vp_views(st, kvc, kb, h)
    ref = _vp_full_rebuild(fk, monkeypatch, st, kvc, kb, user, keys, h, S)
    return _vp_differ(got, ref)


@pytest.mark.parametrize("batch", ["0", "1"])
@pytest.mark.parametrize("vlin", [False, True])
@pytest.mark.parametrize("h", [4 * 1024, 5 * 1024 + 512])
def test_sibling_keeps_the_parent_prefix(fk, monkeypatch, batch, vlin, h):
    """x cold; a resumes from x at h (new suffix); b resumes from x at h (another suffix): b's src (x) is not the views' request (a).
    VLIN: a's chain holds (x, h) -> b keeps [0, h) floored to each view's unit; off: a full rebuild. Views == the full rebuild either way.
    """
    n = 7 * 1024
    st, kvc, kb = _setup(fk, monkeypatch, vlin, batch)
    Kx = _keys(n, 1)
    _vp_request(fk, st, 5, Kx, 0, n, S, "x", "x")
    Ka = _keys(n + 1024, 2, Kx, h)
    _vp_request(fk, st, 5, Ka, h, n + 1024, S, "a", "x")
    assert kvc.content.rid == "a" and (kvc.content.lin == (("x", h),)) == vlin
    Kb = _keys(n + 1024, 3, Kx, h)
    stats = _vp_request(fk, st, 5, Kb, h, h, S, "b", "x")
    if vlin:
        assert stats["rebuild_kv_from"] == h // 512 * 512 and stats["rebuild_keys_from"] == h // 2048 * 2048, stats
    else:
        assert stats["rebuild_kv_from"] == 0 and stats["rebuild_keys_from"] == 0, stats
    assert not _ref(fk, monkeypatch, st, kvc, kb, 5, Kb, h)


@pytest.mark.parametrize("h2", [5 * 1024, 6 * 1024])
def test_common_rows_capped_by_the_branch_point(fk, monkeypatch, h2):
    """the views hold a (branched from x at h1, ran to n); b resumes from x at h2 > h1 on user 6 (whose pool holds x's rows: the same
    computation): rows [h1, h2) of the views are a's own, not x's -> only [0, h1) kept, and the views == the full rebuild
    """
    n, h1 = 8 * 1024, 4 * 1024
    st, kvc, kb = _setup(fk, monkeypatch, True)
    Kx = _keys(n, 1)
    _vp_request(fk, st, 6, Kx, 0, n, S, "x", "x")
    _vp_request(fk, st, 5, Kx, 0, n, S, "x", "x")
    Ka = _keys(n, 2, Kx, h1)
    _vp_request(fk, st, 5, Ka, h1, n, S, "a", "x")
    assert kvc.content.rid == "a" and kvc.content.lin == (("x", h1),)
    Kb = _keys(n, 3, Kx, h2)
    stats = _vp_request(fk, st, 6, Kb, h2, h2, S, "b", "x")
    assert stats["rebuild_kv_from"] == h1 and stats["rebuild_keys_from"] == h1, stats
    assert not _ref(fk, monkeypatch, st, kvc, kb, 6, Kb, h2)


def test_chain_of_two_resumes(fk, monkeypatch):
    """x -> a (from x at h1) -> c (from a at h2 > h1, the views now hold c); d resumes from x at h1: c's chain is ((a, h2), (x, h1)) -> keeps h1"""
    n, h1, h2 = 8 * 1024, 2 * 1024, 4 * 1024
    st, kvc, kb = _setup(fk, monkeypatch, True)
    Kx = _keys(n, 1)
    _vp_request(fk, st, 5, Kx, 0, n, S, "x", "x")
    Ka = _keys(n, 2, Kx, h1)
    _vp_request(fk, st, 5, Ka, h1, n, S, "a", "x")
    Kc = _keys(n, 3, Ka, h2)
    _vp_request(fk, st, 5, Kc, h2, n, S, "c", "a")
    assert kvc.content.rid == "c" and kvc.content.lin == (("a", h2), ("x", h1))
    Kd = _keys(n, 4, Kx, h1)
    stats = _vp_request(fk, st, 5, Kd, h1, h1, S, "d", "x")
    assert stats["rebuild_kv_from"] == h1 and stats["rebuild_keys_from"] == h1, stats
    assert not _ref(fk, monkeypatch, st, kvc, kb, 5, Kd, h1)


def test_other_lineage_still_full(fk, monkeypatch):
    """the views hold a (from x); b resumes from y (same tokens up to h, computed apart: other bytes) -> no common ancestor, full rebuild"""
    n, h = 7 * 1024, 4 * 1024
    st, kvc, kb = _setup(fk, monkeypatch, True)
    Kx = _keys(n, 1)
    _vp_request(fk, st, 6, Kx, 0, n, S, "y", "y", salt=1)
    _vp_request(fk, st, 5, Kx, 0, n, S, "x", "x")
    Ka = _keys(n, 2, Kx, h)
    _vp_request(fk, st, 5, Ka, h, n, S, "a", "x")
    Kb = _keys(n, 3, Kx, h)
    stats = _vp_request(fk, st, 6, Kb, h, h, S, "b", "y")
    assert stats["rebuild_kv_from"] == 0 and stats["rebuild_keys_from"] == 0, stats
    assert not _ref(fk, monkeypatch, st, kvc, kb, 6, Kb, h)


def test_content_prefix_unit():
    """ViewContent.prefix: the lineage path only with a chain given, capped by the content's end and the common ancestor's rows"""
    from models.demos.blackhole.deepseek_v41_flash.tt.p_views import ViewContent

    k = torch.arange(100, dtype=torch.int64)
    c = ViewContent(k, 80, "a", (("x", 40), ("r", 10)))
    assert c.prefix(k, 90, "x", "src") == 0  # (no chain: as before)
    assert c.prefix(k, 90, "x", "src", lin=(("x", 1 << 62),)) == 40
    assert c.prefix(k, 30, "x", "src", lin=(("x", 1 << 62),)) == 30
    assert c.prefix(k, 90, "b", "src", lin=(("b", 1 << 62), ("r", 60))) == 10
    assert c.prefix(k, 90, "b", "src", lin=(("b", 1 << 62), ("a", 50))) == 50
    assert c.prefix(k, 90, "z", "src", lin=(("z", 1 << 62),)) == 0
    k2 = k.clone()
    k2[20] = -1
    assert c.prefix(k2, 90, "x", "src", lin=(("x", 1 << 62),)) == 20  # (the keys check still applies)
