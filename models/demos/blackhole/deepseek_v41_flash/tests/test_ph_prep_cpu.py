# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""lane rf-phost L4 option 2 / DSV41_PH_PREP (p_views prep_rebuild, attention carry_ids_at cache): host tables prepared ahead of a bind
are used only for exactly the pages / key slots they were made from, and the views after a prepared rebuild equal an unprepared one bit
for bit (the store CPU harness with the traced rebuild emulated); other pages miss and compute as before; the carry-id cache returns the
same values as computing them."""


import torch

from models.demos.blackhole.deepseek_v41_flash.tests.test_p_store_cpu import (  # noqa: F401 (fk: the fixture)
    SENT,
    _dmodel,
    _fake_bcast_sp,
    _fake_copy_multi,
    _fake_copy_runs,
    _fake_views,
    _into,
    _keys,
    _trace_emu,
    _vp_differ,
    _vp_request,
    _vp_views,
    fk,
)


def _build(fk, monkeypatch, prep):
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS
    from models.demos.blackhole.deepseek_v41_flash.tt import p_views as PV

    for k, v in (("DS41_STORE", "paged"), ("PONE_STORE_KEYS", "bf16"), ("PONE_STORE_IDS_DATA", "1"), ("PONE_STORE_REBUILD_BATCH", "1"),
                 ("PONE_STORE_REBUILD_KEY_PIECES", "1024,2048"), ("PONE_STORE_REBUILD_TRACE_PIECE", "1024"), ("PONE_STORE_VIEW_PREFIX", "0"),
                 ("PONE_STORE_REBUILD_TRACE", "1"), ("PONE_STORE_REBUILD_CALL_STATS", "1"), ("DSV41_PH_PREP", "1" if prep else "0")):  # fmt: skip
        monkeypatch.setenv(k, v)
    all_gather = _fake_views(fk, monkeypatch)
    monkeypatch.setattr(PS, "copy_runs", _fake_copy_runs(fk))
    monkeypatch.setattr(PS, "copy_multi", _fake_copy_multi(fk))
    tst, rec = _trace_emu(fk, monkeypatch)
    monkeypatch.setattr(PV, "gather_raw", rec(PV.gather_raw))
    monkeypatch.setattr(PS, "copy_runs", rec(PS.copy_runs))
    monkeypatch.setattr(PS, "copy_multi", rec(PS.copy_multi))
    for nm in ("typecast", "to_layout", "reshape", "embedding"):
        monkeypatch.setattr(fk, nm, rec(getattr(fk, nm)))
    g_tp, g_sp = (lambda t: all_gather(t, 2, 1)), _fake_bcast_sp(fk)
    d = _dmodel(fk, 2, True, max_ctx=8192, head_pos=1024)
    st = PS.PagedPStore(d, chunk_sizes=(1024,))
    kvc, kb = PV.KVCache(st), PV.BlockKeyCache(st, 1024, 8192)
    kvc.set_broadcast(g_sp)
    kb.set_gathers(g_tp, g_sp)
    for v in (kvc, kb):
        v.warm()
        v.warm_rebuild_all()
    kvc.set_broadcast_out(rec(_into(fk, g_sp)))
    kvc.warm_rebuild_trace()
    kb.set_gathers_out(rec(_into(fk, g_tp)), rec(_into(fk, g_sp)))
    kb.warm_rebuild_trace()
    st.attach_kv_cache(kvc)
    st.attach_key_block(kb)
    return st, kvc, kb


def _resume(fk, monkeypatch, prep, prep_pages=None, prep_user=None):
    """x cold on user 5, then a resume of user 5 at h (full deferred rebuild, drained); with ``prep``: the tables prepared first from
    ``prep_pages`` (default the user's own) -> (views < h, prepared pieces)"""
    from models.demos.blackhole.deepseek_v41_flash.tt import p_store as PS

    b, U, n, h = 5, 2, 8 * 1024, 6144 + 512
    st, kvc, kb = _build(fk, monkeypatch, prep)
    K = _keys(n, 1)
    _vp_request(fk, st, b, K, 0, n, 1024, "x", "x")
    for v in (kvc, kb):
        for L in v.buf:
            for k in v.view(L).d:
                v.view(L).d[k].fill_(SENT)
    if prep:
        pages = PS.user_page_row(st.pool, b) if prep_pages is None else prep_pages
        kvc.prep_rebuild(h, 0, pages, b // U)
        kb.prep_rebuild(h, 0, b % U if prep_user is None else prep_user)
    st.bind(b, None, h, n, defer_rebuild=True)
    while st.rebuild_step(4):
        pass
    got = st.stats.get("rb_pieces_prepared", 0)
    views = _vp_views(st, kvc, kb, h)
    st.finish()
    return views, got


def test_prepared_rebuild_equals_unprepared(fk, monkeypatch):
    ref, n0 = _resume(fk, monkeypatch, prep=False)
    got, n1 = _resume(fk, monkeypatch, prep=True)
    assert n0 == 0 and n1 > 0
    assert not _vp_differ(got, ref)


def test_other_pages_or_user_miss(fk, monkeypatch):
    """tables prepared for other pages / another user's key slots are not used (content key), and the views are still exact"""
    ref, _ = _resume(fk, monkeypatch, prep=False)
    got, n1 = _resume(fk, monkeypatch, prep=True, prep_pages=torch.arange(64) + 100, prep_user=0)
    assert n1 == 0
    assert not _vp_differ(got, ref)
