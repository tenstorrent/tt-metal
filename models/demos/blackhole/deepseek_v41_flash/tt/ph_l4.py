# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""lane rf-phost L4 option 2 (DSV41_PH_L4, default off, read per step; with DSV41_PH_PREP=1): the NEXT request's host-only bind work runs
inside the current step's final wait.

A P step with a final piece blocks in ``backend.first`` while the device runs that piece (~150-200 ms). Nothing here touches the device or
any device state: for each queued request it looks its APC hit up (the index, no pins, no reservation), reads the pages the hit's chain
holds, and has the store's read views prepare the host tensors of that request's view rebuild (p_views prep_rebuild, DSV41_PH_PREP): the
pieces' id / runs tables and the key groups' tables, kept under their content key. When the request binds (as without the switch, after
the wait) its rebuild finds the tables of exactly its pages and skips their host work; any other pages (a lost hit, an evicted block, a
cross-row hit) miss the key and compute them as before. The same bytes reach the device in the same order: exact by construction.

Queue entries come from ``queue`` (the P-only harness: the next request of a queue; the served path: the plugin's waiting head).
``run_pending`` is called by PPrefill.run right before ``first``."""

import os
import time

import torch

_Q = {}  # id(pp) -> [(user, key tokens, total, size)]


def on():
    return os.environ.get("DSV41_PH_L4", "0") == "1"


def queue(pp, user, tokens, total, size=None):
    """the next request's host prep, run in the next final wait of ``pp`` (PPrefill)"""
    _Q.setdefault(id(pp), []).append((int(user), tokens, int(total), size))


def pending(pp):
    return list(_Q.get(id(pp), ()))


def hit_pages(idx, tokens, total, row, salt=b""):  # noqa: D401
    """(hit tokens, page ids of the hit's chain on mesh row ``row``) as the index's lookup finds them now; no pins (a lookup)"""
    from models.demos.blackhole.deepseek_v41_flash.tt import apc_paged as AP

    n = int(total)
    top = max(n - idx.margin, 0)
    digests = AP.Chain(idx.chunk, salt).extend(AP._as_i64(tokens), top).digests
    with idx._lock:
        hit, blocks = idx._lookup_row(int(row), digests, n, None)
        pages = [p for b in blocks for p in b.pages]
    return int(hit), torch.as_tensor(pages, dtype=torch.long)


def prep_one(pp, user, tokens, total, size=None):
    """one request's host prep (no device op). -> dict(h, pieces) or None (no APC / no hit / views not traced)"""
    b = getattr(pp.backend, "inner", pp.backend)
    apc = getattr(getattr(pp.backend, "apc", None), "idx", None)
    st = getattr(b, "store", None)
    if apc is None or st is None or getattr(st, "kv_cache", None) is None:
        return None
    u = int(user)
    row = u // int(st.U)
    h, pages = hit_pages(apc, tokens, total, row)
    if h <= 0:
        return None
    n = 0
    kv = st.kv_cache
    if hasattr(kv, "prep_rebuild"):
        n += kv.prep_rebuild(h, 0, pages, row)
    kb = st.key_blocks.get(int(size)) if size is not None and getattr(st, "key_blocks", None) else st.key_block
    if kb is not None and hasattr(kb, "prep_rebuild"):
        n += kb.prep_rebuild(h, 0, u % int(st.U))
    return dict(h=h, pieces=n)


_DONE = {}  # id(pp) -> {rid: monotonic time prepared}


def candidates(pp, n=None, max_age=None):
    """(served path, no explicit queue) the next requests to prepare: the waiting requests the scheduler handed to the APC hook
    (DSV41_ADMIT_PREHASH's prepare_model_hit, recorded under DSV41_PH_L4), oldest first, not yet bound to P, not prepared already, at
    most DSV41_PH_L4_N (default 2), none older than DSV41_PH_L4_AGE s (default 120). -> [(rid, key tokens, total, salt)]
    """
    n = int(os.environ.get("DSV41_PH_L4_N", "2")) if n is None else int(n)
    max_age = float(os.environ.get("DSV41_PH_L4_AGE", "120")) if max_age is None else float(max_age)
    hook = getattr(getattr(pp.backend, "apc", None), "hook", None)
    handed = list((getattr(hook, "__dict__", {}).get("_ph_handed") or {}).items())
    done = _DONE.setdefault(id(pp), {})
    now = time.monotonic()
    for rid in [r for r, t in done.items() if now - t > max_age]:
        done.pop(rid, None)
    out = []
    for rid, (t, total, tokens, salt) in handed:
        if len(out) >= n:
            break
        if now - t > max_age or rid in done or pp.lc.user_of(rid) is not None:
            continue
        kt = hook._key_tokens_cached(rid, tokens, total, None, salt)
        if kt is None:
            continue
        out.append((rid, kt, int(total), salt))
    return out


def prep_auto(pp, rid, kt, total, salt):
    """one handed request's host prep on its deepest hit row: the KV pieces of that row's chain, the key pieces for every free user
    of the row (the user is placed at admission). -> dict(h, row, pieces) or None"""
    from models.demos.blackhole.deepseek_v41_flash.tt import apc_paged as AP

    b = getattr(pp.backend, "inner", pp.backend)
    idx = getattr(getattr(pp.backend, "apc", None), "idx", None)
    st = getattr(b, "store", None)
    if idx is None or st is None or getattr(st, "kv_cache", None) is None:
        return None
    best = (0, -1)
    for ri in range(int(idx.rows)):
        h, pages = hit_pages(idx, kt, total, ri, salt=AP._salt_of(salt))
        if h > best[0]:
            best = (h, ri, pages)
    if best[0] <= 0:
        return None
    h, row, pages = best
    n = st.kv_cache.prep_rebuild(h, 0, pages, row) if hasattr(st.kv_cache, "prep_rebuild") else 0
    kb = st.key_block
    U = int(st.U)
    if kb is not None and hasattr(kb, "prep_rebuild"):
        for j in range(U):
            if pp.lc.life(row * U + j) is None:
                n += kb.prep_rebuild(h, 0, j)
    return dict(h=h, row=row, pieces=n)


def run_pending(pp):
    """the queued requests' host prep (the harness), else the handed candidates' (the served path). -> [(user or rid, h, pieces, ms)]"""
    q = _Q.pop(id(pp), [])
    if not q:
        out = []
        for rid, kt, total, salt in candidates(pp):
            t0 = time.perf_counter()
            try:
                got = prep_auto(pp, rid, kt, total, salt)
            except Exception as e:  # noqa: BLE001 - a prep is a hint
                got = None
                pp.stats["ph_l4_failed"] = pp.stats.get("ph_l4_failed", 0) + 1
                if pp.stats["ph_l4_failed"] == 1:
                    pp.log(f"pone: DSV41_PH_L4 prep failed ({type(e).__name__}: {e}); the bind computes its tables")
            _DONE.setdefault(id(pp), {})[rid] = time.monotonic()
            ms = 1e3 * (time.perf_counter() - t0)
            pp.stats["ph_l4_preps"] = pp.stats.get("ph_l4_preps", 0) + int(got is not None)
            pp.stats["ph_l4_ms"] = pp.stats.get("ph_l4_ms", 0.0) + ms
            out.append((rid, None if got is None else got["h"], None if got is None else got["pieces"], round(ms, 2)))
        if out:
            pp.ph_l4_last = out
        return out
    out = []
    for u, tokens, total, size in q:
        t0 = time.perf_counter()
        try:
            got = prep_one(pp, u, tokens, total, size)
        except Exception as e:  # noqa: BLE001 - a prep is a hint: the bind computes everything itself on a miss
            got = None
            pp.stats["ph_l4_failed"] = pp.stats.get("ph_l4_failed", 0) + 1
            if pp.stats["ph_l4_failed"] == 1:
                pp.log(f"pone: DSV41_PH_L4 prep failed ({type(e).__name__}: {e}); the bind computes its tables")
        ms = 1e3 * (time.perf_counter() - t0)
        pp.stats["ph_l4_preps"] = pp.stats.get("ph_l4_preps", 0) + int(got is not None)
        pp.stats["ph_l4_ms"] = pp.stats.get("ph_l4_ms", 0.0) + ms
        out.append((u, None if got is None else got["h"], None if got is None else got["pieces"], round(ms, 2)))
    if out:
        pp.ph_l4_last = out
    return out
