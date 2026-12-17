# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""rel7's side of image prompts prefilled on P (pone PLAN section J; P's side: models/demos/deepseek_v41_flash_d_p/tt/vision_p.py).

What the P prefill path in this process does for a request with images, the same semantics as rel7's own prefill:
  * tower: rel7's DSV41Vision + VisionBook, built by ``init_vision`` on the model's mesh with the MODEL's CCLManager (vision bug 1: a second
    CCLManager created after the model's persistent L1 corrupted the all-reduces). ``tower_update`` runs ``update_many`` for the step BEFORE P's chunk,
    after a ``synchronize_device`` when P returned with work in flight (the mixed-batch hang theory: tower collectives interleaved with in-flight prefill
    collectives);
  * piece ends: a piece never ends inside an image span (``piece_end``: VisionBook only places spans that end at or before the piece's end; a piece cut
    inside a span is shortened to the grid boundary below the span; nothing to compute when that is not past its start). P chunks INSIDE a piece may split
    a span: ``chunk_vis`` slices the user's VisionSeq exactly as ``VisionSeq.window`` does;
  * cache (rel7 parity, coordinator 12-03): with image keys (DSV41_APC_IMG_KEYS=1, TT_MM_PREFIX_KEYS=1: rel7's catalog) an image request resumes at a
    hit like text, the image identity in the block keys (apc track); the cached range is never recomputed, so its stripped pixels are not needed.
    A hit P cannot honour while pixels were stripped is handed back (``prepare_step``'s rejected rows -> cancel_model_hit). Without image keys an
    image request is bound ``nocommit`` (never resumed, never published) and the plugin skips vLLM's prefix cache for it;
  * Engram DEAD / zero rows and bias_vl: P's side, from the chunk's VisChunk.
Pure host code: importable without a device (tests/test_p_vision_cpu.py).
"""

import os

from models.demos.blackhole.deepseek_v41_flash.tt import image_keys as IK

# the piece-end grid for P (a piece cut inside a span ends on a multiple of it); TODO(store): P's resume grid once the paged store fixes it
P_PIECE_ALIGN = int(os.environ.get("DSV41_P_PIECE_ALIGN", "512"))


def piece_end(spans, end, align=None, tokens=None, grids=None, vbook=None):
    """the largest piece end <= ``end`` that does not cut an image span, moved to a multiple of ``align`` when it moves. ``spans``: vLLM's
    [(offset, length, identifier)] of ALL images of the request (authoritative: a literal image token in the text is not an image); without spans (an
    old plugin) the VisionBook's token search on ``tokens`` / ``grids`` (rel7's fallback)."""
    a = int(P_PIECE_ALIGN if align is None else align)
    if spans:
        return IK.cut_end_spans(spans, end, align=a)
    if vbook is not None and grids is not None and tokens is not None:
        return vbook.cut_end(tokens, end, grids, align=a)
    return int(end)


def chunk_vis(seq, start, n):
    """the P chunk [start, start + n) of a user with VisionSeq ``seq`` (None: no image so far) -> vision_p.VisChunk"""
    from models.demos.deepseek_v41_flash_d_p.tt.vision_p import VisChunk

    return VisChunk.from_seq(seq, int(start), int(n))


def is_image_request(mm_spans=None, pixel_values=None):
    """a request with images: vLLM placeholder spans (all images, also those whose pixels vLLM stripped) or pixels"""
    return bool(mm_spans) or pixel_values is not None


def img_keys_on():
    """rel7's ``DSV41_APC_IMG_KEYS`` (its catalog: 1): image requests keyed by image identifier in the prefix cache (rel7 parity, pone PLAN J
    final design: they resume at a hit like text, the image identity in the block keys - the apc track). 0: image requests served cold.
    """
    return os.environ.get("DSV41_APC_IMG_KEYS", "0") == "1"


def bind_policy(mm_spans=None, pixel_values=None):
    """-> {"nocommit": bool, "may_resume": bool} for the request's binding in the paged store / APC. Image requests with image keys
    (DSV41_APC_IMG_KEYS=1, rel7's catalog): commit and resume like text (keyed by image identifier and salt). Without image keys: nocommit and never
    resumed (served cold). Text: commit and resume."""
    img = is_image_request(mm_spans, pixel_values)
    keyed = img and img_keys_on()
    return {"nocommit": img and not keyed, "may_resume": (not img) or keyed}


def needs_stripped_pixels(start, spans, grids, live):
    """Would P compute an image position whose pixels vLLM did not send? vLLM strips the pixels of the images inside its prefix hit (the leading
    spans: ``len(spans) - len(grids)`` of them; all of them when no pixels came). That is fine when P resumes at the hit (``start`` = the hit: the
    cached range is never recomputed) and wrong when P computes from below the end of such a span (a lost hit recomputed from 0 would read the
    placeholder ids: the 10-31 bug). Only a NEW request (``live`` False) is checked: vLLM hits happen at a request's start.
    """
    if not spans or live:
        return False
    n_px = 0 if grids is None else len(grids)
    stripped = sorted(spans)[: max(0, len(spans) - n_px)]
    return any(int(o) + int(n) > int(start) for o, n, *_ in stripped)


def drain_gate_on() -> bool:
    """DSV41_PFOPT_DRAIN_GATE=1: ``tower_update`` waits for P's in-flight chunks only when a request of the step carries pixels (default off)"""
    return os.environ.get("DSV41_PFOPT_DRAIN_GATE", "0") == "1"


def tower_update(vbook, requests, mm_spans=None, mesh_device=None, p_inflight=False, sync=None):
    """the step's tower work, before P's chunk: ``vbook.update_many(requests, mm_spans)`` -> {user: VisionSeq or None}. ``p_inflight``: P returned with
    work still enqueued (an early return / queued read-backs): the device is synchronized first (``sync`` or ttnn.synchronize_device(mesh_device)).
    """
    if not requests:
        return {}
    if p_inflight and drain_gate_on() and not any(r[3] is not None for r in requests):
        # update_many runs the tower (its collectives) only for rows with pixels: a text-only step issues none, so P's chunks may stay in flight
        p_inflight = False
    if p_inflight:
        if sync is not None:
            sync()
        else:
            import ttnn

            ttnn.synchronize_device(mesh_device)
    return vbook.update_many(requests, mm_spans=mm_spans or None)


def prepare_step(
    vbook,
    items,
    rows_mm,
    mm_spans=None,
    salts=None,
    hit_rows=(),
    live_users=(),
    align=None,
    p_inflight=False,
    sync=None,
    mesh_device=None,
    log=None,
):
    """rel7's per-step vision work (generator_vllm._prefill_interleaved, the vbook block) for a step whose pieces P computes, in one call.
    ``items`` [(user, tokens [>= end], start, end)] of the step; ``rows_mm`` [(pixel_values, grids) or (None, None)] per item (``_mm_row``);
    ``mm_spans`` {user: [(offset, length, identifier)]} (``_mm_spans``); ``salts`` [cache_salt or None] per item; ``hit_rows``: item indices that
    start on a prefix hit; ``live_users``: users with a request already in progress (their vision state stays).
    ``items`` carry the EFFECTIVE starts (a prefix hit the store honours starts at the hit; a lost one at 0).
    -> (items with piece ends cut so no piece ends inside an image span, skipped item indices (nothing to compute before the image),
        rejected item indices (a hit P cannot honour while vLLM stripped the pixels of images P would then compute: the caller cancels the model
        hit - prefix_hooks.cancel_model_hit - and has the scheduler restart the request at 0 with all its pixels; never answered from placeholder
        ids), {user: VisionSeq} of the users with images so far). Raises when a request carries images and there is no tower (DSV41_VISION=0).
    """
    items = list(items)
    if any(pv is not None for pv, _ in rows_mm) and vbook is None:
        raise ValueError("a request carries images but the server was started without image input (DSV41_VISION=1)")
    skipped, rejected = set(), set()
    if vbook is None:
        return items, skipped, rejected, {}
    mm_spans = mm_spans or {}
    live_users = set(live_users)
    for i, (p, t, st, e) in enumerate(items):
        pv, gr = rows_mm[i]
        if needs_stripped_pixels(st, mm_spans.get(p), gr if pv is not None else None, p in live_users):
            rejected.add(i)
            if log is not None:
                log(
                    f"P vision: user {p} piece [{st}, {e}): images inside vLLM's prefix hit have no pixels and P would compute them: hit rejected"
                )
            continue
        if pv is None:
            continue
        cut = piece_end(mm_spans.get(p), e, align=align, tokens=t, grids=gr, vbook=vbook)
        if cut < e:
            if log is not None:
                log(
                    f"P vision: piece [{st}, {e}) of user {p} ends inside an image span: {'nothing to compute before the image' if cut <= st else f'shortened to [{st}, {cut})'}"
                )
            if cut <= st:
                skipped.add(i)
            else:
                items[i] = (p, t, st, cut)
    for (
        i
    ) in (
        hit_rows
    ):  # (a prefix hit starts a NEW request at start > 0: the user's previous vision state must not survive)
        if i < len(items) and items[i][2] > 0 and items[i][0] not in live_users:
            vbook.drop(items[i][0])
    try:  # (P_VIS device path: wave slots live for their requests; this step's tower output is handed to P by its wave_sink)
        from models.demos.deepseek_v41_flash_d_p.tt import vision_p as _vp

        if _vp.ACTIVE is not None:  # (the wave slots of images no live request holds any more are free again)
            _vp.ACTIVE.new_step(live_keys=live_image_keys(vbook))
    except ImportError:
        pass
    reqs = [
        (p, t, e, rows_mm[i][0], rows_mm[i][1], st, None if salts is None else salts[i])
        for i, (p, t, st, e) in enumerate(items)
        if i not in skipped and i not in rejected
    ]
    seqs = tower_update(vbook, reqs, mm_spans, mesh_device=mesh_device, p_inflight=p_inflight, sync=sync)
    return items, skipped, rejected, {p: s for p, s in seqs.items() if s is not None}


def live_image_keys(vbook):
    """the content keys of the images every live VisionSeq of ``vbook`` holds (P_VIS: their wave slots stay)"""
    out = set()
    for seq in (getattr(vbook, "seqs", None) or {}).values():
        for k in (getattr(seq, "ckeys", None) or ()) if seq is not None else ():
            if k is not None:
                out.add(k)
    return out


def check_shared_ccl(vision, model):
    """vision bug 1: the tower must run on the model's own CCLManager (no second manager after the model's persistent L1)"""
    ccl = getattr(vision, "ccl", None)
    assert ccl is getattr(model, "ccl", None), "the vision tower must share the model's CCLManager (m.ccl)"
