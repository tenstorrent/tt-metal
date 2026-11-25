# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Image-aware prefix-cache keys, the standard vLLM way (vLLM v1 ``kv_cache_utils._gen_mm_extra_hash_keys``): a block that overlaps an image placeholder range carries the image identifier
(``mm_feature.identifier``) in its hash, blocks without an image are plain token blocks, ``cache_salt`` enters the first block only. Our chains hash the token array itself, so the identifier is
put into the KEY TOKENS: every token of an image span is replaced by one negative value derived from the identifier. The equivalence classes are those of vLLM's per-block extra keys and the
substitution is independent of the chunk size (512 here; any chunk of another prefill, e.g. 10,240), so every user of a chain (paged device cache, host snapshot store, other ports) shares it.

``mm`` everywhere = [(offset, length, identifier)] sorted by offset: vLLM's ``mm_position.offset`` / ``.length`` and ``identifier`` of each image of the request (all of them, also the ones whose
pixels vLLM stripped because they lie inside the prefix hit). The image token id in plain text (the literal) is an ordinary token: spans come from vLLM, never from a token search.
Pure numpy / hashlib: importable without a device.
"""

import hashlib

import numpy as np


def span_value(identifier):
    """one negative int64 per image identifier (never equals a vocabulary id)."""
    d = hashlib.sha256(b"mm\x00" + str(identifier).encode()).digest()[:7]
    return -1 - int.from_bytes(d, "little")


def normalize(mm):
    """-> sorted [(offset, length, identifier)] with ints, or None when the request has an image without an identifier (it cannot be keyed: bypass)."""
    out = []
    for e in mm or ():
        o, n, ident = int(e[0]), int(e[1]), (e[2] if len(e) > 2 else None)
        if ident is None:
            return None
        out.append((o, n, ident))
    return sorted(out)


def key_tokens_from_mm(tokens, mm):
    """-> int64 key tokens (a copy; ``tokens`` itself, as int64, when there are no spans) or None (an image without identifier). A span that crosses the end of ``tokens`` is substituted up to the end."""
    t = np.asarray(tokens).reshape(-1)
    t = t if t.dtype == np.int64 else t.astype(np.int64)
    spans = normalize(mm)
    if spans is None:
        return None
    if not spans:
        return t
    t = t.copy()
    for o, n, ident in spans:
        if o < t.shape[0]:
            t[o : o + n] = span_value(ident)
    return t


def salt_bytes(cache_salt):
    """vLLM ``request.cache_salt`` (str / bytes / None) -> the bytes ``apc_paged.Chain`` feeds first."""
    if not cache_salt:
        return b""
    return cache_salt if isinstance(cache_salt, bytes) else str(cache_salt).encode()


def inside(spans, b):
    """does a span (offset, length, ...) strictly contain position b (offset < b < offset + length)?"""
    return any(o < b < o + n for o, n, *_ in spans or ())


def snap_hit(hit, mm, grid):
    """Largest multiple of ``grid`` <= ``hit`` that is not strictly inside an image span (repeat: moving to a chunk boundary below a span may land inside an earlier one)."""
    h = int(hit) // grid * grid
    spans = list(mm or ())
    again = True
    while again and h > 0:
        again = False
        for o, n, *_ in spans:
            if o < h < o + n:
                h, again = int(o) // grid * grid, True
    return h


def dead_mask(mm, n):
    """bool [n]: positions < n inside an image span (the Engram history holds DEAD there, like the live path's ``token_mask``)."""
    m = np.zeros(int(n), dtype=bool)
    for o, ln, *_ in mm or ():
        if o < n:
            m[o : o + ln] = True
    return m


def cut_end_spans(spans, end, align=1):
    """``vision_state.cut_end`` with the spans given by vLLM (no token search): the largest piece end <= ``end`` (a multiple of ``align`` once moved) that does not cut a span."""
    c, again = int(end), True
    while again:
        again = False
        for o, n, *_ in spans or ():
            if o < c < o + n:
                c, again = o // align * align, True
    return c
