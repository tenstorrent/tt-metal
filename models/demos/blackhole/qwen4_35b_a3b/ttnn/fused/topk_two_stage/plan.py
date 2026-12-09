# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""TK2 host plan and device-semantics model (no ttnn, no torch: host tests run without a device).

Two-stage top-512 of the indexer score rows (P5.2): stage 1 ranks every 16,384-column segment of a row on its own core under the lane's live bound,
stage 2 ranks the S * 512 candidates and translates their slots back to columns.  The functions below mirror, integer for integer, what the kernels in
``kernels/`` do (reader bound derivation, empty / ragged / partial segments, row dealing, writer translation) so that
``tests/test_topk_two_stage_no_device.py`` and the host mutants can pin them; the ranking itself (``rank``) is a model of the fused body whose tie rule is
a parameter until the silicon planted-ties fixture pins it (``TIE_RULES``).
"""

from __future__ import annotations

import numpy as np

K = 512  # the one wired LLK window (also the chunk width)
SEG = 16384  # segment width = 32 chunks = the fused body's maximum
FUSED_MAX_CHUNKS = 32
SENT = 0xFFFFFFFF
TIE_RULES = (
    "asc",
    "desc",
)  # among equal scores the LOWER / HIGHER index ranks first; the device rule is pinned by the planted-ties window


def n_segments(width: int, seg: int = SEG) -> int:
    """Segments of a ``width``-column row (the last one is ragged: 64 columns at every tier >= 128K, W = tier // 4 + 64)."""
    assert width >= K and seg % K == 0 and seg // K <= FUSED_MAX_CHUNKS, (width, seg)
    return -(-width // seg)


def user_len(valid: int, width: int) -> int:
    """The reader's per-user bound: ``min(max(valid, min(K, width)), width)`` (kernel ``tk2_user_len``, cap = the row width)."""
    cap = int(width)
    return min(max(int(valid), min(K, cap)), cap)


def seg_live(valid: int, s: int, width: int, seg: int = SEG) -> int:
    """Live columns of segment ``s``: ``clamp(user_len - s * seg, 0, seg)`` (the last segment holds at most ``width - s * seg``)."""
    v = user_len(valid, width) - s * seg
    return min(max(v, 0), seg)


def chunks(live: int) -> tuple[int, int]:
    """(chunk count, tail elements) the reader pushes for a segment row with ``live`` columns; an empty segment is ONE synthesized -inf chunk of K."""
    if live == 0:
        return 1, K
    n = -(-live // K)
    return n, live - (n - 1) * K


def reader_rows(valid, width: int, seg: int = SEG):
    """Per segment row (user-major ``u * S + s``): ``dict(page, byte_off, live, n_chunks, tail, synth)`` of what the stage-1 reader reads (seg_in_row mode, bf16)."""
    S = n_segments(width, seg)
    out = []
    for u, v in enumerate(valid):
        for s in range(S):
            live = seg_live(v, s, width, seg)
            n, tail = chunks(live)
            out.append(dict(page=u, byte_off=s * seg * 2, live=live, n_chunks=n, tail=tail, synth=live == 0))
    return out


def deal(rows: int, cores: int, strided: bool = True):
    """(start, count, stride) per core: strided = core c takes rows c, c + n, c + 2n ... (n = min(cores, rows)); else contiguous blocks, the first rows % cores one longer."""
    if not strided:
        base, extra = divmod(rows, cores)
        out, start = [], 0
        for c in range(cores):
            n = base + (c < extra)
            out.append((start, n, 1))
            start += n
        return out
    n = min(cores, rows)
    return [(c, -(-(rows - c) // n), n) for c in range(n)] + [(0, 0, 1)] * (cores - n)


def dealt_rows(deal_list):
    """Row ids per core, in order, for a ``deal`` result."""
    return [[st + i * sd for i in range(n)] for st, n, sd in deal_list]


def rank(values, ids, k: int = K, rule: str = "asc"):
    """The fused body as a model: unique ``(value, id)`` keys ranked value-desc, then id by ``rule``; -inf survivors get id SENT.  ``ids`` are the entries' own ids."""
    values = np.asarray(values, dtype=np.float64)
    ids = np.asarray(ids, dtype=np.int64)
    tie = ids if rule == "asc" else -ids
    o = np.lexsort((tie, -values))[:k]
    v, i = values[o], ids[o]
    i = np.where(np.isneginf(v), SENT, i)  # a -inf survivor carries the sentinel
    return v, i


def stage1(row, valid: int, seg: int = SEG, rule: str = "asc"):
    """Candidate tables ``(vals1, ids1)`` of one row, ``[S * K]`` each, user-major (segment s at columns s * K); ids are segment-local; dead slots are (-inf, SENT)."""
    w = len(row)
    S = n_segments(w, seg)
    vals1 = np.full(S * K, -np.inf)
    ids1 = np.full(S * K, SENT, dtype=np.int64)
    for s in range(S):
        live = seg_live(valid, s, w, seg)
        if live == 0:
            continue
        part = np.asarray(row[s * seg : s * seg + live], dtype=np.float64)
        v, i = rank(part, np.arange(live), K, rule)
        vals1[s * K : s * K + len(v)], ids1[s * K : s * K + len(v)] = v, i
    return vals1, ids1


def translate(slots, ids1, seg: int = SEG):
    """The stage-2 writer: candidate slot v -> ``(v // K) * seg + ids1[v]`` (SENT stays SENT)."""
    out = np.full(len(slots), SENT, dtype=np.int64)
    for j, v in enumerate(slots):
        if v != SENT and ids1[v] != SENT:
            out[j] = (v // K) * seg + ids1[v]
    return out


def tk2(row, valid: int, seg: int = SEG, rule: str = "asc"):
    """Two-stage top-512 of one row: ``(values, ids)``; ids are global columns, SENT for a -inf survivor."""
    vals1, ids1 = stage1(row, valid, seg, rule)
    v, slots = rank(vals1, np.arange(len(vals1)), K, rule)
    return v, translate(slots, ids1, seg)


def single_stage(row, valid: int, rule: str = "asc"):
    """The reference: one ranking of the live prefix ``[0, user_len)`` (what a fused single-stage body would return)."""
    w = len(row)
    n = user_len(valid, w)
    return rank(np.asarray(row[:n], dtype=np.float64), np.arange(n), K, rule)


def check_topk(row, valid: int, vals, ids, k: int = K):
    """Acceptance of one (values, ids) answer against the live prefix: (values_ok, set_ok, exact_asc, exact_desc).

    values_ok: the answer's value multiset equals the true top-k values (bitwise as bf16-representable floats); set_ok: every id strictly above the cut value
    is present and the ids at the cut value are distinct members of the tied class (ties may resolve either way); exact_*: the id sequence equals the
    single-stage model under that tie rule.
    """
    w = len(row)
    n = user_len(valid, w)
    live = np.asarray(row[:n], dtype=np.float64)
    tv = np.sort(live)[::-1][:k]
    ids = np.asarray(ids, dtype=np.int64)
    fin = ids != SENT
    assert fin.sum() == 0 or ids[fin].max() < n, "an id beyond the live prefix"
    got = np.where(fin, live[np.where(fin, ids, 0)], -np.inf)
    values_ok = bool(np.array_equal(np.sort(got)[::-1], tv)) and bool(
        np.array_equal(np.asarray(vals, dtype=np.float64), got)
    )
    cut = tv[-1]
    above = set(np.flatnonzero(live > cut).tolist())
    got_set = [int(x) for x in ids[fin]]
    tied = set(np.flatnonzero(live == cut).tolist())
    set_ok = (
        len(got_set) == len(set(got_set))
        and above <= set(got_set)
        and all((g in above) or (g in tied) for g in got_set)
        and (len(got_set) == min(k, n) or not np.isfinite(cut))
    )
    ex = {r: bool(np.array_equal(np.asarray(single_stage(row, valid, r)[1]), ids)) for r in TIE_RULES}
    return values_ok, set_ok, ex["asc"], ex["desc"]
