# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Per-device row-id vectors of the F1 prefill scatter ``kv_quant_rows`` (W2) and the history reader ``kv_gather_rows`` (R1) (P2 M3, b5-model ``p2/P2_F1_CPU_SPEC_v2.md`` s1; numpy only).

Tests: ``tests/test_kv_ids_no_device.py`` (independent re-derivation from ``pool.table``, 15 builder mutants) and the cross-check against ``kv_quant_ref.chunk_row_ids`` / ``history_row_ids``.

P1 runs ONE SPMD prefill program on all chips; the pool of a request lives on its OWNER pair's chips only.  P1 keeps the other pair's pool rows intact with an owner-flag blend on bf16 values, which cannot run on e4m3
bytes, so W2 / R1 take their row ids as a DEVICE-RESIDENT per-device u32 vector (uploaded like ``BlockMapTable``, ``mesh_slices.PerDevice``) and the non-owner devices are pointed at rows nobody reads as KV (writes) /
at an all-zero page (reads).  ``own`` = the per-device 0/1 owner flags (``prefill.sp4_dev.qsa_own_flags`` / ``flags_for``: device d is an owner iff its chip // 2 is the lane's pair; explicit flags accepted).

                 owner devices                                                   non-owner devices
  W2 write  ``rm.rows(user, p0 + arange(t))``, the padded tail rows [t, tp) -> page 0   rows of page 0 (SCRATCH): ``i % 128`` (repeats across pages of 128 are harmless: page 0 is never read as KV by an owner pair)
  R1 read   ``rm.read_rows(user, arange(lk))`` (unmapped -> the ZERO row)               rows of page 1 (ZERO): ``i % 128`` (never written by anything; V / K bytes 0x00 = e4m3 0.0, and on a FRESH K-split pool the ones
                                                                                          columns are 0x38 (``kv_pool.create`` zeroes only ``zero_rows``; every byte is 0 after a ``reset``); always FINITE)

``check_*`` re-derive the invariants (spec v2 s1 (i)-(iv)) from the ids alone; ``write_ids`` / ``read_ids`` run them, so a wrong id never reaches an upload.
"""

from __future__ import annotations

import numpy as np

from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, SCRATCH, ZERO

U32_MAX = 2**32 - 1


def scratch_rows(n: int, start: int = 0) -> np.ndarray:
    """``n`` rows of the scratch page, distinct within a window of ``PAGE``."""
    return SCRATCH * PAGE + (int(start) + np.arange(n, dtype=np.int64)) % PAGE


def zero_rows(n: int) -> np.ndarray:
    """``n`` rows of the zero page (what a non-owner device gathers)."""
    return ZERO * PAGE + np.arange(n, dtype=np.int64) % PAGE


def _flags(own) -> list[bool]:
    flags = [bool(f) for f in own]
    if not flags:
        raise ValueError("no devices")
    return flags


def _u32(ids: np.ndarray) -> np.ndarray:
    ids = np.asarray(ids, dtype=np.int64)
    if ids.size and (ids.min() < 0 or ids.max() > U32_MAX):
        raise ValueError(f"row id outside uint32: [{ids.min()}, {ids.max()}]")
    return ids.astype(np.uint32)


def page_of(ids) -> np.ndarray:
    return np.asarray(ids, dtype=np.int64) // PAGE


def write_ids(rm, own, user: int, p0: int, t: int, tp: int, n_rows: int) -> list[np.ndarray]:
    """W2 ids per device, each uint32 [tp]: rows [0, t) of the chunk are real (positions p0 .. p0 + t - 1), rows [t, tp) are the pad of the SDPA / tile chunk.  ``rm.rows`` is strict: an unmapped page raises.
    ``n_rows`` (the pool's row count) is REQUIRED: the kernels have no bounds guard, an id >= rows would silently read / write another buffer (audit F-5).
    """
    flags = _flags(own)
    if not 0 < t <= tp:
        raise ValueError(f"chunk of {t} real rows padded to {tp}")
    mine = np.concatenate([rm.rows(user, p0 + np.arange(t)), scratch_rows(tp - t, t)])
    sink = scratch_rows(tp)
    ids = [_u32(mine if o else sink) for o in flags]
    check_write_ids(ids, flags, rm, user, p0, t, tp, n_rows)
    return ids


def read_ids(rm, own, user: int, lk: int, n_rows: int) -> list[np.ndarray]:
    """R1 ids per device, each uint32 [lk]: owner devices ``rm.read_rows`` (positions past the mapped pages read the ZERO row), non-owner devices the zero page.  ``n_rows`` (the pool's row count) is REQUIRED (see ``write_ids``)."""
    flags = _flags(own)
    if lk <= 0:
        raise ValueError(f"history of {lk} rows")
    mine = rm.read_rows(user, np.arange(lk))
    sink = zero_rows(lk)
    ids = [_u32(mine if o else sink) for o in flags]
    check_read_ids(ids, flags, rm, user, lk, n_rows)
    return ids


def _fail(msg: str):
    raise ValueError(f"row ids: {msg}")


def check_write_ids(ids, own, rm, user, p0, t, tp, n_rows=None) -> None:
    """(i) no W2 id of any device is on the zero page or on a draft page (only pages 0 and >= the reserved count); (ii) non-owner ids only on page 0; (iv-owner) the real rows are exactly ``rm.rows``, the pad rows page 0, all distinct
    within the real rows; every id < ``n_rows`` (the pool's rows) when given."""
    flags = _flags(own)
    want = rm.rows(user, p0 + np.arange(t))
    for d, (v, o) in enumerate(zip(ids, flags)):
        v = np.asarray(v)
        if v.dtype != np.uint32 or v.shape != (tp,):
            _fail(f"device {d}: dtype {v.dtype} shape {v.shape}, want uint32 ({tp},)")
        pg = page_of(v)
        if n_rows is not None and int(v.max()) >= n_rows:
            _fail(f"device {d}: id {int(v.max())} >= pool rows {n_rows}")
        if (
            (pg > SCRATCH) & (pg < rm.pool.reserved)
        ).any():  # the zero page and the draft pages: only the decode writer ever writes a draft row
            _fail(f"device {d}: a write id on the zero page or a draft page")
        if o:
            if not np.array_equal(v[:t].astype(np.int64), want):
                _fail(f"device {d} (owner): real rows differ from the page table rows")
            if (page_of(v[t:]) != SCRATCH).any():
                _fail(f"device {d} (owner): padded rows not on page 0")
            if len(set(v[:t].tolist())) != t:
                _fail(f"device {d} (owner): duplicate real row ids")
        elif (pg != SCRATCH).any():
            _fail(f"device {d} (non-owner): a write id outside page 0")


def check_read_ids(ids, own, rm, user, lk, n_rows=None) -> None:
    """(iii) non-owner R1 ids only on page 1; owner ids are ``rm.read_rows``; every id < ``n_rows`` when given."""
    flags = _flags(own)
    want = rm.read_rows(user, np.arange(lk))
    for d, (v, o) in enumerate(zip(ids, flags)):
        v = np.asarray(v)
        if v.dtype != np.uint32 or v.shape != (lk,):
            _fail(f"device {d}: dtype {v.dtype} shape {v.shape}, want uint32 ({lk},)")
        if n_rows is not None and int(v.max()) >= n_rows:
            _fail(f"device {d}: id {int(v.max())} >= pool rows {n_rows}")
        if o:
            if not np.array_equal(v.astype(np.int64), want):
                _fail(f"device {d} (owner): rows differ from read_rows")
        elif (page_of(v) != ZERO).any():
            _fail(f"device {d} (non-owner): a read id outside the zero page")


def check_users_disjoint(write_ids_by_user: dict, own, owner_dev: int) -> None:
    """(iv) the owner device's real write rows of different users never overlap (``write_ids_by_user``: user -> (ids of the owner device, t))."""
    seen: dict[int, int] = {}
    for user, (ids, t) in write_ids_by_user.items():
        for r in np.asarray(ids)[:t].tolist():
            if seen.setdefault(r, user) != user:
                _fail(f"row {r} written by users {seen[r]} and {user}")
