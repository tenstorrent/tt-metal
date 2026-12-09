# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the per-device row ids of the F1 prefill scatter W2 (``kv_quant_rows``) and the history reader R1 (``kv_gather_rows``) (P2 M3; b5-model ``p2/P2_F1_CPU_SPEC_v2.md`` s1).  No device, numpy only.

Loads ``ttnn/kv_ids.py`` by path (the mutants load damaged copies the same way).  Against REAL ``PairPool`` / ``PagedRows`` objects (shuffled free lists, several users per pair, both pairs):
* owner devices: W2 ids = the page-table rows of positions p0 .. p0 + t - 1, the padded tail on page 0; R1 ids = ``read_rows`` (past the mapped pages: the ZERO row); chunks that straddle pages, start on any page, end on a partial page;
* non-owner devices: W2 ids only on page 0, R1 ids only on page 1 (the zero page); 4 devices (either pair owns), an explicit single-pair flag list;
* the ids of two users on one pair never overlap; ids are uint32 and exact at 1M rows (past 2^20), and a pool smaller than the largest id is refused;
* every invariant check fails for a hand-corrupted id vector, and every MUTANT of the builders is caught by an independent re-derivation (the expectations here are computed from ``pool.table``, not from ``kv_ids``).
"""

import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from models.demos.blackhole.qwen4_35b_a3b.ttnn.kv_rows import PagedRows
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, SCRATCH, ZERO, PairPool, reserved_pages

SRC = Path(__file__).resolve().parent.parent / "ttnn" / "kv_ids.py"
LANES, CTX = 4, 4224  # 33 pages
OWN = {0: [1, 1, 0, 0], 1: [0, 0, 1, 1]}  # 4 devices: chips // 2 == pair


def load(path=SRC, name="kv_ids_draft"):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


ki = load()


def pair_rm(seed, tokens=(4224, 4097, 300, 128), lanes=LANES, ctx=CTX):
    pool = PairPool(reserved_pages(lanes) + lanes * (ctx // PAGE) + 40, lanes, ctx // PAGE, reserved_pages(lanes))
    np.random.default_rng(seed).shuffle(pool.free)
    for u, n in enumerate(tokens):
        pool.reserve(u, n)
    return PagedRows(pool, ctx)


def pages(ids):
    return np.asarray(ids, dtype=np.int64) // PAGE


CHUNKS = [  # (user, p0, t, tp): page-aligned starts (serving chunks), partial tails, single row, straddles
    (0, 0, 4096, 4096),
    (0, 4096, 128, 256),
    (1, 0, 3000, 3072),
    (1, 4096, 1, 32),
    (2, 0, 300, 320),
    (3, 0, 128, 128),
    (0, 128, 4000, 4096),  # starts mid-way on a page boundary of the chunk grid
    (1, 256, 3841, 4096),
]


def expected_write(rm, user, p0, t, tp, owner):
    pool = rm.pool
    real = np.array(
        [int(pool.table[user, (p0 + i) // PAGE]) * PAGE + (p0 + i) % PAGE for i in range(t)], dtype=np.int64
    )
    if owner:
        return np.concatenate([real, SCRATCH * PAGE + (t + np.arange(tp - t)) % PAGE])
    return SCRATCH * PAGE + np.arange(tp) % PAGE


def expected_read(rm, user, lk, owner):
    pool = rm.pool
    if not owner:
        return ZERO * PAGE + np.arange(lk) % PAGE
    out = []
    for pos in range(lk):
        pg = pos // PAGE
        out.append(int(pool.table[user, pg]) * PAGE + pos % PAGE if pg < pool.mapped[user] else ZERO * PAGE + PAGE - 1)
    return np.array(out, dtype=np.int64)


def must_raise(fn, match):
    """AssertionError unless ``fn`` raises ValueError mentioning ``match`` (the battery runs inside the mutant test, where any exception means 'caught')."""
    try:
        fn()
    except ValueError as e:
        if match not in str(e):
            raise AssertionError(f"raised {e!r}, wanted {match!r}") from e
        return
    raise AssertionError("did not raise ValueError")


def battery(m):
    """Everything the mutants must trip, written against ``m`` (a kv_ids module); expectations are independent of ``m``."""
    for pair in (0, 1):
        rm = pair_rm(3 + pair)
        for own in (OWN[pair], [1, 0], [1, 1]):
            for user, p0, t, tp in CHUNKS:
                ids = m.write_ids(rm, own, user, p0, t, tp, n_rows=rm.pool.n_pages * PAGE)
                assert len(ids) == len(own)
                for v, o in zip(ids, own):
                    assert v.dtype == np.uint32 and v.shape == (tp,)
                    assert np.array_equal(v.astype(np.int64), expected_write(rm, user, p0, t, tp, bool(o)))
            for user, lk in [(0, 4224), (1, 4224), (2, 512), (3, 1024), (2, 4096), (0, 128)]:
                ids = m.read_ids(rm, own, user, lk, n_rows=rm.pool.n_pages * PAGE)
                for v, o in zip(ids, own):
                    assert v.dtype == np.uint32 and v.shape == (lk,)
                    assert np.array_equal(v.astype(np.int64), expected_read(rm, user, lk, bool(o)))
    rm = pair_rm(5)
    top = int(rm.rows(0, np.arange(4096)).max())
    huge = SimpleNamespace(rows=lambda u, pos: np.asarray(pos) + 2**32, pool=SimpleNamespace(reserved=1, lanes=1))
    for bad, match in (
        (
            lambda: m.write_ids(rm, OWN[0], 3, 0, 256, 256, n_rows=rm.pool.n_pages * PAGE),
            "unmapped page",
        ),  # user 3 holds one page: rows past it are unmapped
        (lambda: m.write_ids(rm, OWN[0], 0, 0, 300, 256, n_rows=rm.pool.n_pages * PAGE), "padded to 256"),  # t > tp
        (lambda: m.write_ids(rm, OWN[0], 0, 0, 0, 32, n_rows=rm.pool.n_pages * PAGE), "padded to 32"),
        (lambda: m.write_ids(rm, [], 0, 0, 1, 32, n_rows=rm.pool.n_pages * PAGE), "no devices"),
        (
            lambda: m.write_ids(rm, OWN[0], 0, 0, 4096, 4096, n_rows=top),
            "pool rows",
        ),  # pool smaller than the largest id
        (lambda: m.read_ids(rm, OWN[0], 0, 4224, n_rows=PAGE * 4), "pool rows"),
        (lambda: m.read_ids(rm, OWN[0], 0, 0, n_rows=rm.pool.n_pages * PAGE), "history of 0"),
        (
            lambda: m.write_ids(huge, [1], 0, 0, 4, 32, n_rows=2**40),
            "outside uint32",
        ),  # an id above 2^32 - 1 is never silently wrapped
    ):
        must_raise(bad, match)
    # a read past the table of a lane (padded history tail) is the ZERO row, never an error
    v = m.read_ids(rm, OWN[0], 3, 1024, n_rows=rm.pool.n_pages * PAGE)[0].astype(np.int64)
    assert (v[PAGE:] == ZERO * PAGE + PAGE - 1).all() and (pages(v[:PAGE]) == rm.pool.table[3, 0]).all()


def test_the_builders_match_an_independent_derivation():
    battery(ki)


def test_n_rows_is_required_by_both_builders(expect_error):
    """audit F-5: the kernels have no bounds guard, so a caller cannot skip the pool-row check by omitting it."""
    rm = pair_rm(5)
    with expect_error(TypeError, "n_rows"):
        ki.write_ids(rm, OWN[0], 0, 0, 32, 32)
    with expect_error(TypeError, "n_rows"):
        ki.read_ids(rm, OWN[0], 0, 128)
    good = ki.write_ids(rm, OWN[0], 0, 0, 32, 32, n_rows=rm.pool.n_pages * PAGE)
    with expect_error(TypeError, "n_rows"):  # the checkers too (audit F-15e): no default that skips the bound
        ki.check_write_ids(good, OWN[0], rm, 0, 0, 32, 32)
    with expect_error(TypeError, "n_rows"):
        ki.check_read_ids(ki.read_ids(rm, OWN[0], 0, 128, n_rows=rm.pool.n_pages * PAGE), OWN[0], rm, 0, 128)


def test_the_w2_flag_gate_can_tell_owner_from_non_owner_by_the_first_id_of_a_core():
    """Design v3 s4 (audit F-11): the W2 flag build writes the flag page only on a core whose FIRST row id is not on the scratch page 0 (``noc_event_sim.OWN_MIN_ID`` = PAGE).  That is sound only if, in the ids the real
    builder feeds, every REAL row of an owner device is on a request page (>= the reserved pages) and every id of a non-owner device is on page 0, for every user, chunk start and chunk width.
    """
    for pair in (0, 1):
        rm = pair_rm(9 + pair)
        for own in (OWN[pair], [1, 0], [1, 1]):
            for user, p0, t, tp in CHUNKS:
                ids = ki.write_ids(rm, own, user, p0, t, tp, n_rows=rm.pool.n_pages * PAGE)
                for v, o in zip(ids, own):
                    if o:
                        assert (v[:t] >= PAGE * rm.pool.reserved).all(), "an owner real row on a reserved page"
                        assert (v[t:] < PAGE).all(), "an owner padded row off the scratch page"
                    else:
                        assert (v < PAGE).all(), "a non-owner id off the scratch page: the flag gate would open"


def test_the_ids_agree_with_the_l1_model_of_the_pool_ops():
    """``kv_quant_ref.chunk_row_ids`` / ``history_row_ids`` (the L1 oracle of the two ops) and ``kv_ids`` (what the device is fed) are the same rows: owner and non-owner, the real rows of a write (the padded
    tail is ``kv_ids``'s own page-0 pad) and every history row."""
    from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_quant_ref as kq

    rm = pair_rm(21)
    for user, p0, t, tp in CHUNKS:
        w = ki.write_ids(rm, OWN[0], user, p0, t, tp, n_rows=rm.pool.n_pages * PAGE)
        assert np.array_equal(w[0][:t].astype(np.int64), kq.chunk_row_ids(rm, user, p0, t, owner=True))
        assert np.array_equal(w[2][:t].astype(np.int64), kq.chunk_row_ids(rm, user, p0, t, owner=False))
    for user, lk in [(0, 4224), (2, 512), (3, 1024), (1, 128)]:
        r = ki.read_ids(rm, OWN[0], user, lk, n_rows=rm.pool.n_pages * PAGE)
        assert np.array_equal(r[0].astype(np.int64), kq.history_row_ids(rm, user, lk, owner=True))
        assert np.array_equal(r[2].astype(np.int64), kq.history_row_ids(rm, user, lk, owner=False))


def test_owner_ids_are_the_page_table_rows_with_a_scrambled_pool():
    rm = pair_rm(11)
    assert not np.array_equal(np.diff(rm.pool.table[0, :8]), np.ones(7))  # the shuffle really permuted the pages
    for user, p0, t, tp in CHUNKS:
        own = ki.write_ids(rm, OWN[0], user, p0, t, tp, n_rows=rm.pool.n_pages * PAGE)[0].astype(np.int64)
        assert np.array_equal(own[:t], rm.rows(user, p0 + np.arange(t)))
        assert (pages(own[t:]) == SCRATCH).all()
        assert (pages(own[:t]) >= rm.pool.reserved).all()


def test_non_owner_devices_never_reach_a_data_page():
    for pair in (0, 1):
        rm = pair_rm(20 + pair)
        for user, p0, t, tp in CHUNKS:
            w = ki.write_ids(rm, OWN[pair], user, p0, t, tp, n_rows=rm.pool.n_pages * PAGE)
            r = ki.read_ids(rm, OWN[pair], user, tp, n_rows=rm.pool.n_pages * PAGE)
            for d, o in enumerate(OWN[pair]):
                if not o:
                    assert (pages(w[d]) == SCRATCH).all()
                    assert (pages(r[d]) == ZERO).all()
                else:
                    assert (pages(w[d][:t]) >= rm.pool.reserved).all()


def test_the_two_pairs_get_opposite_owners_from_the_same_pool_pair():
    rms = [pair_rm(40), pair_rm(41)]
    assert not np.array_equal(rms[0].pool.table, rms[1].pool.table)  # pair-local page ids differ per pair
    for pair in (0, 1):
        w = ki.write_ids(rms[pair], OWN[pair], 1, 0, 1000, 1024, n_rows=rms[pair].pool.n_pages * PAGE)
        assert np.array_equal(w[2 * pair].astype(np.int64)[:1000], rms[pair].rows(1, np.arange(1000)))
        assert (pages(w[2 * (1 - pair)]) == SCRATCH).all()


def test_ids_of_two_users_on_a_pair_never_overlap(expect_error):
    rm = pair_rm(7)
    byuser = {
        u: (ki.write_ids(rm, OWN[0], u, 0, t, -(-t // 32) * 32, n_rows=rm.pool.n_pages * PAGE)[0], t)
        for u, t in enumerate((4224, 4097, 300, 128))
    }
    ki.check_users_disjoint(byuser, OWN[0], 0)
    clash = dict(byuser)
    clash[9] = (byuser[1][0].copy(), 10)  # a user that re-uses user 1's first rows
    with expect_error(ValueError, "written by users 1 and 9"):
        ki.check_users_disjoint(clash, OWN[0], 0)


def test_one_million_rows_are_exact_in_uint32_and_past_2_20():
    ctx = 1_048_704  # 8193 pages
    pool = PairPool(reserved_pages(1) + 8193 + 2, 1, 8193, reserved_pages(1))
    pool.reserve(0, 1_048_576)
    rm = PagedRows(pool, ctx)
    p0 = 1_044_480
    ids = ki.write_ids(rm, [1, 0], 0, p0, 4096, 4096, n_rows=pool.n_pages * PAGE)
    own = ids[0].astype(np.int64)
    assert own.max() > 2**20 and ids[0].dtype == np.uint32
    assert np.array_equal(own, rm.rows(0, p0 + np.arange(4096)))
    r = ki.read_ids(rm, [1, 0], 0, 1_048_576 + 256 - 256, n_rows=pool.n_pages * PAGE)
    assert r[0].shape == (1_048_576,) and (pages(r[1]) == ZERO).all()


def test_the_invariant_checks_fail_for_corrupted_ids(expect_error):
    rm = pair_rm(9)
    user, p0, t, tp = 0, 4096, 128, 256
    good = ki.write_ids(rm, OWN[0], user, p0, t, tp, n_rows=rm.pool.n_pages * PAGE)

    def bad_write(dev, new, dtype=np.uint32):
        ids = [v.copy() for v in good]
        ids[dev] = np.asarray(new, dtype=dtype)
        return ids

    own_rows = good[0].astype(np.int64)
    cases = {
        "non-owner writes the owner's rows": bad_write(2, own_rows),
        "non-owner writes the zero page": bad_write(2, ZERO * PAGE + np.arange(tp) % PAGE),
        "owner row off by one": bad_write(0, own_rows + 1),
        "owner pad on a data page": bad_write(0, np.concatenate([own_rows[:t], own_rows[: tp - t] + 0])),
        "owner row on a draft page": bad_write(0, np.concatenate([[2 * PAGE], own_rows[1:]])),
        "duplicate owner rows": bad_write(0, np.concatenate([own_rows[:1], own_rows[:1], own_rows[2:]])),
        "wrong dtype": bad_write(0, own_rows, np.int32),
    }
    for name, ids in cases.items():
        with expect_error(ValueError, "row ids"):
            ki.check_write_ids(ids, OWN[0], rm, user, p0, t, tp, rm.pool.n_pages * PAGE)
    r_good = ki.read_ids(rm, OWN[0], 0, 512, n_rows=rm.pool.n_pages * PAGE)
    r_bad_page0 = [r_good[0], r_good[1], ki.scratch_rows(512).astype(np.uint32), r_good[3]]
    with expect_error(ValueError, "non-owner"):
        ki.check_read_ids(r_bad_page0, OWN[0], rm, 0, 512, rm.pool.n_pages * PAGE)
    r_bad_owner = [r_good[0] + np.uint32(1), r_good[1], r_good[2], r_good[3]]
    with expect_error(ValueError, "owner"):
        ki.check_read_ids(r_bad_owner, OWN[0], rm, 0, 512, rm.pool.n_pages * PAGE)


MUTANTS = {
    "non_owner_writes_owner_rows": ("    sink = scratch_rows(tp)\n", "    sink = mine\n"),
    "non_owner_reads_page_0": ("    sink = zero_rows(lk)\n", "    sink = scratch_rows(lk)\n"),
    "owner_flag_inverted_write": (
        "    ids = [_u32(mine if o else sink) for o in flags]\n    check_write_ids",
        "    ids = [_u32(mine if not o else sink) for o in flags]\n    check_write_ids",
    ),
    "owner_flag_inverted_read": (
        "    ids = [_u32(mine if o else sink) for o in flags]\n    check_read_ids",
        "    ids = [_u32(mine if not o else sink) for o in flags]\n    check_read_ids",
    ),
    "pad_on_the_zero_page": ("scratch_rows(tp - t, t)])", "zero_rows(tp - t)])"),
    "owner_row_off_by_one": (
        "rm.rows(user, p0 + np.arange(t)), scratch_rows",
        "rm.rows(user, p0 + 1 + np.arange(t)), scratch_rows",
    ),
    "int32_ids": ("    return ids.astype(np.uint32)", "    return ids.astype(np.int32)"),
    "read_is_strict": ("mine = rm.read_rows(user, np.arange(lk))", "mine = rm.rows(user, np.arange(lk))"),
    "zero_rows_not_wrapped": (
        "ZERO * PAGE + np.arange(n, dtype=np.int64) % PAGE",
        "ZERO * PAGE + np.arange(n, dtype=np.int64)",
    ),
    "scratch_rows_not_wrapped": (
        "SCRATCH * PAGE + (int(start) + np.arange(n, dtype=np.int64)) % PAGE",
        "SCRATCH * PAGE + (int(start) + np.arange(n, dtype=np.int64))",
    ),
    "pool_bound_not_checked": ("if int(v.max()) >= n_rows:", "if False:"),
    "t_above_tp_accepted": ("    if not 0 < t <= tp:\n", "    if False:\n"),
    "no_devices_accepted": (
        '    if not flags:\n        raise ValueError("no devices")\n',
        "    if False:\n        pass\n",
    ),
    "lk_zero_accepted": ("    if lk <= 0:\n", "    if False:\n"),
    "uint32_wrap": ("    if ids.size and (ids.min() < 0 or ids.max() > U32_MAX):", "    if False:"),
}


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_every_mutant_of_the_builders_is_caught(name, tmp_path, expect_error):
    old, new = MUTANTS[name]
    text = SRC.read_text()
    assert text.count(old) >= 1, f"mutation anchor of {name} not found: kv_ids.py changed, update MUTANTS"
    path = tmp_path / "kv_ids_mut.py"
    path.write_text(text.replace(old, new))
    m = load(path, f"kv_ids_mut_{name}")
    with expect_error((AssertionError, ValueError), "."):  # any assertion / ValueError the battery raises
        battery(m)
