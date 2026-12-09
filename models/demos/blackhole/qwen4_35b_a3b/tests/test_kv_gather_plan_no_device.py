# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the work split / id-page layout / L1 budget model and the barrier protocol of the history reader R1 (``kv_gather_rows``; P2 M3, b5-model ``p2/P2_M3_R1_DESIGN_v2.md``; R1 is conditional on decision (a)).  No device, numpy only.

* ``core_ranges`` / ``blocks`` / ``slots`` partition the rows exactly (contiguous, balanced to one row, no block crosses an ids page, the last slot is partial, cores beyond the rows are empty);
* ``gather_model`` (the kernel's loops) equals ``kv_quant_ref.gather_rows`` on REAL page-table ids (``kv_ids.read_ids``: shuffled pools, owner and non-owner devices, lk past the mapping and not a multiple of anything),
  writes every out row exactly once, never reads an id outside its range (the pad id raises), and leaves NaN bytes (0x7F / 0xFF) untouched: it is a byte copy;
* the L1 use is constant in ``lk``; the id tensor and the output are the sizes the design claims at 1M rows; a row width that is not a positive multiple of 64 raises (audit F-2);
* ``core_trace`` (the per-core op list WITH the NoC barriers) is hazard-free under ``tests/noc_event_sim.py`` (static checker + random completion orders), reads every id exactly once, reads ids pages only inside its range, and the
  out rows equal ``pool[ids]`` for every completion order, with a VALID stale ids tail (audit F-1, F-5);
* every MUTANT of the plan module and of the trace generator is caught.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from models.demos.blackhole.qwen4_35b_a3b.tests import noc_event_sim as sim
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_ids as ki
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_quant_ref as kq
from models.demos.blackhole.qwen4_35b_a3b.ttnn.kv_rows import PagedRows
from models.demos.blackhole.qwen4_35b_a3b.ttnn.server.page_pool import PAGE, PairPool, reserved_pages

SRC = Path(__file__).resolve().parent.parent / "ttnn" / "kv_gather_plan.py"
LANES, CTX = 4, 4224


def load(path=SRC, name="kv_gather_plan_under_test"):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


gp = load()


def rows_and_pool(seed=1, cols=576):
    pool = PairPool(reserved_pages(LANES) + LANES * (CTX // PAGE) + 40, LANES, CTX // PAGE, reserved_pages(LANES))
    np.random.default_rng(seed).shuffle(pool.free)
    for u, n in enumerate((4224, 4097, 300, 128)):
        pool.reserve(u, n)
    rm = PagedRows(pool, CTX)
    rng = np.random.default_rng(seed + 1)
    data = rng.integers(0, 256, size=((pool.n_pages) * PAGE, cols), dtype=np.uint8)
    data[PAGE : 2 * PAGE] = 0  # the zero page
    data[::97, 5] = 0x7F  # NaN / 0xFF bytes ride along untouched
    data[::89, 6] = 0xFF
    return rm, data


def battery(m):
    """Everything the mutants must trip, written against ``m`` (a kv_gather_plan module); expectations are computed here."""
    for lk in (1, 2, 7, 8, 9, 31, 255, 256, 257, 511, 513, 1000, 4224):
        for cores in (1, 2, 3, 7, 32, 64, 130):
            r = m.core_ranges(lk, cores)
            sizes = [hi - lo for lo, hi in r]
            assert len(r) == cores and r[0][0] == 0 and r[-1][1] == lk
            assert all(r[i][1] == r[i + 1][0] for i in range(cores - 1)), "ranges must be contiguous"
            assert max(sizes) - min(sizes) <= 1 and sum(sizes) == lk
            assert sizes == sorted(sizes, reverse=True)  # the extra rows go to the FIRST cores
            if cores > lk:
                assert sizes.count(0) == cores - lk
            for lo, hi in r:
                bl = m.blocks(lo, hi)
                assert sum(b - a for _, a, b in bl) == hi - lo
                assert all(
                    a // 256 == p and (b - 1) // 256 == p and a < b for p, a, b in bl
                ), "a block crosses an ids page"
                flat = [i for _, a, b in bl for i in range(a, b)]
                assert flat == list(range(lo, hi))
                for _, a, b in bl:
                    sl = m.slots(a, b)
                    assert [x for s, e in sl for x in range(s, e)] == list(range(a, b))
                    assert all(e - s <= 8 and e > s for s, e in sl) and all(e - s == 8 for s, e in sl[:-1])
    rm, pool = rows_and_pool()
    for own in ([1, 1, 0, 0], [0, 0, 1, 1]):
        for user, lk in ((0, 4224), (1, 4224), (2, 512), (3, 300), (2, 1), (0, 257), (1, 1000)):
            ids = ki.read_ids(rm, own, user, lk, n_rows=rm.pool.n_pages * PAGE)
            for dev in (0, 2):
                for cores in (1, 5, 64):
                    out, writes = m.gather_model(pool, ids[dev], cores)
                    want = kq.gather_rows(pool, ids[dev].astype(np.int64))
                    assert (writes == 1).all(), "every out row must be written exactly once"
                    assert np.array_equal(out, want)
    assert m.l1_bytes(576) == 2 * 256 * 4 + 2 * 8 * 576 + m.L1_SLACK and m.l1_bytes(576) <= 16 * 1024
    assert m.L1_SLACK == 128
    for c in (512, 320, 384):  # not only the shipped width (audit F-5: l1_bytes ignoring row_bytes survived)
        assert m.l1_bytes(c) == 2 * 256 * 4 + 16 * c + 128
    assert m.out_bytes(257, 576) == 257 * 576 and m.out_bytes(1, 512) == 512  # not rounded to whole ids pages
    assert m.ids_tensor_bytes(1_048_576) == 4 * 2**20 and m.ids_tensor_bytes(257) == 2 * 1024
    assert (
        m.out_bytes(1_048_576, 576) == 1_048_576 * 576 == 603_979_776
        and m.id_pages(1) == 1
        and m.id_pages(256) == 1
        and m.id_pages(257) == 2
    )
    for c in (512, 576, 320, 384):
        assert m.l1_bytes(c) > 0 and m.out_bytes(3, c) == 3 * c
    for c in (288, 300, 1, 0, -64, 100, 575):  # audit F-2: all of these were accepted
        for call in (lambda: m.l1_bytes(c), lambda: m.out_bytes(3, c), lambda: m.check_row_bytes(c)):
            try:
                call()
            except ValueError:
                continue
            raise AssertionError(f"row_bytes {c} accepted")
    try:
        m.gather_model(np.zeros((8, 288), np.uint8), np.arange(4, dtype=np.uint32), 2)
    except ValueError:
        pass
    else:
        raise AssertionError("a 288 B wide pool was accepted by gather_model")
    assert m.MAX_LK == 16_384 and m.check_lk(1) == 1 and m.check_lk(16_384) == 16_384
    for bad_lk in (0, 16_385, -1):
        try:
            m.check_lk(bad_lk)
        except ValueError:
            continue
        raise AssertionError(f"check_lk({bad_lk}) accepted")
    for bad in ((0, 4), (4, 0), (-1, 4)):
        try:
            m.core_ranges(*bad)
        except ValueError:
            continue
        raise AssertionError(f"core_ranges{bad} accepted")


def test_the_plan_matches_an_independent_derivation():
    battery(gp)


def test_one_core_per_row_and_one_row_per_core_edge_cases():
    pool = (
        (np.arange(640) % 251).astype(np.uint8).reshape(10, 64)
    )  # a 64-wide row: the smallest legal width (audit F-2)
    out, writes = gp.gather_model(pool, np.arange(9, -1, -1, dtype=np.uint32), 64)
    assert out.tolist() == pool[::-1].tolist() and (writes == 1).all()


TRACE_CASES = [
    (1, 1),
    (7, 8),
    (8, 1),
    (9, 2),
    (255, 3),
    (256, 1),
    (257, 8),
    (300, 1),
    (300, 64),
    (513, 3),
    (700, 1),
    (1000, 2),
    (1000, 8),
]  # (700, 1), (1000, 2): one core over THREE ids blocks


def assert_budget(m, traces):
    """The trace uses no more ring slots / ids buffers than ``l1_bytes`` pays for (audit F-13b: a ring of three slots passed every other test)."""
    for t in traces:
        for op in t:
            if op[0] in ("read_pool", "write_out"):
                assert op[1] < m.SLOTS, f"{op}: ring slot >= SLOTS {m.SLOTS}"
            if op[0] == "ids_read":
                assert op[1] < m.ID_BUFFERS, f"{op}: ids buffer >= ID_BUFFERS {m.ID_BUFFERS}"
            if op[0] == "read_pool":
                assert op[3] < m.ID_BUFFERS and op[2] < m.BATCH, f"{op}: ids buffer / ring row out of budget"


def trace_case(m, lk, cores, rng, orders, c=576, rows=700):
    """Build one case (a random byte pool with NaN bytes, ids with a VALID stale tail of row 0), check every core's trace statically and run ``orders`` random completion orders; returns ``(wrong_orders, traces)``."""
    pool = rng.integers(0, 256, size=(rows, c), dtype=np.uint8)
    pool[::97, 5] = 0x7F
    pool[::89, 6] = 0xFF
    ids = rng.integers(0, rows, size=lk).astype(np.uint32)
    n_pages = m.id_pages(lk)
    ids_dram = np.zeros(
        (n_pages, m.ID_PAGE), dtype=np.uint32
    )  # the tail is row 0: VALID, so a read past the range does not raise (audit F-5)
    ids_dram.reshape(-1)[:lk] = ids
    ranges = m.core_ranges(lk, cores)
    traces = [m.core_trace(lo, hi, n_pages) for lo, hi in ranges]
    assert_budget(m, traces)
    for (lo, hi), t in zip(ranges, traces):
        bad = sim.check_trace(t)
        assert not bad, bad[:2]
        got_pages = sorted(op[2] for op in t if op[0] == "ids_read")
        assert got_pages == sorted(
            p for p, _, _ in m.blocks(lo, hi)
        ), "ids pages read: exactly the blocks of the range, once each"
        assert all(p < n_pages for p in got_pages)
        groups, cur = [], 0
        for op in t:  # slots: runs of consecutive reads are the 8-row batches of ``slots``
            if op[0] == "read_pool":
                cur += 1
            elif cur:
                groups.append(cur)
                cur = 0
        want = [e - s for _, a, b in m.blocks(lo, hi) for s, e in m.slots(a, b)]
        assert groups == want, "read batches differ from the slots of the range"
    assert sum(op[0] == "read_pool" for t in traces for op in t) == lk, "pool reads must equal lk"
    wrong = 0
    for _ in range(orders):
        out = np.full((lk, c), 0xEE, dtype=np.uint8)
        cs = sim.simulate(traces, rng, {"ids": ids_dram, "pool": pool, "out": out}, row_bytes=c)
        wr = {}
        for core in cs:
            for k, v in core.writes.items():
                wr[k] = wr.get(k, 0) + v
        if (
            not np.array_equal(out, pool[ids])
            or sorted(wr) != [("out", i) for i in range(lk)]
            or set(wr.values()) != {1}
        ):
            wrong += 1
    return wrong, traces


def trace_battery(m, orders=12, cases=TRACE_CASES, seed=7):
    rng = np.random.default_rng(seed)
    for lk, cores in cases:
        wrong, _ = trace_case(m, lk, cores, rng, orders)
        assert wrong == 0, f"lk {lk} cores {cores}: {wrong}/{orders} completion orders gave wrong output"
    for c in (512, 320):
        wrong, _ = trace_case(m, 300, 4, rng, orders, c=c)
        assert wrong == 0
    long_tr = m.core_trace(0, 700, 3)  # a long run uses exactly the budgeted ring slots / ids buffers
    assert max(op[1] for op in long_tr if op[0] == "read_pool") + 1 == m.SLOTS
    assert max(op[1] for op in long_tr if op[0] == "ids_read") + 1 == m.ID_BUFFERS
    assert m.core_trace(5, 5, 1) == [] and m.core_trace(9, 3, 1) == []  # an empty core does nothing, not even a barrier
    try:
        m.core_trace(0, 300, 1)  # ids pages needed: 2 > n_id_pages 1
    except ValueError:
        pass
    else:
        raise AssertionError("core_trace accepted a range whose ids pages exceed n_id_pages")


def test_the_trace_is_hazard_free_under_random_completion():
    trace_battery(gp)


def test_the_trace_survives_100_random_completion_orders_on_the_big_cases():
    rng = np.random.default_rng(11)
    for lk, cores in ((257, 8), (1000, 3), (513, 64)):
        wrong, _ = trace_case(gp, lk, cores, rng, 100)
        assert wrong == 0, f"lk {lk} cores {cores}: {wrong}/100 completion orders wrong"


def test_the_untimed_model_cannot_see_a_barrier_but_the_simulator_does(tmp_path):
    """Non-vacuity of the simulator: with a barrier removed the STATIC checker flags the trace AND some completion orders give wrong bytes (the untimed ``gather_model`` passes both variants by construction)."""
    for name in ("drop_wbar_before_slot_reuse", "drop_rbar_in_loop", "drop_final_wbar"):
        old, new = TRACE_MUTANTS[name]
        path = tmp_path / f"gp_{name}.py"
        path.write_text(SRC.read_text().replace(old, new))
        m = load(path, f"gp_nonvac_{name}")
        rng = np.random.default_rng(3)
        tr = m.core_trace(0, 300, 2)
        assert sim.check_trace(tr), f"{name}: the static checker missed the removed barrier"
        wrongs = 0
        for lk, cores in ((257, 1), (300, 2), (40, 1)):
            pool = rng.integers(0, 256, size=(700, 576), dtype=np.uint8)
            ids = rng.integers(0, 700, size=lk).astype(np.uint32)
            ids_dram = np.zeros((m.id_pages(lk), 256), dtype=np.uint32)
            ids_dram.reshape(-1)[:lk] = ids
            traces = [m.core_trace(lo, hi, m.id_pages(lk)) for lo, hi in m.core_ranges(lk, cores)]
            for _ in range(60):
                out = np.full((lk, 576), 0xEE, dtype=np.uint8)
                sim.simulate(traces, rng, {"ids": ids_dram, "pool": pool, "out": out}, row_bytes=576)
                wrongs += not np.array_equal(out, pool[ids])
        assert wrongs > 0, f"{name}: no completion order shows the hazard: the simulator is vacuous"


MUTANTS = {
    "extra_rows_to_the_last_cores": ("(1 if c < extra else 0)", "(1 if c >= cores - extra else 0)"),
    "last_row_dropped": (
        "hi = lo + base + (1 if c < extra else 0)",
        "hi = lo + base + (1 if c < extra else 0) - (1 if c == cores - 1 else 0)",
    ),
    "range_gap": ("        lo = hi\n    return out", "        lo = hi + 1\n    return out"),
    "block_crosses_the_ids_page": ("end = min(hi, (p + 1) * ID_PAGE)", "end = min(hi, (p + 2) * ID_PAGE)"),
    "block_page_off_by_one": ("p = r // ID_PAGE\n        end", "p = (r + 1) // ID_PAGE\n        end"),
    "partial_slot_dropped": ("for a in range(r0, r1, BATCH)]", "for a in range(r0, r1 - (r1 - r0) % BATCH, BATCH)]"),
    "slot_of_nine": (
        "return [(a, min(a + BATCH, r1)) for a in range(r0, r1, BATCH)]",
        "return [(a, min(a + BATCH + 1, r1)) for a in range(r0, r1, BATCH)]",
    ),
    "id_pages_floor": ("return -(-lk // ID_PAGE)", "return lk // ID_PAGE"),
    "ids_read_from_the_wrong_slot": ("page[i - p * ID_PAGE]", "page[(i + 1) - p * ID_PAGE]"),
    "out_row_off_by_one": ("out[i] = row", "out[(i + 1) % lk] = row"),
    "double_write": ("writes[i] += 1", "writes[i] += 2"),
    "l1_ids_single_buffer": ("ID_BUFFERS = 2", "ID_BUFFERS = 1"),
    "id_page_512": ("ID_PAGE = 256", "ID_PAGE = 512"),
    "zero_cores_accepted": ("if lk <= 0 or cores <= 0:", "if lk <= 0:"),
}


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_every_mutant_of_the_plan_is_caught(name, tmp_path, expect_error):
    old, new = MUTANTS[name]
    text = SRC.read_text()
    assert (
        text.count(old) == 1
    ), f"mutation anchor of {name} found {text.count(old)} times: kv_gather_plan.py changed, update MUTANTS"
    path = tmp_path / "kv_gather_plan_mut.py"
    path.write_text(text.replace(old, new))
    m = load(path, f"kv_gather_plan_mut_{name}")
    with expect_error((AssertionError, ValueError, IndexError, ZeroDivisionError), "."):
        battery(m)


TRACE_MUTANTS = {
    "drop_wbar_before_slot_reuse": (
        '        if k >= 1:\n            tr.append(("wbar",))\n        tr += [("write_out"',
        '        if False:\n            tr.append(("wbar",))\n        tr += [("write_out"',
    ),
    "drop_rbar_in_loop": (
        '    for k, (_, a, b) in enumerate(sl):\n        tr.append(("rbar",))\n',
        "    for k, (_, a, b) in enumerate(sl):\n        pass\n",
    ),
    "drop_final_wbar": ('    tr.append(("wbar",))\n    return tr', "    return tr"),
    "write_issued_before_rbar": (
        '        tr.append(("rbar",))\n        if k >= 1:\n            tr.append(("wbar",))\n        tr += [("write_out", k & 1, j, a + j) for j in range(b - a)]',
        '        if k >= 1:\n            tr.append(("wbar",))\n        tr += [("write_out", k & 1, j, a + j) for j in range(b - a)]\n        tr.append(("rbar",))',
    ),
    "prefetch_into_the_buffer_in_use": (
        'tr.append(("ids_read", (nbi + 1) & 1, bl[nbi + 1][0]))',
        'tr.append(("ids_read", nbi & 1, bl[nbi + 1][0]))',
    ),
    "prefetch_wrong_page": (
        'tr.append(("ids_read", (nbi + 1) & 1, bl[nbi + 1][0]))',
        'tr.append(("ids_read", (nbi + 1) & 1, bl[nbi + 1][0] + 1))',
    ),
    "first_ids_not_barriered": (
        'tr = [("ids_read", 0, bl[0][0]), ("rbar",)] + reads(0)',
        'tr = [("ids_read", 0, bl[0][0])] + reads(0)',
    ),
    "all_reads_into_slot_zero": (
        'return [("read_pool", k & 1, j, bi & 1,',
        'return [("read_pool", 0, j, bi & 1,',
    ),
    "one_row_per_read_batch": (
        "a + j - bl[bi][0] * ID_PAGE) for j in range(b - a)]",
        "a + j - bl[bi][0] * ID_PAGE) for j in range(min(b - a, 1))]",
    ),
    "first_prefetch_dropped": (
        '    if len(bl) > 1:\n        tr.append(("ids_read", 1, bl[1][0]))',
        '    if False:\n        tr.append(("ids_read", 1, bl[1][0]))',
    ),
    "first_prefetch_wrong_buffer": (
        'tr.append(("ids_read", 1, bl[1][0]))',
        'tr.append(("ids_read", 0, bl[1][0]))',
    ),
    "second_prefetch_dropped": (
        "            if first[nbi] == k + 1 and nbi + 1 < len(bl):",
        "            if False and first[nbi] == k + 1 and nbi + 1 < len(bl):",
    ),
    "step_bound_removed_and_stuck": ("        r = end\n    return out", "        r = lo\n    return out"),
    "ring_of_three_slots": [
        ('("read_pool", k & 1, j, bi & 1,', '("read_pool", k % 3, j, bi & 1,'),
        ('("write_out", k & 1, j, a + j)', '("write_out", k % 3, j, a + j)'),
    ],
}


@pytest.mark.parametrize("name", sorted(TRACE_MUTANTS))
def test_every_mutant_of_the_trace_is_caught(name, tmp_path, expect_error):
    pairs = TRACE_MUTANTS[name]
    pairs = pairs if isinstance(pairs, list) else [pairs]
    text = SRC.read_text()
    for old, new in pairs:
        assert (
            text.count(old) == 1
        ), f"mutation anchor of {name} found {text.count(old)} times: kv_gather_plan.py changed, update TRACE_MUTANTS"
        text = text.replace(old, new)
    path = tmp_path / "kv_gather_plan_tmut.py"
    path.write_text(text)
    m = load(path, f"kv_gather_plan_tmut_{name}")
    with expect_error((AssertionError, ValueError, IndexError, RuntimeError), "."):
        trace_battery(m)
