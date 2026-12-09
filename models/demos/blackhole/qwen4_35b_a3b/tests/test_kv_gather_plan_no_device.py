# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the work split / id-page layout / L1 budget model of the history reader R1 (``kv_gather_rows``; P2 M3, b5-model ``p2/P2_M3_R1_DESIGN_v1.md``).  No device, numpy only.

* ``core_ranges`` / ``blocks`` / ``slots`` partition the rows exactly (contiguous, balanced to one row, no block crosses an ids page, the last slot is partial, cores beyond the rows are empty);
* ``gather_model`` (the kernel's loops) equals ``kv_quant_ref.gather_rows`` on REAL page-table ids (``kv_ids.read_ids``: shuffled pools, owner and non-owner devices, lk past the mapping and not a multiple of anything),
  writes every out row exactly once, never reads an id outside its range (the pad id raises), and leaves NaN bytes (0x7F / 0xFF) untouched: it is a byte copy;
* the L1 use is constant in ``lk``; the id tensor and the output are the sizes the design claims at 1M rows;
* every MUTANT of the plan module is caught.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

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
            ids = ki.read_ids(rm, own, user, lk)
            for dev in (0, 2):
                for cores in (1, 5, 64):
                    out, writes = m.gather_model(pool, ids[dev], cores)
                    want = kq.gather_rows(pool, ids[dev].astype(np.int64))
                    assert (writes == 1).all(), "every out row must be written exactly once"
                    assert np.array_equal(out, want)
    assert m.l1_bytes(576) == 2 * 256 * 4 + 2 * 8 * 576 and m.l1_bytes(576) <= 16 * 1024
    assert m.ids_tensor_bytes(1_048_576) == 4 * 2**20 and m.ids_tensor_bytes(257) == 2 * 1024
    assert (
        m.out_bytes(1_048_576, 576) == 1_048_576 * 576 == 603_979_776
        and m.id_pages(1) == 1
        and m.id_pages(256) == 1
        and m.id_pages(257) == 2
    )
    for bad in ((0, 4), (4, 0), (-1, 4)):
        try:
            m.core_ranges(*bad)
        except ValueError:
            continue
        raise AssertionError(f"core_ranges{bad} accepted")


def test_the_plan_matches_an_independent_derivation():
    battery(gp)


def test_one_core_per_row_and_one_row_per_core_edge_cases():
    out, writes = gp.gather_model(
        np.arange(40, dtype=np.uint8).reshape(10, 4), np.arange(9, -1, -1, dtype=np.uint32), 64
    )
    assert out.tolist() == np.arange(40, dtype=np.uint8).reshape(10, 4)[::-1].tolist() and (writes == 1).all()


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
