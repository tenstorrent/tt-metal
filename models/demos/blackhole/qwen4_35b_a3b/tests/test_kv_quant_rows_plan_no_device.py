# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""CPU: the work split, argument guards, L1 budget and barrier protocol of the e4m3 prefill row writer W2 (``kv_quant_rows``; P2 M3, b5-model ``p2/P2_M3_R1_DESIGN_v2.md`` s2b / s4 / s6).  No device, numpy only.

* ``core_trace`` (the per-core op list WITH the NoC barriers) is hazard-free under ``tests/noc_event_sim.py`` (static checker + random completion orders): the pool equals the scatter reference ``kv_quant_ref.quant_row``
  (rows not on page 0), every other pool byte keeps its 0xA5 poison, every row id is dereferenced from an ids page that has landed, ids pages are read only inside the range, and each real row is written exactly once;
* the flag page: a clean input leaves every flag page zero (also with more cores than rows), a NaN in V or in K of a row ``< t_real`` writes a non-zero word 0 to page ``lane`` and zeros to words 1..15, a NaN in a padded row
  ``>= t_real`` writes nothing, a core with no NaN never erases another core's flag;
* argument guards (``t_real <= tp <= 4096``, ``lane < 32``, pool row 512 / 576) and the L1 budget constant in ``tp``;
* every MUTANT of the trace generator is caught.
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from models.demos.blackhole.qwen4_35b_a3b.tests import noc_event_sim as sim
from models.demos.blackhole.qwen4_35b_a3b.ttnn import kv_quant_ref as kq

SRC = Path(__file__).resolve().parent.parent / "ttnn" / "kv_quant_rows_plan.py"


def load(path=SRC, name="kv_quant_rows_plan_under_test"):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


wp = load()
LANE = 5
POISON_POOL = 0xA5
POOL_ROWS = 900  # pages 0 (scratch) .. 6


def make_src(rng, tp, nan_rows=(), nan_cols=(5,)):
    """Random finite bf16 bit patterns ``[tp, 512]`` plus a few special values; ``nan_rows`` get a qNaN at ``nan_cols`` (< 256: V, >= 256: K)."""
    x = (rng.standard_normal((tp, 512)) * rng.choice([0.01, 1.0, 40.0], size=(tp, 1))).astype(np.float32)
    bits = kq.f32_to_bf16_bits(x)
    bits[::7, 3] = 0x7F80  # +inf rides along (finite quantizer path), never a NaN
    bits[::11, 260] = 0x0001  # a bf16 subnormal
    for r in nan_rows:
        for c in nan_cols:
            bits[r, c] = 0x7FC0
    return bits.astype(np.uint16)


def make_ids(rng, tp, t_real):
    """Unique rows on pages >= 1 for the real rows, page 0 (``i % 128``) for the padded rows: the ``kv_ids.write_ids`` shape."""
    ids = np.zeros(tp, dtype=np.uint32)
    ids[:t_real] = rng.permutation(np.arange(128, POOL_ROWS))[:t_real]
    ids[t_real:] = np.arange(t_real, tp) % 128
    return ids


def case(m, tp, t_real, cores, ksplit, rng, orders, nan_rows=(), nan_cols=(5,), flag=True, lane=LANE):
    """One case: build traces, check them statically, run ``orders`` random completion orders, compare with the reference; returns the number of wrong orders (``-1`` if a static hazard was found)."""
    c = 576 if ksplit else 512
    src = make_src(rng, tp, nan_rows, nan_cols)
    ids = make_ids(rng, tp, t_real)
    n_pages = -(-tp // 256)
    ids_dram = np.zeros(
        (n_pages, 256), dtype=np.uint32
    )  # the tail is row 0: a VALID stale id (a read past the range would not raise)
    ids_dram.reshape(-1)[:tp] = ids
    ranges = m.core_ranges(tp, cores)
    traces = [m.core_trace(lo, hi, n_pages, flag=flag, lane=lane) for lo, hi in ranges]
    for (lo, hi), t in zip(ranges, traces):
        bad = sim.check_trace(t)
        assert not bad, bad[:2]
        got_pages = sorted(op[2] for op in t if op[0] == "ids_read")
        assert got_pages == sorted(
            p for p, _, _ in m.blocks(lo, hi)
        ), "ids pages read: exactly the blocks of the range, once each"
        assert [op[3] for op in t if op[0] == "read_src"] == list(
            range(lo, hi)
        ), "source rows read: the range, in order, once"
        assert sum(op[0] == "write_pool" for op in t) == hi - lo
    ref = np.full((POOL_ROWS, c), POISON_POOL, dtype=np.uint8)
    for i in range(t_real):
        ref[ids[i]] = kq.quant_row(src[i, :256], src[i, 256:], ksplit)
    want_flag = any(src[i].astype(np.uint32).__and__(0x7FFF).max() > 0x7F80 for i in range(t_real))
    wrong = 0
    quant = lambda bits: kq.quant_row(bits[:256], bits[256:], ksplit)  # noqa: E731
    for _ in range(orders):
        pool = np.full((POOL_ROWS, c), POISON_POOL, dtype=np.uint8)
        flagt = np.zeros((32, 16), dtype=np.uint32)
        cs = sim.simulate(
            traces,
            rng,
            {"ids": ids_dram, "pool": pool, "src": src, "flag": flagt},
            quant=quant,
            t_real=t_real,
            row_bytes=c,
        )
        ok = np.array_equal(pool[128:], ref[128:]) and (flagt[lane, 1:] == 0).all()
        ok = ok and ((flagt[lane, 0] != 0) == (want_flag and flag))
        ok = ok and (flagt[np.arange(32) != lane] == 0).all()
        writes = {}
        for core in cs:
            for k, v in core.writes.items():
                writes[k] = writes.get(k, 0) + v
        ok = ok and all(writes.get(("pool", int(ids[i])), 0) == 1 for i in range(t_real))
        wrong += not ok
    return wrong


CASES = [  # (tp, t_real, cores, ksplit)
    (1, 1, 1, False),
    (7, 7, 8, True),
    (8, 5, 1, False),
    (9, 9, 2, True),
    (31, 28, 3, False),
    (32, 32, 8, True),
    (33, 33, 64, False),
    (255, 250, 3, True),
    (256, 100, 1, False),
    (257, 257, 8, True),
]


def battery(m, orders=8, seed=5):
    rng = np.random.default_rng(seed)
    for tp, t_real, cores, ks in CASES:
        w = case(m, tp, t_real, cores, ks, rng, orders)
        assert w == 0, f"tp {tp} t_real {t_real} cores {cores} ksplit {ks}: {w}/{orders} completion orders wrong"
    # flags (plain flag-free build too): V-only NaN, K-only NaN, both, a NaN in a PADDED row (no flag), cores > rows
    for nan_rows, nan_cols, t_real in (
        ((3,), (5,), 40),
        ((3,), (300,), 40),
        ((3,), (5, 300), 40),
        ((41,), (5,), 40),
        ((41,), (300,), 40),
    ):
        w = case(m, 48, t_real, 4, False, rng, orders, nan_rows, nan_cols)
        assert w == 0, f"NaN rows {nan_rows} cols {nan_cols} t_real {t_real}: {w} wrong orders"
    assert (
        case(m, 9, 9, 64, True, rng, orders, nan_rows=(8,)) == 0
    )  # NaN on the last row of a 64-core run (55 empty cores)
    assert (
        case(m, 40, 40, 4, False, rng, orders, flag=False) == 0
    )  # the flag-free (production) build: no flag op, no flag page touched
    assert not any(op[0] == "flag_write_if_nan" for op in m.core_trace(0, 40, 1))
    assert (
        m.core_trace(5, 5, 1, flag=True) == [] and m.core_trace(9, 3, 1) == []
    )  # an empty core does nothing, not even a flag
    assert m.core_trace(0, 40, 1, flag=True)[-2] == ("flag_write_if_nan", 0) and m.core_trace(0, 40, 1, flag=True)[
        -1
    ] == ("wbar",)
    try:
        m.core_trace(0, 300, 1)
    except ValueError:
        pass
    else:
        raise AssertionError("core_trace accepted a range whose ids pages exceed n_id_pages")


def test_the_trace_matches_the_reference_and_is_hazard_free():
    battery(wp)


def test_the_trace_survives_60_random_completion_orders_on_the_big_cases():
    rng = np.random.default_rng(21)
    for tp, t_real, cores, ks in ((257, 250, 8, True), (513, 513, 3, False), (300, 300, 64, True)):
        w = case(wp, tp, t_real, cores, ks, rng, 60, nan_rows=(7,), nan_cols=(300,))
        assert w == 0, f"tp {tp} cores {cores}: {w}/60 completion orders wrong"


def test_argument_guards_and_l1_budget():
    assert wp.check_args(4096, 4096, 31) == (4096, 4096, 31) and wp.check_args(1, 1, 0) == (1, 1, 0)
    for bad in (
        (0, 0, 0),
        (4097, 4097, 0),
        (32, 33, 0),
        (32, 0, 0),
        (32, 32, 32),
        (32, 32, -1),
        (32.0, 32, 0),
        (True, 1, 0),
    ):
        try:
            wp.check_args(*bad)
        except ValueError:
            continue
        raise AssertionError(f"check_args{bad} accepted")
    for c in (512, 576):
        assert wp.check_pool_row_bytes(c) == c
    for c in (320, 384, 288, 0, 64, 1024):
        try:
            wp.check_pool_row_bytes(c)
        except ValueError:
            continue
        raise AssertionError(f"pool row {c} accepted")
    assert wp.l1_bytes(576) == 2 * 8 * 1024 + 8 * 576 + 2 * 256 * 4 + 64 + wp.L1_SLACK and wp.l1_bytes(576) <= 32 * 1024
    assert wp.l1_bytes(512) == 2 * 8 * 1024 + 8 * 512 + 2 * 256 * 4 + 64 + wp.L1_SLACK and wp.L1_SLACK == 256
    assert wp.SRC_BYTES == 1024 and wp.SRC_BYTES % 64 == 0 and wp.FLAG_PAGE_BYTES == 64
    assert wp.cores_for(1) == 1 and wp.cores_for(32) == 1 and wp.cores_for(33) == 2 and wp.cores_for(4096) == 110
    assert wp.cores_for(4096, grid=8) == 8


MUTANTS = {
    "drop_wbar_before_staging_reuse": (
        '        if k >= 1:\n            tr.append(("wbar",))\n        tr.append(("quant"',
        '        if False:\n            tr.append(("wbar",))\n        tr.append(("quant"',
    ),
    "drop_rbar_in_loop": (
        '        if k >= 1:\n            tr.append(("rbar",))\n',
        '        if False:\n            tr.append(("rbar",))\n',
    ),
    "drop_prologue_rbar": ('src_reads(0) + [("rbar",)]', "src_reads(0)"),
    "drop_final_wbar": ('    tr.append(("wbar",))\n    return tr', "    return tr"),
    "flag_after_the_final_wbar": (
        '    if flag:\n        tr.append(("flag_write_if_nan", lane))\n    tr.append(("wbar",))\n    return tr',
        '    tr.append(("wbar",))\n    if flag:\n        tr.append(("flag_write_if_nan", lane))\n    return tr',
    ),
    "flag_never_written": ("    if flag:\n        tr.append", "    if False:\n        tr.append"),
    "flag_wrong_lane": ('("flag_write_if_nan", lane)', '("flag_write_if_nan", lane + 1)'),
    # the natural-but-wrong prefetch rule (the R1 rule: right after the first SOURCE read of a block): it overwrites the ids buffer the previous block's last write still dereferences
    "prefetch_with_the_source_read_of_the_block": [
        (
            "        if k + 1 < len(sl):\n            tr += src_reads(k + 1)\n",
            '        if k + 1 < len(sl):\n            tr += src_reads(k + 1)\n            nbi = sl[k + 1][0]\n            if first[nbi] == k + 1 and nbi + 1 < len(bl):\n                tr.append(("ids_read", (nbi + 1) & 1, bl[nbi + 1][0]))\n',
        ),
        (
            '        if first[bi] == k and bi + 1 < len(bl):\n            tr.append(("ids_read", (bi + 1) & 1, bl[bi + 1][0]))\n',
            "",
        ),
    ],
    "prefetch_into_the_buffer_in_use": (
        'tr.append(("ids_read", (bi + 1) & 1, bl[bi + 1][0]))',
        'tr.append(("ids_read", bi & 1, bl[bi + 1][0]))',
    ),
    "prefetch_wrong_page": (
        'tr.append(("ids_read", (bi + 1) & 1, bl[bi + 1][0]))',
        'tr.append(("ids_read", (bi + 1) & 1, bl[bi + 1][0] + 1))',
    ),
    "prefetch_dropped": (
        "        if first[bi] == k and bi + 1 < len(bl):",
        "        if False and first[bi] == k and bi + 1 < len(bl):",
    ),
    "write_dereferences_the_other_ids_buffer": ('("write_pool", j, bi & 1,', '("write_pool", j, (bi + 1) & 1,'),
    "first_ids_page_off_by_one": ('tr = [("ids_read", 0, bl[0][0])]', 'tr = [("ids_read", 0, bl[0][0] + 1)]'),
    "source_row_off_by_one": ('("read_src", k & 1, j, a + j)', '("read_src", k & 1, j, a + j + 1)'),
    "all_source_reads_into_slot_zero": ('("read_src", k & 1, j, a + j)', '("read_src", 0, j, a + j)'),
    "quant_reads_the_wrong_slot": ('("quant", k & 1, a, b - a)', '("quant", (k + 1) & 1, a, b - a)'),
    "nan_counted_over_padded_rows": ('("quant", k & 1, a, b - a)', '("quant", k & 1, 0, b - a)'),
    "quant_one_row_too_few": ('("quant", k & 1, a, b - a)', '("quant", k & 1, a, max(b - a - 1, 1))'),
    "stage_row_index_off_by_one": ('("write_pool", j, bi', '("write_pool", (j + 1) % 8, bi'),
}


@pytest.mark.parametrize("name", sorted(MUTANTS))
def test_every_mutant_of_the_trace_is_caught(name, tmp_path, expect_error):
    pairs = MUTANTS[name]
    pairs = pairs if isinstance(pairs, list) else [pairs]
    text = SRC.read_text()
    for old, new in pairs:
        assert (
            text.count(old) == 1
        ), f"mutation anchor of {name} found {text.count(old)} times: kv_quant_rows_plan.py changed, update MUTANTS"
        text = text.replace(old, new)
    path = tmp_path / "kv_quant_rows_plan_mut.py"
    path.write_text(text)
    m = load(path, f"kv_quant_rows_plan_mut_{name}")
    with expect_error((AssertionError, ValueError, IndexError, KeyError, TypeError), "."):
        battery(m)
