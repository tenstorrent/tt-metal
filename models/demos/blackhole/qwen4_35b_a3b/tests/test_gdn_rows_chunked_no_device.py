# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""G-A0c CPU tests (DFLASH2_PLAN.md K-A): the chunked / WY census stub (``QWEN4_GDN_ROWS_CHUNKED_STUB``) and the operand-precision ladder.

1. host plumbing: default off, the values, what the flag implies (``QWEN4_GDN_ROWS_FULL=3``, ``QWEN4_GDN_ROWS_REPLAY=1``), the stub's circular buffers;
2. the kernels' off path (every G-A0c line behind ``GDN_ROWS_CHUNKED``, default 0) and the static op census of ``chunked_round`` (a fingerprint: an edit of the stub's op structure must be followed by a
   recount of KA_DESIGN.md section 3 and ``chunk_numerics_ladder.CENSUS``);
3. the numerics ladder: the committed 128-round result file (``chunk_numerics_ladder.json``) and the conclusions drawn from it, and a few-round re-run of the ladder code itself.
"""

import json
import re
import sys
from pathlib import Path

import pytest

from models.demos.blackhole.qwen4_35b_a3b.ttnn.fused import gdn_step as gs

KDIR = Path(gs.__file__).parent / "kernels"
PERF = Path(__file__).parent / "perf" / "gdn"
SRC = {n: re.sub(r"\s+", " ", (KDIR / f"{n}.cpp").read_text()) for n in ("compute", "reader", "writer")}
sys.path.insert(0, str(PERF))
import chunk_numerics_ladder as L  # noqa: E402


# ---------------------------------------------------------------- host plumbing
def test_default_off(monkeypatch):
    for key in (gs.ROWS_CHUNKED_ENV, gs.ROWS_FULL_ENV, gs.ROWS_REPLAY_ENV):
        monkeypatch.delenv(key, raising=False)
    assert gs.rows_chunked() == 0
    assert gs.rows_full() == (0, 0)


@pytest.mark.parametrize("value", ["1", "2"])
def test_flag_implies_the_v2_shape(monkeypatch, value):
    monkeypatch.setenv(gs.ROWS_CHUNKED_ENV, value)
    monkeypatch.delenv(gs.ROWS_FULL_ENV, raising=False)
    monkeypatch.delenv(gs.ROWS_REPLAY_ENV, raising=False)
    assert gs.rows_chunked() == int(value)
    assert gs.rows_full() == (3, 1)
    monkeypatch.setenv(gs.ROWS_FULL_ENV, "3")  # explicit, but the same
    monkeypatch.setenv(gs.ROWS_REPLAY_ENV, "1")
    assert gs.rows_full() == (3, 1)


@pytest.mark.parametrize(("full", "replay"), [("1", "0"), ("7", "1"), ("3", "2")])
def test_flag_refuses_another_shape(monkeypatch, expect_error, full, replay):
    monkeypatch.setenv(gs.ROWS_CHUNKED_ENV, "1")
    monkeypatch.setenv(gs.ROWS_FULL_ENV, full)
    monkeypatch.setenv(gs.ROWS_REPLAY_ENV, replay)
    with expect_error(ValueError):
        gs.rows_full()


@pytest.mark.parametrize("value", ["3", "-1"])
def test_bad_values(monkeypatch, expect_error, value):
    monkeypatch.setenv(gs.ROWS_CHUNKED_ENV, value)
    with expect_error(ValueError):
        gs.rows_chunked()


def test_stub_circular_buffers():
    taken = {i for i, _, _ in gs.CBS} | {gs.CB_SNEW, gs.CB_OUTS, gs.CB_SNEW_B, gs.CB_OUTS_B, gs.CB_STATE_B, gs.CB_SMM_B}
    taken |= {gs.CB_STATE, gs.CB_SMM, gs.CB_RK, gs.CB_RU, gs.CB_REC, gs.CB_SIGE}
    ids = [i for i, _ in gs.CHUNK_CBS]
    assert len(set(ids)) == len(ids) and not taken & set(ids)
    assert ids == list(range(38, 38 + len(ids))) and max(ids) < 64  # the kernels' constants (compute.cpp) are 38 .. 59
    tiles = sum(p for _, p in gs.CHUNK_CBS)
    assert (
        tiles == 39 and tiles * gs.fp.TILE_BYTES[gs.FP32] == 159_744
    )  # KA_DESIGN.md section 5: 156 KB, not lifetime-pooled
    ids_in_kernel = dict(
        re.findall(
            r"cb_(\w+) = (\d+)", re.search(r"constexpr uint32_t cb_cm = 38.*?cb_sh = 59;", SRC["compute"]).group(0)
        )
    )
    assert sorted(int(v) for v in ids_in_kernel.values()) == ids


# ---------------------------------------------------------------- the kernels
def test_kernels_off_path_is_the_old_code():
    for name in ("compute", "reader", "writer"):
        assert re.search(r"#ifndef GDN_ROWS_CHUNKED #define GDN_ROWS_CHUNKED 0", SRC[name]), name
    c = SRC["compute"]
    assert (
        "#if GDN_ROWS_CHUNKED // G-A0c CENSUS" in c and len(re.findall(r"#if GDN_ROWS_CHUNKED(?! ==)", c)) == 2
    )  # the stub + the hook
    assert "ALWI void recurrence(bool first, bool last) { #if GDN_ROWS_CHUNKED chunked_round(last); return; #endif" in c
    assert (
        '#if GDN_ROWS_CHUNKED == 2 #include "api/compute/triangle_solve.h" #endif' in c
    )  # Blackhole-only header: only the SFPU variant
    # the G-A0b helpers keep their old behaviour by default arguments
    assert "record_pack(uint32_t cb_ksrc = cb_krow, uint32_t cb_usrc = cb_deltab, uint32_t cb_gsrc = cb_decay)" in c
    assert (
        "ALWI void replay_pass(bool keep = false, uint32_t cb_uu = cb_ru)" in c
        and "if (!keep) { snew_wait(); snew_drop(); }" in c
    )
    assert SRC["reader"].count("#if GDN_ROWS_CHUNKED") == 1 and SRC["reader"].count("#else // the item's R rows") == 1
    assert "constexpr bool chunked = GDN_ROWS_CHUNKED != 0;" in SRC["writer"]
    # the writer waits for / pops the o and record sets once per item, not once per row, only when chunked
    assert (
        SRC["writer"].count("if (!chunked || j == 0)") == 2
        and SRC["writer"].count("if (!chunked || j + 1 == pr_rows)") == 2
    )


def test_the_stub_is_the_real_structure():
    body = SRC["compute"][
        SRC["compute"]
        .index("ALWI void chunked_round(bool last) {") : SRC["compute"]
        .index("// The items of one core share a head")
    ]
    # static counts of the call sites (loops not expanded; both solve variants present): the fingerprint of the op structure, KA_DESIGN.md section 3 counts them loop-expanded
    counts = {
        t: body.count(t)
        for t in (
            "matmul_tiles(",
            "copy_tile(",
            "mul_tiles_bcast_cols(",
            "mul_tiles_bcast_rows(",
            "transpose_tile(",
            "pack_tile(",
            "cr_stage(",
            "cr_stage_a<",
            "triangle_solve_tile(",
            "record_pack(",
            "replay_pass(",
            "mm_snew(",
            "exp_tile<",
            "log_tile(",
        )
    }
    counts["cr_stage("] += counts.pop("cr_stage_a<")  # cr_stage_a<bit>: the same stage with a perf-ablation skip
    # call SITES of the source: the default path plus the GDN_CHUNK_OPT branches (OPT 8 / 16 / 32 / 64 duplicate some stages as fewer, fatter
    # DST sections); the default path alone is 12 / 14 / 5 / 1 / 2 / 8 / 17 / 1 / 1 / 1 / 2 / 2 / 1 (the numbers of KA_DESIGN.md section 3)
    assert counts == {
        "matmul_tiles(": 21,
        "copy_tile(": 18,
        "mul_tiles_bcast_cols(": 11,
        "mul_tiles_bcast_rows(": 1,
        "transpose_tile(": 3,
        "pack_tile(": 20,
        "cr_stage(": 20,
        "triangle_solve_tile(": 1,
        "record_pack(": 1,
        "replay_pass(": 1,
        "mm_snew(": 2,
        "exp_tile<": 3,
        "log_tile(": 1,
    }
    # the exponent is masked BEFORE the exp (inf * 0 = NaN otherwise) and the log of a padded gate entry stays finite
    e = body.index("// E_ji = exp(cum_j - cum_i)")
    assert body.index("mulb(0, 2, 0);", e) < body.index("exp_tile<false>(0);", e)
    assert "add_unary_tile(0, 0x0DA24260)" in body  # 1e-30f
    # no FPU op reads a copy-only (unpack-to-dest) circular buffer: the simulator calls that undefined behaviour (cb_vread = 22 was one)
    assert "cb_vread" not in body and 22 in gs.FP32_COPY_CBS
    for cb in gs.FP32_COPY_CBS:
        assert not any(i == cb for i, _ in gs.CHUNK_CBS)


def test_census_model_matches_the_stub_counts():
    short, long = L.CENSUS["short"], L.CENSUS["long"]
    assert (
        short["MM"] == 105 and long["MM"] == 107
    )  # KA_DESIGN.md section 3: 36 conv shifts + 63 + the Neumann / U products (6; 8 for W > 4)
    assert L.N_MM + L.N_SOLVE["short"] + 36 == short["MM"] and L.N_MM + L.N_SOLVE["long"] + 36 == long["MM"]
    # the chunk-side compute of the tf32 stub at W = 4 / 8, us: the figures of KA_DESIGN.md
    assert round(L.chunk_us(4, "tf32", "tf32"), 1) == 29.4 and round(L.chunk_us(8, "tf32", "tf32"), 1) == 30.0
    # the SFPU solve cannot be priced without X (triangle_solve_tile, unmeasured)
    assert L.chunk_us(8, "tf32", "sfpu") is None and L.chunk_us(8, "tf32", "sfpu", tri_us=0.3) == pytest.approx(
        L.chunk_us(8, "tf32", "tf32") - L.TRI_AUX["long"] + 1.2
    )


# ---------------------------------------------------------------- the ladder
RESULT = json.loads((PERF / "chunk_numerics_ladder.json").read_text())


def test_committed_ladder_conclusions():
    """The 128-round x 2-seed result (W = 4, 5, 8): what KA_DESIGN.md section 7 and D-719 say."""
    for w in (4, 5, 8):
        b1, b2 = RESULT[f"W{w}|serial|tf32"], RESULT[f"W{w}|serial|exact"]
        assert (
            5e-4 < b1["o"] < 2e-3 and b2["o"] < 1e-6
        )  # the serial chain at tf32 operands (today) vs exact fp32: 3 decades apart
        cell = lambda op, so: RESULT[f"W{w}|{op}|{so}"]  # noqa: E731
        for key in ("o", "S"):
            assert cell("tf32", "tf32")[key] <= 2 * b1[key]  # tf32 for everything: within 2x of what runs today
            assert (
                cell("tf32", "bf16")[key] > 2 * b1[key] and cell("bf16", "tf32")[key] > 2 * b1[key]
            )  # bf16 anywhere is not
            assert cell("fp32x3", "fp32x3")[key] < 5e-6  # the 3-pass emulation reaches the exact-fp32 class
            assert (
                cell("tf32", "sfpu")[key] == cell("tf32", "fp32x3")[key]
                or cell("tf32", "sfpu")[key] <= 1.1 * cell("tf32", "fp32x3")[key]
            )
        # nothing is within 2x of the exact-fp32 serial chain (o or S, per W): the 3-pass emulation is the closest
        assert max(cell("fp32x3", "fp32x3")[k] / b2[k] for k in ("o", "S")) > 2
    text = L.table(RESULT)
    assert "cheapest set within 2x of B1 (modelled): **tf32 matmuls / tf32 solve** = 30.0 us" in text
    assert "sets within 2x of B2 (exact fp32 serial): none" in text


def test_ladder_code_orders_the_options():
    """A few rounds of the ladder itself (W = 4, one seed): more operand bits, less error."""
    res = L.run(3, [4], [1], [("tf32", "tf32"), ("bf16", "tf32"), ("fp32x3", "fp32x3")], log=lambda *_: None)
    t, b, x = res["W4|tf32|tf32"], res["W4|bf16|tf32"], res["W4|fp32x3|fp32x3"]
    assert x["o"] < t["o"] < b["o"] and x["S"] < t["S"] < b["S"]
    assert res["W4|serial|exact"]["o"] < 1e-5 < res["W4|serial|tf32"]["o"]


def test_ablation_and_opt_switches_are_compiled_out_by_default():
    """QWEN4_GDN_CHUNK_ABL (perf ablation: skipped stages, garbage) and QWEN4_GDN_CHUNK_OPT (real variants) default to 0 in all three kernels and only exist behind the chunked flag on the host."""
    for n in ("compute", "reader", "writer"):
        assert "#ifndef GDN_CHUNK_ABL #define GDN_CHUNK_ABL 0 #endif" in SRC[n], n
    for n in ("compute", "writer", "reader"):
        assert "#ifndef GDN_CHUNK_OPT #define GDN_CHUNK_OPT 0 #endif" in SRC[n], n
    host = (KDIR.parent / "__init__.py").read_text()
    assert host.count("QWEN4_GDN_CHUNK_ABL") == 1 and host.count("QWEN4_GDN_CHUNK_OPT") == 1


@pytest.mark.parametrize(
    "name",
    ["rows_full_ga0c_abl_window.sh", "rows_full_ga0bc_window_v2.sh", "real_chunk_window.sh", "real_chunk_sim.sh"],
)
def test_window_scripts_parse(name):
    import subprocess

    assert subprocess.run(["bash", "-n", str(PERF / name)]).returncode == 0
