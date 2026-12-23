# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Tests for the canonical perf compare module (tt_metal/tt-llk/perf).

This is the module the PR gate runs, so the two-clause rule it enforces —
more than ``threshold`` slower AND more than ``min_cycles`` slower — is what
most of these tests cover.

Run: pytest test_perf_regression_compare.py
"""

import pathlib
import runpy
import sys

import pandas as pd
import pytest

# tt-llk holds a hyphen, so `perf` is not an importable package path; add its
# directory the way both real callers reach it — by filesystem location.
_PERF = pathlib.Path(__file__).parents[3] / "perf"
sys.path.insert(0, str(_PERF))
from regression_compare import (  # noqa: E402
    DEFAULT_MIN_CYCLES,
    DEFAULT_THRESHOLD,
    _medians,
    compare_runs,
    coverage_gap,
    main,
    render_report,
)

# Magnitudes are realistic cycle counts, not toy numbers: the verdict depends on
# an absolute cycle floor, so a test written at 100 cycles would prove nothing
# about a TILE_LOOP measured in thousands.
_INIT = 900.0
_TILE_LOOP = 2000.0


def _csv(
    tmp_path,
    name,
    init,
    tile_loop,
    run_type="MATH_ISOLATE",
    tile_cnt=4,
    module="perf_x",
    extra=None,
):
    # The real layout: <run>/<module>/<module>.csv, one directory per run here.
    path = tmp_path / name.removesuffix(".csv") / f"{module}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = {
        "marker": ["INIT", "TILE_LOOP"],
        "tile_cnt": [tile_cnt, tile_cnt],  # a config column -> part of the key
        f"mean({run_type})": [init, tile_loop],
    }
    for key, value in (extra or {}).items():
        columns[key] = [value, value]
    pd.DataFrame(columns).to_csv(path, index=False)
    return str(path)


def _sides(tmp_path, base, cur, **kw):
    baseline = [_csv(tmp_path, f"b{i}.csv", *base, **kw) for i in range(3)]
    current = [_csv(tmp_path, f"c{i}.csv", *cur, **kw) for i in range(3)]
    return current, baseline


def _markers(records):
    return {r["marker"] for r in records}


# --- the two-clause rule ----------------------------------------------------


def test_both_clauses_met_is_a_regression(tmp_path):
    """+10% and +200 cycles on TILE_LOOP. Both clauses hold."""
    current, baseline = _sides(tmp_path, (_INIT, _TILE_LOOP), (_INIT, _TILE_LOOP + 200))

    result = compare_runs(current, baseline)

    assert _markers(result["regressions"]) == {"TILE_LOOP"}
    assert abs(result["regressions"][0]["delta"] - 0.10) < 1e-9


def test_percentage_alone_is_not_a_regression(tmp_path):
    """INIT moves +2.2%, which clears the threshold, but only 20 cycles.

    This is the case the cycle floor exists for: a small marker with jitter.
    """
    current, baseline = _sides(tmp_path, (_INIT, _TILE_LOOP), (_INIT + 20, _TILE_LOOP))

    result = compare_runs(current, baseline)

    assert not result["regressions"]
    assert result["noise_filtered"] == 1


def test_cycles_alone_is_not_a_regression(tmp_path):
    """TILE_LOOP moves +38 cycles, over the floor, but only 1.9% of a big number."""
    current, baseline = _sides(
        tmp_path, (_INIT, _TILE_LOOP), (_INIT, _TILE_LOOP * 1.019)
    )

    assert (_TILE_LOOP * 0.019) > DEFAULT_MIN_CYCLES  # the cycle clause holds
    assert 0.019 < DEFAULT_THRESHOLD  # the percentage clause does not

    result = compare_runs(current, baseline)

    assert not result["regressions"]


def test_improvement_is_symmetric(tmp_path):
    current, baseline = _sides(tmp_path, (_INIT, _TILE_LOOP), (_INIT, _TILE_LOOP - 200))

    result = compare_runs(current, baseline)

    assert _markers(result["improvements"]) == {"TILE_LOOP"}
    assert not result["regressions"]


def test_min_cycles_zero_disables_the_absolute_clause(tmp_path):
    current, baseline = _sides(tmp_path, (_INIT, _TILE_LOOP), (_INIT + 20, _TILE_LOOP))

    result = compare_runs(current, baseline, min_cycles=0)

    assert _markers(result["regressions"]) == {"INIT"}


# --- points and coverage ----------------------------------------------------


def test_unchanged_run_still_compares_every_point(tmp_path):
    current, baseline = _sides(tmp_path, (_INIT, _TILE_LOOP), (_INIT, _TILE_LOOP))

    result = compare_runs(current, baseline)

    assert not result["regressions"]
    assert len(result["records"]) == 2


def test_merged_module_matches_the_baseline_of_the_old_module(tmp_path):
    # perf_math_matmul was merged into perf_matmul: its baseline points match the merged module.
    extra = {"dst_index": 0, "num_blocks": 1}
    baseline = [
        _csv(
            tmp_path,
            "baseline.csv",
            _INIT,
            _TILE_LOOP,
            module="perf_math_matmul",
            extra=extra,
        )
    ]
    current = [
        _csv(
            tmp_path,
            "current.csv",
            _INIT,
            _TILE_LOOP,
            module="perf_matmul",
            extra=extra,
        )
    ]

    result = compare_runs(current, baseline)

    assert len(result["records"]) == 2
    assert not result["new_points"] and not result["missing_points"]


def test_old_long_k_rows_match_the_widened_merged_module(tmp_path):
    # The old perf_matmul reported no tile-shape or block columns; perf_math_matmul did.
    wide = {
        "dst_index": 0,
        "in0_c_dim": 32,
        "in0_r_dim": 32,
        "in1_c_dim": 32,
        "in1_r_dim": 32,
        "input_num_blocks": 1,
        "num_blocks": 1,
        "output_num_blocks": 1,
        "partial_a": False,
        "partial_b": False,
        "partial_face_math": False,
        "partial_face_pack": False,
        "row_mop": False,
        "unpack_transpose_within_face": "Transpose.No",
    }
    tiles = {"num_tiles_in_block": 8, "input_num_tiles_in_block": 8}
    tiles["output_num_tiles_in_block"] = 8
    short_k = {**wide, "dst_index": 2, **tiles}
    baseline = [
        _csv(
            tmp_path, "b_long.csv", _INIT, _TILE_LOOP, tile_cnt=32, module="perf_matmul"
        ),
        _csv(
            tmp_path,
            "b_short.csv",
            _INIT,
            _TILE_LOOP,
            tile_cnt=4,
            module="perf_math_matmul",
            extra=short_k,
        ),
    ]
    current = [
        _csv(
            tmp_path,
            "c_long.csv",
            _INIT,
            _TILE_LOOP,
            tile_cnt=32,
            module="perf_matmul",
            extra={**wide, **tiles},
        ),
        _csv(
            tmp_path,
            "c_short.csv",
            _INIT,
            _TILE_LOOP,
            tile_cnt=4,
            module="perf_matmul",
            extra=short_k,
        ),
    ]

    result = compare_runs(current, baseline)

    assert len(result["records"]) == 4
    assert not result["new_points"] and not result["missing_points"]


def test_old_quasar_report_matches_the_single_output_rows_of_the_current_one(tmp_path):
    repeat = {"num_blocks": 1, "input_num_blocks": 1, "output_num_blocks": 1}
    baseline = [_csv(tmp_path, "b.csv", _INIT, _TILE_LOOP, module="perf_matmul_quasar")]
    current = [
        _csv(
            tmp_path,
            "c_single.csv",
            _INIT,
            _TILE_LOOP,
            module="perf_matmul_quasar",
            extra=repeat,
        ),
        _csv(
            tmp_path,
            "c_handoff.csv",
            _INIT,
            _TILE_LOOP,
            tile_cnt=16,
            module="perf_matmul_quasar",
            extra={key: 4 for key in repeat},
        ),
    ]

    result = compare_runs(current, baseline)

    assert len(result["records"]) == 2
    assert len(result["new_points"]) == 2  # the repeated-output rows have no baseline
    assert not result["missing_points"]


def test_column_defaults_are_columns_of_their_catalog_entry():
    import regression_compare

    catalog = runpy.run_path(str(regression_compare.SCHEMA_CATALOG))
    for name in ("PERF_TEST_SCHEMAS", "PERF_TEST_SCHEMAS_QSR"):
        for test, entry in catalog[name].items():
            legacy = set(entry.get("column_defaults", ())) | set(
                entry.get("derived_columns", ())
            )
            assert legacy <= set(entry["columns"]), test


# a baseline under either old module name compares as perf_eltwise_unary_sfpu.
@pytest.mark.parametrize("old_module", ["perf_vif_targets", "perf_vif_equiv_sweep"])
def test_renamed_module_compares_through_schema_alias(tmp_path, old_module):
    baseline = [
        _csv(
            tmp_path,
            "baseline.csv",
            _INIT,
            _TILE_LOOP,
            module=old_module,
        )
    ]
    current = [
        _csv(
            tmp_path,
            "current.csv",
            _INIT,
            _TILE_LOOP,
            module="perf_eltwise_unary_sfpu",
        )
    ]

    result = compare_runs(current, baseline)

    assert len(result["records"]) == 2
    assert not result["new_points"]
    assert {record["test_module"] for record in result["records"]} == {
        "perf_eltwise_unary_sfpu"
    }


def _column_csv(tmp_path, name, module, column, value=4):
    path = tmp_path / name / f"{module}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        {
            "marker": ["TILE_LOOP"],
            column: [value],
            "mean(L1_TO_L1)": [_TILE_LOOP],
        }
    ).to_csv(path, index=False)
    return str(path)


@pytest.mark.parametrize(
    "module, old, new",
    [
        ("perf_sfpu_reduce_sdpa", "reduce_pool_type", "pool_type"),
        ("perf_sfpu_ternary", "ternary_mathop", "mathop"),
    ],
)
def test_renamed_column_matches_old_baseline(tmp_path, module, old, new):
    baseline = [_column_csv(tmp_path, "b", module, old, "X")]
    current = [_column_csv(tmp_path, "c", module, new, "X")]

    result = compare_runs(current, baseline)

    assert len(result["records"]) == 1
    assert not result["new_points"]


def test_renamed_module_and_column_match_together(tmp_path):
    baseline = [_column_csv(tmp_path, "b", "perf_pack_dest_bank", "tile_cnt")]
    current = [_column_csv(tmp_path, "c", "perf_pack_l1_acc", "tile_cnt")]

    assert len(compare_runs(current, baseline)["records"]) == 1


def test_column_alias_only_applies_to_its_own_test(tmp_path):
    # `ternary_mathop` is only a legacy name inside perf_sfpu_ternary. Two values per
    # column: a one-sided column with a single value is dropped as not telling points apart.
    baseline = [
        _column_csv(tmp_path, "b", "perf_x", "ternary_mathop", "X"),
        _column_csv(tmp_path, "b2", "perf_x", "ternary_mathop", "Y"),
    ]
    current = [
        _column_csv(tmp_path, "c", "perf_x", "mathop", "X"),
        _column_csv(tmp_path, "c2", "perf_x", "mathop", "Y"),
    ]

    result = compare_runs(current, baseline)

    assert not result["records"]
    assert len(result["new_points"]) == 2


def _vector_mode_csv(tmp_path, name, modes, tile_loop=_TILE_LOOP, module=None):
    # perf_sfpu_binop_scalar declares column_defaults {vector_mode: VectorMode.RC}.
    module = module or "perf_sfpu_binop_scalar"
    path = tmp_path / name / f"{module}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = {"marker": ["TILE_LOOP"] * max(len(modes), 1)}
    if modes:
        columns["vector_mode"] = modes
    columns["mean(L1_TO_L1)"] = [tile_loop] * max(len(modes), 1)
    pd.DataFrame(columns).to_csv(path, index=False)
    return str(path)


def test_a_baseline_without_a_defaulted_column_matches_its_default(tmp_path):
    baseline = [_vector_mode_csv(tmp_path, "b", [])]
    current = [
        _vector_mode_csv(
            tmp_path,
            "c",
            ["VectorMode.RC", "VectorMode.R", "VectorMode.C"],
            tile_loop=_TILE_LOOP * 1.5,
        )
    ]

    result = compare_runs(current, baseline)

    # The baseline measured RC, so RC is compared (and regressed); R and C are new.
    assert [dict(r["config"])["vector_mode"] for r in result["regressions"]] == [
        "VectorMode.RC"
    ]
    assert len(result["new_points"]) == 2 and not result["missing_points"]


def _transpose_block_csv(tmp_path, name, blocks, tile_loop=_TILE_LOOP):
    # perf_transpose_dest_quasar declares column_defaults {transpose_block: False}.
    path = tmp_path / name / "perf_transpose_dest_quasar.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = {"marker": ["TILE_LOOP"] * max(len(blocks), 1)}
    if blocks:
        columns["transpose_block"] = blocks
    columns["mean(L1_TO_L1)"] = [tile_loop] * max(len(blocks), 1)
    pd.DataFrame(columns).to_csv(path, index=False)
    return str(path)


def test_a_version_6_transpose_dest_baseline_matches_the_tile_form(tmp_path):
    # A v6 baseline has no transpose_block column: its points ran one transpose_tile per tile.
    baseline = [_transpose_block_csv(tmp_path, "b", [])]
    current = [
        _transpose_block_csv(tmp_path, "c", [False, True], tile_loop=_TILE_LOOP * 1.5)
    ]

    result = compare_runs(current, baseline)

    # The tile form is compared (and regressed); only the block form is new.
    assert [dict(r["config"])["transpose_block"] for r in result["regressions"]] == [
        False
    ]
    assert len(result["new_points"]) == 1 and not result["missing_points"]


def test_a_column_default_only_applies_to_its_own_test(tmp_path):
    baseline = [_vector_mode_csv(tmp_path, "b", [], module="perf_x")]
    current = [
        _vector_mode_csv(
            tmp_path, "c", ["VectorMode.RC", "VectorMode.R"], module="perf_x"
        )
    ]

    result = compare_runs(current, baseline)

    assert not result["records"]
    assert len(result["new_points"]) == 2 and len(result["missing_points"]) == 1


def _transpose_reinit_csv(tmp_path, name, reinits, tile_loop=_TILE_LOOP):
    # perf_transpose_dest_quasar declares column_defaults {transpose_reinit: 0}.
    path = tmp_path / name / "perf_transpose_dest_quasar.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = {"marker": ["TILE_LOOP"] * len(reinits)}
    if any(r is not None for r in reinits):
        columns["transpose_reinit"] = reinits
    columns["mean(L1_TO_L1)"] = [tile_loop] * len(reinits)
    pd.DataFrame(columns).to_csv(path, index=False)
    return str(path)


def test_a_transpose_dest_baseline_without_transpose_reinit_matches_reinit_zero(
    tmp_path,
):
    # A report from before the column existed ran transpose_init once, in INIT: reinit 0.
    baseline = [_transpose_reinit_csv(tmp_path, "b", [None])]
    current = [_transpose_reinit_csv(tmp_path, "c", [0, 1], tile_loop=_TILE_LOOP * 1.5)]

    result = compare_runs(current, baseline)

    assert [dict(r["config"])["transpose_reinit"] for r in result["regressions"]] == [0]
    assert len(result["new_points"]) == 1 and not result["missing_points"]


def test_missing_schema_catalog_stops_the_gate(tmp_path, monkeypatch):
    import regression_compare

    monkeypatch.setattr(regression_compare, "SCHEMA_CATALOG", tmp_path / "none.py")
    monkeypatch.setattr(regression_compare, "_HISTORY", None)

    with pytest.raises(  # allow-pytest.raises: no expect_error fixture in LLK suite
        SystemExit
    ):
        regression_compare._naming_history()


def test_new_config_is_reported_not_flagged(tmp_path):
    baseline = [_csv(tmp_path, "b.csv", _INIT, _TILE_LOOP, tile_cnt=4)]
    # tile_cnt=8 exists on the current side only, so it has nothing to compare to.
    current = [_csv(tmp_path, "c.csv", _INIT, _TILE_LOOP * 4, tile_cnt=8)]

    result = compare_runs(current, baseline)

    assert len(result["new_points"]) == 2
    assert not result["regressions"]
    assert not result["records"]  # nothing was actually compared


def test_baseline_point_this_run_did_not_measure_is_counted(tmp_path):
    baseline = [_csv(tmp_path, "b.csv", _INIT, _TILE_LOOP, tile_cnt=4)]
    current = [_csv(tmp_path, "c.csv", _INIT, _TILE_LOOP, tile_cnt=8)]

    result = compare_runs(current, baseline)

    assert len(result["missing_points"]) == 2
    assert len(result["new_points"]) == 2
    assert not result["records"]


def test_full_coverage_leaves_missing_points_empty(tmp_path):
    baseline = [_csv(tmp_path, "b.csv", _INIT, _TILE_LOOP, tile_cnt=4)]
    current = [_csv(tmp_path, "c.csv", _INIT, _TILE_LOOP, tile_cnt=4)]

    result = compare_runs(current, baseline)

    assert not result["missing_points"]
    assert not result["new_points"]
    assert len(result["records"]) == 2


def test_a_column_one_side_added_keeps_the_other_points_comparable(tmp_path):
    baseline = [_csv(tmp_path, "b.csv", _INIT, _TILE_LOOP)]
    current = [_csv(tmp_path, "c.csv", _INIT, _TILE_LOOP, extra={"new_knob": "on"})]

    result = compare_runs(current, baseline)

    assert len(result["records"]) == 2
    assert not result["new_points"] and not result["missing_points"]


def test_a_loop_factor_one_side_added_is_not_compared_raw(tmp_path):
    # perf_transpose_dest gained LOOP_FACTOR=32: 32 times the work, the same per-tile cost.
    baseline = [_csv(tmp_path, "b.csv", _INIT, _TILE_LOOP)]
    current = [
        _csv(tmp_path, "c.csv", _INIT, _TILE_LOOP * 32, extra={"loop_factor": 32})
    ]

    result = compare_runs(current, baseline)

    assert not result["regressions"] and not result["records"]
    assert len(result["new_points"]) == 2 and len(result["missing_points"]) == 2


@pytest.mark.parametrize("side", ["current", "baseline"])
def test_a_one_sided_loop_factor_of_one_still_matches(tmp_path, side):
    plain = _csv(tmp_path, "p.csv", _INIT, _TILE_LOOP)
    looped = _csv(tmp_path, "l.csv", _INIT, _TILE_LOOP, extra={"loop_factor": 1})
    current, baseline = (
        ([looped], [plain]) if side == "current" else ([plain], [looped])
    )

    result = compare_runs(current, baseline)

    assert len(result["records"]) == 2
    assert not result["new_points"] and not result["missing_points"]


def test_runs_with_different_accounting_versions_are_not_compared(tmp_path):
    # A report without the column is version 1: its timings are defined differently.
    baseline = [_csv(tmp_path, "b.csv", _INIT, _TILE_LOOP)]
    current = [
        _csv(tmp_path, "c.csv", _INIT, _TILE_LOOP, extra={"accounting_version": 2})
    ]

    result = compare_runs(current, baseline)

    assert not result["records"] and not result["regressions"]
    assert len(result["new_points"]) == 2 and len(result["missing_points"]) == 2


def test_runs_with_the_same_accounting_version_are_compared(tmp_path):
    baseline = [
        _csv(tmp_path, "b.csv", _INIT, _TILE_LOOP, extra={"accounting_version": 2})
    ]
    current = [
        _csv(tmp_path, "c.csv", _INIT, _TILE_LOOP, extra={"accounting_version": 2})
    ]

    result = compare_runs(current, baseline)

    assert len(result["records"]) == 2
    assert not result["new_points"] and not result["missing_points"]


def test_a_column_another_module_has_is_still_one_sided_here(tmp_path):
    baseline = [
        _csv(tmp_path, "b.csv", _INIT, _TILE_LOOP, module="perf_x"),
        _csv(tmp_path, "b.csv", _INIT, _TILE_LOOP, module="perf_y", extra={"knob": 1}),
    ]
    current = [
        _csv(tmp_path, "c.csv", _INIT, _TILE_LOOP, module="perf_x", extra={"knob": 1}),
        _csv(tmp_path, "c.csv", _INIT, _TILE_LOOP, module="perf_y", extra={"knob": 1}),
    ]

    result = compare_runs(current, baseline)

    assert len(result["records"]) == 4
    assert not result["new_points"] and not result["missing_points"]


def test_a_new_module_is_the_suite_changing_not_a_gap(tmp_path):
    baseline = [_csv(tmp_path, "b.csv", _INIT, _TILE_LOOP, module="perf_x")]
    current = [
        _csv(tmp_path, "c.csv", _INIT, _TILE_LOOP, module="perf_x"),
        _csv(tmp_path, "c.csv", _INIT, _TILE_LOOP, module="perf_new"),
    ]

    result = compare_runs(current, baseline)
    gap_new, gap_missing, added, removed = coverage_gap(result)

    assert added == ["perf_new"] and removed == []
    assert not gap_new and not gap_missing


def test_a_sweep_that_changed_shape_is_a_gap(tmp_path):
    baseline = [_csv(tmp_path, "b.csv", _INIT, _TILE_LOOP, tile_cnt=4)]
    current = [_csv(tmp_path, "c.csv", _INIT, _TILE_LOOP, tile_cnt=8)]

    result = compare_runs(current, baseline)
    gap_new, gap_missing, added, removed = coverage_gap(result)

    assert added == [] and removed == []
    assert len(gap_new) == 2 and len(gap_missing) == 2


def test_require_full_coverage_ignores_points_with_no_baseline(tmp_path):
    _csv(tmp_path, "b3.csv", _INIT, _TILE_LOOP, tile_cnt=4)
    _csv(tmp_path, "c3.csv", _INIT, _TILE_LOOP, tile_cnt=4)
    _csv(tmp_path, "c4.csv", _INIT, _TILE_LOOP, tile_cnt=8)

    with pytest.raises(  # allow-pytest.raises: no expect_error in LLK suite
        SystemExit
    ) as exc:
        main(
            [
                "--current",
                str(tmp_path / "c[34]" / "*.csv"),
                "--baseline",
                str(tmp_path / "b3" / "*.csv"),
                "--report",
                str(tmp_path / "r2.md"),
                "--require-full-coverage",
            ]
        )
    assert exc.value.code == 0


def test_require_full_coverage_exits_two_on_a_short_run(tmp_path):
    _csv(tmp_path, "b1.csv", _INIT, _TILE_LOOP, tile_cnt=4)
    _csv(tmp_path, "b2.csv", _INIT, _TILE_LOOP, tile_cnt=8)
    _csv(tmp_path, "c1.csv", _INIT, _TILE_LOOP, tile_cnt=4)

    argv = [
        "--current",
        str(tmp_path / "c1" / "*.csv"),
        "--baseline",
        str(tmp_path / "b*" / "*.csv"),
        "--report",
        str(tmp_path / "report.md"),
        "--require-full-coverage",
    ]

    with pytest.raises(  # allow-pytest.raises: no expect_error in LLK suite
        SystemExit
    ) as exc:
        main(argv)
    assert exc.value.code == 2

    with pytest.raises(  # allow-pytest.raises: no expect_error in LLK suite
        SystemExit
    ) as exc:
        main(argv[:-1])
    assert exc.value.code == 0


def test_run_type_filter_keeps_only_what_was_asked_for(tmp_path):
    baseline = [_csv(tmp_path, "b.csv", _INIT, _TILE_LOOP, run_type="L1_TO_L1")]
    current = [_csv(tmp_path, "c.csv", _INIT, _TILE_LOOP + 200, run_type="L1_TO_L1")]

    assert compare_runs(current, baseline, run_types="L1_TO_L1")["regressions"]
    # A filter that matches nothing must empty the comparison, not pass it.
    assert not compare_runs(current, baseline, run_types="MATH_ISOLATE")["records"]


# --- the median ------------------------------------------------------------


def test_median_ignores_one_wild_iteration(tmp_path):
    """Three iterations, one of them absurd. The median must not move."""
    baseline = [_csv(tmp_path, f"b{i}.csv", _INIT, _TILE_LOOP) for i in range(3)]
    current = [
        _csv(tmp_path, "c0.csv", _INIT, _TILE_LOOP),
        _csv(tmp_path, "c1.csv", _INIT, _TILE_LOOP),
        _csv(tmp_path, "c2.csv", _INIT, _TILE_LOOP * 10),
    ]

    result = compare_runs(current, baseline)

    assert not result["regressions"]


def test_medians_tolerate_frames_with_different_columns(tmp_path):
    """Iterations need not agree on their sweep columns.

    A column absent from one frame must stay out of that frame's point key,
    rather than merging its rows into another point.
    """
    wide = pd.DataFrame(
        {
            "marker": ["TILE_LOOP"],
            "tile_cnt": [4],
            "math_fidelity": ["HiFi4"],
            "mean(L1_TO_L1)": [_TILE_LOOP],
        }
    )
    narrow = pd.DataFrame(
        {"marker": ["TILE_LOOP"], "tile_cnt": [4], "mean(L1_TO_L1)": [_TILE_LOOP]}
    )

    medians = _medians([wide, narrow])

    assert len(medians) == 2  # two distinct points, not one merged point


def test_medians_of_no_frames_is_empty():
    assert _medians([]) == {}
    assert _medians([pd.DataFrame()]) == {}


def test_points_csv_streams_every_point_with_its_config(tmp_path):
    from regression_compare import _write_points_csv

    records = [
        {
            "marker": "TILE_LOOP",
            "run_type": "L1_TO_L1",
            "current": 2130.0,
            "baseline": 2000.0,
            "delta": 0.065,
            "abs_delta": 130.0,
            "test_module": "perf_matmul",
            "config": (("tile_cnt", 2),),
        },
        {
            "marker": "INIT",
            "run_type": "L1_TO_L1",
            "current": 90.0,
            "baseline": 100.0,
            "delta": -0.10,
            "abs_delta": -10.0,
            "test_module": "perf_pack",
            "config": (("dst_index", 0),),
        },
    ]
    out = tmp_path / "p.csv"
    assert _write_points_csv(records, str(out)) is True
    frame = pd.read_csv(out)

    assert list(frame["marker"]) == ["TILE_LOOP", "INIT"]  # worst delta first
    assert set(frame.columns) >= {"tile_cnt", "dst_index", "test_module"}
    assert frame.loc[0, "delta_pct"] == 6.5


def test_points_csv_writes_nothing_when_there_is_nothing(tmp_path):
    from regression_compare import _write_points_csv

    out = tmp_path / "p.csv"
    assert _write_points_csv([], str(out)) is False
    assert not out.exists()


def test_identical_configs_share_one_pair_object():
    from regression_compare import _point_key

    a = _point_key("INIT", [("tile_cnt", 2), ("dst_index", 0)])
    b = _point_key("TILE_LOOP", [("tile_cnt", 2), ("dst_index", 0)])
    assert a[1] == b[1]
    for x, y in zip(a[1], b[1]):
        assert x is y


def _record(module, marker, **config):
    return {
        "marker": marker,
        "run_type": "L1_TO_L1",
        "current": 110.0,
        "baseline": 100.0,
        "delta": 0.10,
        "abs_delta": 10.0,
        "test_module": module,
        "config": tuple(sorted(config.items())),
    }


def test_report_table_names_the_test_and_keeps_the_whole_config():
    from regression_compare import _delta_table

    wide = {f"param_{i}": f"a_long_enough_value_{i}" for i in range(20)}
    text = "\n".join(
        _delta_table(
            [_record("perf_eltwise_unary_sfpu", "TILE_LOOP", **wide)],
            caption="Top 1 regressions",
        )
    )

    assert "| test |" in text
    assert "perf_eltwise_unary_sfpu" in text
    assert "…" not in text
    for key, value in wide.items():
        assert f"`{key}={value}`" in text


def test_report_table_leaves_out_what_never_changes_in_the_test():
    from regression_compare import _delta_table, _fixed_params

    rows = [
        _record("perf_pack", "INIT", shared="x", tile_cnt=2),
        _record("perf_pack", "INIT", shared="x", tile_cnt=8),
    ]
    lines = _delta_table(rows, caption="c", fixed=_fixed_params(rows))
    row = [l for l in lines if l.startswith("| 1 |")][0]
    assert "| `tile_cnt=2` |" in row and "shared" not in row


def test_report_shortens_enum_and_whole_float_values_and_groups_formats():
    from regression_compare import _params

    config = {
        "dest_acc": "DestAccumulation.Yes",
        "loop_factor": 64.0,
        "formats.input_A": "Float16",
        "formats.input_B": "Float16",
        "formats.output": "Float32",
    }
    assert _params(tuple(config.items())) == (
        "`dest_acc=Yes`, `formats.input=Float16`, `formats.output=Float32`, "
        "`loop_factor=64`"
    )


def test_report_names_the_arch_and_folds_the_improvements(tmp_path):
    current, baseline = _sides(
        tmp_path, (_INIT, _TILE_LOOP), (_INIT, _TILE_LOOP * 1.10)
    )
    text = render_report(
        compare_runs(baseline, current),
        threshold=DEFAULT_THRESHOLD,
        test="LLK perf",
        baseline_sha="a",
        current_sha="b",
        arch="wormhole",
    )
    assert text.startswith("# Perf compare — LLK perf — Wormhole")
    assert "**Wormhole: ✅ no regressions**" in text
    assert "<summary>All 1 improvement findings (faster on current)</summary>" in text


def test_report_folds_the_regressions_too(tmp_path):
    current, baseline = _sides(
        tmp_path, (_INIT, _TILE_LOOP), (_INIT, _TILE_LOOP * 1.10)
    )
    text = render_report(
        compare_runs(current, baseline),
        threshold=DEFAULT_THRESHOLD,
        test="LLK perf",
        baseline_sha="a",
        current_sha="b",
    )
    assert "<summary>All 1 regression findings (slower on current)</summary>" in text


def test_defaults_are_the_measured_ones():
    # perf_compare_commits.sh and the gate both lean on these; keep them pinned.
    assert DEFAULT_THRESHOLD == 0.02
    assert DEFAULT_MIN_CYCLES == 30.0


def test_report_names_the_verdict_and_the_regression(tmp_path):
    current, baseline = _sides(
        tmp_path, (_INIT, _TILE_LOOP), (_INIT, _TILE_LOOP * 1.10)
    )
    result = compare_runs(current, baseline)
    text = render_report(
        result,
        threshold=DEFAULT_THRESHOLD,
        test="LLK perf",
        baseline_sha="aaa",
        current_sha="bbb",
    )
    assert "REGRESSIONS FOUND" in text
    assert "TILE_LOOP" in text and "+10.0%" in text


def test_clean_report_says_so(tmp_path):
    current, baseline = _sides(tmp_path, (_INIT, _TILE_LOOP), (_INIT, _TILE_LOOP))
    text = render_report(
        compare_runs(current, baseline),
        threshold=DEFAULT_THRESHOLD,
        test="LLK perf",
        baseline_sha="aaa",
        current_sha="aaa",
    )
    assert "no regressions" in text


def test_two_modules_on_one_config_stay_separate_points(tmp_path):
    """perf_a regresses 20%, perf_b does not; the regression is not halved."""
    base = [
        _csv(tmp_path, "b0.csv", _INIT, _TILE_LOOP, module="perf_a"),
        _csv(tmp_path, "b1.csv", _INIT, _TILE_LOOP, module="perf_b"),
    ]
    cur = [
        _csv(tmp_path, "c0.csv", _INIT, _TILE_LOOP * 1.2, module="perf_a"),
        _csv(tmp_path, "c1.csv", _INIT, _TILE_LOOP, module="perf_b"),
    ]

    result = compare_runs(cur, base)

    (reg,) = result["regressions"]
    assert reg["test_module"] == "perf_a"
    assert abs(reg["delta"] - 0.20) < 1e-9


def test_run_type_presets_select_the_right_metrics(tmp_path):
    base = [_csv(tmp_path, "b.csv", _INIT, _TILE_LOOP, run_type="MATH_ISOLATE")]
    cur = [_csv(tmp_path, "c.csv", _INIT, _TILE_LOOP + 200, run_type="MATH_ISOLATE")]

    assert compare_runs(cur, base, run_types="ALL_ISOLATION_MODES")["regressions"]
    assert compare_runs(cur, base, run_types="ALL_MODES")["regressions"]
    assert not compare_runs(cur, base, run_types="L1_TO_L1")["records"]


def test_points_that_differ_only_in_marker_and_run_type_are_one_finding():
    from regression_compare import _delta_table

    rows = [
        dict(_record("perf_eltwise_unary_sfpu", marker, mathop="Square"), run_type=rt)
        for marker in ("TILE_LOOP", "KERNEL")
        for rt in ("L1_TO_L1", "MATH_ISOLATE")
    ]
    text = "\n".join(_delta_table(rows, caption="c"))
    body = [l for l in text.splitlines() if l.startswith("| 1 |")]
    assert len(body) == 1 and "| 4 |" in body[0]
    assert "KERNEL, TILE_LOOP" in body[0] and "L1_TO_L1, MATH_ISOLATE" in body[0]
    assert not any(l.startswith("| 2 |") for l in text.splitlines())


def test_a_module_threshold_overrides_the_default(tmp_path):
    rise = (_INIT, _TILE_LOOP * 1.08)
    noisy = _sides(tmp_path / "a", (_INIT, _TILE_LOOP), rise, module="perf_matmul")
    quiet = _sides(tmp_path / "b", (_INIT, _TILE_LOOP), rise, module="perf_pack")
    result = compare_runs(
        noisy[0] + quiet[0],
        noisy[1] + quiet[1],
        threshold=0.03,
        module_thresholds={"perf_matmul": 0.10},
    )
    assert {r["test_module"] for r in result["regressions"]} == {"perf_pack"}


def test_the_report_names_the_module_thresholds(tmp_path):
    current, baseline = _sides(tmp_path, (_INIT, _TILE_LOOP), (_INIT, _TILE_LOOP + 200))
    text = render_report(
        compare_runs(current, baseline),
        threshold=0.03,
        test="t",
        baseline_sha="a",
        current_sha="b",
        module_thresholds={"perf_matmul": 0.10},
    )
    assert "Per-module thresholds: perf_matmul 10%." in text


def test_a_bad_module_threshold_is_refused():
    from regression_compare import _module_thresholds

    assert _module_thresholds("") == {}
    assert _module_thresholds("perf_matmul=0.25, perf_math_matmul=0.25") == {
        "perf_matmul": 0.25,
        "perf_math_matmul": 0.25,
    }
    with pytest.raises(SystemExit):  # allow-pytest.raises: no expect_error in LLK suite
        _module_thresholds("perf_matmul")


def test_a_run_type_preset_selects_its_run_types(tmp_path):
    rise = (_INIT, _TILE_LOOP + 200)
    iso = _sides(tmp_path / "i", (_INIT, _TILE_LOOP), rise, run_type="PACK_ISOLATE")
    l1 = _sides(tmp_path / "l", (_INIT, _TILE_LOOP), rise, run_type="L1_TO_L1")
    result = compare_runs(
        iso[0] + l1[0], iso[1] + l1[1], run_types="ALL_ISOLATION_MODES"
    )
    assert {r["run_type"] for r in result["regressions"]} == {"PACK_ISOLATE"}
