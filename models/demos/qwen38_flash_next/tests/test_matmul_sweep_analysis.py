# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Host-only checks of the matmul profile readers on synthetic Tracy ops reports: perf/analyze_matmul_sweep.py
(signpost pairing and op counts of the sweep's profiled calls) and perf/analyze_decode_matmuls.py (which program each
serving-decode matmul ran in a model profile). No device."""

import pandas as pd
import pytest

from models.demos.qwen38_flash_next.perf import analyze_decode_matmuls as dm
from models.demos.qwen38_flash_next.perf import analyze_matmul_sweep as sweep
from models.demos.qwen38_flash_next.perf.analyze_profile_moe import KERNEL
from models.demos.qwen38_flash_next.tt.matmul_configs import TILE

MATMUL = "MatmulDeviceOperation"
CALLS = 5


def _signpost(name):
    return {"OP CODE": name, "OP TYPE": "signpost", KERNEL: ""}


def _op(code=MATMUL, ns=1000.0):
    return {"OP CODE": code, "OP TYPE": "tt_dnn_device", KERNEL: ns}


def _span(variant, ops):
    return [_signpost(f"start_{variant}"), *ops, _signpost(f"end_{variant}")]


def _report(*rows):
    return pd.DataFrame([r for group in rows for r in group])


def _result(variants, ops_per_call=1):
    return {
        "matmul": "router",
        "m": 32,
        "k": 2560,
        "n": 512,
        "batch": 1,
        "weight_dtype": "BFLOAT16",
        "output_dtype": "FLOAT32",
        "weight_bytes": 80 * 16 * 2048,
        "floor_us": 5.1,
        "calls_per_step": 48,
        "profiled_calls": CALLS,
        "ops_per_call": ops_per_call,
        "device_grid": [12, 10],
        "variants": [
            {
                "variant": v,
                "status": "ok",
                "fp32_acc": True,
                "in_l1": False,
                "out_l1": False,
                "output_dtype": "FLOAT32",
                "pcc": 1.0,
                "bit_identical_to_default": True,
                "max_abs_diff_to_default": 0.0,
            }
            for v in variants
        ],
    }


def _ops(n, ns=1000.0):
    return [_op(ns=ns) for _ in range(n)]


def test_matched_spans_give_one_time_per_variant():
    df = _report(_span("default", _ops(CALLS, 30000.0)), _span("selected", _ops(CALLS, 10000.0)))
    spans = sweep.variant_ops(df)
    sweep.check_spans(spans, ["default", "selected"], CALLS, 1)
    assert sweep.per_call_us([ns for _, ns in spans["selected"]], CALLS) == pytest.approx(10.0)


@pytest.mark.parametrize(
    "rows, problem",
    [
        ([_signpost("start_a"), _op(), _signpost("start_b"), _signpost("end_b")], "inside the open span of a"),
        ([_signpost("start_a"), _op(), _signpost("end_b")], "end_b closes the span of a"),
        ([_signpost("end_a")], "end_a closes no span"),
        ([_signpost("start_a"), _op()], "never closed"),
        ([*_span("a", []), *_span("a", [])], "a profiled twice"),
    ],
    ids=["nested", "crossed", "unopened", "unclosed", "twice"],
)
def test_unmatched_signposts_are_rejected(rows, problem, expect_error):
    with expect_error(sweep.SweepReportError, problem):
        sweep.variant_ops(pd.DataFrame(rows))


def test_op_count_must_be_calls_times_ops_per_call(expect_error):
    """The old reader divided whatever ops a span held evenly over the calls; 6 ops for 5 one-op calls now fail."""
    spans = sweep.variant_ops(_report(_span("default", _ops(CALLS + 1))))
    with expect_error(sweep.SweepReportError, r"6 ops, expected 5 calls x 1 = 5"):
        sweep.check_spans(spans, ["default"], CALLS, 1)


def test_calls_must_run_the_same_ops(expect_error):
    ops = [_op(MATMUL), _op("Typecast")] * (CALLS - 1) + [_op(MATMUL), _op(MATMUL)]
    spans = sweep.variant_ops(_report(_span("default", ops)))
    with expect_error(sweep.SweepReportError, "different ops"):
        sweep.check_spans(spans, ["default"], CALLS, 2)


def test_missing_and_extra_spans_are_rejected(expect_error):
    spans = sweep.variant_ops(_report(_span("default", _ops(CALLS)), _span("stale", _ops(CALLS))))
    with expect_error(sweep.SweepReportError, "selected: ran but has no span") as e:
        sweep.check_spans(spans, ["default", "selected"], CALLS, 1)
    assert "stale: has a span" in str(e.value)


def test_report_states_the_models_call(tmp_path):
    csv = tmp_path / "ops.csv"
    df = _report(_span("default", _ops(CALLS, 35700.0)), _span("selected", _ops(CALLS, 11000.0)))
    df["DEVICE ID"] = 0
    df.to_csv(csv, index=False)
    md = sweep.report(_result(["default", "selected"]), csv)
    assert "selected 11.0 us vs default 35.7 us (3.25x)" in md and "FLOAT32 output" in md


# ------------------------------------------------------------------------------------------ analyze_decode_matmuls
def _matmul_row(device, in0_y, in1, program, kernel_ns, out_memory="DRAM_INTERLEAVED", trace="", in1_dtype="BFLOAT8_B"):
    z, y, x = in1
    return {
        "OP CODE": MATMUL,
        "OP TYPE": "tt_dnn_device",
        "DEVICE ID": device,
        "ATTRIBUTES": f"{{'bcast_batch': 'true'; 'program_config': '{program}'; 'transpose_a': 'false'}}",
        KERNEL: kernel_ns,
        "INPUT_0_Y_PAD[LOGICAL]": f"{-(-in0_y // TILE) * TILE}[{in0_y}]",  # padded[logical]
        "INPUT_1_Z_PAD[LOGICAL]": f"{z}[{z}]",
        "INPUT_1_Y_PAD[LOGICAL]": f"{y}[{y}]",
        "INPUT_1_X_PAD[LOGICAL]": f"{x}[{x}]",
        "INPUT_1_DATATYPE": in1_dtype,
        "INPUT_0_MEMORY": f"DEV_{device}_L1_INTERLEAVED",
        "OUTPUT_0_MEMORY": f"DEV_{device}_{out_memory}",
        "OUTPUT_0_DATATYPE": "BFLOAT16",
        dm.TRACE_ID: trace,
    }


DOWN_8X5 = (
    "MatmulMultiCoreReuseMultiCast1DProgramConfig(compute_with_storage_grid_size=8-5;in0_block_w=10;per_core_M=1;"
    "per_core_N=2;fuse_batch=0)"
)
DOWN_DEFAULT = "MatmulMultiCoreReuseMultiCast1DProgramConfig(compute_with_storage_grid_size=12-10;in0_block_w=2)"


def test_decode_matmuls_are_found_by_weight_shape_and_grouped_by_program():
    rows = [
        _signpost("QWEN38_PROFILE_BEGIN decode"),
        _matmul_row(0, 4, (16, 640, 2560), DOWN_8X5, 84000, out_memory="L1_INTERLEAVED", trace="1"),
        _matmul_row(1, 4, (16, 640, 2560), DOWN_8X5, 116000, out_memory="L1_INTERLEAVED", trace="1"),
        _matmul_row(0, 4, (16, 640, 2560), DOWN_DEFAULT, 203000),
        _matmul_row(0, 4, (1, 2560, 7), DOWN_DEFAULT, 1000),  # no DECODE_MATMULS weight
        _signpost("QWEN38_PROFILE_END decode"),
        _matmul_row(0, 4, (16, 640, 2560), DOWN_8X5, 1),  # after the profiled step
    ]
    for r in rows:
        r.setdefault("DEVICE ID", 0)
    df = pd.DataFrame(rows)
    summary = {(r["name"], r["program"]): r for r in dm.summarize(dm.decode_matmuls(dm.decode_ops(df)))}
    assert set(summary) == {("routed_down", "1D 8x5 in0_block_w 10"), ("routed_down", "1D 12x10 in0_block_w 2")}
    tuned = summary[("routed_down", "1D 8x5 in0_block_w 10")]
    assert tuned["is_decode_config"] == "yes" and tuned["chips"] == 2 and tuned["traced_calls"] == 2
    assert tuned["out_memory"] == "L1_INTERLEAVED" and tuned["in_memory"] == "L1_INTERLEAVED"
    assert tuned["chip_median_us"] == pytest.approx(100.0) and tuned["slowest_chip_us"] == pytest.approx(116.0)
    default = summary[("routed_down", "1D 12x10 in0_block_w 2")]
    assert default["is_decode_config"] == "no (expected 1D 8x5 in0_block_w 10)"
    assert len(dm.decode_matmuls(dm.decode_ops(df, all_ops=True))) == 4  # the op after the step too


def test_prefill_matmuls_are_not_decode_matmuls():
    df = pd.DataFrame(
        [_matmul_row(0, 128, (16, 640, 2560), DOWN_DEFAULT, 1000)]
        + [{**_matmul_row(0, 4, (1, 2560, 512), DOWN_DEFAULT, 1000), "INPUT_0_Y_PAD[LOGICAL]": "64[64]"}]
    )
    assert dm.decode_matmuls(df).empty


def test_one_name_per_weight_shape():
    shapes = dm.weight_shapes()
    assert shapes[(16, 640, 2560, "BFLOAT8_B")] == "routed_down" and shapes[(1, 2560, 512, "BFLOAT16")] == "router"
    assert shapes[(1, 2560, 512, "BFLOAT8_B")] == "slot_kv"  # the router's shape, a bf8_b weight
    assert not any(name.endswith(dm.SWEEP_ONLY_SUFFIX) for name in shapes.values())
