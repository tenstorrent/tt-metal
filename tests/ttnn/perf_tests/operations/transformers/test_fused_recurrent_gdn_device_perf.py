# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Device-time baseline and gate for ttnn.transformer.fused_recurrent_gated_delta_rule.

test_run_fused_recurrent_gdn (the target) runs each served decode shape between Tracy signposts: one warm-up call,
then CALLS calls. test_device_perf_fused_recurrent_gdn (the gate, collected by the device-perf marker) runs the target
under the device profiler and checks, per shape, the recurrence program's device kernel time (median of launches 2..CALLS),
the device kernel time of the whole call (every device op the wrapper issues, same median) and the device-op count per
call against the values stored in EXPECTED. Both bounds are enforced: a faster result also fails until the stored
values are updated, so a PR that moves the numbers states them. The gate writes one row per shape for the device-perf
report, in that report's columns.

test_traced_replay_time (not collected by the marker) reports the host-side cost of a traced replay of the call; it is
logged, not gated."""

import re
import zlib
import time
from dataclasses import dataclass
from typing import Optional

import pandas as pd
import pytest
from loguru import logger
from tracy import signpost
from tracy.common import clear_profiler_runtime_artifacts
from tracy.process_model_log import get_latest_ops_log_filename, get_samples_per_s, run_device_profiler
from tt_py_test_utils_common.perf.device_perf_utils import check_device_perf, prep_device_perf_report

import ttnn
from models.common.utility_functions import is_blackhole
from tests.ttnn.unit_tests.operations.transformers.gdn_decode_test_utils import SHAPES, make_inputs

OP = ttnn.transformer.fused_recurrent_gated_delta_rule
Config = ttnn.transformer.FusedRecurrentGdnProgramConfig
OP_NAME = "FusedRecurrentGatedDeltaRuleDeviceOperation"  # the recurrence program's OP CODE in the ops report
K = V = 128
CALLS = 6  # calls between the signposts; launch 1 is dropped, the median of 2..CALLS is the measurement
MARGIN = 0.05  # applied to both bounds of the two time gates
TARGET = "tests/ttnn/perf_tests/operations/transformers/test_fused_recurrent_gdn_device_perf.py::test_run_fused_recurrent_gdn"
REPORT_COLS = ("DEVICE FW", "DEVICE KERNEL", "DEVICE BRISC KERNEL")  # the durations the device-perf report takes


@dataclass(frozen=True)
class Row:
    shape: str  # key of SHAPES (per-device head counts)
    B: int
    T: int
    num_slices: Optional[int] = None  # V-slices per head; None is the op's pick
    layer_inputs: bool = False  # bf16 q, k, v, g and beta, with q and k normalised in the kernel


# The served decode shapes: single-token decode at the served head counts and batch widths, and the verify path at
# HV 12 (T = 1 + draft tokens). Every row runs the geometry the op picks, except the two that pin the slices of a
# head: at B 1 and HV 12 the op picks four, and the nv1 and nv2 rows are the whole head and two slices of it.
# b4_hv12_t1 runs two slices per head on 96 cores, where the slices of a head share the first token's q and k.
# b16_hv12_t1 and b32_hv12_t1 have more heads than the grid has cores (192 and 384): their units are looped per core,
# and their time is the state traffic to DRAM.
# The rows take fp32 inputs with q and k normalised on the host, except b1_hv12_t1_bf16_norm, which takes the inputs
# as the layer has them.
ROWS = {
    "b1_hv12_t1": Row("qwen27b_tp4", 1, 1),
    "b1_hv12_t1_bf16_norm": Row("qwen27b_tp4", 1, 1, layer_inputs=True),
    "b1_hv12_t1_nv1": Row("qwen27b_tp4", 1, 1, num_slices=1),
    "b1_hv12_t1_nv2": Row("qwen27b_tp4", 1, 1, num_slices=2),
    "b4_hv12_t1": Row("qwen27b_tp4", 4, 1),
    "b8_hv12_t1": Row("qwen27b_tp4", 8, 1),
    "b16_hv12_t1": Row("qwen27b_tp4", 16, 1),
    "b32_hv12_t1": Row("qwen27b_tp4", 32, 1),
    "b1_hv6_t1": Row("qwen27b_tp8", 1, 1),
    "b1_hv32_t1": Row("qwen9b_tp1", 1, 1),
    "b1_hv24_t1": Row("kimi_k3_sp8tp4", 1, 1),
    "b1_hv12_t4": Row("qwen27b_tp4", 1, 4),
    "b1_hv12_t8": Row("qwen27b_tp4", 1, 8),
    "b1_hv12_t12": Row("qwen27b_tp4", 1, 12),
}


@dataclass(frozen=True)
class Expected:
    program_us: float  # recurrence program, device kernel duration
    chain_us: float  # every device op of one call, device kernel durations summed
    ops_per_call: int


# Blackhole P150b, Release build with the profiler. Taken on the device-perf CI runner on 2026-12-03, with the
# geometry the op picks (V-slices, units looped per core beyond the grid). On a P100 several rows are outside the
# margin.
EXPECTED_BLACKHOLE = {
    "b1_hv12_t1": Expected(program_us=12.25, chain_us=12.25, ops_per_call=1),
    "b1_hv12_t1_bf16_norm": Expected(program_us=13.36, chain_us=13.36, ops_per_call=1),
    "b1_hv12_t1_nv1": Expected(program_us=18.73, chain_us=18.73, ops_per_call=1),
    "b1_hv12_t1_nv2": Expected(program_us=14.47, chain_us=14.47, ops_per_call=1),
    "b4_hv12_t1": Expected(program_us=23.31, chain_us=23.31, ops_per_call=1),
    "b8_hv12_t1": Expected(program_us=39.33, chain_us=39.33, ops_per_call=1),
    "b16_hv12_t1": Expected(program_us=69.33, chain_us=69.33, ops_per_call=1),
    "b32_hv12_t1": Expected(program_us=133.81, chain_us=133.81, ops_per_call=1),
    "b1_hv6_t1": Expected(program_us=10.77, chain_us=10.77, ops_per_call=1),
    "b1_hv32_t1": Expected(program_us=20.11, chain_us=20.11, ops_per_call=1),
    "b1_hv24_t1": Expected(program_us=16.66, chain_us=16.66, ops_per_call=1),
    "b1_hv12_t4": Expected(program_us=25.97, chain_us=25.97, ops_per_call=1),
    "b1_hv12_t8": Expected(program_us=41.06, chain_us=41.06, ops_per_call=1),
    "b1_hv12_t12": Expected(program_us=56.94, chain_us=56.94, ops_per_call=1),
}


def _to_device(device, t, dtype=ttnn.float32):
    return ttnn.from_torch(t, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)


def _config(row):
    return None if row.num_slices is None else Config(num_slices=row.num_slices)


def _geometry(device, row):
    return ttnn.transformer.fused_recurrent_gated_delta_rule_geometry(
        batch_size=row.B,
        num_value_heads=SHAPES[row.shape].num_value_heads,
        value_dim=V,
        key_dim=K,
        grid_size=device.compute_with_storage_grid_size(),
        num_tokens=row.T,
        program_config=_config(row),
    )


def _stage(device, row, seed):
    sh = SHAPES[row.shape]
    x = make_inputs(
        row.B, row.T, sh.num_key_heads, sh.num_value_heads, K, V, seed=seed, normalize_qk=not row.layer_inputs
    )
    dtype = ttnn.bfloat16 if row.layer_inputs else ttnn.float32
    inputs = {name: _to_device(device, x[name], dtype) for name in ("q", "k", "v", "g", "beta")}
    inputs["initial_state"] = _to_device(device, x["initial_state"])
    return inputs


def _call(inputs, row):
    per_token = row.T > 1
    return OP(
        inputs["q"],
        inputs["k"],
        inputs["v"],
        inputs["g"],
        inputs["beta"],
        initial_state=inputs["initial_state"],
        output_final_state=not per_token,
        output_per_token_state=per_token,
        program_config=_config(row),
        use_qk_l2norm_in_kernel=row.layer_inputs,
    )


def test_run_fused_recurrent_gdn(device):
    """The profiled target: every runnable row, one warm-up call, then CALLS calls between its signposts."""
    if not is_blackhole():
        pytest.skip("fused_recurrent_gated_delta_rule is Blackhole-only")
    for name, row in ROWS.items():
        geometry = _geometry(device, row)
        logger.info(
            f"{name}: {geometry.num_units} units ({geometry.num_slices} per head) on {geometry.num_cores} cores, up "
            f"to {geometry.units_per_core} per core; the cost model estimates {geometry.predicted_time_ns / 1000:.2f} us"
        )
        inputs = _stage(device, row, seed=zlib.crc32(name.encode()))
        o, state = _call(inputs, row)  # warm-up: JIT and program cache
        ttnn.deallocate(o)
        ttnn.deallocate(state)
        ttnn.synchronize_device(device)
        signpost(f"{name}-start")
        for _ in range(CALLS):
            o, state = _call(inputs, row)
            ttnn.deallocate(o)
            ttnn.deallocate(state)
        ttnn.synchronize_device(device)
        signpost(f"{name}-end")
        for t in inputs.values():
            ttnn.deallocate(t)


def _ops_between_signposts(csv_path):
    """{row name: [(op code, {REPORT_COLS entry: duration in ns}), ...]} for the device ops between each signpost
    pair."""
    df = pd.read_csv(csv_path)
    regions, current = {}, None
    for _, r in df.iterrows():
        if r["OP TYPE"] == "signpost":
            code = r["OP CODE"]
            if code.endswith("-start"):
                current = code[: -len("-start")]
                regions[current] = []
            elif code.endswith("-end"):
                current = None
        elif current is not None and pd.notna(r["DEVICE KERNEL DURATION [ns]"]):
            regions[current].append((r["OP CODE"], {col: float(r[f"{col} DURATION [ns]"]) for col in REPORT_COLS}))
    return regions


def _is_recurrence(op_code):
    return bool(re.search(rf"\b{re.escape(OP_NAME)}(?:<|$|\W)", str(op_code)))


def _median(values):
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def _summarize(ops):
    """From one row's region: program_us, chain_us (medians over calls 2..CALLS) and ops_per_call, and the recurrence
    program's durations in calls 2..CALLS."""
    assert len(ops) % CALLS == 0, f"{len(ops)} device ops between the signposts is not a multiple of {CALLS} calls"
    per_call = len(ops) // CALLS
    program, chain = [], []
    for c in range(CALLS):
        call = ops[c * per_call : (c + 1) * per_call]
        rec = [d for code, d in call if _is_recurrence(code)]
        assert len(rec) == 1, f"call {c + 1}: {len(rec)} recurrence programs among {[code for code, _ in call]}"
        program.append(rec[0])
        chain.append(sum(d["DEVICE KERNEL"] for _, d in call))
    measured = {
        "program_us": _median([d["DEVICE KERNEL"] for d in program[1:]]) / 1000.0,
        "chain_us": _median(chain[1:]) / 1000.0,
        "ops_per_call": float(per_call),
    }
    return measured, program[1:]


def _report_row(calls, batch):
    """The recurrence program in the columns of the device-perf report, in its order (merge_device_perf_results.py
    copies a row by position)."""
    row = {}
    for col in REPORT_COLS:
        ns = [d[col] for d in calls]
        avg = sum(ns) / len(ns)
        row[f"AVG {col} SAMPLES/S"] = get_samples_per_s(avg, batch)
        row[f"MIN {col} SAMPLES/S"] = get_samples_per_s(max(ns), batch)
        row[f"MAX {col} SAMPLES/S"] = get_samples_per_s(min(ns), batch)
        row[f"AVG {col} DURATION [ns]"] = avg
        row[f"MIN {col} DURATION [ns]"] = min(ns)
        row[f"MAX {col} DURATION [ns]"] = max(ns)
    return row


@pytest.mark.models_device_performance_bare_metal
def test_device_perf_fused_recurrent_gdn():
    """Runs the target under the device profiler and gates every row against EXPECTED. The target logs each row's
    geometry and the cost model's estimate of its time."""
    if not is_blackhole():
        pytest.skip("fused_recurrent_gated_delta_rule is Blackhole-only")
    expected_rows = EXPECTED_BLACKHOLE
    subdir = "fused_recurrent_gdn_perf"
    clear_profiler_runtime_artifacts()
    run_device_profiler(f"pytest {TARGET}", subdir, device_analysis_types=["device_kernel_duration"])
    csv_path = get_latest_ops_log_filename(subdir)
    logger.info(f"ops report: {csv_path}")
    regions = _ops_between_signposts(csv_path)

    failures = []
    for name, expected in expected_rows.items():
        if name not in regions:
            failures.append(f"{name}: no signposted region in the ops report")
            continue
        measured, calls = _summarize(regions[name])
        logger.info(
            f"{name}: program {measured['program_us']:.2f} us (expected {expected.program_us}), chain "
            f"{measured['chain_us']:.2f} us (expected {expected.chain_us}), {int(measured['ops_per_call'])} device ops "
            f"per call (expected {expected.ops_per_call})"
        )
        bounds = check_device_perf(
            measured, MARGIN, {"program_us": expected.program_us, "chain_us": expected.chain_us}, assert_on_fail=False
        )
        for col in ("program_us", "chain_us"):
            lo, hi = bounds[f"Lower Threshold {col}"], bounds[f"Upper Threshold {col}"]
            if not lo <= measured[col] <= hi:
                failures.append(f"{name}: {col} {measured[col]:.2f} outside [{lo:.2f}, {hi:.2f}]")
        if int(measured["ops_per_call"]) != expected.ops_per_call:
            failures.append(
                f"{name}: {int(measured['ops_per_call'])} device ops per call, expected {expected.ops_per_call}"
            )
        # The report's check takes samples per second: the program gate's bounds, inverted.
        batch = ROWS[name].B
        expected_sps = get_samples_per_s(expected.program_us * 1000.0, batch)
        report_bounds = {
            "Lower Threshold AVG DEVICE KERNEL SAMPLES/S": expected_sps / (1 + MARGIN),
            "Upper Threshold AVG DEVICE KERNEL SAMPLES/S": expected_sps / (1 - MARGIN),
        }
        prep_device_perf_report("fused_recurrent_gdn", batch, _report_row(calls, batch), report_bounds, comments=name)
    if failures:
        pytest.fail(
            "device time outside the stored bounds (update EXPECTED when the change is intended):\n"
            + "\n".join(failures)
        )


@pytest.mark.parametrize("device_params", [{"trace_region_size": 2000000}], indirect=True)
@pytest.mark.parametrize("name", ["b1_hv12_t1", "b8_hv12_t1", "b1_hv12_t4"])
def test_traced_replay_time(device, name):
    """Host wall time per traced replay of the whole call: 100 replays then one synchronize, and the median of 20
    blocking replays. Logged, not gated."""
    if not is_blackhole():
        pytest.skip("fused_recurrent_gated_delta_rule is Blackhole-only")
    row = ROWS[name]
    inputs = _stage(device, row, seed=zlib.crc32(name.encode()))
    o, state = _call(inputs, row)
    ttnn.deallocate(o)
    ttnn.deallocate(state)
    trace_id = ttnn.begin_trace_capture(device, cq_id=0)
    o, state = _call(inputs, row)
    ttnn.end_trace_capture(device, trace_id, cq_id=0)
    try:
        for _ in range(5):
            ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
        t0 = time.perf_counter()
        for _ in range(100):
            ttnn.execute_trace(device, trace_id, cq_id=0, blocking=False)
        ttnn.synchronize_device(device)
        pipelined_us = (time.perf_counter() - t0) / 100 * 1e6
        blocking = []
        for _ in range(20):
            t0 = time.perf_counter()
            ttnn.execute_trace(device, trace_id, cq_id=0, blocking=True)
            blocking.append((time.perf_counter() - t0) * 1e6)
        logger.info(f"{name}: traced replay {pipelined_us:.1f} us pipelined, {_median(blocking):.1f} us blocking")
    finally:
        ttnn.release_trace(device, trace_id)
