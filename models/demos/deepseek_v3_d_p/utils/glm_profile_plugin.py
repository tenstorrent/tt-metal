# SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0
"""One test per process; strict RT evidence derives counts from host dispatch audit.

Load with -p models.demos.deepseek_v3_d_p.utils.glm_profile_plugin.
GLM_PROFILE_RT=1 requires GLM_PROFILE_AUDIT=1 and complete identity/count checks.
GLM_PROFILE_RT=record preserves exploratory raw data without claiming validation.
"""
import json
import os
from collections import Counter
from pathlib import Path
import pytest
from .glm_profile import (NativeRealtimeCapture, Telemetry, audit_event, drain_audit,
                          execution_plan, normalize_executions, read_realtime_records, validate_host_clock, write_json)


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_call(item):
    import ttnn
    output = Path(os.environ["GLM_PROFILE_OUT"])
    output.mkdir(parents=True, exist_ok=True)
    mode = os.getenv("GLM_PROFILE_RT", "0")
    if mode not in ("0", "1", "record"):
        pytest.fail("invalid GLM_PROFILE_RT mode")
    if mode == "1" and os.getenv("GLM_PROFILE_AUDIT") != "1":
        pytest.fail("strict RT requires the independent host dispatch audit")
    if mode != "0" and os.getenv("GLM_PROFILE_DISABLE_RT"):
        pytest.fail("RT callback requested with the RT drainer disabled")
    write_json(output / "profiler-mode.json", dict(
        callback=mode, rt_drainer_disabled=os.getenv("GLM_PROFILE_DISABLE_RT") == "1",
        classic_profiler=os.getenv("TT_METAL_DEVICE_PROFILER"),
        audit=os.getenv("GLM_PROFILE_AUDIT"),
        baseline_scope="RT drainer and timestamp publication disabled; reserved core and dispatch firmware retained"))
    capture = None
    plan = None
    first_sequence = 0
    errors = []
    outcome = None
    if os.getenv("GLM_PROFILE_AUDIT") == "1":
        write_json(output / "host-clock-brackets.json", validate_host_clock(ttnn._ttnn.profiler))
        rows = drain_audit()
        first_sequence = rows[-1]["next_sequence"]
    try:
        with Telemetry(output / "telemetry"):
            if mode != "0":
                mesh = item.funcargs["mesh_device"]
                chips = list(mesh.get_device_ids())
                expected=int(os.getenv("GLM_PROFILE_EXPECTED_CHIPS","32"))
                local_node = item.nodeid.split("::")[0] in (
                    "models/demos/deepseek_v3_d_p/tests/perf/test_glm_loudbox_profile.py",
                    "models/demos/deepseek_v3_d_p/tests/perf/test_glm_random_row_read.py",
                )
                if expected not in (1, 32) or len(chips) != expected or len(set(chips)) != expected:
                    pytest.fail("RT coverage does not match the explicit local-chip or 32-chip Galaxy scope")
                if expected == 1 and not (local_node or "test_glm_ird_trace_smoke" in item.nodeid):
                    pytest.fail("one-chip RT scope is restricted to explicitly local profiling harnesses")
                write_json(output / "coverage-scope.json", dict(
                    expected_chips=expected, physical_chip_ids=chips,
                    scope="Galaxy" if expected == 32 else "local-chip; no distributed coverage claim"))
                capture = NativeRealtimeCapture(output / "rt.jsonl", chips).register()
            audit_event("test_start", node_id=item.nodeid, rt_mode=mode, first_sequence=first_sequence)
            outcome = yield
    finally:
        try:
            drain_audit()
            if capture is not None and os.getenv("GLM_PROFILE_AUDIT") == "1":
                events = [json.loads(line) for line in (output / "dispatch-audit.jsonl").read_text().splitlines()]
                plan = execution_plan(events, first_sequence=first_sequence)
                write_json(output / "expected-executions.json", plan)
        except Exception as exc:
            errors.append(f"dispatch audit: {exc!r}")
        if capture is not None and not capture.closed:
            expected = dict(Counter(row["chip_id"] for row in plan)) if plan else None
            quality = capture.finish(expected)
            try:
                if plan is None:
                    raise ValueError("no independent execution plan")
                records = list(read_realtime_records(output / "rt.jsonl"))
                normalized = normalize_executions(records, plan)
                with (output / "normalized-intervals.jsonl").open("x") as stream:
                    for row in normalized:
                        stream.write(json.dumps(row)+"\n")
            except Exception as exc:
                errors.append(f"mapping: {exc!r}")
            if quality["status"] != "PASS":
                errors.append("RT callback coverage/count/drop checks failed")
            write_json(output / "mapping-quality.json", dict(
                status="FAIL" if errors else "PASS", errors=errors,
                all_chip_count_check=quality, mode=mode,
                clock_alignment="requires independent fit and bounded drift; not implied by mapping"))
            item.add_report_section("call", "GLM RT quality", json.dumps(quality))
        audit_event("test_end", node_id=item.nodeid, evidence_errors=errors)
        if mode == "1" and errors and outcome is not None and outcome.excinfo is None:
            pytest.fail(f"RT evidence incomplete: {errors}")
