# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPT = REPO_ROOT / "tt-train" / "scripts" / "analyze_memory.py"


def _load_analyze_memory():
    spec = importlib.util.spec_from_file_location("analyze_memory", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _make_log(micro):
    suffix = "_micro_0" if micro else ""
    peak = "960.00" if micro else "860.00"
    lines = [
        "params  1,000",
        "memory  10,000 MB",
        "",
        "=== Memory Usage Summary ===",
        "",
        "--- ENTRY ---",
        "  DRAM: Segment Peak 0.00 MB, Allocations 0.00 MB, Deallocations 0.00 MB, Segment Change +0.00 MB",
        "  DRAM: Cumulative Peak 0.00 MB, Cumulative Current 0.00 MB",
        "--- MODEL_CREATION ---",
        "  DRAM: Segment Peak 100.00 MB, Allocations 110.00 MB, Deallocations 10.00 MB, Segment Change +100.00 MB",
        "  DRAM: Cumulative Peak 100.00 MB, Cumulative Current 100.00 MB",
        "--- OPTIMIZER_CREATION ---",
        "  DRAM: Segment Peak 200.00 MB, Allocations 200.00 MB, Deallocations 0.00 MB, Segment Change +200.00 MB",
        "  DRAM: Cumulative Peak 300.00 MB, Cumulative Current 300.00 MB",
        f"--- FORWARD_PASS{suffix} ---",
        "  DRAM: Segment Peak 500.00 MB, Allocations 510.00 MB, Deallocations 10.00 MB, Segment Change +500.00 MB",
        "  DRAM: Cumulative Peak 800.00 MB, Cumulative Current 800.00 MB",
        f"--- BACKWARD_PASS{suffix} ---",
        "  DRAM: Segment Peak 60.00 MB, Allocations 150.00 MB, Deallocations 550.00 MB, Segment Change -400.00 MB",
        "  DRAM: Cumulative Peak 860.00 MB, Cumulative Current 400.00 MB",
    ]
    if micro:
        lines.extend(
            [
                "--- FORWARD_PASS_micro_1 ---",
                "  DRAM: Segment Peak 490.00 MB, Allocations 500.00 MB, Deallocations 10.00 MB, Segment Change +490.00 MB",
                "  DRAM: Cumulative Peak 890.00 MB, Cumulative Current 890.00 MB",
                "--- BACKWARD_PASS_micro_1 ---",
                "  DRAM: Segment Peak 70.00 MB, Allocations 100.00 MB, Deallocations 590.00 MB, Segment Change -490.00 MB",
                "  DRAM: Cumulative Peak 960.00 MB, Cumulative Current 400.00 MB",
            ]
        )
    lines.extend(
        [
            "--- FIRST_ITERATION_COMPLETE ---",
            "  DRAM: Segment Peak 0.00 MB, Allocations 0.00 MB, Deallocations 0.00 MB, Segment Change +0.00 MB",
            f"  DRAM: Cumulative Peak {peak} MB, Cumulative Current 400.00 MB",
            "",
            "=== Final Totals ===",
            f"Overall DRAM Peak: {peak} MB, Final DRAM Usage: 400.00 MB",
        ]
    )
    return "\n".join(lines) + "\n"


def test_single_step_memory_summary_unchanged(tmp_path):
    analyze_memory = _load_analyze_memory()
    log_path = tmp_path / "single.log"
    log_path.write_text(_make_log(False), encoding="utf-8")
    breakdown = analyze_memory.main(["--logs", str(log_path)])
    assert math.isclose(breakdown["activations"], 500.0)
    assert math.isclose(breakdown["gradients_overhead"], 60.0)


def test_gradient_accumulation_micro_snapshots(tmp_path):
    analyze_memory = _load_analyze_memory()
    log_path = tmp_path / "micro.log"
    log_path.write_text(_make_log(True), encoding="utf-8")
    breakdown = analyze_memory.main(["--logs", str(log_path)])
    assert math.isclose(breakdown["activations"], 500.0)
    assert math.isclose(breakdown["gradients_overhead"], 70.0)
    assert math.isclose(breakdown["other"], 390.0, abs_tol=0.01)
