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


# Memory summaries printed by train.py --track_memory (nanogpt shakespeare char, batch size 8, Wormhole N150),
# without the L1 lines. The accumulation log is cut to its first two micro steps.
HEADER = "params  10,819,584\nmemory  12,254 MB\n\n"

SINGLE_STEP_SUMMARY = """\
=== Memory Usage Summary ===

--- ENTRY ---
  DRAM: Segment Peak 0.00 MB, Allocations 0.00 MB, Deallocations 0.00 MB, Segment Change +0.00 MB
  DRAM: Cumulative Peak 0.00 MB, Cumulative Current 0.00 MB
--- MODEL_CREATION ---
  DRAM: Segment Peak 23.60 MB, Allocations 43.18 MB, Deallocations 20.64 MB, Segment Change +22.55 MB
  DRAM: Cumulative Peak 23.60 MB, Cumulative Current 22.55 MB
--- OPTIMIZER_CREATION ---
  DRAM: Segment Peak 44.93 MB, Allocations 44.93 MB, Deallocations 0.00 MB, Segment Change +44.93 MB
  DRAM: Cumulative Peak 67.48 MB, Cumulative Current 67.48 MB
--- FORWARD_PASS ---
  DRAM: Segment Peak 235.60 MB, Allocations 235.73 MB, Deallocations 0.64 MB, Segment Change +235.09 MB
  DRAM: Cumulative Peak 303.08 MB, Cumulative Current 302.57 MB
--- BACKWARD_PASS ---
  DRAM: Segment Peak 8.34 MB, Allocations 308.97 MB, Deallocations 520.65 MB, Segment Change -211.69 MB
  DRAM: Cumulative Peak 310.91 MB, Cumulative Current 90.89 MB
--- FIRST_ITERATION_COMPLETE ---
  DRAM: Segment Peak 0.22 MB, Allocations 0.22 MB, Deallocations 0.00 MB, Segment Change +0.22 MB
  DRAM: Cumulative Peak 310.91 MB, Cumulative Current 91.11 MB

=== Final Totals ===
Overall DRAM Peak: 310.91 MB, Final DRAM Usage: 91.11 MB
"""

ACCUMULATION_SUMMARY = """\
=== Memory Usage Summary ===

--- ENTRY ---
  DRAM: Segment Peak 0.00 MB, Allocations 0.00 MB, Deallocations 0.00 MB, Segment Change +0.00 MB
  DRAM: Cumulative Peak 0.00 MB, Cumulative Current 0.00 MB
--- MODEL_CREATION ---
  DRAM: Segment Peak 23.60 MB, Allocations 43.18 MB, Deallocations 20.64 MB, Segment Change +22.55 MB
  DRAM: Cumulative Peak 23.60 MB, Cumulative Current 22.55 MB
--- OPTIMIZER_CREATION ---
  DRAM: Segment Peak 44.93 MB, Allocations 44.93 MB, Deallocations 0.00 MB, Segment Change +44.93 MB
  DRAM: Cumulative Peak 67.48 MB, Cumulative Current 67.48 MB
--- FORWARD_PASS_micro_0 ---
  DRAM: Segment Peak 235.60 MB, Allocations 235.73 MB, Deallocations 0.64 MB, Segment Change +235.09 MB
  DRAM: Cumulative Peak 303.08 MB, Cumulative Current 302.57 MB
--- BACKWARD_PASS_micro_0 ---
  DRAM: Segment Peak 8.36 MB, Allocations 308.99 MB, Deallocations 520.66 MB, Segment Change -211.67 MB
  DRAM: Cumulative Peak 310.93 MB, Cumulative Current 90.91 MB
--- FORWARD_PASS_micro_1 ---
  DRAM: Segment Peak 235.16 MB, Allocations 235.41 MB, Deallocations 0.78 MB, Segment Change +234.62 MB
  DRAM: Cumulative Peak 326.06 MB, Cumulative Current 325.53 MB
--- BACKWARD_PASS_micro_1 ---
  DRAM: Segment Peak 6.88 MB, Allocations 330.94 MB, Deallocations 565.56 MB, Segment Change -234.62 MB
  DRAM: Cumulative Peak 332.41 MB, Cumulative Current 90.91 MB
--- FIRST_ITERATION_COMPLETE ---
  DRAM: Segment Peak 0.22 MB, Allocations 0.22 MB, Deallocations 0.00 MB, Segment Change +0.22 MB
  DRAM: Cumulative Peak 332.41 MB, Cumulative Current 91.13 MB

=== Final Totals ===
Overall DRAM Peak: 332.41 MB, Final DRAM Usage: 91.13 MB
"""


def _breakdown(tmp_path, summary):
    log_path = tmp_path / "train.log"
    log_path.write_text(HEADER + summary, encoding="utf-8")
    return _load_analyze_memory().main(["--logs", str(log_path)])


def test_single_step_memory_summary_unchanged(tmp_path):
    breakdown = _breakdown(tmp_path, SINGLE_STEP_SUMMARY)
    assert math.isclose(breakdown["activations"], 235.09)
    assert math.isclose(breakdown["gradients_overhead"], 8.34)


def test_gradient_accumulation_micro_snapshots(tmp_path):
    # Micro step 0 peaks at 310.93 MB; micro step 1, with the gradients held, sets the 332.41 MB peak.
    breakdown = _breakdown(tmp_path, ACCUMULATION_SUMMARY)
    assert math.isclose(breakdown["activations"], 234.62)
    assert math.isclose(breakdown["gradients_overhead"], 6.88)
    assert math.isclose(breakdown["total"], 332.41)
    assert math.isclose(breakdown["other"], 29.0, abs_tol=0.01)


MULTI_LOG_SUMMARY = """=== Memory Usage Summary ===
--- FORWARD_PASS ---
  DRAM: Segment Peak 50.00 MB, Allocations 50.00 MB, Deallocations 0.00 MB, Segment Change +50.00 MB
  DRAM: Cumulative Peak 350.00 MB, Cumulative Current 350.00 MB
=== Final Totals ===
Overall DRAM Peak: 350.00 MB, Final DRAM Usage: 350.00 MB
"""


def _header(params, memory_mb):
    return f"params  {params:,}\nmemory  {memory_mb:,} MB\n" + "Step: 1, Loss: 1.0\n" * 80


def _read_headers(content):
    return [(params, memory) for _, _, params, memory in _load_analyze_memory().find_memory_summaries(content)]


def test_concatenated_logs_use_their_own_header(tmp_path, capsys):
    log = tmp_path / "combined.log"
    log.write_text(_header(1000, 12288) + MULTI_LOG_SUMMARY + _header(2000, 24576) + MULTI_LOG_SUMMARY)

    assert _read_headers(log.read_text()) == [(1000, 12288.0), (2000, 24576.0)]

    breakdown = _load_analyze_memory().main(["--logs", str(log)])
    output = capsys.readouterr().out
    assert "Number of parameters: 2,000" in output
    assert "24,576.00 MB" in output
    assert breakdown["device_memory"] == 24576.0
    assert breakdown["model"] == 2000 * 2 / (1024 * 1024)


def test_later_summary_of_the_same_log_keeps_its_header():
    content = _header(1000, 12288) + MULTI_LOG_SUMMARY + MULTI_LOG_SUMMARY
    assert _read_headers(content) == [(1000, 12288.0), (1000, 12288.0)]


def test_header_flushed_after_the_summary_is_still_found():
    assert _read_headers(MULTI_LOG_SUMMARY + _header(1000, 12288)) == [(1000, 12288.0)]
