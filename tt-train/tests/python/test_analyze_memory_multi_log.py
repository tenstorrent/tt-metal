# SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "analyze_memory.py"
spec = importlib.util.spec_from_file_location("analyze_memory_multi_log", SCRIPT)
analyze_memory = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analyze_memory)

SUMMARY = """=== Memory Usage Summary ===
--- FORWARD_PASS ---
  DRAM: Segment Peak 50.00 MB, Allocations 50.00 MB, Deallocations 0.00 MB, Segment Change +50.00 MB
  DRAM: Cumulative Peak 350.00 MB, Cumulative Current 350.00 MB
=== Final Totals ===
Overall DRAM Peak: 350.00 MB, Final DRAM Usage: 350.00 MB
"""


def header(params, memory_mb):
    return (
        f"params  {params:,}\nmemory  {memory_mb:,} MB\n" + "Step: 1, Loss: 1.0\n" * 80
    )


def read_headers(content):
    return [
        (params, memory)
        for _, _, params, memory in analyze_memory.find_memory_summaries(content)
    ]


def test_concatenated_logs_use_their_own_header(tmp_path, capsys):
    log = tmp_path / "combined.log"
    log.write_text(header(1000, 12288) + SUMMARY + header(2000, 24576) + SUMMARY)

    assert read_headers(log.read_text()) == [(1000, 12288.0), (2000, 24576.0)]

    breakdown = analyze_memory.main(["--logs", str(log)])
    output = capsys.readouterr().out
    assert "Number of parameters: 2,000" in output
    assert "24,576.00 MB" in output
    assert breakdown["device_memory"] == 24576.0
    assert breakdown["model"] == 2000 * 2 / (1024 * 1024)


def test_later_summary_of_the_same_log_keeps_its_header():
    assert read_headers(header(1000, 12288) + SUMMARY + SUMMARY) == [
        (1000, 12288.0),
        (1000, 12288.0),
    ]


def test_header_flushed_after_the_summary_is_still_found():
    assert read_headers(SUMMARY + header(1000, 12288)) == [(1000, 12288.0)]
