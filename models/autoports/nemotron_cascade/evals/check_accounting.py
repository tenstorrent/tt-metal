# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Check overlapping adapter events, chunk reuse, counters and the first SWE2 metric deltas."""

import argparse
import json
import math
import struct
import tempfile
from pathlib import Path

from accounting import chunks, counters, phases, report, union


def fixture(root):
    assert union([(30, 60), (25, 35), (1, 5), (31, 32)]) == 39
    rows = {
        0: dict(begin=10, ready=20, active=1, host=False, prefill=False),
        1: dict(begin=22, ready=35, active=2, host=False, prefill=True),
        2: dict(begin=29, ready=38, active=2, host=False, prefill=False),
        3: dict(begin=44, ready=60, active=1, host=False, prefill=False),
        4: dict(begin=70, ready=80, active=1, host=True, prefill=True),
        5: dict(begin=90, ready=100, active=1, host=True, prefill=False),
    }
    result = phases(rows, [(1, 4), (21, 27), (56, 70)], 21, 90)
    assert result["decode_steps"] == 4 and result["host_sampled"] == 1
    assert result["active_rows"] == 6
    assert result["gap_pairs"] == 2 and result["overlapped_pairs"] == 1
    assert result["host_gap_ms"] == 3 / 1e6
    assert result["phase_overlap_seconds"] == 9 / 1e9
    assert result["prefill_seconds"] == 20 / 1e9
    assert result["decode_seconds"] == 42 / 1e9
    assert result["active_seconds"] == 53 / 1e9
    (root / "prefill_counts.bin").write_bytes(struct.pack("<6Q", 1, 2, 3, 204, 5, 6))
    (root / "prefill_timing.bin").write_bytes(struct.pack("<QQ", 8, 1000))
    counts = counters(root)
    assert counts["prompt_adapter_ns"] == 1000 and counts["submitted_prompt_tokens"] == 204
    out = root / "fixture"
    out.mkdir()
    row = {
        "task": "0",
        "id": "chatcmpl-test",
        "usage": {"prompt_tokens": 4096, "prompt_tokens_details": {"cached_tokens": 1024}},
    }
    (out / "replies.jsonl").write_text(json.dumps(row) + "\n")
    (root / "job.log").write_text(
        "".join(
            f"Prefill chunk for request chatcmpl-test-001: tokens [{a}, {b}) of 4096.\n"
            for a, b in [(1024, 2048), (2048, 3072), (2048, 3072), (3072, 4096)]
        )
    )
    assert chunks(out) == dict(requests=1, chunks=4, tokens=4096, repeated_tokens=1024, uncovered_tokens=0)


def first_pair(out):
    assert json.loads((out / "run.json").read_text())["server_git"].startswith("4a44cfa2e4e")
    info = report(out)
    assert info["generation"] == 20174 and info["steps"] == 20174 and info["host_steps"] == 0
    assert info["cached"] == 1480192 and info["prompts"] == 1554849 and info["kv_computed_tokens"] == 74657
    assert info["excess_prompt_tokens"] == 0
    assert info["logged_chunks"] == dict(requests=23, chunks=64, tokens=51478, repeated_tokens=0, uncovered_tokens=0)
    assert info["activity"] is None
    assert math.isclose(info["request_prefill_share"], 0.2733976016)
    assert math.isclose(info["wall_per_slot_tps"], 74.25233981)
    assert math.isclose(info["active_user_tps"], 161.5895611)
    assert math.isclose(info["mean_ttft_seconds"], 0.6970479556)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--first-pair", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        fixture(Path(folder))
    if args.first_pair:
        first_pair(args.first_pair)
    print("Accounting checks passed")
