# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Capture server sampling counters at validation boundaries."""

import json
import struct
import sys
import time
from pathlib import Path


def record(directory, name, status=None):
    now = time.perf_counter_ns()
    raw = (directory / "sampling_counts.bin").read_bytes()
    host, steps = struct.unpack("<QQ", raw) if raw else (0, 0)
    path = directory / "validation.jsonl"
    data = dict(test=name, perf_ns=now, host=host, steps=steps, status=status)
    if status is not None:
        before = json.loads(path.read_text().splitlines()[-1])
        assert before["test"] == name and before["status"] is None
        count = steps - before["steps"]
        cpu = host - before["host"]
        assert 0 <= cpu <= count
        data.update(
            elapsed_s=(now - before["perf_ns"]) / 1e9,
            test_host=cpu,
            test_steps=count,
            test_host_fraction=cpu / count if count else None,
        )
    with path.open("a") as f:
        print(json.dumps(data), file=f)
    print("Cascade validation", json.dumps(data))


if __name__ == "__main__":
    record(Path.cwd(), sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else None)
