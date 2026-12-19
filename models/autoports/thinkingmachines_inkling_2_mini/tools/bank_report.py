# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Report prefill clocks for each six-visit KV bank, reconciled to the stage totals."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from .chunk_report import Chunk


def validate(banks, times):
    if len(banks) != 8:
        raise ValueError("Expected eight independent KV banks")
    combined = Counter()
    labels = set(times) - {"other", "attention"} | {"global", "sliding"}
    for bank in banks:
        if set(bank) != labels or any(not math.isfinite(v) or v <= 0 for v in bank.values()):
            raise ValueError("Missing or invalid per-bank times")
        combined.update(bank)
    combined["attention"] = combined.pop("global") + combined.pop("sliding")
    for key, value in combined.items():
        # Each bank and total is rounded to six decimals. Allow the
        # two separately rounded attention columns of all eight banks.
        if abs(value - times[key]) > 0.000009:
            raise ValueError(f"Inconsistent bank timing for {key}")


def read(lines, length):
    pending = None
    total = [Counter() for _ in range(8)]
    done = 0
    for line in lines:
        if line.startswith("bank_ms "):
            if pending is not None:
                raise ValueError("Missing clock data for previous chunk")
            _, start, rows, data = line.split(maxsplit=3)
            pending = int(start), int(rows), json.loads(data)
        elif line.startswith("chunk_parts "):
            item = Chunk.parse(line)
            if pending is None or pending[:2] != (item.start, item.rows):
                raise ValueError("Mismatched chunk and bank clocks")
            banks = pending[2]
            pending = None
            validate(banks, item.times)
            if item.rows == 128 and length != 128 and done == 0:
                continue
            if item.start != done:
                raise ValueError("Nonconsecutive chunks")
            for dest, source in zip(total, banks, strict=True):
                dest.update(source)
            done += item.rows
            if done == length:
                return total
    raise ValueError(f"Missing prompt timing through {length}")


def report(banks):
    keys = list(banks[0])
    print("| Visits | " + " | ".join(keys) + " | Total ms |")
    print("|---|" + "---:|" * (len(keys) + 1))
    for i, bank in enumerate(banks):
        row = " | ".join(f"{bank[k]:.3f}" for k in keys)
        print(f"| {6*i}–{6*i+5} | {row} | {bank.total():.3f} |")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--length", type=int, choices=(128, 4096, 32768, 1048576), default=32768)
    args = parser.parse_args()
    with args.log.open() as lines:
        report(read(lines, args.length))
