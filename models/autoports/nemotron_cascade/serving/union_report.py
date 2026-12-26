# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Sum per-step compulsory DRAM traffic for measured, asynchronously served batches."""

import argparse
import json
import statistics
from collections import Counter
from pathlib import Path

from ..roofline import DRAM, MOE, TOP, decode
from .step_timing import UNION, read
from .summary import wave

# The mixed head retains the first 2048 BF16 entries out of each rank's 32768.
MIXED_TILE = (2048 + 15 * 1088) // 16
KV_PER_SLOT_TOKEN = decode(1, 1, [TOP] * MOE)["KV"]


def records(folder, storage=None):
    timings = read(folder / "step_timing.bin")
    seen = set()
    for step, context, *unions in UNION.iter_unpack((folder / "expert_unions.bin").read_bytes()):
        if step in seen:
            raise ValueError(f"Duplicate route record at decode step {step}")
        seen.add(step)
        sample = timings[step]
        batch = sample["active"]
        assert 1 <= batch <= sample["batch"] and 0 <= context <= batch * 1048576 and not sample["host"]
        assert all(TOP <= n <= TOP * batch for n in unions)
        parts = decode(batch, 0, unions, **(storage or {"head_tile": MIXED_TILE}))
        parts["KV"] = KV_PER_SLOT_TOKEN * context
        sample.update(bytes=sum(parts.values()), kv=context, experts=sum(unions))
    if seen != {i for i, s in timings.items() if not s["host"]}:
        raise ValueError("Unmatched asynchronous route records")
    return timings


def describe(measurements):
    """The sum of per-step read floors includes every dispatched live row."""
    if not measurements:
        return dict(steps=0)
    n = len(measurements)
    tokens = sum(m["active"] for m in measurements)
    ms = 1000 * sum(m["bytes"] for m in measurements) / DRAM
    return dict(
        steps=n,
        active_tokens=tokens,
        active_histogram=sorted(Counter(m["active"] for m in measurements).items()),
        mean_context=sum(m["kv"] for m in measurements) / tokens,
        mean_union_per_layer=statistics.mean(m["experts"] for m in measurements) / MOE,
        dram_ms=ms,
        dram_step_ms=ms / n,
        tokens_per_second_limit=tokens * 1000 / ms,
    )


def report(path, storage=None):
    timings = records(path.parent, storage)
    phases = [json.loads(x) for x in path.with_name("validation.jsonl").read_text().splitlines()]
    start, end = [p for p in phases if p["test"] == path.stem]
    assert start["status"] is None and end["status"] == 0
    offset = start["steps"]
    for line in path.read_text().splitlines():
        trial = json.loads(line)
        if "error" in trial:
            continue
        n = trial["steps"]
        if trial["host"]:
            raise ValueError("Host steps require independent routing measurements")
        active = wave(trial["rows"])
        stats = describe([timings[i] for i in range(offset + 1, offset + n + 1)])
        offset += n
        if n and active["active_decode_s"]:
            stats.update(
                delivered=active["decode_intervals"],
                extra_tokens=stats["active_tokens"] - active["decode_intervals"],
                dram_to_active_time=stats["dram_ms"] / (1000 * active["active_decode_s"]),
            )
        yield dict(name=trial["name"], **stats)
    assert offset == end["steps"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", type=Path, help="Measured point, mixed or sweep JSONL using CASCADE_PROFILE_UNIONS=1")
    for row in report(parser.parse_args().sweep):
        print(json.dumps(row))
