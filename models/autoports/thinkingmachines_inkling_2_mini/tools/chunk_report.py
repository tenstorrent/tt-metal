# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Turn tests.real_history --chunk-trace into cumulative stage gaps and suffix costs."""

import argparse
import ast
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Chunk:
    start: int
    rows: int
    plain: float
    observed: float
    marker: float
    spread: float
    times: dict
    unions: list
    floors: dict

    @classmethod
    def parse(cls, line):
        header, rest = line.strip().split(" stage_ms ")
        stage, rest = rest.split(" unions ")
        counts, floors = rest.split(" floors ")
        keys = header.split()
        if keys[0] != "chunk_parts" or keys[3::2] != ["plain_ms", "observed_ms", "marker_ms", "rank_spread_ms"]:
            raise ValueError("Unexpected clock format")
        item = cls(
            int(keys[1]),
            int(keys[2]),
            *map(float, keys[4::2]),
            ast.literal_eval(stage),
            ast.literal_eval(counts),
            ast.literal_eval(floors),
        )
        if len(item.unions) != 48 or not all(8 <= k <= 128 for k in item.unions):
            raise ValueError("Missing expert counts")
        if set(item.times) != set(item.floors) or "other" not in item.times:
            raise ValueError("Inconsistent stage set")
        if not all(math.isfinite(v) and v > 0 for v in (*item.times.values(), item.plain, item.observed, item.marker)):
            raise ValueError("Nonpositive or nonfinite interval")
        return item


def report(chunks):
    n = chunks[0].start
    rows = []
    times, dram, fpu = Counter(), Counter(), Counter()
    actual = observed = 0
    for chunk in chunks:
        if chunk.start != n:
            raise ValueError(f"Gap in profile at position {n}")
        n += chunk.rows
        actual += chunk.plain
        observed += chunk.observed
        times.update(chunk.times)
        for key, cost in chunk.floors.items():
            # Useful prefill FPU work projects only one final token.
            # DRAM includes all physical chunk head passes.
            if key != "other" or chunk is chunks[-1]:
                fpu[key] += cost["fpu"]
            dram[key] += cost["dram"]
    label = f"{chunks[0].start:,} + {n-chunks[0].start:,}"
    rows.append(f"### Tokens {label}")
    rows.append("")
    rows.append(
        f"Uninstrumented {actual/1000:.6f} s, {100*fpu.total()/actual:.3f}% useful FPU utilization. "
        f"The second replay took {observed/1000:.6f} s, with {times.total()/1000:.6f} s between stage clocks. "
        f"Maximum marker {1000*max(c.marker for c in chunks):.3f} µs. "
        f"Maximum rank spread {max(c.spread for c in chunks):.4f} ms."
    )
    rows.extend(["", "| Part | Observed ms | FPU ms | DRAM ms | Gap ms |", "|---|---:|---:|---:|---:|"])
    for name, duration in times.most_common():
        floor = max(fpu[name], dram[name])
        rows.append(f"| {name} | {duration:.4f} | {fpu[name]:.4f} | {dram[name]:.4f} | {duration-floor:.4f} |")
    return "\n".join(rows)


def read(lines):
    prefix = []
    reports = []
    points = {}
    for raw in lines:
        if raw.startswith("prompt point "):
            words = raw.split()
            points[int(words[2])] = (float(words[4]), float(words[6]))
        if not raw.startswith("chunk_parts "):
            continue
        chunk = Chunk.parse(raw)
        if chunk.start == 0:
            prefix = []
        if chunk.start != sum(c.rows for c in prefix):
            raise ValueError("Missing earlier prompt chunk")
        prefix.append(chunk)
        end = chunk.start + chunk.rows
        if chunk.start in (4096, 32768, 1048576 - 2048):
            reports.append(report([chunk]))
        if end in (128, 4096, 32768, 1048576):
            reports.append(report(prefix))
            plain_seconds = sum(c.plain for c in prefix) / 1000
            cost = sum(sum(d["fpu"] for k, d in c.floors.items() if k != "other" or c is chunk) for c in prefix) / 1000
            points_key = ("chunks", end)
            if points_key in points:
                raise ValueError("Duplicate point")
            points[points_key] = (plain_seconds, cost)
    if not reports or 128 not in points or 4096 not in points:
        raise ValueError("Missing short prompt data")
    for key, value in points.items():
        peer = key[1] if isinstance(key, tuple) else ("chunks", key)
        if peer not in points or not all(abs(a - b) <= 3e-5 for a, b in zip(value, points[peer], strict=True)):
            raise ValueError("Prompt and stage totals disagree")
    return "\n\n".join(reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    with parser.parse_args().log.open() as stream:
        print(read(stream))
