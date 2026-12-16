# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Emit one JSON record per workload and placement. See README.md for scope."""

import argparse
import json
from collections.abc import Iterator

from models.demos.deepseek_v3_d_p.analysis.dsv41.layouts import scenario


def comparison(capacity_gib: int | None = None) -> Iterator[dict]:
    """Compare partial device service with an optional DRAM allowance per chip."""
    if capacity_gib is not None and (type(capacity_gib) is not int or capacity_gib <= 0):
        raise ValueError("expected positive integer GiB per chip")
    budget = capacity_gib * 2**30 if capacity_gib else None
    cases = {
        "fresh": {},
        "split": dict(chunks=2, tokens=2560),
        "resumed": dict(prefix=131072),
        "split_resumed": dict(chunks=2, tokens=2560, prefix=131072),
        "one_slot": dict(prefix=131072, slots=1),
        "hot": dict(prefix=131072, skew=2),
        "replay": dict(prefix=131072, replay=True),
        "deep": dict(prefix=1024000),
        "engine": dict(tokens=8192, prefix=917504),
        "packed": dict(tokens=2048, lanes=4, prefix=131072),
        "packed_deep": dict(tokens=2048, lanes=4, prefix=1024000),
    }
    for name, case in cases.items():
        chunks = case.get("chunks", 1)
        tokens = case.get("tokens", 5120)
        prefix = case.get("prefix", 0)
        lanes = case.get("lanes", 1)
        slots = case.get("slots", 2 * lanes)
        workload = dict(lanes=lanes, slots=slots, skew=case.get("skew", 1), replay=case.get("replay", False))
        for cut in (None, 8, 10, 14):
            devices = 16 if cut else 32
            for tp in (1, 2, 4, 8) if cut else (None, 1, 2, 4, 8):
                row = dict(
                    case=name,
                    tokens=tokens,
                    chunks=chunks,
                    prefix=prefix,
                    **workload,
                    sp=devices // tp if tp else None,
                    tp=tp,
                    cut=cut,
                    ep=devices,
                    capacity_gib=capacity_gib,
                )
                if (tp or 1) * lanes > devices:
                    yield dict(row, rejected="TP group crosses packed lanes")
                    continue
                runs = [
                    scenario(tokens, prefix + i * tokens, tp=tp, cut=cut, capacity_bytes=budget, **workload)
                    for i in range(chunks)
                ]
                stages = [s for run in runs for s in run.stages]
                ceiling = min(s.slot_ceiling(budget) for s in stages) if budget else None
                latency = sum(run.latency_ns for run in runs)
                interval = runs[0].interval_ns if chunks == 1 and slots >= lanes * len(stages) else latency
                yield dict(
                    row,
                    unsupported=sorted({gap for run in runs for gap in run.unsupported}),
                    stage_ms=[[s.ns / 1e6 for s in run.stages] for run in runs],
                    handoff_ms=sum(run.handoff_ns for run in runs) / 1e6,
                    latency_ms=latency / 1e6,
                    early_ms=sum(run.early_latency_ns for run in runs) / 1e6,
                    interval_ms=interval / 1e6,
                    tokens_per_s=None
                    if workload["replay"] or (ceiling is not None and ceiling < slots)
                    else tokens * lanes * chunks * 1e9 / interval,
                    peak_gib=max(s.total_bytes for s in stages) / 2**30,
                    slot_ceiling=ceiling,
                )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capacity-gib", type=int, help="per-chip DRAM allowance")
    for result in comparison(parser.parse_args().capacity_gib):
        print(json.dumps(result))
