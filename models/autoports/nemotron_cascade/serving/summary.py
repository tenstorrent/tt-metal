# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compute the served-speed floors, client rates, vLLM timing and measured tier."""

import argparse
import json
import statistics
from pathlib import Path

from ..roofline import DRAM, MOE, TOP, decode, prefill

# The inference-server convention uses the original BF16-equivalent weights
# even when a device stores compressed tiles. It defines a separate ceiling.
TPS_CEILING = 4 * 560e9 / (3227754560 * 2)
TTFT_CEILING = 1000 * 31577937344 * 2 / (4 * 560e9)


def floors(length, tiles, mhz):
    # A single-user request. A fresh prompt reads its selected embedding rows,
    # the shared weights and one copy of every expert. The estimate is for a
    # cold random prompt with dense coverage of the router's expert table.
    step = decode(1, length, [TOP] * MOE, **tiles)
    weights = sum(n for name, n in step.items() if name not in ("M state", "KV", "routed", "embedding"))
    weights += step["routed"] * 128 // TOP + length * step["embedding"]
    weight_ms = 1000 * weights / DRAM
    fpu_ms = sum(prefill(length).values()) * 64 / (110 * mhz * 1000)
    step_ms = 1000 * sum(step.values()) / DRAM
    return dict(
        step_floor_ms=step_ms, weight_ms=weight_ms, fpu_ms=fpu_ms, ttft_floor_ms=max(weight_ms, fpu_ms) + step_ms
    )


def point(trials, tiles, mhz):
    assert len(trials) == 5
    for t in trials:
        assert len(t["rows"]) == 1
        row = t["rows"][0]
        assert row["prompt"] == 128 and row["requested"] == len(row["tokens"]) == 128 and row.get("cached") in (None, 0)
    step_ms = statistics.mean(1000 / t["tps_per_user"] for t in trials)
    ttft_ms = statistics.mean(t["ttft_ms"] for t in trials)
    tps = 1000 / step_ms
    tps_ratio = tps / TPS_CEILING
    ttft_ratio = TTFT_CEILING / ttft_ms
    ratio = min(tps_ratio, ttft_ratio)
    tier = "COMPLETE" if ratio >= 0.5 else "FUNCTIONAL" if ratio >= 0.1 else "BELOW FUNCTIONAL"
    f = floors(128, tiles, mhz)
    data = dict(
        name="128x128",
        **f,
        step_ms=step_ms,
        ttft_ms=ttft_ms,
        tps_per_user=tps,
        tps_total=tps,
        decode_share=f["step_floor_ms"] / step_ms,
        ttft_share=f["ttft_floor_ms"] / ttft_ms,
        tier=tier,
        tps_ceiling=TPS_CEILING,
        ttft_ceiling_ms=TTFT_CEILING,
        tps_ratio=tps_ratio,
        ttft_ratio=ttft_ratio,
        spec_tps_met=tps >= 174,
        spec_ttft_met=ttft_ms <= 56,
        **{k: sum(t[k] for t in trials) for k in ["host", "steps", "preemptions"]},
    )
    for key in ("time_to_first_token", "request_prefill_time", "request_queue_time", "request_decode_time"):
        if all(t.get(key + "_seconds_count") == 1 for t in trials):
            data[key + "_ms"] = 1000 * statistics.mean(t[key + "_seconds_sum"] for t in trials)
    if all(t.get("adapter_calls") == 1 for t in trials):
        data["adapter_ms"] = statistics.mean(t["adapter_ns"] for t in trials) / 1e6
        data["client_minus_adapter_ms"] = ttft_ms - data["adapter_ms"]
    return data


def report(path, tiles, mhz):
    with path.open() as source:
        rows = [json.loads(line) for line in source]
    yield point([r for r in rows if r["name"] == "128x128"], tiles, mhz)
    for r in rows:
        if "error" in r:
            yield r
            continue
        if not r["name"].startswith("B"):
            continue
        metrics = {
            key: r[key]
            for key in (
                "name",
                "host",
                "steps",
                "ttft_ms",
                "tps_total",
                "tps_per_user",
                "min_tps",
                "preemptions",
                "wall_s",
                "peak_decoding",
                "mean_decoding",
                "delivered_per_step",
            )
        }
        if len(r["rows"]) == 1:
            metrics.update(floors(r["rows"][0]["prompt"], tiles, mhz))
            if r["tps_per_user"] is not None:
                metrics["decode_share"] = metrics["step_floor_ms"] * r["tps_per_user"] / 1000
            metrics["ttft_share"] = metrics["ttft_floor_ms"] / r["ttft_ms"]
        yield metrics
    total = {
        k: sum(r[k] for r in rows if "steps" in r and r["name"] != "warmup") for k in ("host", "steps", "preemptions")
    }
    yield dict(
        name="all measured requests", **total, host_fraction=total["host"] / total["steps"] if total["steps"] else None
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path, help="point.jsonl or sweep.jsonl")
    p.add_argument("--mhz", type=float, default=1350)
    p.add_argument("--bfp8", nargs="+", choices=("up", "down", "head"), default=[])
    p.add_argument("--mixed-head", action="store_true", help="64 BF16 and 960 BFP8_B tile columns per rank")
    args = p.parse_args()
    if args.mixed_head and "head" in args.bfp8:
        p.error("--mixed-head and --bfp8 head are mutually exclusive")
    tiles = {name + "_tile": 1088 for name in args.bfp8}
    if args.mixed_head:
        tiles["head_tile"] = (64 * 2048 + 960 * 1088) // 1024
    for item in report(args.results, tiles, args.mhz):
        print(json.dumps(item))


if __name__ == "__main__":
    main()
