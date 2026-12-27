# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Compute the served-speed floors, client rates, vLLM timing and measured tier."""

import argparse
import json
import math
import statistics
from pathlib import Path

from ..roofline import DRAM, MOE, TOP, decode, observed_storage, prefill
from ..stages import prompt_bytes, read

# The inference-server convention uses the original BF16-equivalent weights
# even when a device stores compressed tiles. It defines a separate ceiling.
TPS_CEILING = 4 * 560e9 / (3227754560 * 2)
TTFT_CEILING = 1000 * 31577937344 * 2 / (4 * 560e9)


def floors(length, tiles, mhz):
    # A single-user request. A fresh prompt reads its selected embedding rows,
    # the shared weights and one copy of every expert. The estimate is for a
    # cold random prompt with dense coverage of the router's expert table.
    step = decode(1, length, [TOP] * MOE, **tiles)
    # Use the physical prompt operands, including their extra planes.
    # Measured T128 unions replace this full-coverage estimate on replay.
    full = dict(length=length, context=0, experts=[128] * MOE, slices=[130] * MOE)
    weights, _ = prompt_bytes(full, {"head_tile": 2048, "up_tile": 2048, "down_tile": 2048, **tiles})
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
        weight_basis="all experts (estimate)",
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


def replay_floors(log, cases, point_result, tiles, mhz):
    """Recompute individual expert traffic from the five matching prompt replays."""
    markers = []
    storage = None
    matched = None
    for event in read(log):
        if "storage" in event:
            storage = event["storage"]
            measured_mhz = event["mhz"]
            markers.clear()
        elif "experts" in event:
            markers.append(event)
        elif "served_point" in event and event["seed"] == cases[0]["seed"]:
            if matched is not None or storage is None or len(markers) < 5:
                raise ValueError("Missing or ambiguous prompt timing records")
            if not math.isclose(measured_mhz, mhz):
                raise ValueError("Clock disagrees with prompt replay")
            if storage != {"head_tile": 2048, "up_tile": 2048, "down_tile": 2048, **tiles}:
                raise ValueError("Storage disagrees with prompt replay")
            matched = (event, markers[-5:], storage)
    if not matched:
        raise ValueError("No expert replay for this served seed")
    record, markers, storage = matched
    assert all(c["seed"] == record["seed"] for c in cases)
    assert math.isclose(record["ttft_ms"], point_result["ttft_ms"])
    observations = []
    for idx, (trial, marker) in enumerate(zip(record["trials"], markers, strict=True)):
        assert trial["trial"] == idx and marker["length"] == 128 and marker["context"] == 0
        compulsory, issued = prompt_bytes(marker, storage)
        weight = compulsory * 1000 / DRAM
        values = dict(
            expert_mean=statistics.mean(marker["experts"]),
            weight_ms=weight,
            packed_ms=issued * 1000 / DRAM,
            ttft_floor_ms=max(point_result["fpu_ms"], weight) + point_result["step_floor_ms"],
        )
        assert all(math.isclose(v, trial[k]) for k, v in values.items())
        observations.append(values)
    means = {k: statistics.mean(t[k] for t in observations) for k in observations[0]}
    share = means["ttft_floor_ms"] / point_result["ttft_ms"]
    assert math.isclose(means["ttft_floor_ms"], record["mean_floor_ms"])
    assert math.isclose(share, record["share"])
    return dict(
        name="128x128 measured routing",
        weight_basis="distinct experts per prompt",
        seed=record["seed"],
        **means,
        fpu_ms=point_result["fpu_ms"],
        step_floor_ms=point_result["step_floor_ms"],
        ttft_ms=point_result["ttft_ms"],
        ttft_share=share,
        trials=observations,
    )


def wave(rows):
    """Report offered latency, gaps without any decode client, and active throughput."""
    spans = []
    count = 0
    first = []
    for row in rows:
        tokens = row["tokens"]
        times = row["times"]
        assert len(times) == len(tokens) == row["requested"] > 0
        assert row["cached"] in (None, 0), "Sweep requires a cold prompt for each client"
        assert times == sorted(times) and times[0] >= row["start"]
        spans.append((times[0], times[-1]))
        count += len(tokens) - 1
        first.append(1000 * (times[0] - row["start"]))
    spans.sort()
    start, end = spans[0]
    occupied = 0
    for begin, stop in spans[1:]:
        if begin > end:
            occupied += end - start
            start = begin
        end = max(end, stop)
    occupied += end - start
    return dict(
        ttft_min_ms=min(first),
        ttft_max_ms=max(first),
        decode_intervals=count,
        active_decode_s=occupied,
        between_decode_s=max(0, end - spans[0][0] - occupied),
        active_tps_total=count / occupied if occupied else None,
    )


def report(path, tiles, mhz, point_log=None):
    with path.open() as source:
        rows = [json.loads(line) for line in source]
    cases = [r for r in rows if r["name"] == "128x128"]
    client = point(cases, tiles, mhz)
    yield client
    if point_log is not None:
        yield replay_floors(point_log, cases, client, tiles, mhz)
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
                "clients",
                "host",
                "steps",
                "ttft_ms",
                "tps_total",
                "tps_per_user",
                "min_tps",
                "preemptions",
                "wall_s",
                "tps_with_prefill",
                "peak_decoding",
                "mean_decoding",
                "delivered_per_step",
            )
        }
        metrics.update(wave(r["rows"]))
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
    p.add_argument("--point-log", type=Path, help="tt.context_sweep --point replay job.log for this measurement")
    p.add_argument("--bfp8", nargs="+", choices=("up", "down", "head"), default=[])
    p.add_argument("--bf16-experts", action="store_true", help="Older controls without a projection tile record")
    head = p.add_mutually_exclusive_group()
    head.add_argument(
        "--mixed-head", action="store_true", help="64 BF16 and 960 BFP8_B tile columns per rank (default)"
    )
    head.add_argument("--bf16-head", action="store_true", help="All BF16 columns for uncompressed controls")
    args = p.parse_args()
    if (args.mixed_head or args.bf16_head) and "head" in args.bfp8:
        p.error("--mixed-head, --bf16-head and --bfp8 head are mutually exclusive")
    if args.bf16_experts and set(args.bfp8).intersection({"up", "down"}):
        p.error("Conflicting expert formats")
    tiles = {name + "_tile": 1088 for name in args.bfp8}
    if not args.bf16_head and "head" not in args.bfp8:
        tiles["head_tile"] = (64 * 2048 + 960 * 1088) // 1024
    if not (args.bf16_experts or args.bfp8 or args.bf16_head or args.mixed_head):
        tiles = observed_storage(args.results.parent)
    for item in report(args.results, tiles, args.mhz, args.point_log):
        print(json.dumps(item))


if __name__ == "__main__":
    main()
