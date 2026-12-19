# SPDX-License-Identifier: Apache-2.0
"""Account for one GPQA or SWE agent run from a serving.evaluate job directory."""

import argparse
import csv
import json
import math
import re
from bisect import bisect_right
from collections import Counter, defaultdict
from pathlib import Path

from . import decode_clock

NS = 1_000_000_000
RANGES = (0, 128, 1024, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 524288)


def ratio(a, b):
    return a / b if b else None


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def lines(path, offset=0):
    if path.exists():
        with path.open("rb") as f:
            f.seek(offset)
            for line in f:
                yield json.loads(line)


def stats(data):
    values = sorted(v for v in data if v is not None)
    if not values:
        return {"n": 0}
    return dict(
        n=len(values),
        mean=sum(values) / len(values),
        p50=values[(len(values) - 1) // 2],
        p95=values[math.ceil(0.95 * len(values)) - 1],
        maximum=values[-1],
    )


def benchmark(paths):
    """Read tt.bench logs or a CSV with columns mode,batch,context,step_ms."""
    table = defaultdict(dict)
    pattern = re.compile(r"\b(feedback|forward) B(\d+) (\d+) floor=[\d.]+ms step=([\d.]+)ms")
    for path in paths:
        with path.open() as f:
            if path.suffix == ".csv":
                records = ((r["mode"], r["batch"], r["context"], r["step_ms"]) for r in csv.DictReader(f))
            else:
                records = (m.groups() for line in f if (m := pattern.search(line)))
            count = 0
            for mode, batch, context, step in records:
                key = (mode, int(batch))
                point = int(context)
                if mode not in ("forward", "feedback") or key[1] < 1 or point < 0 or not 0 < float(step) < math.inf:
                    raise ValueError(f"Invalid benchmark in {path}")
                if point in table[key]:
                    raise ValueError(f"Choose one benchmark per mode, batch and context. Duplicate {key} {point}")
                table[key][point] = float(step)
                count += 1
            if not count:
                raise ValueError(f"No tt.bench step times found in {path}")
    return table


def metrics(folder):
    """Return server histogram deltas, converting cumulative buckets to disjoint bins."""

    def values(phase):
        path = folder / f"metrics.{phase}.txt"
        d = Counter()
        if path.exists():
            for line in path.read_text().splitlines():
                match = re.match(
                    r'vllm:(time_to_first_token|inter_token_latency)_seconds_bucket\{.*?le="([^"]+)".*?\}\s+(\S+)', line
                )
                if match:
                    d[match[1], match[2]] += float(match[3])
                sample = re.match(
                    r"vllm:(time_to_first_token|inter_token_latency)_seconds_(sum|count)\{.*?\}\s+(\S+)", line
                )
                if sample:
                    d[sample[1], sample[2]] += float(sample[3])
        return d

    before, after = values("before"), values("after")
    result = {}
    means = {}
    for metric in sorted({key[0] for key in after if key in before}):
        if all((metric, k) in before and (metric, k) in after for k in ("sum", "count")):
            means[metric] = ratio(
                after[metric, "sum"] - before[metric, "sum"], after[metric, "count"] - before[metric, "count"]
            )
        counts = {}
        prev = 0
        for _, hi in sorted(
            (k for k in after if k[0] == metric and k[1] not in ("sum", "count") and k in before),
            key=lambda k: float(k[1]),
        ):
            total = after[metric, hi] - before[metric, hi]
            if total != prev:
                counts[hi] = int(total - prev)
            prev = total
        result[metric] = counts
    return result, means


def client(folder, gpqa):
    rows = {}
    for row in lines(folder / ("tasks.jsonl" if gpqa else "model_replies.jsonl")):
        rid = row["id_response"] if gpqa else row["response"]["id"]
        usage = (row if gpqa else row["response"]).get("usage") or {}
        if rid:
            rows[rid] = dict(
                elapsed_s=row["elapsed_s"],
                ttft_s=row.get("ttft_s"),
                rate=row.get("tokens_per_s_after_first"),
                prompt=usage.get("prompt_tokens", 0),
                output=usage.get("completion_tokens", 0),
            )
    return rows


def windows(root, clients):
    probe = read(root / "probe.json")
    skip = {Path(p).name for p in probe.get("files", [])}
    spans = []
    for path in sorted((root / "replies").glob("*.body")):
        if path.name in skip:
            continue
        with path.open("rb") as f:
            m = re.search(rb'"id"\s*:\s*"([^"]+)"', f.read(1024))
        rid = m[1].decode() if m else None
        if rid and rid == probe.get("id"):
            continue
        stamp = read(path.with_suffix(".timing"))
        start = stamp.get("start_ns", int(path.name.split("-")[0]))
        end = stamp.get("end_ns", path.stat().st_mtime_ns)
        spans.append(dict(start=start, end=end, sidecar=bool(stamp), id=rid, prompt=clients.get(rid, {}).get("prompt")))
    return sorted(spans, key=lambda x: x["start"])


def http(spans, clients, wall, workers):
    events = Counter()
    for r in spans:
        events[r["start"]] += 1
        events[r["end"]] -= 1
    active = prev = 0
    duration = Counter()
    for t, delta in sorted(events.items()):
        if active:
            duration[active] += (t - prev) / NS
        active += delta
        prev = t
    busy = sum(duration.values())
    matched = {r["id"] for r in spans if r["id"] in clients}
    idle = wall - busy if wall is not None and spans else None
    return dict(
        captured=len(spans),
        matched=len(matched),
        unmatched_clients=len(clients) - len(matched),
        mtime_fallback=sum(not r["sidecar"] for r in spans),
        busy_s=busy,
        wall_without_http_s=idle,
        concurrent_s=dict(duration),
        worker_seconds_outside_recorded_client_calls=(
            wall * workers - sum(r["elapsed_s"] for r in clients.values()) if wall else None
        ),
    )


class Legacy:
    """Estimate context only for logs predating model-side active-lane telemetry."""

    def __init__(self, spans):
        self.pending = list(reversed(spans))
        self.ready = []
        self.active = []

    def advance(self, row):
        now = row["start_ns"]
        if row["step"] == "prefill":
            while self.pending and self.pending[-1]["start"] <= now:
                self.ready.append(self.pending.pop())
            for end, final in zip(row["ends"], row["final"], strict=True):
                if final:
                    match = next((r for r in self.ready if r["prompt"] == end and r["end"] >= now), None)
                    if match:
                        self.ready.remove(match)
                        self.active.append([match["end"], end])
            return
        self.active = [r for r in self.active if r[0] >= now]
        if self.active:
            row["context_max"] = max(r[1] for r in self.active)
            row["context_min"] = min(r[1] for r in self.active)
            row["estimated"] = True
            row["estimated_active"] = min(len(self.active), row["bucket"])
            for r in self.active:
                r[1] += 1


def selected(root, accounting, spans):
    legacy = Legacy(spans)
    start = spans[0]["start"] if spans else 0
    for row in lines(root / "steps.jsonl", accounting.get("step_offset", 0)):
        if "step_offset" not in accounting and row["start_ns"] < start:
            continue
        if "step_offset" not in accounting:
            legacy.advance(row)
        yield row


def decode(rows, table, clocks=None):
    measured = defaultdict(Counter)
    timing = Counter()
    buckets = defaultdict(Counter)
    groups = defaultdict(Counter)
    prefill = Counter()
    costs = Counter()
    total = Counter()
    previous = None
    consecutive = 0
    occupancy = defaultdict(Counter)
    for r in rows:
        if previous:
            p = previous
            delta = r["start_ns"] - p["start_ns"]
            if delta < 0:
                raise ValueError("Non-monotonic step log")
            if p["step"] == "prefill":
                costs["prefill_to_next"] += delta
            elif (
                r["step"] == "decode"
                and p["bucket"] == r["bucket"]
                and p["host"] == r["host"]
                and not r["reload"]
                and not p["reload"]
                and consecutive >= 3
            ):
                costs["steady_decode"] += delta
                b = p["bucket"]
                context = p.get("context_max")
                mode = "forward" if p["host"] else "feedback"
                key = (mode, 1 << (b - 1).bit_length())
                pts = table.get(key, {})
                nearest = min(pts, key=lambda x: (abs(x - context), x)) if context is not None and pts else None
                lower = RANGES[bisect_right(RANGES, context) - 1] if context is not None else None
                group = groups[mode, b, lower, nearest]
                group["n"] += 1
                group["ns"] += delta
                bucket = buckets[b]
                bucket["steady_steps"] += 1
                bucket["steady_ns"] += delta
                if clocks is not None and not p["host"]:
                    decode_clock.interval(clocks, measured[b], p, r)
                if nearest is not None:
                    expected = pts[nearest] * 1e6
                    total["matched"] += 1
                    total["estimated_ns"] += expected
                    total["matched_ns"] += delta
                    group["estimated_ns"] += expected
            else:
                costs["decode_transition"] += delta
        consecutive = (
            consecutive + 1
            if previous
            and previous["step"] == r["step"] == "decode"
            and previous["bucket"] == r["bucket"]
            and previous["host"] == r["host"]
            and not r["reload"]
            else 1
        )
        previous = r
        elapsed = r["end_ns"] - r["start_ns"]
        if r["step"] == "prefill":
            prefill["calls"] += 1
            prefill["rows"] += len(r["starts"])
            prefill["final_rows"] += sum(r["final"])
            prefill["synchronous_calls"] += int(any(r["final"]))
            prefill["call_ns"] += elapsed
            prefill["prompt_computed"] += sum(e - s for s, e in zip(r["starts"], r["ends"], strict=True))
            for key in ("reused", "skipped", "saved"):
                prefill[key] += r.get(key, 0)
            continue
        b = r["bucket"]
        bucket = buckets[b]
        bucket["steps"] += 1
        occupancy[b][r.get("active", r.get("estimated_active", 0))] += 1
        bucket["slots"] += 1 << (b - 1).bit_length()
        bucket["call_ns"] += elapsed
        bucket["host"] += r["host"]
        bucket["reload"] += r["reload"]
        bucket["page_only"] += r["page_only"]
        bucket["estimated_context"] += r.get("estimated", False)
        if "active" in r:
            bucket["active_rows"] += r["active"]
            bucket["known"] += 1
        if "context_max" in r:
            bucket["max_context"] = max(bucket["max_context"], r["context_max"])
            bucket["min_context"] = min(bucket.get("min_context", r["context_min"]), r["context_min"])
    comparisons = []
    for (mode, b, lo, near), group in groups.items():
        n = group["n"]
        comparisons.append(
            dict(
                mode=mode,
                physical_batch=1 << (b - 1).bit_length(),
                bucket=b,
                context_bin_start=lo,
                benchmark_context=near,
                steps=n,
                step_ms=group["ns"] / 1e6 / n,
                benchmark_ms=group["estimated_ns"] / 1e6 / n if near is not None else None,
                gap_ms=(group["ns"] - group["estimated_ns"]) / 1e6 / n if near is not None else None,
            )
        )
    for b, c in buckets.items():
        if b in measured:
            c["hardware"] = decode_clock.summarize(measured[b])
            timing.update(measured[b])
        c["occupancy"] = dict(occupancy[b])
        c["mean_call_us"] = c.pop("call_ns") / 1e3 / c["steps"]
        c["steady_s"] = c.pop("steady_ns", 0) / NS
        c["steady_ms"] = ratio(c["steady_s"] * 1e3, c["steady_steps"])
        c["padding_rows"] = c["slots"] - c["active_rows"] if c["known"] == c["steps"] else None
    prefill["call_s"] = prefill.pop("call_ns", 0) / NS
    prefill["tokens_per_call_s"] = ratio(prefill["prompt_computed"], prefill["call_s"])
    return dict(
        buckets=dict(buckets),
        hardware=decode_clock.summarize(timing) if clocks is not None else None,
        prefill=prefill,
        intervals_s={k: v / NS for k, v in costs.items()},
        benchmark=dict(
            groups=comparisons,
            matched_steps=total["matched"],
            matched_step_ms=ratio(total["matched_ns"] / 1e6, total["matched"]),
            estimated_device_step_ms=ratio(total["estimated_ns"] / 1e6, total["matched"]),
            estimated_gap_ms=ratio((total["matched_ns"] - total["estimated_ns"]) / 1e6, total["matched"]),
        ),
    )


def analyze(root, table):
    account = read(root / "accounting.json")
    folders = [x.parent for x in root.glob("*/manifest.json") if x.parent.name.startswith(("gpqa", "swe"))]
    if len(folders) != 1:
        raise ValueError("Pass the directory containing steps.jsonl and one GPQA or SWE evaluation directory")
    folder = folders[0]
    gpqa = folder.name.startswith("gpqa")
    summary = read(folder / ("summary.json" if gpqa else "serving.json"))
    workers = read(folder / "manifest.json")["workers"]
    clients = client(folder, gpqa)
    spans = windows(root, clients)
    if not spans and "step_offset" not in account:
        raise ValueError("No evaluation reply timestamps or step offset to exclude probe")
    report = decode(selected(root, account, spans), table, decode_clock.records(root / "steps.jsonl.cycles"))
    wall = summary.get("wall_s")
    requests = http(spans, clients, wall, workers)
    prompt = sum(r["prompt"] for r in clients.values())
    output = sum(r["output"] for r in clients.values())
    useful = sum(max(0, r["output"] - 1) for r in clients.values())
    slots = sum(b["slots"] for b in report["buckets"].values())
    measured = report["prefill"]["prompt_computed"]
    cached = summary.get("cached_prompt_tokens")
    expected = prompt - cached if cached is not None else None
    bins, means = metrics(folder)
    report.update(
        complete_metrics=bool(summary),
        task=folder.name,
        workers=workers,
        wall_s=wall,
        http=requests,
        ttft_s=stats(r["ttft_s"] for r in clients.values()),
        per_user_tokens_s=stats(r["rate"] for r in clients.values()),
        request_s=stats(r["elapsed_s"] for r in clients.values()),
        server_histogram_upper_s=bins,
        output=output,
        prompt=prompt,
        aggregate_tokens_s=ratio(output, wall),
        preemptions=summary.get("preemptions"),
        cached_prompt_tokens=cached,
        excess_prefill_tokens=measured - expected if expected is not None else None,
        bucket_slots=slots,
        useful_decode_rows=useful,
        useful_fraction=ratio(useful, slots) if summary else None,
        prefill_call_wall_fraction=ratio(report["prefill"]["call_s"], wall),
        server_mean_ttft_s=means.get("time_to_first_token"),
        server_mean_itl_s=means.get("inter_token_latency"),
    )
    if not gpqa:
        report["verification_s"] = read(folder / "verify_timing.json").get("wall_s")
    if "start_ns" in account:
        report["harness_wall_s"] = (account["end_ns"] - account["start_ns"]) / NS
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", type=Path)
    p.add_argument(
        "--bench",
        action="append",
        type=Path,
        default=[],
        help="tt.bench output.log or mode,batch,context,step_ms CSV. Repeat for distinct batches.",
    )
    args = p.parse_args()
    report = analyze(args.job, benchmark(args.bench))
    report["benchmark"]["sources"] = [str(path) for path in args.bench]
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
