#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Totals of the Flash-Next vLLM server's prefix-cache log lines (tt/qwen38_vllm.py), to answer: of the tokens vLLM
reported as cached, how many did the model actually resume on device, and why were the others recomputed?

Lines it reads (one per prefill call, and one warning per slot-affinity miss):
  Prefilled K request(s) of A..B tokens into slots [...]; prefix cache: vLLM cached C tokens, resumed R, recomputed X of them
  Prefilled K request(s) of A..B tokens on all mesh rows (row split) [...]; prefix cache: vLLM cached C tokens, the row split recomputed them
  vLLM slot S: C cached tokens, the chip's KV holds H; recomputing
  ...; snapshot keeping so far: D keeps, T snapshot tokens kept, +E s estimated, U resumes from them (R tokens);
    F resumed anyway
    (running totals, on every prefill line once a request resumed instead of row-splitting to keep other chips'
    snapshots: the report gives their change over the window, to weigh the time lost against the prefill reused)

Recomputed cached tokens by cause:
  affinity : the request's chip does not hold the prefix vLLM has cached (C - H per warning)
  row split: a row-split prefill recomputes everything
  other    : the chip holds it, but no snapshot at or below the hit, the 128-token alignment, or the last 3 tokens a
             resume always computes
Stdlib only.
"""

import argparse
import json
import re

TS = re.compile(r"(\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2})")
SLOTS = re.compile(
    r"Prefilled (\d+) request\(s\) of (\d+)\.\.(\d+) tokens into slots \[[^\]]*\]"
    r"(?:; prefix cache: vLLM cached (\d+) tokens, resumed (\d+), recomputed (\d+) of them)?"
)
SPLIT = re.compile(
    r"Prefilled (\d+) request\(s\) of (\d+)\.\.(\d+) tokens on all mesh rows \(row split\)"
    r"(?:.*?; prefix cache: vLLM cached (\d+) tokens, the row split recomputed them)?"
)
MISS = re.compile(r"vLLM slot (\d+): (\d+) cached tokens, the chip's KV holds (\d+); recomputing")
# vllm-tt-plugin's routing log (DEBUG): where an arriving request went and why, and its prefix lookup.
ROUTE = re.compile(
    r"Prefix route \S+ \(\d+ prompt tokens\): "
    r"(?:lane \d+, row \d+|lane \d+, (waits) for row \d+|least-loaded lane \d+) \((.*)\)"
)
HOLD = re.compile(r"Prefix hold \S+: (waits for row|released, (.*))")
KEEPS = re.compile(
    r"snapshot keeping so far: (\d+) keeps, (\d+) snapshot tokens kept, \+([\d.]+) s estimated, "
    r"(\d+) resumes from them \((\d+) tokens\); (\d+) resumed anyway"
)
KEEP_FIELDS = ("decisions", "kept_tokens", "extra_s", "reuses", "reused_tokens", "free")
LOOKUP = re.compile(
    r"Prefix lookup \S+: (?:lane \d+, row \d+, hit (\d+)(?:, routed for row \d+ \(\d+ tokens\): (.*))?|"
    r"lane \d+ has no free row)"
)


def route_cause(why, waits=False):
    """A routing reason -> its category."""
    if waits:
        return "waits for its row"
    if why.startswith("holds "):
        return "to its row"
    if "load" in why:
        return "lane too loaded"
    for key in ("busy", "reserved", "no row holds a block", "no row holds a prompt"):
        if key in why:
            return key
    return why


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("log", help="the server's log file")
    p.add_argument("--after", help="only lines at or after this time (YYYY-MM-DD HH:MM:SS), e.g. load.py's start")
    p.add_argument("--before", help="only lines at or before this time")
    p.add_argument("--load", help="load.py's JSON: adds vLLM's /metrics deltas to the report")
    p.add_argument("--out", help="write the report as JSON too")
    args = p.parse_args()

    t = {
        "prefill_calls": 0,
        "requests": 0,
        "split_requests": 0,
        "vllm_cached": 0,
        "resumed": 0,
        "recomputed_cached": 0,
        "split_cached": 0,
        "affinity_misses": 0,
        "affinity_tokens": 0,
    }
    routes, lookups, holds = {}, {}, {}
    keeps_before = keeps_last = None  # the running keep totals before the window, and the last in it
    last_ts = None
    with open(args.log, errors="replace") as f:
        for line in f:
            m = TS.search(line)
            if m:
                last_ts = m.group(1)
            keeps = KEEPS.search(line)
            if last_ts is not None:  # lines without a timestamp take the previous one
                if args.after and last_ts < args.after:
                    keeps_before = keeps or keeps_before
                    continue
                if args.before and last_ts > args.before:
                    continue
            keeps_last = keeps or keeps_last
            if m := SLOTS.search(line):
                t["prefill_calls"] += 1
                t["requests"] += int(m.group(1))
                if m.group(4) is not None:
                    t["vllm_cached"] += int(m.group(4))
                    t["resumed"] += int(m.group(5))
                    t["recomputed_cached"] += int(m.group(6))
            elif m := SPLIT.search(line):
                t["prefill_calls"] += 1
                t["requests"] += int(m.group(1))
                t["split_requests"] += int(m.group(1))
                if m.group(4) is not None:
                    t["vllm_cached"] += int(m.group(4))
                    t["split_cached"] += int(m.group(4))
            elif m := MISS.search(line):
                t["affinity_misses"] += 1
                t["affinity_tokens"] += int(m.group(2)) - int(m.group(3))
            elif m := ROUTE.search(line):
                cause = route_cause(m.group(2), waits=m.group(1) is not None)
                routes[cause] = routes.get(cause, 0) + 1
            elif m := HOLD.search(line):
                key = "held" if m.group(2) is None else f"released: {m.group(2)}"
                holds[key] = holds.get(key, 0) + 1
            elif m := LOOKUP.search(line):
                if m.group(1) is None:
                    cause = "no free row in its lane"
                elif m.group(2) is not None:
                    cause = f"routed row {m.group(2)}"
                else:
                    cause = "hit" if int(m.group(1)) > 0 else "miss"
                lookups[cause] = lookups.get(cause, 0) + 1

    cached = t["vllm_cached"]
    other = t["recomputed_cached"] - t["affinity_tokens"]
    report = dict(t)
    report["recomputed_by_cause"] = {"affinity": t["affinity_tokens"], "row_split": t["split_cached"], "other": other}
    report["resumed_share_of_vllm_cached"] = t["resumed"] / cached if cached else None
    report["routes"], report["lookups"], report["holds"] = routes, lookups, holds
    if keeps_last is not None:  # the keeps' change over the window (the totals run over the server's life)
        last = [float(x) for x in keeps_last.groups()]
        first = [float(x) for x in keeps_before.groups()] if keeps_before else [0.0] * len(KEEP_FIELDS)
        report["snapshot_keeping"] = {k: b - a for k, a, b in zip(KEEP_FIELDS, first, last)}
    if args.load:
        with open(args.load) as f:
            load = json.load(f)
        report["load"] = {
            k: load[k]
            for k in ("config", "window", "requests", "vllm_metrics_delta", "vllm_hit_rate", "ideal_hit_rate")
        }
        hits = (load.get("vllm_metrics_delta") or {}).get("hits")
        if hits is not None:
            report["log_cached_vs_metrics_hits"] = {"log": cached, "metrics": hits}

    pct = lambda x: "n/a" if x is None else f"{100 * x:.1f}%"  # noqa: E731
    print(f"prefill calls {t['prefill_calls']}, requests {t['requests']} ({t['split_requests']} row split)")
    print(f"vLLM cached tokens          {cached}")
    print(f"  resumed on device         {t['resumed']}  ({pct(report['resumed_share_of_vllm_cached'])})")
    print(f"  recomputed: affinity      {t['affinity_tokens']}  ({t['affinity_misses']} requests)")
    print(f"  recomputed: row split     {t['split_cached']}")
    print(f"  recomputed: other         {other}  (no snapshot / alignment / last tokens)")
    if routes:
        print("routing (arrivals):        " + ", ".join(f"{k} {v}" for k, v in sorted(routes.items())))
        print("prefix lookups:            " + ", ".join(f"{k} {v}" for k, v in sorted(lookups.items())))
    if holds:
        print("prefix holds:              " + ", ".join(f"{k} {v}" for k, v in sorted(holds.items())))
    if "snapshot_keeping" in report:
        k = report["snapshot_keeping"]
        print(
            f"snapshot keeping:          {k['decisions']:.0f} keeps ({k['kept_tokens']:.0f} snapshot tokens kept, "
            f"+{k['extra_s']:.1f} s estimated), {k['reuses']:.0f} resumes from them ({k['reused_tokens']:.0f} tokens); "
            f"{k['free']:.0f} resumed anyway (no split prevented, not counted)"
        )
    if "load" in report:
        print(
            f"vLLM /metrics hit rate      {pct(report['load']['vllm_hit_rate'])} "
            f"(ideal for this load {pct(report['load']['ideal_hit_rate'])})"
        )
    if args.out:
        with open(args.out, "w") as f:
            json.dump(report, f, indent=1)


if __name__ == "__main__":
    main()
