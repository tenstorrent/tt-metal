#!/usr/bin/env python3
"""Served decode step stats from a QWEN4_STEP_LOG (steps.jsonl).
Step interval = t(decode i+1) - t(decode i) with no prefill in between (the served per-token time, host incl.).
Context per active row estimated from the last `active` completed prefills (their end + decode steps since).
Usage: steplog_stats.py steps.jsonl [--since T0] [--until T1]"""
import collections
import json
import sys

path = sys.argv[1]
since = float(sys.argv[sys.argv.index("--since") + 1]) if "--since" in sys.argv else 0
until = float(sys.argv[sys.argv.index("--until") + 1]) if "--until" in sys.argv else 9e18
recent = []  # [end_pos, t_end] of completed prefills (non-intermediate rows)
prev = None
bins = collections.defaultdict(list)
nsteps = 0


def cbin(c):
    for b in (32e3, 64e3, 128e3, 256e3, 384e3, 520e3):
        if c <= b:
            return int(b / 1000)
    return 999


tot_dec_time = collections.Counter()
with open(path) as f:
    for l in f:
        try:
            r = json.loads(l)
        except Exception:
            continue
        if r["t"] < since or r["t"] > until:
            continue
        k = r["kind"]
        if k == "prefill":
            for e, im in zip(r["ends"], r["intermediate"]):
                if not im:
                    recent.append([e, r["t"], 0])
            recent = recent[-16:]
            prev = None
        elif k == "prefill_start":
            prev = None
        elif k == "decode":
            a = r["active"]
            rows = recent[-a:] if a <= len(recent) else recent
            for x in rows:
                x[2] += 1
            if prev is not None and not r["reload_inputs"]:
                dt = (r["t"] - prev["t"]) * 1e3
                if dt < 2000:
                    ctxs = [x[0] + x[2] for x in rows]
                    mx = max(ctxs) if ctxs else 0
                    bins[(r["rows"], a, cbin(mx))].append(dt)
                    tot_dec_time[(r["rows"], cbin(mx))] += dt
            prev = r
print(f"{'bucket':>6} {'active':>6} {'maxctx<=K':>9} {'n':>8} {'med ms':>8} {'p10':>7} {'p90':>7} {'tok/s/row':>9}")
for key in sorted(bins):
    v = bins[key]
    if len(v) < 200:
        continue
    v.sort()
    med = v[len(v) // 2]
    print(
        f"{key[0]:>6} {key[1]:>6} {key[2]:>9} {len(v):>8} {med:8.2f} {v[len(v)//10]:7.2f} {v[9*len(v)//10]:7.2f} {1e3/med:9.1f}"
    )
T = sum(tot_dec_time.values())
print("\nshare of decode wall time by (bucket, maxctx bin):")
for k, v in sorted(tot_dec_time.items(), key=lambda x: -x[1])[:15]:
    print(f"  B{k[0]} ctx<={k[1]}K: {100*v/T:5.1f}%  ({v/3.6e6:.2f} h)")
