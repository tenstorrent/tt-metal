#!/usr/bin/env python3
"""rows1844.py <results.jsonl>: the set-up split of task 1844, from the rows patch1844.py adds.

Per timed clip: pre (prompt encode end to the denoise start), set-up (denoise start to the first forward's start),
the forwards and the first forward's surplus over the mean of the others. Then, per kind and mode (plain / synced),
the mean exclusive seconds of every hooked call in the window, in call order, and what no hook covers.
A row is left out when it is a warm-up clip, when its chip clock reads 1200 MHz or less in mid-clip, or when the
1-minute host load is 48 or more.
"""
import json
import sys
from collections import OrderedDict, defaultdict

rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]


def excl(calls):
    """Exclusive seconds per call: its seconds minus those of the calls one level deeper inside it."""
    out = []
    for i, (name, depth, start, dur, tag) in enumerate(calls):
        kids = sum(c[3] for c in calls if c[1] == depth + 1 and start - 1e-6 <= c[2] and c[2] + c[3] <= start + dur + 1e-6)
        out.append((name, depth, start, dur, max(dur - kids, 0.0), tag))
    return out


groups = defaultdict(list)
for r in rows:
    name = r.get("name") or r.get("clip") or "?"
    m = r.get("marks") or {}
    fs = r.get("forward_start_t") or []
    st = r.get("step_t") or []
    warm = bool(r.get("warm")) or "-w" in "-" + name.split("served-")[-1][:1]
    load = (r.get("host") or {}).get("load1")
    mid = r.get("aiclk_mid") or r.get("aiclk")
    why = ""
    if warm:
        why = "warm-up"
    elif (mid and mid[1] <= 1200) or (r.get("aiclk") and r["aiclk"][1] <= 1200):
        why = "clock capped"  # a cap at 1200 MHz holds every chip at or under it: judged on the highest read
    elif load is not None and load >= 48:
        why = "host load"
    if not (fs and st and "encoder:end" in m and "denoising:start" in m):
        print(f"{name}: no marks ({sorted(m)[:6]})")
        continue
    enc, den = m["encoder:end"], m["denoising:start"]
    fw = [round(st[i] - fs[i], 3) for i in range(min(len(st), len(fs)))]
    surplus = round(fw[0] - sum(fw[1:]) / max(len(fw) - 1, 1), 3) if len(fw) > 1 else None
    # calls inside the window only: a call that ends after the first forward's start (_denoise and what holds it) is
    # no part; the time of its own code shows as "(inline) before <next call>"
    calls = [c for c in excl(sorted(r.get("setup_calls") or [], key=lambda c: (c[2], c[1])))
             if c[2] >= enc - 1e-4 and c[2] + c[3] <= fs[0] + 1e-4]
    cur, gaps = enc, []
    for c in sorted(calls, key=lambda c: c[2]) + [("first forward", 0, fs[0], 0.0, 0.0, "")]:
        if c[2] > cur + 2e-5:
            for lo, hi in ((cur, min(c[2], den)), (max(cur, den), c[2])):
                if hi > lo + 2e-5:
                    gaps.append(("(inline) before " + c[0], 0, lo, hi - lo, hi - lo, ""))
        cur = max(cur, c[2] + c[3])
    calls = sorted(calls + gaps, key=lambda c: c[2])
    top = sum(c[4] for c in calls)
    kind = ("fl" if "-e-" in name else "text") + (" synced" if r.get("sync1844") else " plain")
    print(f"{name}: {why or 'kept'} | load {load} clock {r.get('aiclk')} {r.get('aiclk_mid')} {r.get('aiclk_end')} | "
          f"pre {den - enc:.3f} set-up {fs[0] - den:.3f} window {fs[0] - enc:.3f} hooked {top:.3f} calls {len(calls)} | "
          f"forwards {fw} surplus {surplus} | call {r.get('call_s')}")
    if not why:
        groups[kind].append((r, calls, enc, den, fs[0], surplus))

for kind, items in groups.items():
    print(f"\n== {kind}: {len(items)} clip(s); mean exclusive seconds per part, in call order ==")
    agg = OrderedDict()
    for r, calls, enc, den, f0, surplus in items:
        for name, depth, start, dur, ex, tag in calls:
            part = "pre" if start < den - 1e-4 else "set-up"
            key = (part, name, tag if name in ("StateTensor.update", "from_torch", "sync:StateTensor.update") else "")
            a = agg.setdefault(key, [0.0, 0, 0.0])
            a[0] += ex
            a[1] += 1
            a[2] += dur
    n = len(items)
    tot = {"pre": 0.0, "set-up": 0.0}
    for (part, name, tag), (ex, cnt, dur) in agg.items():
        tot[part] += ex / n
        if ex / n >= 0.0005 or dur / n >= 0.002:
            print(f"  {part:6s} {name:34s} {tag:22s} excl {ex / n:7.4f}  incl {dur / n:7.4f}  calls {cnt / n:5.1f}")
    pre = sum(den - enc for _, _, enc, den, _, _ in items) / n
    su = sum(f0 - den for _, _, _, den, f0, _ in items) / n
    sp = [s for *_, s in items if s is not None]
    print(f"  pre {pre:.4f} (hooked {tot['pre']:.4f}, not hooked {pre - tot['pre']:.4f}) | set-up {su:.4f} "
          f"(hooked {tot['set-up']:.4f}, not hooked {su - tot['set-up']:.4f}) | first-forward surplus "
          f"{sum(sp) / max(len(sp), 1):.4f}")
