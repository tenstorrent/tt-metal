#!/usr/bin/env python3
"""t1082: the speed lines of a job folder for a progress note (speed only, no verdict).

  python3 -I note1082.py <job out folder>

One line an arm: the pattern its clips ran, the clip seconds of its counted clips (the driver's, sound decode
not traced), seconds per forward, the repeated request with prompt reuse, the decode at tile overlap 64 and 32.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path


def rows(p):
    return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else float("nan")


def main(out):
    last = {}
    for r in rows(out / "renders.jsonl"):
        if "render_s" in r and not r.get("warm_up"):
            last[r["name"]] = r  # the last record of a name is the kept one
    arms = defaultdict(list)
    for r in last.values():
        arms[r["name"].split("-")[0]].append(r)
    dec = defaultdict(list)
    for r in {r["name"]: r for r in rows(out / "results.jsonl")}.values():
        dec[(r["arm"], r["tile_overlap"])].append(r)
    lines = []
    for a, rs in arms.items():
        plain = [r for r in rs if r["prompt_reuse"] == "off" and "error" not in r]
        again = [r for r in rs if r["prompt_reuse"] == "on" and "error" not in r]
        if not plain:
            continue
        n = len(plain[0]["step_s"])
        steps = [mean([r["step_s"][i] for r in plain]) for i in range(n)]
        sec = {k: mean([r["sections_s"].get(k) for r in plain]) for k in plain[0]["sections_s"]}
        line = (f"{a} ran {'/'.join(sorted({r['pattern_ran'] for r in plain}))}: {len(plain)} clips {mean([r['render_s'] for r in plain]):.2f} s"
                f" (forwards {' '.join(f'{x:.2f}' for x in steps)}; " + ", ".join(f"{k} {v:.2f}" for k, v in sec.items()) + ")")  # fmt: skip
        dirty = sum(bool(r.get("trace_captures") or r.get("cache_misses")) for r in plain)
        if dirty:
            line += f"; {dirty} clips with a trace capture or cache miss"
        for r in again:
            line += (f"; repeated request {r['render_s']:.2f} s (encoder {r['sections_s'].get('encoder', float('nan')):.2f},"
                     f" reuse {'hit' if r['prompt_reuse_hit'] else 'NOT hit'})")  # fmt: skip
        for o in (64, 32):
            d = dec.get((a, o))
            if d:
                line += f"; decode@{o} {mean([r['decode_wall_s'] for r in d]):.2f} s ({len(d)})"
        lines.append(line)
    for p in sorted(out.glob("*.unreachable")):
        lines.append(f"not reached: {p.read_text().strip()[:300]}")
    errs = [r["name"] for r in rows(out / "renders.jsonl") if "error" in r]
    if errs:
        lines.append(f"errors: {', '.join(errs[:6])}")
    print(" | ".join(lines) if lines else "no counted clip yet")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
