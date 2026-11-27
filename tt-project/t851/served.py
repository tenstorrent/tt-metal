#!/usr/bin/env python3
"""t851: the live service's own stage lines, per served request (read-only; blx04 broker job logs of user ltx-host).

Per request: the set-up between the denoise preamble and the first forward (from the log clock: the time from the
`packed sequence` line, logged as the preamble starts, to the `denoise breakdown` line, logged right after the last
forward, minus the preamble, first-forward and steady times that line prints; each is rounded to 0.1 s, so the
set-up is good to about 0.15 s), whether the request rewrote the resident AdaLN tables, and the VAE decode.

usage: served.py <broker job log>... > table-served.md
"""
import re
import sys
from datetime import datetime
from pathlib import Path

STAMP = re.compile(r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3})")
REQ = re.compile(r" (\w+) (\d+)x(\d+), (\d+) frames \(([\d.]+) s\).*?(\d+) steps")
PACK = re.compile(r"packed sequence (\d+) -> bucket (\d+)")
WROTE = re.compile(r"adaLN tables: wrote (\d+) schedule\(s\), (\d+) rows")
BREAK = re.compile(r"denoise breakdown: preamble ([\d.]+)s .*?first step ([\d.]+)s.*?steady ([\d.]+)s over (\d+) steps")
VAE = re.compile(r"VAE decode profile: ([\d.]+) s over (\d+) waves / (\d+) units")
BLEND = re.compile(r" blend\s+([\d.]+) s")
JOB = re.compile(r"\[worker\] job (\d+) (\S+):")
WALL = re.compile(r"PERF\|render\|generate_wall=([\d.]+)s")


def ts(line):
    m = STAMP.search(line)
    return datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S.%f").timestamp() if m else None


def pst(t):
    return datetime.utcfromtimestamp(t - 8 * 3600).strftime("%m-%d %H:%M:%S")


print("| broker job log | PST | served job | weights | task | size | clip s | forwards | rows written | preamble s"
      " | set-up s | first fwd s | ms/fwd after | VAE s | VAE units | of it blend s | generate wall s |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
for path in sys.argv[1:]:
    cur = None
    name = Path(path).name.removesuffix(".log")
    rows = []

    def flush():
        if cur and "bd" in cur:
            pre, first, steady, n = cur["bd"]
            span = cur["t_bd"] - cur["t_pack"] if "t_pack" in cur else None
            setup = f"{span - pre - first - steady:.2f}" if span is not None else "?"
            vae = cur.get("vae", ("?", "?", "?"))
            print(
                f"| {name} | {pst(cur['t_bd'])} | {cur.get('job', '-')} | {cur.get('weights', '-')} | {cur.get('task', '?')} | "
                f"{cur.get('size', '?')} | {cur.get('secs', '?')} | {n + 1} | {cur.get('wrote', '-')} | {pre} | {setup} | {first} | "
                f"{steady / max(n, 1) * 1000:.0f} | {vae[0]} | {vae[2]} | {cur.get('blend', '?')} | {cur.get('wall', '?')} |"
            )

    pending = {}
    for line in open(path, errors="replace"):
        if m := JOB.search(line):
            pending = {"job": m.group(1), "weights": m.group(2)}
        elif m := REQ.search(line):
            flush()
            cur = {"task": m.group(1), "size": f"{m.group(2)}x{m.group(3)}", "secs": m.group(5), **pending}
            pending = {}
        elif cur is None:
            continue
        elif m := PACK.search(line):
            if "bd" in cur:  # a second denoise in one request (not seen): keep the first
                continue
            cur["t_pack"] = ts(line)
        elif m := WROTE.search(line):
            if "bd" not in cur:
                cur["wrote"] = f"{m.group(2)} ({m.group(1)} sched)"
        elif m := BREAK.search(line):
            if "bd" not in cur:
                cur["bd"] = (float(m.group(1)), float(m.group(2)), float(m.group(3)), int(m.group(4)))
                cur["t_bd"] = ts(line)
        elif m := VAE.search(line):
            cur.setdefault("vae", (m.group(1), m.group(2), m.group(3)))
        elif (m := BLEND.search(line)) and "vae" in cur:
            cur.setdefault("blend", m.group(1))
        elif m := WALL.search(line):
            cur.setdefault("wall", m.group(1))
    flush()
