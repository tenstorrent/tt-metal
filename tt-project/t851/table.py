#!/usr/bin/env python3
"""t851: per-clip table from task #808's saved records (blx04 broker jobs 804 and 820; no device job).

For every clip in run order: the set-up before each stage's first forward, the VAE stage, and the resident AdaLN
table write the pipeline logged for that stage (`adaLN tables: wrote N schedule(s), R rows`), placed on the clip's
own clock from the log's timestamps.

usage: table.py [out dir of #808] > table.md
"""
import json
import re
import sys
from datetime import datetime
from pathlib import Path

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/data/t808/out/f158_fw8")
STAMP = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3}) ")
WROTE = re.compile(r"adaLN tables: wrote (\d+) schedule\(s\), (\d+) rows")
BREAK = re.compile(r"denoise breakdown: preamble ([\d.]+)s .*?first step ([\d.]+)s")


def ts(line):
    m = STAMP.match(line)
    return datetime.strptime(m.group(1), "%Y-%m-%d %H:%M:%S.%f").timestamp() if m else None


# run.log events in order: table writes, breakdown lines (one per stage, right after its last forward), clip ends
events = []
for line in (OUT / "run.log").read_text(errors="replace").splitlines():
    t = ts(line)
    if t is None:
        continue
    if "t808 gen {" in line:  # first: the record line quotes the breakdown line in its "log" field
        events.append((t, "gen", None))
    elif m := WROTE.search(line):
        events.append((t, "wrote", (int(m.group(1)), int(m.group(2)))))
    elif m := BREAK.search(line):
        events.append((t, "break", (float(m.group(1)), float(m.group(2)))))

clips, cur = [], []
for ev in events:
    if ev[1] == "gen":
        clips.append(cur)
        cur = []
    else:
        cur.append(ev)

recs = [json.loads(line) for line in (OUT / "results.jsonl").read_text().splitlines() if line.strip()]
assert len(recs) == len(clips), (len(recs), len(clips))
BROKER = {"1795781804": "802 (preempted)", "1795782600": "804", "1795794835": "820"}
STEADY = {True: 0.282, False: 1.047}  # one forward at 672x384 / at 1344x768 (medians of these jobs)

print("| job | # | PST end | kind | arm | fwd | seed | stage | steps | set-up s | of it: preamble s | table write ends at s"
      " | rows written | first fwd s | VAE s | wall s |")
print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
pos = {}
for rec, evs in zip(recs, clips):
    job = rec["job"]
    pos[job] = pos.get(job, 0) + 1
    se = rec["step_end_s"]  # from the start of the denoising section
    k = int(rec.get("k") or 0)
    stages = [(0, k, True), (k, len(se), False)] if k else [(0, len(se), False)]
    breaks = [e for e in evs if e[1] == "break"]
    # the last breakdown line is logged right after the last forward: that fixes the section's start on the log clock
    den = breaks[-1][0] - se[-1] if breaks else None
    h, m_, s_ = rec["utc"][11:].split(":")
    pst = f"{(int(h) - 8) % 24:02d}:{m_}:{s_}"
    for si, (a, b, low) in enumerate(stages):
        start = se[a - 1] if a else 0.0  # the stage starts where the stage before it ended
        first_end = se[a]
        # the forwards after the first in the stage give this clip's own steady forward
        later = [se[i] - se[i - 1] for i in range(a + 1, b)]
        steady = sorted(later)[len(later) // 2] if later else STEADY[low]
        setup = first_end - start - steady
        wrote = [e for e in evs if e[1] == "wrote" and den is not None and start - 0.05 <= e[0] - den <= first_end]
        w_at = f"{wrote[-1][0] - den - start:.2f}" if wrote else "none"
        w_rows = f"{wrote[-1][2][1]} ({wrote[-1][2][0]} sched)" if wrote else "-"
        pre = f"{breaks[si][2][0]:.1f}" if si < len(breaks) else "?"
        print(
            f"| {BROKER.get(job, job)} | {pos[job]} | {pst} | {rec['kind']} | {rec['arm']} | {rec['forwards']} | {rec['seed']} | "
            f"{'low-res' if low else 'full'} | {b - a} | {setup:.2f} | {pre} | {w_at} | {w_rows} | {steady:.3f} | "
            f"{rec['sections_s']['vae']:.2f} | {rec['wall_s']:.2f} |"
        )
