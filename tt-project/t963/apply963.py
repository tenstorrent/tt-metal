#!/usr/bin/env python3
"""Task 963: the HyperFlow 10 s image VBench rows on the Sol sheet, once all 12 clips are scored.

    apply963.py [--finish] [VB_DIR [PAGE...]]

Reads the scores with task 908's vbread908.py and its trip rule. With a clip still missing it exits 1, with a
tripped score 2, and changes nothing: a worker then applies the rule. With no trip it writes the table (dense
beside hf3, same seeds) into both copies of the notes page and prints the verdict as JSON. `--finish` is the
model-free end of the task (its on_pass_cmd): it also commits the tracked page, tells sulphur once and writes the
hand-off to $TTP_RESULT. Safe to run twice.
"""
import contextlib
import datetime
import io
import json
import os
import pathlib
import runpy
import subprocess
import sys
import zoneinfo

TP = pathlib.Path(__file__).resolve().parent.parent
SHEET = "/home/smarton/fasth3/private/sol-hyperflow/index.html"
CELL, MARK, START = "hf-10s-image", "<!--t908-10s-->", "<!--t963-vb-->"
# Sentences of the page that the scores make stale: (old, new).
STALE = (
    (
        "10 s image (6 seeds): 2 of its 12 clips were scored at\n"
        "02:15 PST; the rest are in the scoring queue and their rows are added when they are in.",
        '10 s image (6 seeds): all 12 clips are\nscored, in the table under "10 s image jobs" below.',
    ),
    (
        "The 10 s scores are not in yet.",
        "The 10 s scores are in and neither cell trips on its score: text on subject consistency (it trips on\n"
        "background consistency, above), image on imaging quality (table below). Both 6 s cells stay on.",
    ),
)

args = [a for a in sys.argv[1:] if a != "--finish"]
finish = "--finish" in sys.argv[1:]
pages = [pathlib.Path(p) for p in args[1:]] or [TP / "t908/page-notes.html", pathlib.Path(SHEET)]

sys.argv = ["vbread908.py"] + args[:1]
out = io.StringIO()
with contextlib.redirect_stdout(out):
    vb = runpy.run_path(str(TP / "t908/vbread908.py"))
lines = out.getvalue().splitlines()
mine = [l for l in lines if l.startswith(CELL)]
print("\n".join(mine), file=sys.stderr)
if not mine or any(": open" in l for l in mine):
    sys.exit(1)
if any(l.endswith("TRIPS") for l in mine):
    sys.exit(2)
if not any(l.startswith("hf-10s-text subject_consistency") and l.endswith("ok") for l in lines):
    sys.exit(f"apply963: the 10 s text cell trips on subject consistency or is open: {lines}")

DIMS = vb["DIMS"]
rows = [(c[-1], vb["score"](f"{c}_dense"), vb["score"](f"{c}_hf3")) for c in vb["CELLS"][CELL]]
mean = {k: [sum(r[i][k] for r in rows) / len(rows) for i in (1, 2)] for k in DIMS}
gap = {k: mean[k][1] - mean[k][0] for k in DIMS}
spread = {k: max(d[k] for _, d, _ in rows) - min(d[k] for _, d, _ in rows) for k in DIMS}


def signed(x):
    return f"{x:+.4f}".replace("-", "&minus;")


def pair(d, h):
    return "".join(f"<td>{d[k]:.4f}</td><td>{h[k]:.4f}</td>" for k in DIMS)


now = datetime.datetime.now(zoneinfo.ZoneInfo("America/Los_Angeles"))
block = (
    "\n<h3>10 s image jobs: VBench, dense beside Sol (hf3), same seeds</h3>\n"
    f"<p>All 12 clips are scored (read {now:%H:%M} PST {now:%m-%d}; scores 0-1). <b>No score trips</b>: on each one "
    "the mean of hf3 is under the mean of dense by less than the range of dense over its six seeds, or above it. "
    "By the rule fixed at 01:10 PST 11-28 the 6 s image cell stays on. VBench does not stand against Sol for 10 s "
    "image jobs; they stay dense by default until someone has listened (message 1388).</p>\n"
    "<table><tr><th>seed</th>"
    + "".join(f"<th>{k.replace('_', ' ')}, dense</th><th>hf3</th>" for k in DIMS)
    + "</tr>\n"
    + "".join(f"<tr><td>{s}</td>{pair(d, h)}</tr>\n" for s, d, h in rows)
    + "<tr><td>mean</td>"
    + "".join(f"<td>{mean[k][0]:.4f}</td><td>{mean[k][1]:.4f}</td>" for k in DIMS)
    + "</tr>\n<tr><td>hf3 minus dense, mean</td>"
    + "".join(f'<td colspan="2">{signed(gap[k])}</td>' for k in DIMS)
    + "</tr>\n<tr><td>range of dense over the seeds</td>"
    + "".join(f'<td colspan="2">{spread[k]:.4f}</td>' for k in DIMS)
    + "</tr></table>\n"
)
for page in pages:
    text = page.read_text()
    for old, new in STALE:
        if old not in text and new not in text:
            sys.exit(f"apply963: {page} has neither the old nor the new sentence: {old[:40]!r}")
        text = text.replace(old, new)
    end = text.index(MARK)
    start = text.find(START)
    text = text[: start if start >= 0 else end] + START + block + text[end:]
    tmp = page.with_name(page.name + ".t963")
    tmp.write_text(text)
    tmp.replace(page)

per_dim = "; ".join(
    f"{k.replace('_', ' ')} {mean[k][0]:.4f} dense, {mean[k][1]:.4f} Sol ({gap[k]:+.4f}, dense range {spread[k]:.4f})"
    for k in DIMS
)
conclusion = (
    f"HyperFlow 10 s image jobs, VBench means over 6 seeds, dense beside Sol on the same seeds: {per_dim}. No score "
    "trips (a trip is Sol's mean under dense's by more than the range of dense over its seeds). Nothing changes in "
    "the code: HyperFlow 6 s image jobs stay on Sol by default, and 10 s image jobs stay dense by default until the "
    f"listen that message 1388 asks for. The scores are on the sheet: {SHEET}"
)
verdict = {"cell": CELL, "trip": False, "mean_dense_sol": mean, "gap": gap, "dense_range": spread}
print(json.dumps(verdict))
if not finish:
    sys.exit(0)

os.chdir(TP.parent)
subprocess.run(
    [TP / "harness/bin/tp-commit", "tt-project: t963 HyperFlow 10 s image VBench rows on the Sol sheet",
     "tt-project/t908/page-notes.html"],
    check=True,
)
sent = TP / "t963/sulphur-note.sent"
if not sent.exists():
    subprocess.run(
        [TP / "harness/bin/ttp", "note", "--to", "sulphur",
         "Re your note c810f8902aac4bc8: the VBench of HyperFlow 10 s image jobs with Sol is in (6 seeds, dense beside "
         "Sol) and no score trips. Nothing changes for you: no new commit, 6 s image jobs stay on Sol by default, "
         "10 s image jobs stay dense by default until the user's listen verdict. Sheet: "
         f"{SHEET} [Authored by AI]"],
        check=True,
    )
    sent.write_text(now.isoformat())
subprocess.run(
    [TP / "harness/bin/ttp", "obligation", "progress", "o93",
     "#963: HyperFlow 10 s image VBench in on all 12 clips: no trip, no code change; scores on the sheet, sulphur told"],
    check=False,
)
handoff = {
    "status": "done",
    "summary": "The 3 rows lost when the scoring environment was deleted (Sol seeds 3-5) were rescored through "
    "fasth3-score, so all 12 clips of the cell are in. " + conclusion + " Sulphur was told in one line that nothing "
    "changes for it. No device job, no PR, no commit on the task branch.",
    "outcome": "kept",
    "cells": [CELL, "hf-6s-image"],
    "artifacts": [SHEET, str(TP / "t908/page-notes.html"), str(TP / "t963/apply963.py")],
    "metrics": {f"{k}_{n}": round(v, 4) for k in DIMS for n, v in (("dense", mean[k][0]), ("sol", mean[k][1]))},
    "self_check": "Ticked: both rc files read, vbread908.py run, rows on both pages, rule applied (no trip: no code "
    "change), sulphur told. Tried: apply963.py on copies of the pages with all rows in, a row missing (exit 1), "
    "a tripping score (exit 2) and twice in a row (same pages).",
}
pathlib.Path(os.environ["TTP_RESULT"]).write_text(json.dumps(handoff, indent=1))
