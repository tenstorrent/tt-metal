"""t946: the cell and arms of the Sol 10% kept, pooled term off, look on 10 s text clips, and where each clip is (from
t900's cells900.py).

The cell is the text job at 10 s (243 frames), 1344x768, 10Eros-Max v1.0, 8 forwards. Its arms: dense (the reference),
sol10np (tau 1.97, pooled term off: the setting to land) and sol22 (the preset: tau 1.13, 3 dense steps; speed only
unless its clips are asked for). Seeds 2, 3 and 4 are test_t946_drive.py's clips on ltx-rt 5cb1f0c2f2e with the
H3_SOL_POOLED switch: out/<cell>/<arm>_s<seed>.mp4 with the raw audio in <arm>_s<seed>.audio.npy. Seeds 0 and 1 are
links to #900's clips of the same cell and arms (run946.sh makes them; an older base, each arm beside its own dense).
A stem is the clip's path without ".mp4"; a key is <cell>__<arm>_s<seed>.
T946_POST_ROOT and T946_POST_SHEET move the data root and the sheet folder (tests).
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

R = Path(os.environ.get("T946_POST_ROOT") or "/home/smarton/fasth3/data/t946")
SHEET = Path(os.environ.get("T946_POST_SHEET") or "/home/smarton/fasth3/data/t946/sheet")
OUT = R / "out"
VB = R / "vb"
POST = R / "post"
REF = "dense"
ARMS = ("dense", "sol10np", "sol22")  # dense is the reference
ARM = {
    "dense": "dense",
    "sol22": "Sol 22% kept",
    "sol10": "Sol 10% kept",
    "sol10np": "Sol 10% kept, no pooled term",
}
ARM_LONG = {
    "dense": "dense attention (the reference)",
    "sol22": "the 10Eros-Max preset: tau 1.13, about 20% kept, 3 dense steps",
    "sol10": "the preset with tau 1.97, about 10% kept",
    "sol10np": "tau 1.97 with the pooled term off (H3_SOL_POOLED=0)",
}
FAST = "subject_consistency,background_consistency,imaging_quality"
PARTS = (("fast", FAST), ("ms", "motion_smoothness"))  # no dynamic_degree in this task
DIMS = FAST.split(",") + ["motion_smoothness"]
JOB = {"t2v": "text", "fl2v": "image (first and last frame)"}
MIN_SEEDS = (2, 3, 4)
SCORED = ("dense", "sol10np")  # the arms VBench scores: the landing's arm and its reference
MS_ORDER = (0, 2, 3, 4, 1)  # motion_smoothness by seed: dense seed 0 has its score from #900


def cells():
    out = []
    for task in ("t2v",):
        cid = f"f243_{task}"
        out.append(dict(
            id=cid, frames=243, length="10 s", task=task, job=JOB[task], title=f"10 s, {JOB[task]} job",
            stems={a: (lambda s, a=a, cid=cid: str(OUT / cid / f"{a}_s{s}")) for a in ARMS},
            results=OUT / cid / "results.jsonl",
        ))
    return out


def seeds():
    """MIN_SEEDS and every other seed that has a clip of a listed cell and arm on disk."""
    got = set(MIN_SEEDS)
    for c in cells():
        for p in (OUT / c["id"]).glob("*_s*.mp4"):
            m = re.fullmatch(r"(\w+)_s(\d+)\.mp4", p.name)
            if m and m[1] in ARMS:
                got.add(int(m[2]))
    return tuple(sorted(got))


def key(cell, arm, seed):
    return f"{cell['id']}__{arm}_s{seed}"


def ready(stem, now=None):
    """The clip's mp4 is on disk and at rest for 45 s."""
    p = Path(stem + ".mp4")
    return p.exists() and (now or time.time()) - p.stat().st_mtime > 45


def clips(only_ready=True):
    """(key, cell, arm, seed, stem) of every clip; only_ready: the mp4 is on disk and at rest for 45 s."""
    now = time.time()
    for c in cells():
        for a in ARMS:
            for s in seeds():
                stem = c["stems"][a](s)
                if not only_ready or ready(stem, now):
                    yield key(c, a, s), c, a, s, stem


def stamp(stem):
    """What a cached result of a clip is checked against: the mp4's size and time."""
    st = Path(stem + ".mp4").stat()
    return [st.st_size, int(st.st_mtime)]


def scores():
    """key -> {dim: value} from the VB lines of the logs in VB."""
    got = {}
    for p in sorted(VB.glob("*.log")):
        k = p.name.rsplit(".", 2)[0]
        for line in p.read_text(errors="replace").splitlines():
            if line.startswith("VB "):
                d = json.loads(line[3:])
                d.pop("tag", None)
                got.setdefault(k, {}).update(d)
    return got


def kept():
    """cell id -> arm -> the kept share the driver read back on the arm's untimed clip (its last such row)."""
    got = {}
    for c in cells():
        if not c["results"].exists():
            continue
        for line in c["results"].read_text(errors="replace").splitlines():
            try:
                r = json.loads(line)
            except ValueError:
                continue
            share = (r.get("kept") or {}).get("mean")
            if r.get("arm") in ARMS and share is not None:
                got.setdefault(c["id"], {})[r["arm"]] = float(share)
    return got


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.rename(path)
