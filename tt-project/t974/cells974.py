"""t974: the cells and arms of the one-dense-step look on LightX2V image jobs, and where each clip is (from task
972's cells file).

The worker is the LightX2V fl2v 4-step adapter as sulphur serves h3-fast: 1344x768, 4 forwards, video shift 6.
Plan m (the measurement, ltx-rt c4776d4f357): first-and-last-frame cells f<frames>_fl2v with the arms dense
(H3_SOL_ATTN=0, the reference), def (no switch: Sol attention, 2 dense + 2 sparse steps) and d1
(H3_SOL_DENSE_STEPS=1: 1 dense + 3 sparse steps). Plan l (the landing job, on the head): start-frame cells
f<frames>_i2v with dense and def, where def is the head's default. Clips are test_t974_drive.py's:
out/<plan>/<cell>/<arm>_s<seed>.mp4 with the raw audio in <arm>_s<seed>.audio.npy.
A stem is the clip's path without ".mp4"; a key is <cell>__<arm>_s<seed>.
T974_POST_PLAN picks the plan (m); T974_POST_ROOT and T974_POST_SHEET move the data root and the sheet folder.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

PLAN = os.environ.get("T974_POST_PLAN") or "m"
DATA = Path(os.environ.get("T974_POST_ROOT") or "/home/smarton/fasth3/data/t974")
SHEET = Path(os.environ.get("T974_POST_SHEET") or "/home/smarton/fasth3/private/lightx2v-image-d1")
R = DATA if PLAN == "m" else DATA / f"plan-{PLAN}"
if PLAN != "m":
    SHEET = SHEET / ("start-frame" if PLAN == "l" else f"start-frame-{PLAN}")  # k: the 10 s head
OUT = DATA / "out" / PLAN
VB = R / "vb"
POST = R / "post"
REF = "dense"
ARMS = ("dense", "def", "d1") if PLAN == "m" else ("dense", "def")  # dense is the reference
ARM = {"dense": "dense", "def": "2 dense steps" if PLAN == "m" else "the head's default", "d1": "1 dense step"}
ARM_LONG = {
    "dense": "dense attention on all 4 forwards (H3_SOL_ATTN=0; the reference)",
    "def": "no switch set: Sol attention, 2 dense forwards then 2 sparse (ltx-rt today)"
    if PLAN == "m"
    else "no switch set, on the landing head: Sol attention with the head's dense step count for this job",
    "d1": "H3_SOL_DENSE_STEPS=1: Sol attention, 1 dense forward then 3 sparse",
}
FAST = "subject_consistency,background_consistency,imaging_quality"
PARTS = (("fast", FAST), ("ms", "motion_smoothness"))  # no dynamic_degree in this task
DIMS = FAST.split(",") + ["motion_smoothness"]
JOB = {"fl2v": "first-and-last-frame"} if PLAN == "m" else {"i2v": "start-frame"}
LENGTH = {243: "10 s", 158: "6 s"}
MIN_SEEDS = (0, 1)
SCORED = ARMS  # the arms VBench scores
MS_ORDER = (0, 1)  # motion_smoothness by seed


def cells():
    out = []
    for frames in LENGTH:
        for task in JOB:
            cid = f"f{frames}_{task}"
            out.append(dict(
                id=cid, frames=frames, length=LENGTH[frames], task=task, job=JOB[task],
                title=f"{LENGTH[frames]}, {JOB[task]} job",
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
