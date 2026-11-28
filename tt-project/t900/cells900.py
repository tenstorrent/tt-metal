"""t900: the cells and arms of the Sol 22% / 10% kept look on 10 s clips, and where each clip is (from t893's cells893.py).

A cell is one job (text, or image with a first and a last frame) at 10 s (243 frames), 1344x768, 10Eros-Max v1.0,
8 forwards. Its arms: dense (the reference), sol22 (Sol preset 10eros-max: tau 1.13, 3 dense steps), sol10 (tau 1.97)
and sol10np (tau 1.97, pooled term off). Clips are test_t900_drive.py's: out/<cell>/<arm>_s<seed>.mp4 with the raw
audio in <arm>_s<seed>.audio.npy. A stem is the clip's path without ".mp4"; a key is <cell>__<arm>_s<seed>.
The cell f243_t2v_c1 (a kernel change) is not part of the look and is not listed here.
Seeds are (0, 1) and whatever else is on disk. T900_POST_ROOT and T900_POST_SHEET move the data root and the sheet
folder (tests).
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

R = Path(os.environ.get("T900_POST_ROOT") or "/home/smarton/fasth3/data/t900")
SHEET = Path(os.environ.get("T900_POST_SHEET") or "/home/smarton/fasth3/private/sol10-sheet")
OUT = R / "out"
VB = R / "vb"
POST = R / "post"
REF = "dense"
ARMS = ("dense", "sol22", "sol10", "sol10np")  # dense is the reference
ARM = {
    "dense": "dense",
    "sol22": "Sol 22% kept",
    "sol10": "Sol 10% kept",
    "sol10np": "Sol 10% kept, no pooled term",
}
ARM_LONG = {
    "dense": "dense attention (the reference)",
    "sol22": "Sol preset 10eros-max: tau 1.13, about 21.8% kept, 3 dense steps",
    "sol10": "the preset with tau 1.97, about 10% kept",
    "sol10np": "tau 1.97 with the pooled term off (H3_SOL_POOLED=0)",
}
FAST = "subject_consistency,background_consistency,imaging_quality"
PARTS = (("fast", FAST), ("ms", "motion_smoothness"))  # no dynamic_degree in this task
DIMS = FAST.split(",") + ["motion_smoothness"]
JOB = {"t2v": "text", "fl2v": "image (first and last frame)"}
MIN_SEEDS = (0, 1)


def cells():
    out = []
    for task in ("t2v", "fl2v"):  # the text job first
        cid = f"f243_{task}"
        out.append(dict(
            id=cid, frames=243, length="10 s", task=task, job=JOB[task], title=f"10 s, {JOB[task]} job",
            stems={a: (lambda s, a=a, cid=cid: str(OUT / cid / f"{a}_s{s}")) for a in ARMS},
            results=OUT / cid / "results.jsonl",
        ))
    return out


def seeds():
    """(0, 1) and every other seed that has a clip of a listed cell and arm on disk."""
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
