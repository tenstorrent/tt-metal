"""t979: the cells and arms of the Sol look on 10Eros-Max Mystic and Turbo on a ref2va pipeline, and where each
clip is (from t972's cells972.py).

One ref2va pipeline per model file (Mystic v1tm, Turbo v1t), 1344x768, as sulphur's F3 worker runs it. A cell is
<model>-<job kind>-<length>-<forwards>: r2v a reference job (sulphur's sheet picture), t2v a text job, i2v an image
job (first frame). Arms: dense (H3_SOL_ATTN=0, the reference) and sol (H3_SOL_ATTN=1: the 10Eros-Max preset, tau
1.13, 3 dense steps). Clips are drive_t979.py's on ltx-rt c4776d4f357: out/<cell>/<arm>_s<seed>.mp4 with the raw
audio in <arm>_s<seed>.audio.npy.
A stem is the clip's path without ".mp4"; a key is <cell>__<arm>_s<seed>.
T979_POST_ROOT and T979_POST_SHEET move the data root and the sheet folder (tests).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

R = Path(os.environ.get("T979_POST_ROOT") or "/home/smarton/fasth3/data/t979")
SHEET = Path(os.environ.get("T979_POST_SHEET") or "/home/smarton/fasth3/private/sol-mystic-ref-sheet")
OUT = R / "out"
VB = R / "vb"
POST = R / "post"
REF = "dense"
ARMS = ("dense", "sol")  # dense is the reference
ARM = {"dense": "dense", "sol": "Sol"}
ARM_LONG = {
    "dense": "dense attention (the reference; what a ref2va worker runs with no switch today)",
    "sol": "Sol attention, the 10Eros-Max preset: the first 3 forwards dense, then sparse (tau 1.13)",
}
FAST = "subject_consistency,background_consistency,imaging_quality"
PARTS = (("fast", FAST), ("ms", "motion_smoothness"))  # no dynamic_degree in this task
DIMS = FAST.split(",") + ["motion_smoothness"]
MODEL = {"mystic": "Mystic", "turbo": "Turbo"}
JOB = {"r2v": "reference", "t2v": "text", "i2v": "image"}
LENGTH = {107: "4 s", 158: "6 s", 243: "10 s"}
SEEDS = (4243, 4244, 4245)
PROMPT = {4243: "ex2", 4244: "ex3", 4245: "ex6"}  # sulphur's bench fixture of each seed
MIN_SEEDS = SEEDS[:2]
SCORED = ARMS  # the arms VBench scores
MS_ORDER = SEEDS[:2]  # motion_smoothness: these seeds only
# In landing order: the 4-step Mystic reference cells first.
IDS = (
    "mystic-r2v-10s-4", "mystic-r2v-6s-4", "mystic-r2v-4s-4", "mystic-t2v-10s-4", "mystic-i2v-10s-4",
    "mystic-r2v-10s-8", "mystic-r2v-6s-8", "mystic-t2v-10s-8", "mystic-i2v-10s-8",
    "turbo-r2v-10s-4", "turbo-r2v-6s-4",
)
FIRST = IDS[:3]  # the cells an early verdict is for


def cells():
    out = []
    for cid in IDS:
        model, task, length, forwards = cid.split("-")
        frames = {v.replace(" ", ""): k for k, v in LENGTH.items()}[length]
        out.append(dict(
            id=cid, frames=frames, length=LENGTH[frames], task=task, job=JOB[task], model=MODEL[model],
            forwards=int(forwards), seeds=SEEDS[:2] if cid == "mystic-r2v-4s-4" else SEEDS,
            title=f"{MODEL[model]}, {JOB[task]} job, {LENGTH[frames]}, {forwards} steps",
            stems={a: (lambda s, a=a, cid=cid: str(OUT / cid / f"{a}_s{s}")) for a in ARMS},
            results=OUT / cid / "results.jsonl",
        ))
    return out


def seeds():
    return SEEDS


def key(cell, arm, seed):
    return f"{cell['id']}__{arm}_s{seed}"


def ready(stem, now=None):
    """The clip's mp4 is on disk and at rest for 45 s."""
    p = Path(stem + ".mp4")
    return p.exists() and (now or time.time()) - p.stat().st_mtime > 45


def whole(cell, now=None):
    """Every clip of the cell (both arms, its seeds) is on disk and at rest."""
    return all(ready(cell["stems"][a](s), now) for a in ARMS for s in cell["seeds"])


def clips(only_ready=True):
    """(key, cell, arm, seed, stem) of every clip; only_ready: the mp4 is on disk and at rest for 45 s."""
    now = time.time()
    for c in cells():
        for a in ARMS:
            for s in c["seeds"]:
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


def records():
    """Every results.jsonl row of every cell, in the order the jobs wrote them (by utc)."""
    rows = []
    for c in cells():
        if c["results"].exists():
            for line in c["results"].read_text(errors="replace").splitlines():
                try:
                    rows.append(json.loads(line))
                except ValueError:
                    pass
    return sorted(rows, key=lambda r: r.get("utc", ""))


def kept():
    return {}  # this driver reads back no kept share


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.rename(path)
