"""t972: the cells and arms of the Sol look on sulphur's h3-fast-r2v worker, and where each clip is (from t946's
cells946.py).

The worker is the LightX2V ref2v 4-step adapter on the ref2va pipeline, 1344x768, 4 forwards, video shift 12, audio
shift 3. It serves two kinds of request: a reference job (one reference picture) and sulphur's plain text job (no
picture), so each length has two cells: f<frames>_ref and f<frames>_t2v. Arms: dense (H3_SOL_ATTN=0, the reference)
and sol (H3_SOL_ATTN=1: tau 1.0, 2 dense steps, 2 dense blocks, sinks on). Clips are test_t972_drive.py's on ltx-rt
f978620f6b3: out/<cell>/<arm>_s<seed>.mp4 with the raw audio in <arm>_s<seed>.audio.npy.
A stem is the clip's path without ".mp4"; a key is <cell>__<arm>_s<seed>.
T972_POST_ROOT and T972_POST_SHEET move the data root and the sheet folder (tests).
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path

R = Path(os.environ.get("T972_POST_ROOT") or "/home/smarton/fasth3/data/t972")
SHEET = Path(os.environ.get("T972_POST_SHEET") or "/home/smarton/fasth3/private/sol-lightx2v-r2v-sheet")
OUT = R / "out"
VB = R / "vb"
POST = R / "post"
REF = "dense"
ARMS = ("dense", "sol")  # dense is the reference
ARM = {"dense": "dense", "sol": "Sol"}
ARM_LONG = {
    "dense": "dense attention (the reference; what sulphur serves today)",
    "sol": "Sol attention: 2 of the 4 forwards dense, then sparse (tau 1.0, 2 dense blocks, sinks on)",
}
FAST = "subject_consistency,background_consistency,imaging_quality"
PARTS = (("fast", FAST), ("ms", "motion_smoothness"))  # no dynamic_degree in this task
DIMS = FAST.split(",") + ["motion_smoothness"]
JOB = {"ref": "reference (one picture)", "t2v": "text"}
LENGTH = {158: "6 s", 243: "10 s"}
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
