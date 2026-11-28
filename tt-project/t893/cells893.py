"""t893: the cells of the 4 against 8 forwards verdict and where each clip is.

A cell is one clip length, one job (text or image) and one attention setting; its two arms are the 8-forward clip
(the reference) and the 4-forward clip of seeds 0-4. Clips made by this task are under out/<cell>/; the 6 s text
dense cell is #807's clips (same model file and settings), the 10 s text dense cell is #875's when they are there.
A stem is the clip's path without ".mp4"; its raw audio is <stem>.audio.npy or <stem>.npy.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

R = Path("/home/smarton/fasth3/data/t893")
OUT = R / "out"
VB = R / "vb"
SHEET = Path("/home/smarton/fasth3/private/steps4-sheet")
T807 = Path("/home/smarton/fasth3/data/t807")
T875 = Path("/home/smarton/fasth3/data/t875/out")
SEEDS = (0, 1, 2, 3, 4)
ARMS = (8, 4)  # forwards; 8 is the reference
FAST = "subject_consistency,background_consistency,imaging_quality"
PARTS = (("fast", FAST), ("ms", "motion_smoothness"), ("dd", "dynamic_degree"))
DIMS = FAST.split(",") + ["motion_smoothness", "dynamic_degree"]
LENGTH = {158: "6 s", 243: "10 s"}
JOB = {"t2v": "text", "fl2v": "image (first and last frame)"}


def _mine(cell, sol):
    tail = "_sol" if sol else ""
    return {f: (lambda s, f=f: str(OUT / cell / f"f{f}_k0{tail}_s{s}")) for f in ARMS}, {f: OUT / cell / "results.jsonl" for f in ARMS}


def cells():
    out = []
    for frames in (243, 158):  # the 10 s cells first, and Sol (the gap table's row) before dense: message id 1281
        for task in ("t2v", "fl2v"):
            for sol in (True, False):
                cid = f"f{frames}_{task}_{'sol' if sol else 'dense'}"
                stems, results = _mine(cid, sol)
                source = "this task"
                if cid == "f158_t2v_dense":
                    stems = {f: (lambda s, f=f: str(T807 / f"out/v1/eros{f}_f158/dense/t2v_s{s}")) for f in ARMS}
                    results = {f: T807 / f"out/v1/eros{f}_f158/dense/results.jsonl" for f in ARMS}
                    source = "task 807's clips"
                elif cid == "f243_t2v_dense" and not Path(stems[8](0) + ".mp4").exists():
                    theirs = {f: (lambda s, f=f: str(T875 / f"eros243f{f}/f{f}_k0_s{s}")) for f in ARMS}
                    if all(Path(theirs[f](s) + ".mp4").exists() for f in ARMS for s in SEEDS):
                        stems, source = theirs, "task 875's clips"
                        results = {f: T875 / f"eros243f{f}/results.jsonl" for f in ARMS}
                out.append(dict(
                    id=cid, frames=frames, length=LENGTH[frames], task=task, job=JOB[task], sol=sol,
                    attention="Sol" if sol else "dense", source=source, stems=stems, results=results,
                    title=f"{LENGTH[frames]}, {JOB[task]} job, {'Sol' if sol else 'dense'} attention",
                ))
    return out


def key(cell, forwards, seed):
    return f"{cell['id']}__f{forwards}_s{seed}"


def clips(only_ready=True):
    """(key, cell, forwards, seed, stem) of every clip; only_ready: the mp4 is on disk and at rest for 45 s."""
    now = time.time()
    for c in cells():
        for f in ARMS:
            for s in SEEDS:
                stem = c["stems"][f](s)
                p = Path(stem + ".mp4")
                if not only_ready or (p.exists() and now - p.stat().st_mtime > 45):
                    yield key(c, f, s), c, f, s, stem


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
