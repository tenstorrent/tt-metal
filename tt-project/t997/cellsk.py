"""t997: t979's post tools on the clips of the t2va keyframe check (chain997k, run 3584).

cellsk.py <tool> [args] runs tt-project/t979/<tool>.py (frames979, audio979, vblist979, vbsum979, time979) with
cells979 pointed at the check's cells: t2va-mystic-<last|firstlast>-<10s|6s>-4, 10Eros-Max Mystic (v1tm) on a t2va
pipeline, 4 steps, 1344x768. Arms: dense (H3_SOL_ATTN=0) and default (H3_SOL_ATTN unset: what the tree does by
itself, Sol by the 10eros-max preset). Seeds 0-2 are the camera-motion fixtures (fixtures-cam/cases.json).
Clips: <data>/out-land-<sha12>/<cell>/<arm>_s<seed>.mp4 (data: /home/smarton/fasth3/data/t979). The tools' files go
under <data>/k/ (psnr979.json, audio979.json, vb/, post/, bg/), images and clips to the sheet folder's keyframes/.
T997_K_DATA, T997_K_SHA12 and T997_K_SHEET move them (tests).
"""
import os
import runpy
import sys
from pathlib import Path

T979 = Path(__file__).resolve().parents[1] / "t979"
sys.path.insert(0, str(T979))
import cells979 as C  # noqa: E402

DATA = Path(os.environ.get("T997_K_DATA") or "/home/smarton/fasth3/data/t979")
SHA12 = os.environ.get("T997_K_SHA12") or "2a13c065d651"
C.R = DATA / "k"
C.SHEET = Path(os.environ.get("T997_K_SHEET") or "/home/smarton/fasth3/private/sol-mystic-ref-sheet/keyframes")
C.OUT, C.VB, C.POST = DATA / f"out-land-{SHA12}", C.R / "vb", C.R / "post"
C.ARMS = C.SCORED = ("dense", "default")
C.ARM = {"dense": "dense", "default": "default"}
C.ARM_LONG = {
    "dense": "dense attention (H3_SOL_ATTN=0, the reference)",
    "default": "no switch set: Sol attention by the 10eros-max preset (3 dense forwards, then sparse, tau 1.13)",
}
C.SEEDS, C.MS_ORDER = (0, 1, 2), (0, 1)
C.MIN_SEEDS = C.SEEDS[:2]
C.PROMPT = {0: "cam1 (pan along a street)", 1: "cam2 (tracking shot past market stalls)", 2: "cam1 (pan along a street)"}
C.IDS = tuple(f"t2va-mystic-{kind}-{length}-4" for length in ("10s", "6s") for kind in ("last", "firstlast"))
C.FIRST = C.IDS
JOB = {"last": "last-frame", "firstlast": "first+last-frame"}
FRAMES = {"10s": 243, "6s": 158}


def cells():
    out = []
    for cid in C.IDS:
        kind, length, forwards = cid.split("-")[2:]
        frames = FRAMES[length]
        out.append(dict(
            id=cid, frames=frames, length=C.LENGTH[frames], task=kind, job=JOB[kind], model="Mystic", forwards=int(forwards),
            seeds=C.SEEDS, title=f"Mystic, {JOB[kind]} job, {C.LENGTH[frames]}, {forwards} steps, t2va pipeline",
            stems={a: (lambda s, a=a, cid=cid: str(C.OUT / cid / f"{a}_s{s}")) for a in C.ARMS},
            results=C.OUT / cid / "results.jsonl",
        ))
    return out


C.cells = cells
C.seeds = lambda: C.SEEDS

if __name__ == "__main__":
    tool = T979 / f"{sys.argv.pop(1)}.py"
    sys.argv[0] = str(tool)
    runpy.run_path(str(tool), run_name="__main__")
