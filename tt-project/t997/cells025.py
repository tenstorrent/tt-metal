"""t997: t979's post tools on the clips of the Mystic 0.25 re-run (chain997m, user msg #1613, order o225).

cells025.py <tool> [args] runs tt-project/t979/<tool>.py (frames979, audio979, vblist979, vbsum979, time979) with
cells979 pointed at the re-run's 20 cells: 10Eros-Max Mystic 0.25 (v1tm025.safetensors), 1344x768, at ltx-rt
bc83f80b9d3. mystic-<r2v|t2v|i2v>-<10s|6s>-<4|8> on a ref2va pipeline (seeds 4243-4245), and
t2va-mystic-<last|firstlast>-<10s|6s>-<4|8> on a t2va pipeline (seeds 0-2, the camera-motion fixtures). Arms: dense
(H3_SOL_ATTN=0) and default (no switch set: what the tree does by itself on this file's header hash).
Clips: <data>/out-land-<sha12>/<cell>/<arm>_s<seed>.mp4 (data: /home/smarton/fasth3/data/t979). The tools' files go
under <data>/m025/ (psnr979.json, audio979.json, vb/, post/, bg/), images and clips to the sheet folder's m025/.
T997_M_DATA, T997_M_SHA12 and T997_M_SHEET move them (tests).
cells025.py whole          the ids of the cells whose clips are all on disk and at rest
cells025.py left [first]   score lines left: "<fast> <motion, first seed> <motion, second seed>"; first: only of the
                           cells of the chain's first four units (the 4-step cells and the 6 s keyframe cells at 8)
"""
import os
import runpy
import sys
from pathlib import Path

T979 = Path(__file__).resolve().parents[1] / "t979"
sys.path.insert(0, str(T979))
import cells979 as C  # noqa: E402

DATA = Path(os.environ.get("T997_M_DATA") or "/home/smarton/fasth3/data/t979")
SHA12 = os.environ.get("T997_M_SHA12") or "bc83f80b9d3c"
C.R = DATA / "m025"
C.SHEET = Path(os.environ.get("T997_M_SHEET") or "/home/smarton/fasth3/private/sol-mystic-ref-sheet/m025")
C.OUT, C.VB, C.POST = DATA / f"out-land-{SHA12}", C.R / "vb", C.R / "post"
C.ARMS = C.SCORED = ("dense", "default")
C.ARM = {"dense": "dense", "default": "default"}
C.ARM_LONG = {
    "dense": "dense attention (H3_SOL_ATTN=0, the reference)",
    "default": "no switch set: Sol attention by the 0.25 file's entries in policy.py (3 dense forwards, then sparse, tau 1.13)",
}
REF_SEEDS, KEY_SEEDS = (4243, 4244, 4245), (0, 1, 2)
C.SEEDS = REF_SEEDS + KEY_SEEDS
C.MS_ORDER = (4243, 0, 4244, 1)  # motion_smoothness: two seeds a cell, every cell's first seed before any second one
MS_FIRST = (4243, 0)
C.MIN_SEEDS = (4243, 4244, 0, 1)
C.PROMPT = {4243: "ref2va cases, seed 4243", 4244: "ref2va cases, seed 4244", 4245: "ref2va cases, seed 4245",
            0: "cam1 (pan along a street)", 1: "cam2 (tracking shot past market stalls)", 2: "cam1 (pan along a street)"}
REF_JOB = {"r2v": "reference", "t2v": "text", "i2v": "image"}
KEY_JOB = {"last": "last-frame", "firstlast": "first+last-frame"}
FRAMES = {"10s": 243, "6s": 158}
# In the order the chain's units render them (m10a, m6a, mk10a, mk6, then m10b, m10c, m6b, mk10b).
C.FIRST = (
    "mystic-r2v-10s-4", "mystic-t2v-10s-4", "mystic-i2v-10s-4", "mystic-r2v-6s-4", "mystic-t2v-6s-4", "mystic-i2v-6s-4",
    "t2va-mystic-last-10s-4", "t2va-mystic-firstlast-10s-4", "t2va-mystic-last-6s-4", "t2va-mystic-firstlast-6s-4",
    "t2va-mystic-last-6s-8", "t2va-mystic-firstlast-6s-8",
)
C.IDS = C.FIRST + (
    "mystic-r2v-10s-8", "mystic-t2v-10s-8", "mystic-i2v-10s-8", "mystic-r2v-6s-8", "mystic-t2v-6s-8", "mystic-i2v-6s-8",
    "t2va-mystic-last-10s-8", "t2va-mystic-firstlast-10s-8",
)
# reportk.py: the groups the background rule is applied to (a job kind at a step count, both lengths together).
KINDS = tuple((f"{t}-{n}", f"{job} jobs at {n} steps") for n in (4, 8) for t, job in list(REF_JOB.items()) + list(KEY_JOB.items()))
LOOK = "look025.json"
TITLE = "10Eros-Max Mystic 0.25 (v1tm025): dense beside the default (Sol attention), re-run of the Mystic rows, task 997"
INTRO = (
    "<p><b>Mystic 0.25 fuse, the file serving moved to on 11-28 (user msg #1613).</b> These rows replace the 0.75 rows "
    "(<a href='../index.html'>ref2va</a>, <a href='../keyframes/index.html'>keyframes</a>), which no longer describe what is served.</p>"
    "<div class='small'>FastH3 task 997 · blx04, Blackhole Galaxy 4x8 · ltx-rt bc83f80b9d3 · /home/sulphur/models/v1/v1tm025.safetensors · "
    "1344x768 · reference, text and image jobs on a ref2va pipeline (seeds 4243-4245), last-frame and first+last-frame jobs on a t2va "
    "pipeline (seeds 0-2) · 10 s (243 frames) and 6 s (158) · 4 and 8 steps · the default arm sets no switch: Sol attention by the "
    "file's header hash (3 dense forwards, then sparse, tau 1.13) · off switch H3_SOL_ATTN=0</div>"
)


def cells():
    out = []
    for cid in C.IDS:
        task, length, forwards = cid.split("-")[-3:]
        frames, job = FRAMES[length], REF_JOB.get(task) or KEY_JOB[task]
        pipe = "ref2va" if task in REF_JOB else "t2va"
        out.append(dict(
            id=cid, frames=frames, length=C.LENGTH[frames], task=task, job=job, model="Mystic 0.25", forwards=int(forwards),
            group=f"{task}-{forwards}", seeds=REF_SEEDS if task in REF_JOB else KEY_SEEDS,
            title=f"Mystic 0.25, {job} job, {C.LENGTH[frames]}, {forwards} steps, {pipe} pipeline",
            stems={a: (lambda s, a=a, cid=cid: str(C.OUT / cid / f"{a}_s{s}")) for a in C.ARMS},
            results=C.OUT / cid / "results.jsonl",
        ))
    return out


C.cells = cells
C.seeds = lambda: C.SEEDS


def left(first, only=()):
    """Score lines still without a VB line, of the cells listed (whole or not): fast, motion first seed, motion second seed.

    first: the stage-1 cells only; only: cells whose id ends with one of these (`left -8` is every 8-step cell)."""
    n = [0, 0, 0]
    for c in cells():
        if first and c["id"] not in C.FIRST or only and not c["id"].endswith(tuple(only)):
            continue
        for part, _ in C.PARTS:
            for s in c["seeds"] if part == "fast" else [s for s in C.MS_ORDER if s in c["seeds"]]:
                for a in C.SCORED:
                    log = C.VB / f"{C.key(c, a, s)}.{part}.log"
                    if not (log.exists() and any(line.startswith("VB ") for line in log.read_text(errors="replace").splitlines())):
                        n[0 if part == "fast" else 1 if s in MS_FIRST else 2] += 1
    return n


if __name__ == "__main__":
    if sys.argv[1] == "whole":
        print("\n".join(c["id"] for c in cells() if C.whole(c)))
    elif sys.argv[1] == "left":
        print(*left("first" in sys.argv[2:], [a for a in sys.argv[2:] if a != "first"]))
    else:
        tool = T979 / f"{sys.argv.pop(1)}.py"
        sys.argv[0] = str(tool)
        runpy.run_path(str(tool), run_name="__main__")
