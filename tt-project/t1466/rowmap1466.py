#!/usr/bin/env python
"""rowmap1466.py: CPU test of task #1466's row mapping, before the device job (run as T1466_ROWMAP=1 run1466.sh ...,
which sets the job's own Python path, through harness/bin/fasth3-cpu).

It proves, on files that exist already (task 1342's reference run and its switches-off twin of job 005):
 1. cmp1466.py's mapping of device rows to C, F, H, W reproduces task 1462's stage rows of the twin's saved pass-1
    rows and upscaled rows against the authors' latents (head window and whole frame, by latent frame);
 2. the driver's own _ref_rows (the text of drive_t1466.py, run here) is the tree's patchify, and unrows undoes it
    exactly, for both passes; the head windows are the rows and columns Addendum 12 names;
 3. the driver's sound mapping is the tree's channel-major layout (unpack_audio_tokens undoes it);
 4. the sound identities the fed mode rests on: the authors' sound x0 is 4 x the clean sound, pass 2's sound starts
    from that clean sound, our sound sigma is sigma_v / (4 - 3 sigma_v), and the authors' x-in of the next forward,
    scaled to our sound sigma, is our scheduler's own step of their clean sound with their step noise;
 5. the same for the picture: their x-in of the next forward is the LCM step of their x0 with their step noise.
Exit 0 only when every line holds.
"""
import ast
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cmp1466 as c  # noqa: E402

from models.tt_dit.pipelines.minimax_h3 import packing  # noqa: E402
from models.tt_dit.pipelines.minimax_h3 import pipeline_minimax_h3 as pm  # noqa: E402

REF = c.REF
TWIN = Path("/home/smarton/fasth3/data/t1342/out/full")
PATCH = (1, 2, 2)
bad = []


def check(ok, text):
    print(("ok   " if ok else "FAIL ") + text)
    if not ok:
        bad.append(text)


def driver_function(name):
    """The function as drive_t1466.py has it (its source text, run with the tree's pm)."""
    src = (HERE / "drive_t1466.py").read_text()
    node = next(n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.FunctionDef) and n.name == name)
    space = {"torch": torch, "np": np, "pm": pm}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "drive_t1466.py", "exec"), space)
    return space[name]


ref_rows = driver_function("_ref_rows")

# 1. the twin's saved stage rows against the authors' latents: task 1462's rows (stagecmp1462.txt)
want = {"p1": ("p1-x0-7-video.npy", [0.9996, 0.9469, 0.9880, 0.9871, 0.9889, 0.9891, 0.9937], [0.9996, 0.9972, 0.9989, 0.9976, 0.9981, 0.9981, 0.9970]),
        "up": ("p2-up-video.npy", [0.9989, 0.9262, 0.9840, 0.9840, 0.9850, 0.9870, 0.9906], None)}
for ext, (name, head_want, whole_want) in want.items():
    ref = c.load(name)
    h, w = c.by_frame(c.clip(np.load(TWIN / f"full-card.{ext}.npy"), ref), ref[0])
    check(np.allclose(h, head_want, atol=1.5e-4), f"twin {ext} rows against {name}, head window: {c.fmt(h)} (task 1462: {c.fmt(head_want)})")
    if whole_want:
        check(np.allclose(w, whole_want, atol=1.5e-4), f"twin {ext} rows against {name}, whole frame: {c.fmt(w)} (task 1462: {c.fmt(whole_want)})")

# 2. the driver's mapping of the authors' files is the tree's patchify; unrows undoes it; the head windows
for name, shape in (("p1-x-in-3-video.npy", (3136, 96)), ("p2-x-in-1-video.npy", (7056, 96)), ("p1-x0-7-video.npy", (3136, 96))):
    x = np.load(REF / name)
    rows = ref_rows(REF / name, "video", PATCH)
    same = torch.equal(rows, pm.patchify_video_latents(torch.from_numpy(x).float(), PATCH)) and pm.patchify_video_latents is packing.patchify_video_latents
    back = c.clip(rows.numpy(), x)
    check(tuple(rows.shape) == shape and same and np.array_equal(back, x[0].astype(np.float64)), f"{name}: driver rows {tuple(rows.shape)} are the tree's patchify and unrows gives the file back exactly")
for W, (r0, r1, c0, c1) in ((56, (13, 23, 10, 20)), (84, (20, 34, 15, 29))):
    ys, xs = c.head(W)
    check((ys.start, ys.stop, xs.start, xs.stop) == (r0, r1, c0, c1),
          f"head window at latent width {W}: slice bounds rows {ys.start}-{ys.stop} cols {xs.start}-{xs.stop} as Addendum 12 and stagecmp1462.py name them (the last excluded: rows {ys.start}..{ys.stop - 1}, cols {xs.start}..{xs.stop - 1})")

# 3. the sound mapping
x = np.load(REF / "p1-x-in-2-audio.npy")
rows = ref_rows(REF / "p1-x-in-2-audio.npy", "audio", PATCH)
back = packing.unpack_audio_tokens(rows, x.shape[3])  # (2, C, T)
check(tuple(rows.shape) == (74, 32) and torch.equal(back, torch.from_numpy(x).float()[0].permute(1, 0, 2)) and np.array_equal(c.audio_rows(x), rows.numpy()),
      f"sound: driver rows {tuple(rows.shape)} are channel-major, the tree's unpack_audio_tokens gives the file back, cmp1466's mapping is the same")

# 4. the sound identities
rec = json.loads((TWIN / "full-card.json").read_text())
sv = {1: c.load("p1-sigmas.npy"), 2: c.load("p2-sigmas.npy")}
sa = {1: np.array(rec["audio_sigmas6"]), 2: np.array(rec["refine_sigmas6"][1])}
check(np.allclose(rec["refine_sigmas6"][0], sv[2], atol=2e-6), f"our refine picture sigmas {rec['refine_sigmas6'][0]} are the authors'")
for p in (1, 2):
    check(np.allclose(sa[p], sv[p] / (4 - 3 * sv[p]), atol=2e-6), f"pass {p}: our sound sigmas {[round(float(v), 6) for v in sa[p]]} are sigma_v / (4 - 3 sigma_v)")
d = np.abs(c.load("p1-latent-audio.npy") - c.load("p1-x0-7-audio.npy") / 4).max()
check(d < 1e-5, f"the authors' sound x0 of pass 1's last forward is 4 x their clean sound (largest difference {d:.2e})")
d = np.abs(c.load("p2-x-in-0-audio.npy") - ((1 - sv[2][0]) * c.load("p1-x0-7-audio.npy") + sv[2][0] * c.load("p2-noise-audio.npy"))).max()
check(d < 1e-4, f"pass 2's sound starts from that clean sound with their noise (largest difference {d:.2e})")
worst = 0.0
for p, n in ((1, 7), (2, 2)):
    for i in range(n):
        clean = c.audio_rows(c.load(f"p{p}-x0-{i}-audio.npy")) / 4
        ours = (1 - sa[p][i + 1]) * clean + sa[p][i + 1] * c.audio_rows(c.load(f"p{p}-stepnoise{i}-audio.npy"))  # our scheduler's step
        fed = c.audio_rows(c.load(f"p{p}-x-in-{i + 1}-audio.npy")) * (sa[p][i + 1] / sv[p][i + 1])  # what the fed mode hands on
        worst = max(worst, float(np.abs(ours - fed).max()))
check(worst < 2e-4, f"sound: the authors' next x-in, scaled to our sound sigma, is our step of their clean sound with their step noise (largest difference {worst:.2e} over 9 steps)")

# 5. the picture step
worst = 0.0
for p, n in ((1, 7), (2, 2)):
    for i in range(n):
        step = (1 - sv[p][i + 1]) * c.load(f"p{p}-x0-{i}-video.npy") + sv[p][i + 1] * c.load(f"p{p}-stepnoise{i}-video.npy")
        worst = max(worst, float(np.abs(step - c.load(f"p{p}-x-in-{i + 1}-video.npy")).max()))
check(worst < 2e-4, f"picture: the authors' next x-in is the LCM step of their x0 with their step noise (largest difference {worst:.2e} over 9 steps)")
d = np.abs(c.load("p2-x-in-0-video.npy") - ((1 - sv[2][0]) * c.load("p2-up-video.npy") + sv[2][0] * c.load("p2-noise-video.npy"))).max()
check(d < 2e-4, f"pass 2's picture starts from their upscaled latent with their noise (largest difference {d:.2e})")

# for the record, not a condition: the keyframe rows are ours in both requests
ref = c.load("p2-keyframe0-latent.npy")
h, w = c.by_frame(c.clip(np.load(TWIN / "full-card.kf.npy"), ref), ref[0])
print(f"note the twin's full-size keyframe rows against the authors' keyframe latent: head {c.fmt(h)}, whole {c.fmt(w)} (ours in both requests, never fed)")

print(f"rowmap1466: {'every line holds' if not bad else str(len(bad)) + ' lines FAIL'}")
sys.exit(1 if bad else 0)
