"""Where forward k's rows land with the fix off and on, from the saved rows of blx04 job 342 (task #1202 step 2).

Both arms start forward k from the same state (the authors', overwritten on the device), so d = on - off is what
the fix changed in that one forward. Per clip, forward and modality, in units of the authors' update of the forward:
err off, err on (rule (a)'s numbers, recomputed), |d|, and cos(e_off, d). err_on^2 = err_off^2 + |d|^2 +
2 err_off |d| cos: the fix ends closer only when cos < -|d| / (2 err_off).
Run isolated from another folder: cd /tmp && fasth3-cpu <root>/python_env/bin/python -I split_rows.py [label dir]
"""
import sys
from pathlib import Path

import torch

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/data/t1189/out/lx.e")
REF = {"c4": Path("/home/smarton/fasth3/data/t1124/ref-r3"), "ex4": Path("/home/smarton/fasth3/data/t1124/ref-ex4-lx")}
CLIP = {"c4": "c4-s42", "ex4": "ex4-s44"}
COND = {"c4": 0, "ex4": 112}  # the start-frame rows that lead the authors' video rows (drive_t1189.py)
FORWARDS = 4


def authors(case):  # drive_t1189.py's _authors: entry k is the state after forward k
    saved = [torch.load(REF[case] / f"forward{k:02d}.pt", map_location="cpu", weights_only=True) for k in range(FORWARDS)]
    cond = COND[case]
    video = [f["x"].double().reshape(-1, f["x"].shape[-1])[cond:] for f in saved]
    audio = [f["xa"].double().reshape(-1, f["xa"].shape[-1]) for f in saved]
    last = saved[-1]
    tv, ta = (float(x) for x in last["timestep"].flatten()[:2])
    video.append(video[-1] + (1.0 - tv) * last["v"].double().reshape(-1, video[-1].shape[-1])[cond:])
    audio.append(audio[-1] + (1.0 - ta) * last["va"].double().reshape(-1, audio[-1].shape[-1]))
    return {"video": video, "audio": audio}


print(f"{OUT.name}: clip forward rows  | err off  err on   | |d|      cos(e_off, d) | closer needs cos < | part of d along e_off, across it")
for case in ("c4", "ex4"):
    auth = authors(case)
    for tag, suffix in (("video", "fwd"), ("audio", "afwd")):
        off, on = (torch.load(OUT / f"{OUT.name}-{CLIP[case]}-{arm}.{suffix}.pt", map_location="cpu", weights_only=True) for arm in ("off", "on"))
        for k in range(1, FORWARDS + 1):
            n, width = auth[tag][k].shape
            update = (auth[tag][k] - auth[tag][k - 1]).norm()
            e_off = off[k - 1].reshape(-1, width)[:n].double() - auth[tag][k]
            e_on = on[k - 1].reshape(-1, width)[:n].double() - auth[tag][k]
            d = e_on - e_off
            cos = float((e_off * d).sum() / (e_off.norm() * d.norm()))
            a, b, c = float(e_off.norm() / update), float(e_on.norm() / update), float(d.norm() / update)
            print(f"{case:4} {k} {tag:5} | {a:.5f}  {b:.5f} | {c:.5f}  {cos:+.4f}        | {-c / (2 * a):+.4f}            | {c * cos:+.5f}, {c * (1 - cos * cos) ** 0.5:.5f}")
