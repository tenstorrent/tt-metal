# SPDX-License-Identifier: Apache-2.0
"""Task 1517, job 2: the device's step-invariant inputs of the seed-42 request beside the reference's.

  src1517.py <dump folder with f00-p.npy, f00-cv.npy, sources.json> <reference folder with forward00.pt> <text-state.pt>

p   the prompt rows the device transformer gets (prompt_1BLP) against the reference's prompt_embeds
cv  the start-picture rows the device transformer gets (condition_video_1BKC) against rows 0..1007 of the reference's x
A row count or width that differs is printed, and the compare is made on the rows both have when the widths agree.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch


def row(name, a, b):
    n = min(len(a), len(b))
    a, b = a[:n].astype(np.float64), b[:n].astype(np.float64)
    d = a - b
    cos = float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
    rel = float(np.linalg.norm(d) / (np.linalg.norm(b) + 1e-30))
    per = np.linalg.norm(d, axis=1) / (np.linalg.norm(b, axis=1) + 1e-30)
    scale = float((a * b).sum() / ((b * b).sum() + 1e-30))
    out = dict(kind=name, rows=n, cosine=round(cos, 6), rel=round(rel, 5), scale=round(scale, 5),
               row_rel_median=round(float(np.median(per)), 5), row_rel_max=round(float(per.max()), 5),
               row_rel_max_at=int(per.argmax()), rms_dev=round(float(np.sqrt((a * a).mean())), 5),
               rms_ref=round(float(np.sqrt((b * b).mean())), 5))
    print(json.dumps(out))


def main():
    d, ref, text = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    if (d / "sources.json").exists():
        print("sources.json:", " ".join((d / "sources.json").read_text().split())[:600])
    st = torch.load(text, map_location="cpu", weights_only=False)
    pe = st["values"]["prompt_embeds"][0].float().numpy()
    tags = st["values"]["text_token_tags"].numpy()
    print(f"reference prompt_embeds {pe.shape}, tags: {int((tags == 0).sum())} zeros, {int((tags != 0).sum())} others")
    if (d / "f00-p.npy").exists():
        p = np.load(d / "f00-p.npy")
        print(f"device prompt rows {p.shape}; rows that are all zero: {int((np.abs(p).max(axis=1) == 0).sum())}")
        if p.shape[1] == pe.shape[1]:
            row("p", p, pe)
        else:
            print(f"p: widths differ ({p.shape[1]} against {pe.shape[1]}): the device rows are taken at another stage; no compare")
    else:
        print("no f00-p.npy")
    x = torch.load(ref / "forward00.pt", map_location="cpu", weights_only=False)["x"][0].float().numpy()
    if (d / "f00-cv.npy").exists():
        cv = np.load(d / "f00-cv.npy")
        print(f"device start-picture rows {cv.shape}; reference x {x.shape}, its first 1008 rows are the start picture's")
        if cv.shape[1] == x.shape[1]:
            row("cv", cv, x[:1008])
        else:
            print(f"cv: widths differ ({cv.shape[1]} against {x.shape[1]}); no compare")
    else:
        print("no f00-cv.npy")


main()
