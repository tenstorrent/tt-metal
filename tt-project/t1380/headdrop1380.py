#!/usr/bin/env python3
"""Task #1380: the head-drop row (RULE-TEXTONLY.txt lines H1, H2) of one or more clips, and the late-motion row.

  headdrop1380.py rows <out.json> <name>=<export.mp4>[,<lossless .yuv file | folder of PNG frames | ->] ...
  headdrop1380.py motion <out.json> <name>=<export.mp4> ...

rows: the head window of the clip's own frame 0 (x 240, y 328, w 224, h 208 on 1344x768) is searched in frames
1..16 in whole pixels, each way within 24 px (and 48 px beside it), by the smallest mean squared luma difference,
ties to the smaller move; dy > 0 is down. D = largest dy over frames 1..8, D16 over frames 1..16, 0 when the head
is never lower. Read on the export (decoded with accurate_rnd+full_chroma_int) and on the lossless frames.
search() and reading() are copies of tt-project/t1324/measure1324.py (sha256 4cc1a7adf39a...), d16 as
tt-project/t1369/measure1369.py reads it; neither is imported (measure1369 creates folders at import).
motion: correlation of the grey frame (224x128) with the clip's own frame 0 at frames 120 and 239
(tt-project/t1356/motion_late.py, as rows1369.motion reads it).
Run with python -I through harness/bin/fasth3-cpu. Reads clips, writes only <out.json>.
"""
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

W, H, KEEP = 1344, 768, 17
HEAD = (240, 328, 224, 208)  # x, y, w, h
ACC = "accurate_rnd+full_chroma_int"
MFR = (120, 239)


def search(a0, yt):
    """measure1260.shift at 24 px and at 48 px each way from one pass over the 48 px window."""
    x0, y0, w, h = HEAD
    best = {24: None, 48: None}
    for dy in range(-48, 49):
        for dx in range(-48, 49):
            m = float(np.mean((yt[y0 + dy : y0 + dy + h, x0 + dx : x0 + dx + w] - a0) ** 2))
            key = (m, dx * dx + dy * dy)
            for r in (24, 48):
                if abs(dx) <= r and abs(dy) <= r and (best[r] is None or key < best[r][0]):
                    best[r] = (key, dx, dy)
    return {r: (best[r][1], best[r][2]) for r in best}


def reading(frames):
    """frames: luma planes at 1344x768, frames 0..n-1 (n >= 9; 13 or more for the pulse)."""
    x0, y0, w, h = HEAD
    n = len(frames)
    a0 = frames[0][y0 : y0 + h, x0 : x0 + w]
    sh = {24: {0: (0, 0)}, 48: {0: (0, 0)}}
    for t in range(1, n):
        got = search(a0, frames[t])
        for r in got:
            sh[r][t] = got[r]
    out = {}
    for r, s in sh.items():
        mv = {t: math.hypot(*s[t]) for t in s}
        d = {"shift": {str(t): list(s[t]) for t in s},
             "D": max(0, max(s[t][1] for t in range(1, 9))),
             "sink": max(0, max(s[t][1] for t in range(1, 7))),
             "T": round(max(mv[t] for t in range(1, 9)), 3),
             "edge": any(abs(v) == r for t in range(1, 9) for v in s[t])}  # fmt: skip
        if n >= 13:
            d["pulse"] = round(max(mv[t] for t in range(1, 7)) - min(mv[t] for t in range(7, 13)), 3)
        if n >= 17:
            d["D16"] = max(0, max(s[t][1] for t in range(1, 17)))
            d["at16"] = max(range(1, 17), key=lambda t: s[t][1])
        out[f"r{r}"] = d
    return out


def fit(planes_):
    return [f if f.shape == (H, W) else np.asarray(Image.fromarray(f, "F").resize((W, H), Image.BICUBIC), np.float32)
            for f in planes_]  # fmt: skip


def size_of(mp4):
    p = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                        "stream=width,height,nb_read_packets", "-of", "json", mp4], capture_output=True, text=True, check=True)  # fmt: skip
    s = json.loads(p.stdout)["streams"][0]
    return int(s["width"]), int(s["height"]), int(s["nb_read_packets"])


def export_planes(mp4):
    w, h, n = size_of(mp4)
    keep = min(KEEP, n)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", mp4, "-map", "0:v:0", "-frames:v", str(keep),
                          "-vf", f"scale=flags={ACC}", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                         capture_output=True, check=True).stdout  # fmt: skip
    a = np.frombuffer(raw, np.uint8).reshape(-1, h * 3 // 2, w)[:keep, :h].astype(np.float32)
    assert len(a) == keep, (mp4, len(a), keep)
    return fit(list(a)), (w, h, n)


def lossless_planes(src):
    p = Path(src)
    if p.is_dir():  # PNG frames (the card's CPU clip): luma as ffmpeg's bt601 tv-range yuv420p makes it from RGB
        files = sorted(p.glob("*.png"))[:KEEP]
        out = []
        for f in files:
            raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(f), "-vf",
                                  f"scale=flags={ACC}:out_color_matrix=bt601:out_range=tv", "-f", "rawvideo",
                                  "-pix_fmt", "yuv420p", "-"], capture_output=True, check=True).stdout  # fmt: skip
            im = Image.open(f)
            w, h = im.size
            out.append(np.frombuffer(raw, np.uint8).reshape(h * 3 // 2, w)[:h].astype(np.float32))
        return fit(out)
    fsz = W * H * 3 // 2
    n = min(KEEP, os.path.getsize(src) // fsz)
    with open(src, "rb") as f:
        raw = f.read(n * fsz)
    a = np.frombuffer(raw, np.uint8).reshape(-1, H * 3 // 2, W)[:, :H].astype(np.float32)
    return list(a)


def row(name, mp4, src):
    ex, (w, h, n) = export_planes(mp4)
    d = {"name": name, "export_file": mp4, "size": [w, h], "frames": n, "read_frames": len(ex)}
    if len(ex) < 9:
        d["cannot"] = f"{len(ex)} frames: the measure needs frames 0..8"
        return d
    d["export"] = reading(ex)
    if src and src != "-" and os.path.exists(src):
        ll = lossless_planes(src)
        if len(ll) >= 9:
            d["lossless_file"] = src
            d["lossless"] = reading(ll)
    e = d["export"]["r24"]
    d["D"], d["D16"], d["sink"] = e["D"], e.get("D16"), e["sink"]
    d["ducks"] = bool(e["D"] >= 3)
    if "lossless" in d:
        d["D_lossless"] = d["lossless"]["r24"]["D"]
        d["undecided"] = bool((d["D_lossless"] >= 3) != d["ducks"])
    d["after8"] = bool(e["D"] < 3 and (e.get("D16") or 0) >= 3)
    d["edge"] = e["edge"]
    if e["edge"]:
        d["D48"] = d["export"]["r48"]["D"]
    return d


def motion(mp4):
    import cv2

    cap, g, n = cv2.VideoCapture(mp4), {}, 0
    while n <= max(MFR):
        ok, img = cap.read()
        if not ok:
            break
        if n in (0,) + MFR:
            g[n] = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (224, 128), interpolation=cv2.INTER_AREA).astype(np.float64)
        n += 1
    cap.release()
    return {str(f): round(float(np.corrcoef(g[0].ravel(), g[f].ravel())[0, 1]), 4) for f in MFR if f in g}


def main():
    mode, out = sys.argv[1], sys.argv[2]
    rows = {}
    if os.path.exists(out):
        rows = json.load(open(out))
    for a in sys.argv[3:]:
        name, _, rest = a.partition("=")
        mp4, _, src = rest.partition(",")
        if name in rows or not os.path.exists(mp4):
            continue
        if mode == "rows":
            d = row(name, mp4, src)
            if "cannot" in d:
                print(f"head {name}: cannot: {d['cannot']}", flush=True)
            else:
                ll = d.get("D_lossless", "-")
                print(f"head {name}: D {d['D']}|{ll} D16 {d['D16']} sink {d['sink']} ducks {d['ducks']}"
                      f"{' UNDECIDED' if d.get('undecided') else ''}{' after8' if d['after8'] else ''}"
                      f"{' edge D48 ' + str(d['D48']) if d['edge'] else ''} dy1-16 "
                      + " ".join(str(d['export']['r24']['shift'][str(t)][1]) for t in range(1, d['read_frames'])), flush=True)  # fmt: skip
        elif mode == "motion":
            d = {"name": name, "export_file": mp4, "corr": motion(mp4)}
            print(f"motion {name}: " + " ".join(f"f{k} {v:.3f}" for k, v in d["corr"].items()), flush=True)
        else:
            sys.exit("mode: rows | motion")
        rows[name] = d
        tmp = out + ".tmp"
        json.dump(rows, open(tmp, "w"), indent=1)
        os.replace(tmp, out)


if __name__ == "__main__":
    main()
