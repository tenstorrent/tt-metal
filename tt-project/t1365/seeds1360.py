#!/usr/bin/env python3
"""Task 1360: the ErosMax sign-text pulse across seeds, scenes and arms, from clips on disk.

The rule is /home/smarton/fasth3/private/erosmax-wobble-seeds/RULE-SEEDS.txt (written before a clip was opened).
  list  LIST.jsonl                names and sizes only: every clip the read may use, one line each
  rows  LIST.jsonl ROWS.jsonl X [0]  read each clip (resumes by key); X = folder for the x264 exports of lossless
                                  clips (0: no exports in this pass)
The measure functions are wobble1320.py's (task 1320), on the stored Y plane. numpy only.
"""
import glob
import json
import os
import re
import subprocess
import sys

import numpy as np

W0, H0, T0, NF = 1344, 768, 24, 243
WINDOWS = {"text": (1150, 300, 192), "leaves": (0, 270, 192)}
STEP, FADE, LATENT = (0, 1), (3,), (5, 9, 13)
JOIN = STEP + FADE
D = "/home/smarton/fasth3/data"
# (source task, folder, the ltx-rt commit its clips were rendered on)
SOURCES = [
    ("1360", D + "/t1360/out/v1t", "f08d45a1ebf1"),   # this task's one blx04 job
    ("1324", "/home/smarton/fasth3/private/head-dip-rate/clips", "f08d45a1ebf1"),
    ("1324", D + "/t1324/out/v1t", "f08d45a1ebf1"),
    ("1317", D + "/t1317/out/v1t", "f08d45a1ebf1"),
    ("1280", D + "/t1280/out/v1te", "51a4e808fa4c"),
    ("1236", D + "/t1236/out/v1t", "51a4e808fa4c"),
    ("1236", D + "/t1236/out/v1tf", "51a4e808fa4c"),
    ("1320", D + "/t1320/out/v1t", "1f60777b73a1"),
    ("1315", D + "/t1315/out/v1t", "f08d45a1ebf1"),
    ("1315", D + "/t1315/out/v1tm", "f08d45a1ebf1"),
    ("1328", D + "/t1328/out/srv", "f08d45a1ebf1"),
    ("1334", D + "/t1334/out/v1tm025", "f08d45a1ebf1"),
    ("1352", D + "/t1352/out/v1tm025", "f08d45a1ebf1"),
    ("1321", D + "/t1321/out/lxh", "1f60777b73a1"),
    ("1205", D + "/t1205/out/lxh", "51a4e808fa4c"),
]
MODEL = {"v1t": "erosmax", "v1te": "erosmax", "v1tf": "erosmax", "srv": "erosmax", "v1tm": "erosmax-treemm",
         "v1tm025": "mystic", "lxh": "lightx2v"}
SIZE = {"f8-se": (896, 512), "f8-sl": (896, 512), "f8-me": (1120, 640)}
NAME = re.compile(r"^(?P<label>[a-z0-9]+)-(?P<scene>ex\d)(?P<job>s|fl)-(?:10|n243)-(?P<arm>[a-z0-9-]+?)-s(?P<seed>\d+)"
                  r"(?P<suf>-w|-c\d)?(?P<var>\.sharp)?\.(?P<ext>yuv|mp4)$")
# task 1324's export line (its kept mp4s), and serving's (wobble1320.py export): the second has bframes=0
E1324 = ("-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params "
         "mbtree=0:colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv -r 24").split()
ESRV = ("-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params "
        "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0").split()
SHARPEN = "unsharp=5:5:0.5:5:5:0"
EXPORTS = {"e1324": (E1324, False), "e1324s": (E1324, True), "esrv": (ESRV, False), "esrvs": (ESRV, True)}


def listing(out):
    n = 0
    with open(out, "w") as f:
        for src, folder, tree in SOURCES:
            for p in sorted(glob.glob(folder + "/*.yuv") + glob.glob(folder + "/*.mp4")):
                m = NAME.match(os.path.basename(p))
                if not m or m["label"] not in MODEL:
                    continue
                w, h = SIZE.get(m["arm"], (W0, H0))
                lossless = m["ext"] == "yuv"
                if lossless and os.path.getsize(p) != w * h * 3 // 2 * NF:
                    continue                      # a partial or other-length file gets no row
                model = MODEL[m["label"]]
                export = "lossless" if lossless else ("kept1324s" if m["var"] else "kept1324")
                e = dict(key=f"{src}:{os.path.basename(p)}", model=model, label=m["label"], scene=m["scene"],
                         job=m["job"], arm=m["arm"], seed=int(m["seed"]), suf=m["suf"] or "", export=export, w=w, h=h,
                         path=p, src=src, tree=tree, derive=[])
                if lossless and (w, h) == (W0, H0) and not (m["suf"] or "").startswith("-c2"):
                    if model == "erosmax" and m["scene"] + m["job"] == "ex4s":
                        e["derive"] = ["e1324", "e1324s", "esrv", "esrvs"]
                    elif model == "erosmax" and m["scene"] == "ex4":
                        e["derive"] = ["e1324"]       # streams: beside task 1324's kept stream mp4s
                    elif model == "erosmax" or (model == "lightx2v" and src == "1321"):
                        e["derive"] = ["esrv"]
                f.write(json.dumps(e) + "\n")
                n += 1
    print("listed", n)


def load_y(path, w, h):
    if path.endswith(".yuv"):
        raw = np.memmap(path, np.uint8, "r")
    else:
        raw = np.frombuffer(subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", path, "-f", "rawvideo",
                                            "-pix_fmt", "yuv420p", "-"], check=True, capture_output=True).stdout,
                            np.uint8)
    fs = w * h * 3 // 2
    if raw.size % fs:
        return None
    return raw.reshape(-1, fs)[:, :w * h].reshape(-1, h, w)


def probe(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                          "-of", "csv=p=0", path], check=True, capture_output=True, text=True).stdout.strip()
    w, h = out.split(",")[:2]
    return int(w), int(h)


def series(win):
    win = win.astype(np.float32)
    d = win[1:] - win[:-1]
    d = d - d.mean((1, 2), keepdims=True)
    return np.concatenate([[np.nan], np.abs(d).mean((1, 2))])


def level(s, phases, inside=True):
    t = np.arange(T0 + 1, len(s))
    hit = np.isin(t % 17, phases)
    return float(s[t[hit if inside else ~hit]].mean())


def cells(frame):
    q = frame.shape[0] // 8 * 8, frame.shape[1] // 8 * 8
    c = frame[:q[0], :q[1]].astype(np.float32).reshape(q[0] // 8, 8, q[1] // 8, 8).mean((1, 3))
    return (c - c.mean()).ravel()


def corr(a, b):
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / den) if den > 0 else 0.0


def lap(frame):
    f = frame.astype(np.float32)
    return float(np.abs(f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:] - 4 * f[1:-1, 1:-1]).mean())


def still(y, a, b, q):
    c24 = cells(y[24, b:b + q, a:a + q])
    return corr(c24, cells(y[133, b:b + q, a:a + q])), corr(c24, cells(y[242, b:b + q, a:a + q]))


def measure(y, a, b, q):
    win = np.asarray(y[:, b:b + q, a:a + q])
    s = series(win)
    plain = level(s, JOIN + LATENT, inside=False)
    L = level(s, LATENT)
    c1, c2 = still(y, a, b, q)
    return dict(win=[a, b, q], F=float(s[T0 + 1:].mean()), L=L, plain=plain, P=L - plain, R=L / max(plain, 0.02),
                L_step=level(s, STEP), L_fade=level(s, FADE), c133=c1, c242=c2, still=bool(min(c1, c2) >= 0.90),
                detail=float(np.mean([lap(win[t]) for t in (24, 48, 120, 240)])),
                phase=[round(level(s, (k,)), 4) for k in range(17)])


def scene_window(y, w, h):
    """The rule's pick for another scene: on a 96-pixel grid, the still 192x192 window with the most detail in frame 0."""
    best = None
    for b in range(0, h - 192 + 1, 96):
        for a in range(0, w - 192 + 1, 96):
            if min(still(y, a, b, 192)) < 0.90:
                continue
            d = lap(y[0, b:b + 192, a:a + 192])
            if best is None or d > best[0]:
                best = (d, a, b)
    return best


def read(e, path, export):
    w, h = (e["w"], e["h"]) if path.endswith(".yuv") else probe(path)
    y = load_y(path, w, h)
    r = {k: e[k] for k in ("model", "label", "scene", "job", "arm", "seed", "suf", "src", "tree")}
    r.update(key=e["key"] + "|" + export, export=export, w=w, h=h, path=path, frames=0 if y is None else len(y))
    if y is None or len(y) != NF:
        r["skip"] = "not 243 frames"
        return r
    sx, sy = w / float(W0), h / float(H0)
    r["windows"] = {n: measure(y, int(x0 * sx), int(y0 * sy), int(S * sx)) for n, (x0, y0, S) in WINDOWS.items()}
    if e["scene"] != "ex4" and (w, h) == (W0, H0):
        pick = scene_window(y, w, h)
        r["pick"] = None if pick is None else dict(detail0=pick[0], **measure(y, pick[1], pick[2], 192))
    return r


def rows(lst, out, xdir, derive="1"):
    os.makedirs(xdir, exist_ok=True)
    done = set()
    if os.path.exists(out):
        done = {json.loads(line)["key"] for line in open(out)}
    with open(out, "a") as f:
        for line in open(lst):
            e = json.loads(line)
            todo = [("%s" % e["export"], e["path"])]
            for x in e["derive"] if derive == "1" else []:
                todo.append((x, os.path.join(xdir, os.path.basename(e["path"])[:-4] + f".t{e['src']}.{x}.mp4")))
            for export, path in todo:
                if e["key"] + "|" + export in done:
                    continue
                if not os.path.exists(path):
                    enc, sharp = EXPORTS[export]
                    tmp = path + ".part.mp4"
                    subprocess.run(["ffmpeg", "-y", "-v", "error", "-threads", "4", "-f", "rawvideo", "-pix_fmt",
                                    "yuv420p", "-s", f"{e['w']}x{e['h']}", "-r", "24", "-i", e["path"],
                                    *(["-vf", SHARPEN] if sharp else []), "-an", *enc, "-threads", "4", tmp], check=True)
                    os.replace(tmp, path)
                f.write(json.dumps(read(e, path, export)) + "\n")
                f.flush()
    print("rows done")


if __name__ == "__main__":
    {"list": listing, "rows": rows}[sys.argv[1]](*sys.argv[2:])
