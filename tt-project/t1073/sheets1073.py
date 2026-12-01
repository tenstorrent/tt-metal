#!/usr/bin/env python3
"""Task 1073/1074: clip list and contact sheets for the AI looks (CPU only, read-only on the clips).

  sheets1073.py list                 rows.json: every row of clips.json plus the 4 Chili gate clips, with a random id
  sheets1073.py grab SCR             frames 0, 40, 80 of every row -> SCR/frames/<id>.npy
  sheets1073.py locate SCR           step 1 sheets: quarter-size frame 0, 16 tiles an image
  sheets1073.py width SCR LOC.json   step 2 sheets: frame-0 crops round the hedgehog, 32 px grid, 12 tiles an image
  sheets1073.py belly SCR PTS.json [IDS.json]   marking sheets: full-size crops of frames 0, 40, 80 round the belly point
  sheets1073.py check SCR WINS.json  check sheets: the windows drawn on full-size crops of frames 0, 40, 80
Tiles carry only the random id (amendment 1: the looker is told no name, side or width).
"""
import json
import os
import random
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "t1068"))
OUT = "/home/smarton/fasth3/private/fine-noise/settings-marks"
GATE_CHILI = ("chili-cals4-s42", "chili-s43", "chili-s44", "chili-sq-slo-s42")
CONTROL = {f"turbo-{f}-1344x768-dense-c4-s{s}.mp4": f"ours-{f}-s{s}" for f in ("6f", "8f") for s in (42, 43)}
IDX = [0, 40, 80]
WIN = 96
YEL = (255, 255, 0)


def build():
    from clips1068 import clips
    rows = []
    for r in json.load(open(f"{HERE}/clips.json")):
        ll = [o.split(" (")[0] for o in r["other_files"] if "(lossless" in o and os.path.exists(o.split(" (")[0])]
        exp = r["export"]
        if exp == "crf17":
            kind, meas = "crf17", r["path"]
        elif exp == "lossless":
            kind, meas = "enc", r["path"]
        elif ll:
            kind, meas = "enc", ll[0]
        else:
            kind, meas = "other", r["path"]
        w = r["wording"]
        klass = ("main" if r["seed"] in (42, 43) else "beside") if w == "s4" else ("ind-ex4" if w == "ex4-original" else "ind-ref")
        rows.append({"tag": r["tag"], "klass": klass, "seed": r["seed"], "look": r["path"], "meas": meas, "kind": kind,
                     "export": exp, "size": r["size"], "render_size": r["render_size"],
                     "n_ok": kind != "other" and r["size"] == "1344x768" and r["render_size"] == "1344x768",
                     "control": CONTROL.get(os.path.basename(r["path"])) if "lowres-upscale" in r["path"] else None})
    by = {c[0]: c[4] for c in clips()}
    for t in GATE_CHILI:
        rows.append({"tag": t, "klass": "gate-chili", "seed": None, "look": by[t], "meas": None, "kind": "gate",
                     "export": "Chili's own file", "size": None, "render_size": None, "n_ok": False, "control": None})
    rng = random.Random(1073)
    ids = rng.sample(range(100, 1000), len(rows))
    for r, i in zip(rows, ids):
        r["id"] = f"k{i}"
    rows.sort(key=lambda r: r["id"])
    json.dump(rows, open(f"{HERE}/rows.json", "w"), indent=0)
    from collections import Counter
    print(len(rows), Counter(r["klass"] for r in rows), Counter(r["kind"] for r in rows),
          "n_ok", sum(r["n_ok"] for r in rows), "control", sorted(r["control"] for r in rows if r["control"]))


def rows():
    return json.load(open(f"{HERE}/rows.json"))


def grab(scr):
    os.makedirs(f"{scr}/frames", exist_ok=True)
    for r in rows():
        out = f"{scr}/frames/{r['id']}.npy"
        if os.path.exists(out):
            continue
        p = r["look"]
        o = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                            "-of", "csv=p=0", p], capture_output=True, text=True, check=True).stdout.strip().split(",")
        w, h = int(o[0]), int(o[1])
        sel = "+".join(f"eq(n\\,{i})" for i in IDX)
        raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-i", p, "-vf", f"select={sel}", "-vsync", "0",
                              "-frames:v", "3", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
        np.save(out + ".tmp.npy", np.frombuffer(raw, np.uint8).reshape(3, h, w, 3))
        os.replace(out + ".tmp.npy", out)
        print(r["id"], w, h, flush=True)
    print("grab done", flush=True)


def fr(scr, i):
    return np.load(f"{scr}/frames/{i}.npy")


def crop_tile(img, x0, y0, cw, ch, scale, grid, label, title, boxes=()):
    """Crop [x0, x0+cw) x [y0, y0+ch) of a frame, scaled, with a grid in frame px; labels in strips left and top."""
    ML, MT = 26, 24
    c = Image.fromarray(img[y0:y0 + ch, x0:x0 + cw])
    tw, th = int(round(cw * scale)), int(round(ch * scale))
    if scale != 1:
        c = c.resize((tw, th), Image.LANCZOS)
    d = ImageDraw.Draw(c, "RGBA")
    t = Image.new("RGB", (tw + ML, th + MT), (30, 30, 30))
    d0 = ImageDraw.Draw(t)
    d0.text((2, 0), title, fill=(255, 255, 255))
    for gx in range(-(-x0 // grid) * grid, x0 + cw, grid):
        px = (gx - x0) * scale
        d.line([px, 0, px, th], fill=YEL + (170 if gx % label == 0 else 70,))
        if gx % label == 0:
            d0.text((ML + px - 9, 12), str(gx), fill=YEL)
    for gy in range(-(-y0 // grid) * grid, y0 + ch, grid):
        py = (gy - y0) * scale
        d.line([0, py, tw, py], fill=YEL + (170 if gy % label == 0 else 70,))
        if gy % label == 0:
            d0.text((1, MT + py - 5), str(gy), fill=YEL)
    for k, (bx, by) in enumerate(boxes):
        d.rectangle([(bx - x0) * scale, (by - y0) * scale, (bx - x0 + WIN) * scale - 1, (by - y0 + WIN) * scale - 1],
                    outline=(0, 255, 255, 255))
        d.text(((bx - x0) * scale + 3, (by - y0) * scale + 2), "ab"[k % 2], fill=(0, 255, 255, 255))
    t.paste(c, (ML, MT))
    return t


def pack(tiles, cols, out, name):
    os.makedirs(out, exist_ok=True)
    per = cols[0] * cols[1]
    names = []
    for s in range(0, len(tiles), per):
        part = tiles[s:s + per]
        tw, th = max(t.width for t in part), max(t.height for t in part)
        im = Image.new("RGB", (cols[0] * (tw + 4), -(-len(part) // cols[0]) * (th + 4)), (0, 0, 0))
        for k, t in enumerate(part):
            im.paste(t, ((k % cols[0]) * (tw + 4), (k // cols[0]) * (th + 4)))
        p = f"{out}/{name}-{s // per:02d}.png"
        im.save(p)
        names.append(p)
    print(len(names), "sheets", names[0], names[-1], im.size)


def clampbox(cx, cy, cw, ch, w, h):
    x0 = int(min(max(cx - cw // 2, 0), w - cw)) // 2 * 2
    y0 = int(min(max(cy - ch // 2, 0), h - ch)) // 2 * 2
    return x0, y0


def locate(scr):
    tiles = []
    for r in rows():
        f = fr(scr, r["id"])[0]
        h, w = f.shape[:2]
        tiles.append(crop_tile(f, 0, 0, w, h, 0.25, 128, 256, r["id"]))
    pack(tiles, (4, 4), f"{OUT}/looks/locate", "loc")


def width(scr, locf):
    loc = json.load(open(locf))
    tiles = []
    for r in rows():
        b = loc.get(r["id"])
        if not b:
            continue
        f = fr(scr, r["id"])[0]
        h, w = f.shape[:2]
        x0, y0, x1, y1 = b
        cw, ch = (576, 480) if (x1 - x0) <= 420 and (y1 - y0) <= 440 else (768, 640)  # one scale for all but the close shots
        cw, ch = min(cw, w), min(ch, h)
        cx0, cy0 = clampbox((x0 + x1) // 2, (y0 + y1) // 2, cw, ch, w, h)
        tiles.append(crop_tile(f, cx0, cy0, cw, ch, 5 / 9 if cw <= 576 else 5 / 12, 32, 64, r["id"]))
    pack(tiles, (4, 3), f"{OUT}/looks/width", "w")


def width2(scr, locf):
    """Second look (amendment 1): one crop size and one scale for every tile, 9 tiles an image."""
    loc = json.load(open(locf))
    tiles = []
    for r in rows():
        f = fr(scr, r["id"])[0]
        h, w = f.shape[:2]
        x0, y0, x1, y1 = loc[r["id"]]
        cx0, cy0 = clampbox((x0 + x1) // 2, (y0 + y1) // 2, 640, 512, w, h)
        tiles.append(crop_tile(f, cx0, cy0, 640, 512, 0.625, 32, 64, r["id"]))
    pack(tiles, (3, 3), f"{OUT}/looks/width2", "v")


def belly(scr, ptsf, idsf=None):
    pts = json.load(open(ptsf))
    ids = json.load(open(idsf)) if idsf else None
    tiles = []
    for r in rows():
        p = pts.get(r["id"])
        if not p or (ids is not None and r["id"] not in ids) or r["klass"] == "gate-chili" or r["control"]:
            continue
        f = fr(scr, r["id"])
        h, w = f.shape[1:3]
        cw, ch = (320, 288) if idsf else (256, 224)  # the second marking sees more of the belly
        cx0, cy0 = clampbox(p[0], p[1], cw, ch, w, h)
        row = [crop_tile(f[k], cx0, cy0, cw, ch, 1, 32, 64, f"{r['id']} f{IDX[k]}") for k in range(3)]
        t = Image.new("RGB", (sum(q.width for q in row) + 4, row[0].height), (0, 0, 0))
        x = 0
        for q in row:
            t.paste(q, (x, 0))
            x += q.width + 2
        tiles.append(t)
    pack(tiles, (1, 4 if idsf else 5), f"{OUT}/looks/{'belly2' if idsf else 'belly'}", "b")


def check(scr, winsf):
    wins = json.load(open(winsf))
    tiles = []
    for r in rows():
        ws = wins.get(r["id"])
        if not ws:
            continue
        f = fr(scr, r["id"])
        h, w = f.shape[1:3]
        bx0, by0 = min(x for x, _ in ws) - 16, min(y for _, y in ws) - 16
        bx1, by1 = max(x for x, _ in ws) + WIN + 16, max(y for _, y in ws) + WIN + 16
        bx0, by0, bx1, by1 = max(bx0, 0), max(by0, 0), min(bx1, w), min(by1, h)
        row = [crop_tile(f[k], bx0, by0, bx1 - bx0, by1 - by0, 1, 32, 64, f"{r['id']} f{IDX[k]}", ws) for k in range(3)]
        t = Image.new("RGB", (max(sum(q.width for q in row) + 4, 560), row[0].height), (0, 0, 0))
        x = 0
        for q in row:
            t.paste(q, (x, 0))
            x += q.width + 2
        tiles.append(t)
    pack(tiles, (2, 5), f"{OUT}/looks/{os.path.basename(winsf)[:-5]}", "c")


if __name__ == "__main__":
    a = sys.argv[1:]
    {"list": build, "grab": grab, "locate": locate, "width": width, "width2": width2, "belly": belly, "check": check}[a[0]](*a[1:])
