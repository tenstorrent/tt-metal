#!/usr/bin/env python3
"""Task 1325: the two-pass shapes read again under one export on both arms, and the luma line on still pixels. CPU only.

  measure1325.py export [cell ...]   the 24 two-pass clips of task 1318 from its kept lossless frames with the export it used
                                     for its sharpened one-pass arm (x264 veryfast crf 17, mbtree=0, -vf unsharp=5:5:0.5:5:5:0),
                                     measured with the rule's tool (t1253/measure1253.py through t1318/measure1318.py), a pair
                                     video of both sharpened arms, one row file per cell and seed
  measure1325.py check               the one-pass sharpened export of one cell made again and compared with task 1318's clip
  measure1325.py still               luma on still pixels beside the whole frame for every arm of the 24 rows (plain and
                                     sharpened) and for the ErosMax pairs of the one-seed table: the still set, the flicker and
                                     the luma of the chat's perframe.py, plus the last frame the rule measures on 4 s clips

Nothing is written into task 1318's folders, the one-seed table's folders or ~/fasth3/data: every output goes to O.
Mystic rows of the one-seed table are left out (no Mystic work in this task)."""
import hashlib
import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

T = Path("/home/smarton/fasth3/tt-metal/tt-project")
_s = importlib.util.spec_from_file_location("measure1318", T / "t1318" / "measure1318.py")
q = importlib.util.module_from_spec(_s)
_s.loader.exec_module(q)  # no side effects on import; pair(), sharp(), pairvideo(), sheets(), main() are never called here
m = q.m
D18 = Path("/home/smarton/fasth3/data/t1318")  # read only: rows and the kept lossless frames
X18 = Path("/home/smarton/fasth3/private/two-pass-shapes/three-seeds")  # read only: task 1318's exports
X1 = Path("/home/smarton/fasth3/private/two-pass-shapes/clips")  # read only: the one-seed table's exports (seed 44)
P1 = Path("/home/smarton/fasth3/data/t1253/frames")  # read only: the start picture at each size
O = Path("/home/smarton/fasth3/private/two-pass-shapes/three-seeds-same-export")
ONESEED = [(sec, w, h) for (w, h) in ((1344, 768), (768, 1344), (768, 768)) for sec in (4, 5, 6, 8, 10, 15)]


def save(path, obj):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1) + "\n")
    os.replace(tmp, path)


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def export(cell, seed):
    sec, w, h, _ = q.CELLS[cell]
    out = O / "rows" / f"{cell}-s{seed}-2psharp.json"
    if out.exists():
        return json.loads(out.read_text())
    row = json.loads((D18 / "rows" / f"{cell}-s{seed}.json").read_text())
    srow = json.loads((D18 / "rows" / f"{cell}-s{seed}-sharp.json").read_text())
    _, c2 = q.names(cell, seed)
    src = D18 / "out" / "v1t" / c2
    rec = json.loads(Path(f"{src}.json").read_text())
    mp4 = O / "clips" / f"erosmax-{sec}s-{w}x{h}-two-pass-f8-sharp-s{seed}.mp4"
    if not mp4.exists():
        tmp = O / "tmp" / mp4.name
        m.ff("-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", "24", "-i", f"{src}.yuv", "-vf", q.SHARP, *m.ENC, tmp)  # fmt: skip
        os.replace(tmp, mp4)
    two, _ = m.measure(rec, mp4, row["picture"])
    one_mp4 = X18 / "clips" / srow["clips"][0]
    pv = O / "clips" / f"pair-{cell}-s{seed}-left-one-pass-sharpened-right-two-passes-sharpened.mp4"
    if not pv.exists():
        hh = 640 * h // w
        png, tmp = O / "tmp" / f"bar-{cell}-s{seed}.png", O / "tmp" / pv.name
        q.bar("one pass (6), sharpened", "two passes (8 + 3), sharpened", f"ErosMax {cell} seed {seed}", png)
        m.ff("-i", one_mp4, "-i", mp4, "-i", png, "-filter_complex",
             f"[0:v]scale=640:{hh}[a];[1:v]scale=640:{hh}[b];[a][b]hstack,pad=1280:{hh + 40}:0:40:black[v];[v][2:v]overlay=0:0",
             "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", tmp)  # fmt: skip
        os.replace(tmp, pv)
        png.unlink()
    r = {
        "cell": cell, "seed": seed, "filter": q.SHARP, "frames_source": f"{src}.yuv", "two_sharp": two,
        "two_sharp_motion": q.motion(mp4, w, h), "one_sharp": srow["one_sharp"], "one_sharp_motion": srow["one_sharp_motion"],
        "one": row["one"], "two": row["two"], "one_motion": row["one_motion"], "two_motion": row["two_motion"],
        "verdict_same_export": q.detail_verdict(srow["one_sharp"], two), "verdict_plain": q.detail_verdict(row["one"], row["two"]),
        "verdict_plain_task1318": row["detail_verdict"], "picture": row["picture"],
        "clips": {"one": row["clips"][0], "two": row["clips"][1], "one_sharp": srow["clips"][0], "two_sharp": mp4.name, "pair_sharp": pv.name},
        "sha256_two_sharp": sha(mp4),
    }  # fmt: skip
    save(out, r)
    return r


def check():
    """The one-pass sharpened export of one cell made again here: the same bytes as task 1318's clip, or the same row."""
    cell, seed = "sq768x768-8s", 42
    sec, w, h, _ = q.CELLS[cell]
    row = json.loads((D18 / "rows" / f"{cell}-s{seed}.json").read_text())
    srow = json.loads((D18 / "rows" / f"{cell}-s{seed}-sharp.json").read_text())
    c1, _ = q.names(cell, seed)
    src = D18 / "out" / "v1t" / c1
    rec = json.loads(Path(f"{src}.json").read_text())
    tmp = O / "tmp" / "check-one-pass-sharp.mp4"
    m.ff("-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", "24", "-i", f"{src}.yuv", "-vf", q.SHARP, *m.ENC, tmp)
    one, _ = m.measure(rec, tmp, row["picture"])
    a, b = sha(tmp), sha(X18 / "clips" / srow["clips"][0])
    keys = ("hair", "edge", "luma", "flicker_text", "flicker_leaves")
    r = {"cell": cell, "seed": seed, "same_bytes": a == b, "sha256_here": a, "sha256_task1318": b,
         "same_row": all(one[k] == srow["one_sharp"][k] for k in keys), "row_here": {k: one[k] for k in keys},
         "row_task1318": {k: srow["one_sharp"][k] for k in keys}}  # fmt: skip
    tmp.unlink()
    save(O / "rows" / "check-export.json", r)
    print("check:", json.dumps({k: r[k] for k in ("same_bytes", "same_row")}), flush=True)
    return r


# ---- the chat's perframe.py, its still set, luma and flicker (sha256 b0b87a0e... as fixed 02:50 PST 12-05), same lines ----
def cover(img, w, h):
    s = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * s)), max(h, math.ceil(img.height * s))
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + w, y + h))


def blur(a, k=5):
    c = np.cumsum(np.cumsum(np.pad(a, ((k, 0), (k, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def stillrow(c, pic):
    """One clip: perframe.py's still pixels (|5x5 mean of frame 24 - of frame 8| < 3, Y as stored), its flicker on them, and
    the luma offset from the start picture at frames 8, 24 and the rule's last frame (min(120, n - 1)): on still pixels and
    on the whole frame in perframe.py's units (stored Y levels), and on the whole frame in the rule's units (measure1253)."""
    s = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,color_range", "-of", "json", str(c)], capture_output=True, text=True, check=True).stdout)["streams"][0]  # fmt: skip
    w, h, full = int(s["width"]), int(s["height"]), s.get("color_range") == "pc"
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-i", str(c), "-vf", "extractplanes=y", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True, check=True).stdout  # fmt: skip
    Y = np.frombuffer(raw, np.uint8).reshape(-1, h, w)
    n = len(Y)
    f32 = lambda i: Y[i].astype(np.float32)
    im = Image.open(pic).convert("RGB")
    rgb = np.asarray(cover(im, w, h), dtype=np.float32)
    yp = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    if not full:
        yp = 16 + yp * 219 / 255
    P = np.asarray(im, np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)  # the rule's picture luma (measure1253)
    still = np.abs(blur(f32(24)) - blur(f32(8))) < 3
    fl = float(np.mean([np.abs(f32(i + 1) - f32(i))[still].mean() for i in range(24, n - 1, 4)]))
    fr = [8, 24, min(120, n - 1)]
    return {
        "clip": Path(c).name, "frames": n, "size": [w, h], "full_range": full, "picture_size": list(im.size),
        "still_pct": round(100 * float(still.mean()), 1), "flicker_still": round(fl, 3), "at": fr,
        "luma_still": [round(float((f32(f) - yp)[still].mean()), 2) for f in fr],
        "luma_whole_tool": [round(float((f32(f) - yp).mean()), 2) for f in fr],
        "luma_whole_rule": [round(float(m.luma(Y[f]).mean() - P.mean()), 1) for f in fr] if im.size == (w, h) else None,
        "detail_tool": [round(m.lap(f32(f)) / m.lap(yp), 3) for f in fr],
    }  # fmt: skip


def still():
    out = O / "rows" / "still-rows.json"
    d = json.loads(out.read_text()) if out.exists() else {"three_seeds": {}, "one_seed": {}}
    for cell in q.CELLS:
        for seed in q.SEEDS:
            tag = f"{cell}-s{seed}"
            if tag in d["three_seeds"]:
                continue
            r = json.loads((O / "rows" / f"{tag}-2psharp.json").read_text())
            c = r["clips"]
            d["three_seeds"][tag] = {
                "cell": cell, "seed": seed,
                "one": stillrow(X18 / "clips" / c["one"], r["picture"]), "two": stillrow(X18 / "clips" / c["two"], r["picture"]),
                "one_sharp": stillrow(X18 / "clips" / c["one_sharp"], r["picture"]), "two_sharp": stillrow(O / "clips" / c["two_sharp"], r["picture"]),
            }  # fmt: skip
            save(out, d)
            print("still", tag, flush=True)
    for sec, w, h in ONESEED:
        tag = f"erosmax-{sec}s-{w}x{h}-s44"
        if tag in d["one_seed"]:
            continue
        pic = P1 / f"ex4-first-{w}x{h}.png"
        c1, c2 = (X1 / f"erosmax-{sec}s-{w}x{h}-{a}-s44.mp4" for a in ("one-pass-f6", "two-pass-f8"))
        if not (c1.exists() and c2.exists() and pic.exists()):
            d["one_seed"][tag] = {"missing": [str(p) for p in (c1, c2, pic) if not p.exists()]}
        else:
            d["one_seed"][tag] = {"sec": sec, "size": [w, h], "one": stillrow(c1, pic), "two": stillrow(c2, pic)}
        save(out, d)
        print("still", tag, flush=True)


if __name__ == "__main__":
    mode, args = sys.argv[1], sys.argv[2:]
    for sub in ("clips", "rows", "tmp"):
        (O / sub).mkdir(parents=True, exist_ok=True)
    if mode == "export":
        for cell in args or list(q.CELLS):
            for seed in q.SEEDS:
                r = export(cell, seed)
                print("export", cell, seed, "| same export:", r["verdict_same_export"], "| plain:", r["verdict_plain"], flush=True)
    elif mode == "check":
        check()
    elif mode == "still":
        still()
    else:
        sys.exit("measure1325.py export [cell ...] | check | still")
