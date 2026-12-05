#!/usr/bin/env python
"""pose1324.py: the pose jump at frames 1-2 (RULE-RATE.txt addition A9) and the per-seed sheets of frames 0-11.

  pose1324.py frame YUV N OUT.jpg            one frame at half size with the head window and the subject's box drawn
  pose1324.py one YUV [YUV ...]              the A9 numbers of single clips (first 13 frames of a 1344x768 yuv420p dump)
  pose1324.py pose                           all kept stream and start-picture clips -> pose.json, pose.txt
  pose1324.py sheets                         sheets/<label>-<arm>-s<seed>.jpg: served on top, the arm below, frames 0-11

Reads only the lossless frames 0-12 kept by the post step (and, for `one`, any dump named). Run with -I.
"""
import glob
import json
import os
import re
import sys

import numpy as np
from PIL import Image, ImageDraw

D = "/home/smarton/fasth3/data/t1324/out"
X = "/home/smarton/fasth3/private/head-dip-rate"
W, H, KEEP = 1344, 768, 13
HEAD = (240, 328, 224, 208)   # x, y, w, h: the head window of RULE-DIP.txt
BOX = (128, 288, 416, 384)    # x, y, w, h: the subject's box of A9 (head, both arms and body), on the 32 px grid
CELL = 8                      # A9: the box is read on 8x8 block means
LINE_P, LINE_J = 2.0, 1.0     # A9's first line (failed its check; printed, not counted)
LINE_Q, LINE_X = 0.40, 3.0    # A10: a pose jump is Q >= LINE_Q and X >= LINE_X grey levels
NEAR = (0.30, 0.50)           # A10: Q in this band is printed as near the line
NAME = re.compile(r"^(?P<label>[a-z0-9]+)-(?P<ex>ex\d)(?P<kind>s|fl)-10-f(?P<n>\d)(?:r(?P<r>\d))?-(?P<arm>[a-z0-9]+)-s(?P<seed>\d+)$")
SERVED = {"srv": "f4-eu", "v1t": "f8-eu"}   # the arm on top of a sheet: as served (stream), the full-size Euler pass (start picture)


def size_of(path):
    rec = re.sub(r"\.f0-12\.yuv$|\.yuv$", ".json", path)
    try:
        r = json.load(open(rec))
        for k in (("width", "height"), ("w", "h")):
            if k[0] in r and k[1] in r:
                return int(r[k[0]]), int(r[k[1]])
    except (OSError, ValueError):
        pass
    n = os.path.getsize(path)
    for w, h in ((1344, 768), (896, 512), (1120, 640)):
        if n % (w * h * 3 // 2) == 0 and (n // (w * h * 3 // 2) == KEEP or path.endswith(".yuv") and not path.endswith(".f0-12.yuv")):
            return w, h
    raise SystemExit(f"size of {path}?")


def load(path):
    """-> Y (KEEP, H, W) float32, U, V (KEEP, H/2, W/2) uint8, at the dump's own size"""
    w, h = size_of(path)
    fs = w * h * 3 // 2
    with open(path, "rb") as f:
        raw = np.frombuffer(f.read(fs * KEEP), np.uint8)
    assert raw.size == fs * KEEP, (path, raw.size)
    a = raw.reshape(KEEP, fs)
    y = a[:, :w * h].reshape(KEEP, h, w)
    u = a[:, w * h:w * h * 5 // 4].reshape(KEEP, h // 2, w // 2)
    v = a[:, w * h * 5 // 4:].reshape(KEEP, h // 2, w // 2)
    return y, u, v


def rgb(y, u, v):
    """BT.601 tv range (the colour matrix the export is tagged with) -> uint8 RGB image"""
    yy = (y.astype(np.float32) - 16.0) * (255.0 / 219.0)
    uu = np.repeat(np.repeat(u, 2, 0), 2, 1).astype(np.float32) - 128.0
    vv = np.repeat(np.repeat(v, 2, 0), 2, 1).astype(np.float32) - 128.0
    r = yy + 1.596 * vv
    g = yy - 0.392 * uu - 0.813 * vv
    b = yy + 2.017 * uu
    return Image.fromarray(np.clip(np.stack([r, g, b], -1) + 0.5, 0, 255).astype(np.uint8))


def full(img_or_y, w, h):
    """a frame at 1344x768 (bicubic for smaller dumps, as the head rule's reader does)"""
    if (w, h) == (W, H):
        return img_or_y
    return img_or_y.resize((W, H), Image.BICUBIC)


def blocks(y):
    """the subject's box of one luma frame (at 1344x768) as 8x8 block means"""
    x0, y0, bw, bh = BOX
    b = y[y0:y0 + bh, x0:x0 + bw].astype(np.float32)
    return b.reshape(bh // CELL, CELL, bw // CELL, CELL).mean((1, 3))


def dist(a, b):
    e = b - a
    return float(np.abs(e - e.mean()).mean())


def numbers(path):
    """A10: X = max over k = 1..5 of [d(0,k) + d(k,8) - d(0,8)] / 2, Q = X / d(0,8); A9's J, R, P beside them"""
    y, _, _ = load(path)
    w, h = size_of(path)
    fr = []
    for k in range(KEEP):
        f = y[k]
        if (w, h) != (W, H):
            f = np.asarray(Image.fromarray(f.astype(np.float32), "F").resize((W, H), Image.BICUBIC), np.float32)
        fr.append(blocks(f))
    m = [dist(fr[k], fr[k + 1]) for k in range(KEEP - 1)]
    j = max(m[0], m[1])
    r = float(np.median(m[4:12]))
    p = j / r if r > 0 else float("inf")
    far = [dist(fr[0], fr[k]) for k in range(KEEP)]
    det = [(far[k] + dist(fr[k], fr[8]) - far[8]) / 2 for k in range(1, 6)]
    x = max(det)
    q = x / far[8] if far[8] > 0 else float("inf")
    return {"X": round(x, 2), "Q": round(q, 3), "at": 1 + det.index(x), "d08": round(far[8], 2),
            "jump": bool(q >= LINE_Q and x >= LINE_X), "near": bool(NEAR[0] <= q < NEAR[1] and x >= LINE_X),
            "far": [round(v, 2) for v in far], "m": [round(v, 3) for v in m],
            "J": round(j, 3), "R": round(r, 3), "m89": round(m[8], 3), "P": round(p, 2)}


def clips():
    out = {}
    for path in sorted(glob.glob(f"{D}/*/*.f0-12.yuv")):
        name = os.path.basename(path)[:-len(".f0-12.yuv")]
        g = NAME.match(name)
        if not g:
            continue
        arm = f"f{g['n']}" + (f"r{g['r']}" if g["r"] else "") + f"-{g['arm']}"
        out[(g["label"], arm, int(g["seed"]))] = path
    return out


ARMS = {"f4-eu": "SRV (one pass 4, as served)", "f3r1-2e": "3+1 Euler", "f3r1-2p": "3+1 LCM (task 1316's recipe)",
        "f8-se": "S-E (896x512 Euler)", "f8-sl": "S-L (896x512 LCM)", "f8-eu": "F-E (1344x768 Euler)", "f8-lc": "F-L (1344x768 LCM)",
        "f8-me": "M-E (1120x640 Euler)"}


def do_pose():
    c = clips()
    rows = {}
    for (label, arm, seed), path in sorted(c.items()):
        rows.setdefault(label, {}).setdefault(arm, {})[seed] = numbers(path)
    json.dump({"box": BOX, "cell": CELL, "line_Q": LINE_Q, "line_X": LINE_X, "near": NEAR, "rows": rows}, open(f"{X}/pose.json", "w"), indent=1)
    t = [f"POSE JUMP AT FRAMES 1-2 (RULE-RATE.txt A9 as fixed by A10), lossless frames 0-12, the subject's box x {BOX[0]}-{BOX[0] + BOX[2]}, "
         f"y {BOX[1]}-{BOX[1] + BOX[3]}, 8x8 block means.",
         f"X = max over k=1..5 of [d(0,k)+d(k,8)-d(0,8)]/2 (grey levels off the way from the start picture to frame 8), Q = X/d(0,8); "
         f"a POSE JUMP is Q >= {LINE_Q} and X >= {LINE_X}; 'near' is Q {NEAR[0]}-{NEAR[1]}. P is A9's first line (not counted)."]
    for label, arms in rows.items():
        base = SERVED.get(label)
        srv = arms.get(base, {})
        for arm, seeds in arms.items():
            js = [s for s in sorted(seeds) if seeds[s]["jump"]]
            new = [s for s in js if s in srv and not srv[s]["jump"]]
            row = "" if arm == base or not srv else (" | pose row against " + base + ": " + ("CLEAN" if not new else "NOT CLEAN (new on " + " ".join(map(str, new)) + ")"))
            t.append(f"{label} {arm} {ARMS.get(arm, '')}: pose jump on {len(js)} of {len(seeds)} seeds: {' '.join(map(str, js)) or 'none'}{row}")
            for seed in sorted(seeds):
                s = seeds[seed]
                b = srv.get(seed)
                t.append(f"  s{seed} X {s['X']:5.2f} (frame {s['at']}) d08 {s['d08']:5.2f} Q {s['Q']:.2f} {'JUMP ' if s['jump'] else 'clean'}{' near' if s['near'] else ''}"
                         f" | P {s['P']:.2f} J {s['J']:.2f}" + (f" | {base} X {b['X']:.2f} Q {b['Q']:.2f}" if b and arm != base else ""))
    open(f"{X}/pose.txt", "w").write("\n".join(t) + "\n")
    print("\n".join(x for x in t if not x.startswith("  ")))


CROP, TILE = (64, 208, 640, 480), (320, 240)   # the subject and its arms with room around, at half size


def tiles(path, tag):
    y, u, v = load(path)
    w, h = size_of(path)
    x0, y0, cw, ch = CROP
    out = []
    for k in range(12):
        im = full(rgb(y[k], u[k], v[k]), w, h).crop((x0, y0, x0 + cw, y0 + ch)).resize(TILE, Image.LANCZOS)
        d = ImageDraw.Draw(im)
        t = f"{tag} {k}" if k in (0, 6) else str(k)
        d.rectangle((0, 0, 8 + 6 * len(t), 12), fill=(0, 0, 0))
        d.text((3, 1), t, fill=(255, 255, 255))
        out.append(im)
    return out


def do_sheets():
    """one sheet per seed: frames 0-11 in two rows of six per arm; the served arm on top, the other arms below it"""
    c = clips()
    os.makedirs(f"{X}/sheets", exist_ok=True)
    made = []
    for label, base in SERVED.items():
        arms = sorted({a for (l, a, _) in c if l == label and a != base})
        for seed in sorted({s for (l, a, s) in c if l == label and a == base}):
            have = [a for a in arms if (label, a, seed) in c]
            if not have:
                continue
            blocks_ = [tiles(c[(label, a, seed)], t) for a, t in [(base, "top: " + ARMS.get(base, base).split(" (")[0])] + [(a, ARMS.get(a, a).split(" (")[0]) for a in have]]
            tw, th = TILE
            sheet = Image.new("RGB", (tw * 6, (th * 2 + 6) * len(blocks_) - 6), (255, 255, 255))
            for i, bl in enumerate(blocks_):
                for k in range(12):
                    sheet.paste(bl[k], (tw * (k % 6), (th * 2 + 6) * i + th * (k // 6)))
            out = f"{X}/sheets/{label}-s{seed}.jpg"
            sheet.save(out, quality=88)
            made.append(out)
    print(f"sheets: {len(made)} in {X}/sheets")


def do_page():
    """pose.html: the pose rows, one sheet per seed and the AI look at each (looks.json beside this script)."""
    import html
    here = os.path.dirname(os.path.abspath(__file__))
    looks = json.load(open(f"{here}/looks.json")) if os.path.exists(f"{here}/looks.json") else {}
    out = ["<!doctype html><meta charset=utf-8><title>Task 1324: pose jump at frames 1-2</title>"
           "<style>body{font:14px sans-serif;margin:16px;max-width:1300px}img{width:100%}pre{background:#f4f4f4;padding:8px;overflow:auto}"
           "small{color:#555}</style>",
           "<h2>Task 1324: pose jump right after the start picture (ErosMax v1t, hedgehog ex4, 10 s, seeds 42-51)</h2>",
           "<p>Measure: rule additions A9 and A10 of <a href=RULE-RATE.txt>RULE-RATE.txt</a>, on the lossless frames 0-12 inside the "
           "subject's box. Head-duck table and clips: <a href=index.html>index.html</a>. Each sheet shows frames 0-11, the served arm "
           "on top. The remarks under the sheets are AI looks; no person has watched these sheets.</p>"]
    if os.path.exists(f"{X}/pose.txt"):
        out.append("<pre>" + html.escape(open(f"{X}/pose.txt").read()) + "</pre>")
    for label, title in (("srv", "Stream pair: served one pass 4 (top), 3+1 Euler, 3+1 LCM"),
                         ("v1t", "Start-picture arms: F-E (top), S-E, S-L, F-L when rendered")):
        out.append(f"<h3>{html.escape(title)}</h3>")
        for seed in range(42, 52):
            if not os.path.exists(f"{X}/sheets/{label}-s{seed}.jpg"):
                continue
            look = looks.get(label, {}).get(str(seed), "not looked at")
            out.append(f"<p><b>seed {seed}</b><br><img loading=lazy src='sheets/{label}-s{seed}.jpg'><br>AI look: {html.escape(look)}</p>")
    open(f"{X}/pose.html", "w").write("\n".join(out) + "\n")
    print(f"page {X}/pose.html")


def main():
    cmd = sys.argv[1]
    if cmd == "frame":
        path, n, out = sys.argv[2], int(sys.argv[3]), sys.argv[4]
        w, h = size_of(path)
        fs = w * h * 3 // 2
        with open(path, "rb") as f:
            f.seek(fs * n)
            a = np.frombuffer(f.read(fs), np.uint8)
        im = full(rgb(a[:w * h].reshape(h, w), a[w * h:w * h * 5 // 4].reshape(h // 2, w // 2), a[w * h * 5 // 4:].reshape(h // 2, w // 2)), w, h)
        d = ImageDraw.Draw(im)
        for (x, y, bw, bh), col in ((HEAD, (255, 255, 0)), (BOX, (255, 0, 0))):
            d.rectangle((x, y, x + bw, y + bh), outline=col, width=3)
        im.resize((W // 2, H // 2), Image.LANCZOS).save(out, quality=85)
    elif cmd == "one":
        for path in sys.argv[2:]:
            s = numbers(path)
            print(os.path.basename(path), "X", s["X"], "at", s["at"], "d08", s["d08"], "Q", s["Q"], "JUMP" if s["jump"] else "clean", "| A9: J", s["J"], "R", s["R"], "P", s["P"])
    elif cmd == "pose":
        do_pose()
    elif cmd == "sheets":
        do_sheets()
    elif cmd == "page":
        do_page()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
