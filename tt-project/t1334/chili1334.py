#!/usr/bin/env python3
"""t1334 Chili read, second views and sheets (rule: RULE-MYSTIC-ADD-2.txt).

  common OUT.jsonl      still-pixel flicker of each of our clips and of Chili's on the still set the two
                        share (view v1), beside each clip's own still set (perframe.py's figure, MARGIN=16)
  sheet OUTDIR          2x fur crops (BOX 100,330,320,240) at frames 8, 24, 120: Chili beside Console and
                        our arms, one sheet per seed

Reads clips only; writes under the blur-mystic folder. Same loading and still set as chat-run/perframe.py."""
import json, os, subprocess, sys, tempfile
import numpy as np
from PIL import Image, ImageDraw

B1 = "/home/smarton/chat-run/cb/b1"
R = "/home/smarton/fasth3/private/blur-mystic"
M = 16
SEEDS = (44, 42, 43)
BOX = (100, 330, 320, 240)


def ours(seed):
    d = "v1tm025-ex4s-10-1344x768-f8-eu-s44" if seed == 44 else "v1tm025-ex4s-10-f8-eu-s%d" % seed
    return [
        ("D one pass 8", "%s/clips/%s.mp4" % (R, d)),
        ("C 8+3", "%s/clips/v1tm025-ex4s-10-f8-2p-s%d.mp4" % (R, seed)),
        ("A 8+4", "%s/clips/v1tm025-ex4s-10-f8r4-2p-s%d.mp4" % (R, seed)),
        ("F fl 4+3", "%s/clips/v1tm025-ex4fl-10-f4-2p-s%d.mp4" % (R, seed)),
        ("chat my", "%s/my-s%d.mp4" % (B1, seed)),
        ("Console", "%s/ttc-s%d.mp4" % (B1, seed)),
    ]


def blur(a, k=5):
    c = np.cumsum(np.cumsum(np.pad(a, ((k, 0), (k, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def load(c):
    s = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "json", c], capture_output=True, text=True).stdout)["streams"][0]
    w, h = int(s["width"]), int(s["height"])
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", c, "-vf", "extractplanes=y", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
    n = len(raw) // (w * h)
    return np.frombuffer(raw, np.uint8)[:n * w * h].reshape(n, h, w)[:, M:-M, M:-M]


def still(Y):
    return np.abs(blur(Y[24].astype(np.float32)) - blur(Y[8].astype(np.float32))) < 3


def flicker(Y, mask):
    return float(np.mean([np.abs(Y[i + 1].astype(np.float32) - Y[i].astype(np.float32))[mask].mean() for i in range(24, len(Y) - 1, 4)]))


def common(out):
    with open(out, "w") as f:
        for seed in SEEDS:
            Yc = load("%s/chili-s%d.mp4" % (B1, seed)); sc = still(Yc)
            for name, clip in ours(seed):
                if not os.path.exists(clip):
                    continue
                Yo = load(clip)
                if Yo.shape[1:] != Yc.shape[1:]:
                    f.write(json.dumps({"seed": seed, "arm": name, "skip": "size differs"}) + "\n"); continue
                so = still(Yo); both = sc & so
                row = {"seed": seed, "arm": name, "clip": os.path.basename(clip),
                       "own_still": round(100 * float(so.mean()), 1), "own_flicker": round(flicker(Yo, so), 3),
                       "chili_still": round(100 * float(sc.mean()), 1), "chili_flicker": round(flicker(Yc, sc), 3),
                       "common_still": round(100 * float(both.mean()), 1)}
                if both.mean() >= 0.05:
                    row["common_flicker"] = round(flicker(Yo, both), 3); row["chili_common_flicker"] = round(flicker(Yc, both), 3)
                f.write(json.dumps(row) + "\n"); f.flush()
                del Yo


def crops(clip, tmp):
    x, y, w, h = BOX
    pat = os.path.join(tmp, "f%d.png")
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", clip, "-vf", "select='eq(n,8)+eq(n,24)+eq(n,120)',crop=%d:%d:%d:%d,scale=%d:%d:flags=lanczos" % (w, h, x, y, 2 * w, 2 * h), "-vsync", "0", pat], check=True)
    return [Image.open(pat % i).convert("RGB").copy() for i in (1, 2, 3)]


def sheet(outdir):
    os.makedirs(outdir, exist_ok=True)
    x, y, w, h = BOX
    for seed in SEEDS:
        rows = [("Chili", "%s/chili-s%d.mp4" % (B1, seed))] + [r for r in ours(seed) if os.path.exists(r[1])]
        rows = [rows[0], rows[-1]] + rows[1:-1]  # Chili, Console, then ours
        lab = 110
        im = Image.new("RGB", (lab + 3 * (2 * w + 4), 16 + len(rows) * (2 * h + 4)), "white")
        d = ImageDraw.Draw(im)
        for j, fr in enumerate((8, 24, 120)):
            d.text((lab + j * (2 * w + 4) + 4, 2), "frame %d" % fr, fill="black")
        for i, (name, clip) in enumerate(rows):
            with tempfile.TemporaryDirectory() as tmp:
                cs = crops(clip, tmp)
            d.text((2, 16 + i * (2 * h + 4) + 4), "%s s%d" % (name, seed), fill="black")
            for j, c in enumerate(cs):
                im.paste(c, (lab + j * (2 * w + 4), 16 + i * (2 * h + 4)))
        im.save(os.path.join(outdir, "chili-fur-s%d.jpg" % seed), quality=92)


if __name__ == "__main__":
    {"common": common, "sheet": sheet}[sys.argv[1]](sys.argv[2])
