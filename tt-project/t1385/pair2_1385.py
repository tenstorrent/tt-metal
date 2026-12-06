#!/usr/bin/env python3
"""pair2_1385.py [v2] [v3]: the rows of the readable portrait pair (task #1385, RULE-WIDER-2026-12-05.txt, the addition
of 22:38 PST 12-05). Per clip: flavor, seconds, K (bgkept.py's kept_min on a lossless x264 qp 0 file of the driver's raw
frames), W (the flicker of the two still windows on the raw yuv420p luma, frames 24 to the last, each pair's mean step
removed), the owl detail row, and one strips sheet a model (start picture, then frames at 0/25/50/75/100%).
Run as: tt-project/harness/bin/fasth3-cpu <python> -I tt-project/t1385/pair2_1385.py"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

OUT = Path("/home/smarton/fasth3/data/t1385/out")
SHEETS = Path("/home/smarton/fasth3/private/blur-textonly/portrait")
START = Path("/home/smarton/fasth3/data/t1385/frames/ex1-first-768x1344.png")
PY = "/home/smarton/fasth3/tt-metal/python_env/bin/python"
MODEL = {"v2": "ErosMax v1t", "v3": "Mystic v1tm025"}
STILL = (("store name letters", 96, 128, 192), ("MARKET sign text", 288, 288, 192))
OWL = ("the owl", 224, 928, 192)
W, H = 768, 1344


def lossless(label, token):
    yuv, mp4 = OUT / label / f"{label}-{token}.yuv", OUT / label / "pair2" / f"{label}-{token}.qp0.mp4"
    mp4.parent.mkdir(exist_ok=True)
    if not mp4.exists():
        tmp = mp4.with_suffix(".tmp.mp4")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-threads", "4", "-f", "rawvideo", "-pix_fmt", "yuv420p",
                        "-s", f"{W}x{H}", "-r", "24", "-i", str(yuv), "-c:v", "libx264", "-qp", "0", "-preset",
                        "ultrafast", "-pix_fmt", "yuv420p", "-an", str(tmp)], check=True)  # fmt: skip
        tmp.rename(mp4)
    return mp4


def kept(mp4):
    out = subprocess.run([PY, "-I", "/home/smarton/chat-run/bgkept.py", str(mp4)], capture_output=True, text=True, check=True)
    return json.loads(out.stdout.strip().splitlines()[-1])


def flicker(y, box):
    _, x0, y0, s = box
    win = y[24:, y0 : y0 + s, x0 : x0 + s].astype(np.float32)
    d = win[1:] - win[:-1]
    return float(np.abs(d - d.mean((1, 2), keepdims=True)).mean())


def detail(img):
    _, x0, y0, s = OWL
    a = img[y0 - 1 : y0 + s + 1, x0 - 1 : x0 + s + 1].astype(np.float32)
    blur = sum(a[1 + dy : 1 + dy + s, 1 + dx : 1 + dx + s] for dy in (-1, 0, 1) for dx in (-1, 0, 1)) / 9
    return float(np.abs(a[1:-1, 1:-1] - blur).mean())


def main():
    start = np.asarray(Image.open(START).convert("L"))
    lines = [f"start picture {START.name}: owl detail {detail(start):.2f} (PIL luma, full range)"]
    for label in sys.argv[1:] or ("v2", "v3"):
        rows, strips = {}, []
        for seed in (42, 43):
            for arm in ("zero", "one"):
                token = f"ex1-10p-{arm}-s{seed}"
                p = OUT / label / f"{label}-{token}.json"
                if not p.exists():
                    lines.append(f"{label} {token}: no clip")
                    continue
                r = json.loads(p.read_text())
                n = r["frames"]
                y = np.memmap(OUT / label / f"{label}-{token}.yuv", np.uint8, "r", shape=(n, H * 3 // 2, W))[:, :H]
                k = kept(lossless(label, token))
                row = {"flavor": r["prompt"][0]["ran"], "pictures": r["prompt"][0]["pictures_in_prompt"],
                       "render_s": r["render_s"], "first": r["first_clip_of_process"], "K": k["kept_min"],
                       "kept": [k.get(f"kept_{q}") for q in (25, 50, 75, 100)], "W": [flicker(y, b) for b in STILL],
                       "detail": [detail(y[i]) for i in (0, 24, 120, n - 1)], "crc32": r["crc32"]}  # fmt: skip
                rows[(seed, arm)] = row
                lines.append(f"{label} {MODEL[label]} seed {seed} {'text-only' if arm == 'zero' else 'tree request'}: "
                             f"{row['flavor']} pictures in prompt {row['pictures']}, {row['render_s']} s"
                             f"{' (first clip of the process)' if row['first'] else ''}, K {row['K']:.3f} "
                             f"(kept at 25/50/75/100% {' '.join('%.3f' % v for v in row['kept'])}), "
                             f"W letters {row['W'][0]:.3f} MARKET {row['W'][1]:.3f}, owl detail at 0/24/120/last "
                             f"{' '.join('%.2f' % v for v in row['detail'])}, crc32 {row['crc32']}")  # fmt: skip
                fr = [Image.open(START).convert("L")] + [Image.fromarray(np.asarray(y[round(q * (n - 1))])) for q in (0, 0.25, 0.5, 0.75, 1)]
                strip = Image.new("L", (6 * 196, 336 + 16), 0)
                for i, im in enumerate(fr):
                    strip.paste(im.resize((192, 336), Image.LANCZOS), (i * 196, 16))
                ImageDraw.Draw(strip).text((2, 2), f"{label} seed {seed} {'text-only (key 0)' if arm == 'zero' else 'tree request (key 1)'}: start picture, 0, 25, 50, 75, 100%", fill=255)
                strips.append(strip)
        for seed in (42, 43):
            if (seed, "zero") in rows and (seed, "one") in rows:
                t, f = rows[(seed, "zero")], rows[(seed, "one")]
                lines.append(f"{label} seed {seed} lines: (b) K text {t['K']:.3f} against tree {f['K']:.3f}, line {0.97 * f['K']:.3f}: "
                             f"{'holds' if t['K'] >= 0.97 * f['K'] else 'MISS'}; (c) "
                             + "; ".join(f"W {b[0]} text {t['W'][i]:.3f} against tree {f['W'][i]:.3f}, line {1.03 * f['W'][i]:.3f}: "
                                         f"{'holds' if t['W'][i] <= 1.03 * f['W'][i] else 'MISS'}" for i, b in enumerate(STILL)))  # fmt: skip
        if strips:
            sheet = Image.new("L", (strips[0].width, sum(s.height for s in strips)), 0)
            for i, s in enumerate(strips):
                sheet.paste(s, (0, i * s.height))
            sheet.save(SHEETS / f"pair2-{label}-strips.png")
            lines.append(f"{label} strips: {SHEETS / f'pair2-{label}-strips.png'}")
    text = "\n".join(lines) + "\n"
    (SHEETS / "pair2-TABLE.txt").write_text(text)
    (Path(__file__).parent / "evidence" / "pair2-TABLE.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
