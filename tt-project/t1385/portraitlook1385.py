#!/usr/bin/env python3
"""portraitlook1385.py -> strip sheets of the four 10 s 768x1344 spot clips (ErosMax w2 and Mystic w3, seed 42, text-only
against frames in the prompt): the start picture and the frames bgkept.py reads (0, 25, 50, 75, 100% of the clip).
sheet.png: one row per clip. windows.png: the start picture and each clip's last frame with bgkept.py's band (the top 45%
of the frame) and the rule's two flicker windows drawn in. strip-*.png: one row at full sheet scale per clip.
CPU only; run through fasth3-cpu. Reads the x264 exports spot1385.py kept under out/LABEL/spot."""
import pathlib, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw

DATA = pathlib.Path("/home/smarton/fasth3/data/t1385")
OUT = pathlib.Path("/home/smarton/fasth3/private/blur-textonly/portrait")
W, H, S = 768, 1344, 2  # the clip's size and the sheet's reduction
CLIPS = (("w2", "zero", "ErosMax text-only"), ("w2", "one", "ErosMax frames in prompt"),
         ("w3", "zero", "Mystic text-only"), ("w3", "one", "Mystic frames in prompt"))
WINDOWS = (("sign text", 192, 160, 192), ("wall and shelf", 384, 560, 192))  # spot1385.py's, for 768x1344
BAND = 0.45  # bgkept.py's


def frames(mp4):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-i", str(mp4), "-f", "rawvideo", "-pix_fmt", "rgb24",
                          "pipe:1"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def small(a):
    return Image.fromarray(a).resize((W // S, H // S), Image.LANCZOS)


def marked(a):
    im = small(a)
    d = ImageDraw.Draw(im)
    d.line([(0, int(H * BAND) // S), (W // S, int(H * BAND) // S)], fill=(255, 0, 0), width=3)
    for _, x0, y0, s in WINDOWS:
        d.rectangle([x0 // S, y0 // S, (x0 + s) // S, (y0 + s) // S], outline=(255, 255, 0), width=3)
    return im


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    start = np.asarray(Image.open(DATA / "frames/ex4-first-768x1344.png").convert("RGB"))
    assert start.shape == (H, W, 3), start.shape
    cw, ch, pad = W // S, H // S, 8
    sheet = Image.new("RGB", (6 * (cw + pad), len(CLIPS) * (ch + pad)), (32, 32, 32))
    win = Image.new("RGB", ((1 + len(CLIPS)) * (cw + pad), ch + pad), (32, 32, 32))
    win.paste(marked(start), (0, 0))
    for row, (label, arm, name) in enumerate(CLIPS):
        f = frames(DATA / f"out/{label}/spot/{label}-ex4-10p-{arm}-s42.mp4")
        n = len(f)
        picks = [0] + [min(n - 1, int(n * q)) for q in (0.25, 0.5, 0.75, 0.999)]  # bgkept.py's frames
        strip = Image.new("RGB", (6 * (cw + pad), ch), (32, 32, 32))
        for col, a in enumerate([start] + [f[i] for i in picks]):
            strip.paste(small(a), (col * (cw + pad), 0))
        strip.save(OUT / f"strip-{label}-{arm}.png")
        sheet.paste(strip, (0, row * (ch + pad)))
        win.paste(marked(f[picks[-1]]), ((1 + row) * (cw + pad), 0))
        # how much each frame differs from the start picture inside and under the band, as mean |difference| in grey levels
        g = f[picks].astype(np.float32).mean(-1)
        g0 = start.astype(np.float32).mean(-1)
        b = int(H * BAND)
        print(f"{label} {arm} ({name}): frames {n}, read {picks}; mean |frame - start picture| top 45%: "
              + " ".join(f"{np.abs(x[:b] - g0[:b]).mean():.1f}" for x in g) + "; bottom 55%: "
              + " ".join(f"{np.abs(x[b:] - g0[b:]).mean():.1f}" for x in g), flush=True)
        # when the scene leaves the start picture: the first frames whose mean |frame - frame 0| passes 15, 30 and 45
        d = np.abs(f[:, ::4, ::4].astype(np.float32).mean(-1) - f[0, ::4, ::4].astype(np.float32).mean(-1)).mean((1, 2))
        step = np.abs(np.diff(f[:, ::4, ::4].astype(np.float32).mean(-1), axis=0)).mean((1, 2))
        print(f"  leaves the start picture: |frame - frame 0| passes 15/30/45 at frames "
              + "/".join(str(int(np.argmax(d > t))) if (d > t).any() else "never" for t in (15, 30, 45))
              + f"; at frames 8/16/24/32/48: " + " ".join(f"{d[i]:.1f}" for i in (8, 16, 24, 32, 48))
              + f"; largest frame-to-frame step {step.max():.1f} at frame {int(step.argmax()) + 1}; "
              f"mean step frames 60-242 {step[60:].mean():.2f}", flush=True)
    sheet.save(OUT / "sheet.png")
    win.save(OUT / "windows.png")
    print("rows: " + "; ".join(f"{i + 1} {c[2]}" for i, c in enumerate(CLIPS)) + ". columns: start picture, then 0/25/50/75/100%")
    print(f"wrote {OUT}/sheet.png {sheet.size}, windows.png {win.size}, strip-*.png")


if __name__ == "__main__":
    sys.exit(main())
