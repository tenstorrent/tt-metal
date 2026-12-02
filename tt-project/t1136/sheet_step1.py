#!/usr/bin/env python3
"""sheet_step1.py: frame sheets of step 1's four existing clips (main and ltx-rt, LightX2V and HyperFlow, ex4 seed 44).
start picture | frame 0 | frame 8 | frame 24 | frame 120 | frame 0 luma minus a faithful copy x16, whole frame and one
unscaled crop, as after1136.py's sheets. The main clips got the picture stretched to 1344x768, the ltx-rt clips the
cover crop (step1-main-align.txt), so each sheet prepares the picture the way its clip got it.
  sheet_step1.py   (no arguments; writes /home/smarton/fasth3/private/darkening/sheets/step1-NAME.png)
"""
import importlib.util
import os
import subprocess

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("fit1136", os.path.join(HERE, "fit1136.py"))
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)

O = "/home/smarton/fasth3/private/darkening/sheets"
CLIPS = "/home/smarton/fasth3/private/fine-noise/main-vs-ltx-rt/clips"
PICTURE = "/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/first.jpg"
W, H = 1344, 768
FRAMES = (0, 8, 24, 120)
CROP = (448, 512, 448, 256)


def frames(clip):
    sel = "+".join("eq(n\\,%d)" % i for i in FRAMES)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", "-i", clip, "-vf", "select='%s'" % sel, "-vsync",
                          "0", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], capture_output=True, check=True).stdout
    fs = W * H * 3 // 2
    return [np.frombuffer(raw[k * fs:(k + 1) * fs], np.uint8).reshape(H * 3 // 2, W) for k in range(len(raw) // fs)]


def rgb_of(frame):  # BT.601 limited range, chroma repeated (after1136.py's)
    y = (frame[:H].astype(np.float32) - 16.0) * (255.0 / 219.0)
    q = H // 4
    u, v = ((np.repeat(np.repeat(frame[H + i * q: H + (i + 1) * q].reshape(H // 2, W // 2), 2, 0), 2, 1)
             .astype(np.float32) - 128.0) * (255.0 / 224.0) for i in (0, 1))
    return np.clip(np.stack([y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u], -1).round(), 0,
                   255).astype(np.uint8)


def panel(rgb, text, size=None, crop=None):
    im = Image.fromarray(rgb)
    if crop:
        im = im.crop((crop[0], crop[1], crop[0] + crop[2], crop[1] + crop[3]))
    if size:
        im = im.resize(size, Image.LANCZOS)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 8 + 6 * len(text), 14), fill=(0, 0, 0))
    d.text((4, 2), text, fill=(255, 255, 255))
    return im


for name, prep in (("main-lx-ex4-s44", "stretch"), ("main-hf-ex4-s44", "stretch"),
                   ("ltxrt-box-lx-ex4-s44", "cover"), ("ltxrt-box-hf-ex4-s44", "cover")):
    src = Image.open(PICTURE).convert("RGB")
    start = np.asarray(src.resize((W, H), Image.LANCZOS) if prep == "stretch" else F.cover(src, W, H))
    raw = frames(os.path.join(CLIPS, name + ".mp4"))
    cols = [("start picture (%s)" % prep, start)] + [("frame %d" % i, rgb_of(f)) for i, f in zip(FRAMES, raw)]
    faithful = 16.0 + 219.0 / 255.0 * F.luma601(start)
    y0 = raw[0][:H].astype(np.float32)
    d = np.clip(128.0 + 16.0 * (y0 - faithful), 0, 255).astype(np.uint8)
    cols.append(("frame 0 luma - faithful copy, x16", np.stack([d] * 3, -1)))
    pw, ph = 448, 256
    out = Image.new("RGB", (pw * len(cols), ph * 2), (0, 0, 0))
    for k, (text, rgb) in enumerate(cols):
        out.paste(panel(rgb, text, size=(pw, ph)), (pw * k, 0))
        out.paste(panel(rgb, text + ", crop x%d y%d unscaled" % CROP[:2], crop=CROP), (pw * k, ph))
    path = os.path.join(O, "step1-" + name + ".png")
    out.save(path)
    print("%s: frame 0 mean Y minus a faithful copy %+.2f | sheet %s" % (name, float((y0 - faithful).mean()), path))
