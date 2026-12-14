"""t1870 (copy of t1809 exp1809.py, seed 42 only), ON the box, CPU only: write each raw clip (frames.yuv + audio.npy of a job's out folder) as an mp4 with the
tree's own exporter, and the look grids of each pair from the raw frames.
Use: exp1809.py <tree> <out dir of the tree's arms> <dst dir> <as served>:<arm> ..."""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

TREE, OUT, DST = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
PAIRS = [p.split(":") for p in sys.argv[4:]]
spec = importlib.util.spec_from_file_location("video1809", f"{TREE}/models/tt_dit/utils/video.py")
video = importlib.util.module_from_spec(spec)
sys.modules["video1809"] = video
spec.loader.exec_module(video)
W, H = 1344, 768
SEEDS = (int(__import__("os").environ.get("T1870_SEED", "42")),)  # 43, 44: the seeds job
FONT = ImageFont.load_default(size=18)


def clip(arm, seed):
    a = np.memmap(OUT / arm / f"s{seed}" / "frames.yuv", dtype=np.uint8, mode="r")
    n = a.size // (W * H * 3 // 2)
    return a[: n * W * H * 3 // 2].reshape(n, H * 3 // 2, W)


def rgb_of(fr):
    """One stored frame (planar yuv420, BT.601, tv range) to RGB uint8 at 672x384."""
    y = fr[:H].astype(np.float32).reshape(H // 2, 2, W // 2, 2).mean((1, 3))
    u = fr[H:H + H // 4].reshape(H // 2, W // 2).astype(np.float32) - 128.0
    v = fr[H + H // 4:].reshape(H // 2, W // 2).astype(np.float32) - 128.0
    c, k = (y - 16.0) * (255.0 / 219.0), 255.0 / 224.0
    rgb = np.stack([c + 1.402 * k * v, c - 0.344136 * k * u - 0.714136 * k * v, c + 1.772 * k * u], -1)
    return Image.fromarray(np.clip(rgb + 0.5, 0, 255).astype(np.uint8))


def tag(img, text):
    d = ImageDraw.Draw(img)
    box = d.textbbox((6, 4), text, font=FONT)
    d.rectangle((box[0] - 4, box[1] - 3, box[2] + 4, box[3] + 3), fill=(0, 0, 0))
    d.text((6, 4), text, fill=(255, 255, 255), font=FONT)
    return img


def grid(base, arm, seed, frames, path, names):
    a, b = clip(base, seed), clip(arm, seed)
    sheet = Image.new("RGB", (2 * 672, len(frames) * 384))
    for i, f in enumerate(frames):
        f = min(f, len(a) - 1, len(b) - 1)
        sheet.paste(tag(rgb_of(a[f]), f"{names[0]} s{seed} f{f}"), (0, i * 384))
        sheet.paste(tag(rgb_of(b[f]), f"{names[1]} s{seed} f{f}"), (672, i * 384))
    sheet.save(path, quality=88)


DST.mkdir(parents=True, exist_ok=True)
for base, arm in PAIRS:
    for seed in SEEDS:
        for x in (base, arm):
            dst = DST / f"{x}-s{seed}.mp4"
            if dst.exists() and dst.stat().st_size > 0:
                continue
            y = np.ascontiguousarray(clip(x, seed))
            wav = torch.from_numpy(np.load(OUT / x / f"s{seed}" / "audio.npy"))
            tmp = DST / f"{x}-s{seed}.tmp.mp4"
            video.export_video_audio_yuv(y, str(tmp), fps=24, audio=video.Audio(waveform=wav, sampling_rate=32000))
            tmp.rename(dst)
            print("EXP", x, seed, len(y), dst.stat().st_size, flush=True)
        names = (base, arm)
        grid(base, arm, seed, (8, 60, 120, 180, 240), DST / f"look-{base}-{arm}-s{seed}.jpg", names)
        grid(base, arm, seed, (24, 235), DST / f"look2-{base}-{arm}-s{seed}.jpg", names)
        print("GRID", base, arm, seed, flush=True)
print("EXP DONE", flush=True)
