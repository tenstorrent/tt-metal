#!/usr/bin/env python3
"""t1029: the files for the user's folder from the reference frames and the device dump. CPU only (ffmpeg, libx264).

  deliver1029.py clips --ref DIR --dump DIR --tag dev4a --out DIR [--crop x,y,w,h] [--suffix 4s] [--left NAME]
      reference-<suffix>.mp4 and device-<suffix>.mp4 (each with its own sound), side-by-side-<suffix>.mp4 (reference
      left, device right, labelled, 1280 wide, no sound), face-crop-2x-<suffix>.mp4 (the crop at 2x, both sides),
      psnr-<suffix>.csv and .png (per frame, device against reference: Y plane and RGB).
      --ref-name picks <name>.rgb.npy / <name>.audio.npy in --ref (default ref).
  deliver1029.py strip --a FILE --b FILE --frames 140,145,150,155,160 --crop x,y,w,h --out FILE.png [--labels A,B]
      one png: the crop at 2x for the frames listed, clip a on the top row and clip b below.

The device frames are the ones the device handed back before the mp4 export (planar yuv420, BT.601 limited), turned
to RGB by swscale; the reference frames are the torch decode's RGB.
"""
import argparse
import json
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from cmp1029 import load_clip, psnr

FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def write_wav(path, audio, rate):
    a = np.asarray(audio, dtype=np.float32)
    if a.ndim == 1:
        a = a[None]
    if a.shape[0] > a.shape[1]:
        a = a.T
    pcm = (np.clip(a, -1, 1) * 32767.0).astype("<i2").T.copy()  # (samples, channels)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(pcm.shape[1])
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(pcm.tobytes())


def encode(frames, path, fps, wav=None, crf=18):
    """RGB frames (F, H, W, 3) -> mp4 (libx264, yuv420p)."""
    f, h, w, _ = frames.shape
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-r", str(fps),
           "-i", "-"]
    if wav:
        cmd += ["-i", str(wav), "-c:a", "aac", "-b:a", "160k", "-shortest"]
    cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p", "-threads", "4",
            "-movflags", "+faststart", str(path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    p.stdin.write(np.ascontiguousarray(frames).tobytes())
    p.stdin.close()
    assert p.wait() == 0, cmd


def label(im, text, size=18):
    d = ImageDraw.Draw(im)
    font = ImageFont.truetype(FONT, size)
    box = d.textbbox((8, 6), text, font=font)
    d.rectangle((box[0] - 4, box[1] - 3, box[2] + 4, box[3] + 3), fill=(0, 0, 0))
    d.text((8, 6), text, fill=(255, 255, 255), font=font)
    return im


def side(left, right, names, width=640, crop=None, zoom=2):
    out = []
    for i in range(min(len(left), len(right))):
        tiles = []
        for fr, name in ((left[i], names[0]), (right[i], names[1])):
            im = Image.fromarray(fr)
            if crop:
                x, y, w, h = crop
                im = im.crop((x, y, x + w, y + h)).resize((w * zoom, h * zoom), Image.LANCZOS)
            else:
                hh = int(round(im.height * width / im.width / 2)) * 2
                im = im.resize((width, hh), Image.LANCZOS)
            tiles.append(label(im, f"{name}  f{i}", 14 if crop else 18))
        canvas = Image.new("RGB", (tiles[0].width * 2, tiles[0].height))
        canvas.paste(tiles[0], (0, 0))
        canvas.paste(tiles[1], (tiles[0].width, 0))
        if canvas.width % 2 or canvas.height % 2:
            canvas = canvas.crop((0, 0, canvas.width // 2 * 2, canvas.height // 2 * 2))
        out.append(np.asarray(canvas))
    return np.stack(out)


def cmd_clips(a):
    ref, dump, out = Path(a.ref), Path(a.dump), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    sfx = a.suffix
    meta = {}
    for line in (dump / "results.jsonl").read_text().splitlines():
        r = json.loads(line)
        if r.get("tag") == a.tag:
            meta = r
    fps = int(meta.get("fps", 24))
    rate = int(meta.get("sampling_rate", 32000))
    ry, rr = load_clip(ref / f"{a.ref_name}.rgb.npy")
    dy, dr = load_clip(dump / f"{a.tag}.yuv.npy")
    n = min(len(rr), len(dr))
    tmp = out / ".tmp1029"
    tmp.mkdir(exist_ok=True)
    wav = None
    if (ref / f"{a.ref_name}.audio.npy").exists():
        wav = tmp / "ref.wav"
        write_wav(wav, np.load(ref / f"{a.ref_name}.audio.npy"), rate)
    encode(rr, out / f"{a.left_file}-{sfx}.mp4", fps, wav)
    shutil.copyfile(dump / f"{a.tag}.mp4", out / f"device-{sfx}.mp4")
    names = (a.left, "device dense (blx04)")
    encode(side(rr[:n], dr[:n], names), out / f"side-by-side-{sfx}.mp4", fps, crf=20)
    if a.crop:
        crop = [int(x) for x in a.crop.split(",")]
        encode(side(rr[:n], dr[:n], names, crop=crop), out / f"face-crop-2x-{sfx}.mp4", fps, crf=14)
    py, pr = psnr(ry[:n], dy[:n]), psnr(rr[:n], dr[:n])
    name = "psnr.csv" if a.main else f"psnr-{sfx}.csv"
    (out / name).write_text("frame,psnr_y_db,psnr_rgb_db\n" + "".join(f"{i},{py[i]:.3f},{pr[i]:.3f}\n" for i in range(n)))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=110)
    ax.plot(py, label="Y plane")
    ax.plot(pr, label="RGB")
    ax.set_xlabel("frame")
    ax.set_ylabel("PSNR, dB")
    ax.set_title(f"device against {a.left}, per frame ({sfx})")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / name.replace(".csv", ".png"))
    shutil.rmtree(tmp)
    print(json.dumps({"frames": n, "fps": fps, "psnr_y_mean": round(float(py.mean()), 2), "psnr_y_min": round(float(py.min()), 2),
                      "psnr_rgb_mean": round(float(pr.mean()), 2), "out": str(out)}))


def cmd_crop(a):
    """The 2x crop pair alone (left: --a FILE or --ref/--ref-name, right: the device clip of --dump/--tag) -> --out (mp4)."""
    _, rr = load_clip(a.a if a.a else Path(a.ref) / f"{a.ref_name}.rgb.npy")
    _, dr = load_clip(Path(a.dump) / f"{a.tag}.yuv.npy")
    n = min(len(rr), len(dr))
    crop = [int(x) for x in a.crop.split(",")]
    encode(side(rr[:n], dr[:n], (a.left, "device dense (blx04)"), crop=crop, zoom=a.zoom), Path(a.out), 24, crf=14)
    print(f"{a.out}: {n} frames, crop {crop}")


def cmd_strip(a):
    crop = [int(x) for x in a.crop.split(",")]
    x, y, w, h = crop
    frames = [int(v) for v in a.frames.split(",")]
    labels = a.labels.split(",") if a.labels else ["a", "b"]
    firsts = [int(v) for v in a.firsts.split(",")] if a.firsts else [0, 0]  # clip frame number of each file's frame 0
    rows = []
    for src, name, f0 in zip([a.a, a.b] if a.b else [a.a], labels, firsts):
        _, rgb = load_clip(src)
        tiles = [label(Image.fromarray(rgb[i - f0]).crop((x, y, x + w, y + h)).resize((w * a.zoom, h * a.zoom), Image.LANCZOS),
                       f"{name} f{i}", 13) for i in frames if 0 <= i - f0 < len(rgb)]
        row = Image.new("RGB", (sum(t.width for t in tiles), tiles[0].height))
        for k, t in enumerate(tiles):
            row.paste(t, (k * t.width, 0))
        rows.append(row)
    canvas = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)))
    for k, r in enumerate(rows):
        canvas.paste(r, (0, k * r.height))
    canvas.save(a.out)
    print(f"{a.out}: {canvas.size}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["clips", "strip", "crop"])
    p.add_argument("--ref")
    p.add_argument("--ref-name", default="ref")
    p.add_argument("--dump")
    p.add_argument("--tag", default="dev4a")
    p.add_argument("--suffix", default="4s")
    p.add_argument("--left", default="torch reference (fp32)")
    p.add_argument("--left-file", default="reference")
    p.add_argument("--main", action="store_true", help="name the csv psnr.csv")
    p.add_argument("--crop")
    p.add_argument("--zoom", type=int, default=2)
    p.add_argument("--a")
    p.add_argument("--b")
    p.add_argument("--frames")
    p.add_argument("--labels")
    p.add_argument("--firsts", help="strip: clip frame number of the first frame of a and of b, e.g. 119,0")
    p.add_argument("--out")
    a = p.parse_args()
    {"clips": cmd_clips, "strip": cmd_strip, "crop": cmd_crop}[a.cmd](a)


if __name__ == "__main__":
    main()
