#!/usr/bin/env python3
"""post1129.py <label>: export and 5-frame strip of task #1129's clip (host CPU, through fasth3-cpu).

For each <name>.json in /home/smarton/fasth3/data/t1129/out/<label>/ without <name>.mp4 in the result folder: the
lossless frames are checked against the job's crc32, encoded with the one export line (x264 veryfast crf 17, 24 fps,
AAC 192k stereo, no sharpen), the strip (0/25/50/75/100%, as task #1122's strip1122.py picks them) is cut from the
export, the job's record is copied beside them and the lossless frames are deleted.
Run with `python -I` from another directory than the clips."""
import hashlib
import json
import os
import subprocess
import sys
import wave
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

R = Path("/home/smarton/fasth3/data/t1129/out")
OUT = Path("/home/smarton/fasth3/private/hyperflow-default")
W, H, FPS = 1344, 768, 24
X264 = "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv"
EXPORT = f"-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params {X264}"
FF, FP = "/usr/bin/ffmpeg", "/usr/bin/ffprobe"
TW, TH = 672, 384
FR = (0.0, 0.25, 0.5, 0.75, 0.999)


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL, **kw)


def font(sz):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def crc_file(path):
    crc = 0
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            crc = zlib.crc32(chunk, crc)
    return f"{crc:08x}"


def export(src, name, rec):
    raw, npy = src / f"{name}.yuv", src / f"{name}.aud.npy"
    n = int(rec["raw"]["shape"][0])
    assert rec["raw"]["shape"] == [n, H * 3 // 2, W] and rec["raw"]["dtype"] == "uint8", rec["raw"]
    assert raw.stat().st_size == n * H * 3 // 2 * W, raw.stat().st_size
    assert crc_file(raw) == rec["crc32"], "the lossless frames do not match the job's crc32"
    x = np.load(npy, allow_pickle=False).astype(np.float32)
    x = x.T if x.ndim == 2 and x.shape[0] <= 8 else x.reshape(len(x), -1)
    pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2")
    wav = src / f"{name}.wav"
    with wave.open(str(wav), "wb") as f:
        f.setnchannels(pcm.shape[1])
        f.setsampwidth(2)
        f.setframerate(int(rec["sampling_rate"]))
        f.writeframes(pcm.tobytes())
    clip, tmp = OUT / f"{name}.mp4", OUT / f".{name}.tmp.mp4"
    run([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", str(FPS), "-i", str(raw), "-i", str(wav),
         "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k", "-ac", "2", *EXPORT.split(), "-threads", "4", str(tmp)])
    p = run([FP, "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames",
             "-of", "csv=p=0", str(tmp)], capture_output=True, text=True)
    assert p.stdout.strip().startswith(f"{W},{H},{FPS}/1,{n}"), p.stdout
    os.replace(tmp, clip)
    return clip, n, [raw, npy, wav]


def strip(clip, n, out):
    idx = [min(n - 1, int(n * f)) for f in FR]
    sel = "+".join(f"eq(n\\,{i})" for i in idx)
    raw = run([FF, "-v", "error", "-i", str(clip), "-vf", f"select='{sel}',scale={TW}:{TH}", "-vsync", "0", "-f", "rawvideo",
               "-pix_fmt", "rgb24", "-threads", "4", "pipe:1"], capture_output=True).stdout
    k = len(raw) // (TW * TH * 3)
    assert k == len(set(idx)) == 5, (clip, k, idx)
    im = Image.new("RGB", (TW * 5 + 4 * 4, TH + 30), "black")
    d, f = ImageDraw.Draw(im), font(20)
    for j in range(k):
        im.paste(Image.frombytes("RGB", (TW, TH), raw[j * TW * TH * 3:(j + 1) * TW * TH * 3]), (j * (TW + 4), 30))
        d.text((j * (TW + 4) + 6, 4), f"{clip.stem}  {int(round(FR[j] * 100))}%  frame {idx[j]}/{n}"[:60], fill="white", font=f)
    tmp = out.with_suffix(".tmp.jpg")
    im.save(tmp, quality=92)
    os.replace(tmp, out)
    return idx


def main(label):
    src = R / label
    OUT.mkdir(parents=True, exist_ok=True)
    bad = 0
    for marker in sorted(src.glob(f"{label}-*.json")):
        name = marker.stem
        clip, still, kept = OUT / f"{name}.mp4", OUT / f"{name}.strip.jpg", OUT / f"{name}.json"
        rec = json.loads(marker.read_text())
        try:
            scratch, n = [], int(rec["raw"]["shape"][0])
            if not clip.exists():
                clip, n, scratch = export(src, name, rec)
            picks = strip(clip, n, still) if not still.exists() else None
            assert clip.exists() and still.exists(), (clip, still)
            if not kept.exists() or picks is not None:
                rec.update(clip=str(clip), clip_sha256=hashlib.sha256(clip.read_bytes()).hexdigest()[:16], strip=str(still),
                           strip_frames=picks, export=EXPORT + ", 24 fps, AAC 192k stereo, no sharpen, from the job's lossless frames")
                tmp = OUT / f".{name}.json.tmp"
                tmp.write_text(json.dumps(rec, indent=1))
                os.replace(tmp, kept)
            for f in scratch:
                f.unlink(missing_ok=True)
            print(f"POST1129 {name}: {clip} {still}", flush=True)
        except Exception as e:  # the lossless frames stay
            bad += 1
            print(f"POST1129 FAILED {name}: {type(e).__name__}: {e}", flush=True)
    return bad


if __name__ == "__main__":
    sys.exit(1 if main(sys.argv[1]) else 0)
