"""Export before/after (task 2075): the raw frames and the sound of one clip through the tree's own export
(models/tt_dit/utils/video.py export_video_audio_yuv) at its default and with the existing keys LTX_EXPORT_PRESET and
LTX_EXPORT_CRF.  Per arm: the x264 settings found in the file, the 17-frame rows of the decoded picture, luma PSNR to
the raw frames, and sha256 of the sound packets and of the decoded sound.
Use: export2075.py <clip.yuv> <audio.npy> <sampling rate> <out dir> <tag> [arm ...]   arm = name[:PRESET[:CRF]]"""
import hashlib
import os
import subprocess
import sys

import numpy as np
import torch

from models.tt_dit.utils import video

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 1344, 768
FS = W * H * 3 // 2
yuv, aud, sr, out, tag = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4], sys.argv[5]
arms = sys.argv[6:] or ["default", "veryfast23:veryfast", "veryfast20:veryfast:20"]
os.makedirs(out, exist_ok=True)
frames = np.fromfile(yuv, dtype=np.uint8).reshape(-1, H * 3 // 2, W)
wave = torch.from_numpy(np.load(aud).astype(np.float32))
print(f"{tag}: {frames.shape[0]} frames, sound {tuple(wave.shape)} at {sr} Hz")


def sh(*cmd):
    return subprocess.run(cmd, check=True, capture_output=True).stdout


for arm in arms:
    name, *rest = arm.split(":")
    for k in ("LTX_EXPORT_PRESET", "LTX_EXPORT_CRF", "LTX_EXPORT_LOSSLESS"):
        os.environ.pop(k, None)
    if rest:
        os.environ["LTX_EXPORT_PRESET"] = rest[0]
    if len(rest) > 1:
        os.environ["LTX_EXPORT_CRF"] = rest[1]
    mp4 = f"{out}/{tag}-{name}.mp4"
    video.export_video_audio_yuv(frames, mp4, fps=24, audio=video.Audio(waveform=wave, sampling_rate=sr))
    dec = f"{out}/{tag}-{name}.dec.yuv"
    sh("ffmpeg", "-v", "error", "-y", "-i", mp4, "-an", "-f", "rawvideo", "-pix_fmt", "yuv420p", dec)
    d = np.memmap(dec, np.uint8, "r")
    n = min(d.size // FS, frames.shape[0])
    ps = []
    for i in range(n):
        x = frames[i, :H].astype(np.float32).ravel()
        y = np.asarray(d[i * FS : i * FS + W * H]).astype(np.float32)
        ps.append(10 * np.log10(255.0**2 / max(float(((x - y) ** 2).mean()), 1e-9)))
    rows = sh(sys.executable, f"{HERE}/phase17.py", "--brief", dec).decode().strip()
    os.remove(dec)
    pk = (
        sh("ffmpeg", "-v", "error", "-i", mp4, "-map", "0:a", "-c", "copy", "-f", "hash", "-hash", "sha256", "-")
        .decode()
        .strip()
    )
    pcm = hashlib.sha256(sh("ffmpeg", "-v", "error", "-i", mp4, "-vn", "-f", "s16le", "-")).hexdigest()
    opts = subprocess.run(
        f"strings -n 20 {mp4} | grep -m1 -o 'options:.*'", shell=True, capture_output=True
    ).stdout.decode()
    keep = " ".join(
        p
        for p in opts.split()
        if p.split("=")[0] in ("cabac", "deblock", "me", "subme", "bframes", "mbtree", "crf", "aq")
    )
    print(
        f"== {tag} {name}: keys {dict((k, os.environ[k]) for k in ('LTX_EXPORT_PRESET', 'LTX_EXPORT_CRF') if k in os.environ)} "
        f"{os.path.getsize(mp4)} bytes; x264 {keep}"
    )
    print(rows)
    print(f"   luma PSNR to the raw frames: mean {np.mean(ps):.2f} dB, min {np.min(ps):.2f} dB")
    print(f"   sound packets {pk}  decoded sound sha256 {pcm[:16]}")
    print(f"   file sha256 {hashlib.sha256(open(mp4, 'rb').read()).hexdigest()}")
