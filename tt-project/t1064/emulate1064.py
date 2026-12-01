#!/usr/bin/env python3
"""emulate1064.py: step 2 of task 1064 (CPU only). Post-steps applied to our two control clips' raw frames.

  emulate1064.py fit                  the blur width that brings our fur's 1-3 px amount A down to Chili's
  emulate1064.py build SIGMA [ARM..]  the arms below, each with and without grain, as lossless clips in ARMS
  emulate1064.py psnr                 PSNR of each arm's luma against the control's (first pass only)

Source: the raw yuv420p frames of task 1062's in-job control (10Eros-Max Turbo, 8 forwards, all 8 dense, exact math,
Euler, 1344x768, 243 frames, 24 fps, hedgehog, seeds 42 and 43). Nothing is rendered here.
Arms (frames are blended as they are stored, in gamma-coded YUV, as a player or ffmpeg's frame blenders would):
  ctl       the control's frames unchanged
  rt-blend  2:3 re-time by linear blend: the 243 frames are read as 16 fps and 3 frames are made from every 2,
            out[3m] = s[2m], out[3m+1] = 1/3 s[2m] + 2/3 s[2m+1], out[3m+2] = 2/3 s[2m+1] + 1/3 s[2m+2]
  rt-mi     the same 2:3 re-time by ffmpeg minterpolate (motion-compensated, its default settings)
  blend3    each frame the mean of itself and its two neighbours (motion not slowed)
  soft      each frame blurred by a Gaussian of SIGMA px (luma; chroma at half): less detail by construction
The two re-timed arms keep the first 243 output frames: they show the first 6.75 s of our clip with every motion
1.5 times slower. The true arm of that kind would be a render at 16 frames a second.
Grain: ffmpeg noise=c0s=4:c0f=t (luma, strength 4, new in every frame) on the arm's frames, before the encode.
export: x264 qp 0 (lossless), no sharpen, no scaling: every clip here.
"""
import os
import subprocess
import sys

if not sys.flags.isolated:
    os.execv(sys.executable, [sys.executable, "-I"] + sys.argv)
sys.dont_write_bytecode = True

import numpy as np
from scipy import ndimage

FFMPEG = "/usr/bin/ffmpeg"
W, H, N = 1344, 768, 243
FRAME = W * H * 3 // 2
SRC = "/home/smarton/fasth3/data/t1062/out/044720054576-turbo-ra/frames/turbo-exact-8f-1344x768-dense-ctl-c4-s%d.yuv"
ARMS = "/home/smarton/fasth3/data/t1064/arms"
SEEDS = (42, 43)
FUR = {42: (330, 510), 43: (300, 492)}       # our fur windows, 128x128
CHILI_A = {42: 3.27, 43: 3.02}               # Chili's fur amount A of the 1-3 px band (step 1)
GRAIN = "noise=c0s=4:c0f=t"
X264 = ["-c:v", "libx264", "-preset", "veryfast", "-qp", "0", "-pix_fmt", "yuv420p", "-threads", "2", "-an"]


def src(seed):
    return np.memmap(SRC % seed, np.uint8, "r").reshape(N, FRAME)


def box3(a):
    return ndimage.uniform_filter(a, size=(1, 3, 3), mode="nearest")


def fit():
    for seed in SEEDS:
        x, y = FUR[seed]
        m = 16
        luma = src(seed)[::6, : W * H].reshape(-1, H, W)[:, y - m:y + 128 + m, x - m:x + 128 + m].astype(np.float32)
        for sigma in (0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0):
            f = ndimage.gaussian_filter(luma, (0, sigma, sigma), mode="nearest") if sigma else luma
            b1 = (f - box3(f))[:, m:-m, m:-m]
            print("seed %d sigma %.1f: fur A %.2f (Chili's %.2f)" % (seed, sigma, float(np.sqrt((b1 ** 2).mean())), CHILI_A[seed]), flush=True)


def planes(frame):
    y = frame[: W * H].reshape(H, W)
    u = frame[W * H: W * H * 5 // 4].reshape(H // 2, W // 2)
    v = frame[W * H * 5 // 4:].reshape(H // 2, W // 2)
    return y, u, v


def frames_of(arm, seed, sigma):
    s = src(seed)
    f32 = lambda i: s[i].astype(np.float32)
    for j in range(N):
        if arm == "ctl":
            out = s[j]
        elif arm == "rt-blend":
            m, r = divmod(j, 3)
            out = s[2 * m] if r == 0 else (f32(2 * m) + 2 * f32(2 * m + 1)) / 3 if r == 1 else (2 * f32(2 * m + 1) + f32(2 * m + 2)) / 3
        elif arm == "blend3":
            out = (f32(max(j - 1, 0)) + f32(j) + f32(min(j + 1, N - 1))) / 3
        elif arm == "soft":
            y, u, v = planes(s[j])
            out = np.concatenate([ndimage.gaussian_filter(p.astype(np.float32), sg, mode="nearest").ravel()
                                  for p, sg in ((y, sigma), (u, sigma / 2), (v, sigma / 2))])
        yield np.clip(np.rint(out), 0, 255).astype(np.uint8).tobytes() if out.dtype != np.uint8 else out.tobytes()


def build(sigma, arms):
    os.makedirs(ARMS, exist_ok=True)
    for arm in arms:
        for seed in SEEDS:
            plain, grain = ("%s/%s%s-s%d.mp4" % (ARMS, arm, g, seed) for g in ("", "-grain"))
            if os.path.exists(plain) and os.path.exists(grain):
                print("have", arm, seed, flush=True)
                continue
            tmp = [p[:-4] + ".tmp.mp4" for p in (plain, grain)]
            raw = ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "%dx%d" % (W, H)]
            if arm == "rt-mi":   # 164 source frames at 16 fps -> 24 fps, the first 243 kept
                head = raw + ["-r", "16", "-t", "10.25", "-i", SRC % seed]
                chain = "[0:v]minterpolate=fps=24,split[a][b];[b]%s[g]" % GRAIN
            else:
                head = raw + ["-r", "24", "-i", "pipe:0"]
                chain = "[0:v]split[a][b];[b]%s[g]" % GRAIN
            cmd = [FFMPEG, "-v", "error", "-y", *head, "-filter_complex", chain,
                   "-map", "[a]", "-frames:v", str(N), *X264, tmp[0], "-map", "[g]", "-frames:v", str(N), *X264, tmp[1]]
            if arm == "rt-mi":
                subprocess.run(cmd, check=True)
            else:
                p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
                for b in frames_of(arm, seed, sigma):
                    p.stdin.write(b)
                p.stdin.close()
                if p.wait():
                    sys.exit("ffmpeg failed for %s seed %d" % (arm, seed))
            for t, o in zip(tmp, (plain, grain)):
                os.rename(t, o)
            print("built", arm, seed, flush=True)


def luma(path):
    raw = subprocess.run([FFMPEG, "-v", "error", "-threads", "2", "-i", path, "-f", "rawvideo", "-pix_fmt", "yuv420p", "pipe:1"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, FRAME)[:, : W * H]


def psnr():
    for seed in SEEDS:
        ref = src(seed)[:, : W * H]
        for name in sorted(os.listdir(ARMS)):
            if not name.endswith("-s%d.mp4" % seed) or ".tmp" in name:
                continue
            x = luma(os.path.join(ARMS, name))
            v = []
            for i in range(len(x)):
                mse = float(np.mean((x[i].astype(np.float32) - ref[i].astype(np.float32)) ** 2))
                v.append(99.0 if mse == 0 else 10 * np.log10(255.0 ** 2 / mse))
            print("PSNR %s: mean %.2f dB, lowest frame %.2f dB (luma, against the control's same-numbered frame)" % (name, np.mean(v), np.min(v)), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "fit":
        fit()
    elif sys.argv[1] == "build":
        build(float(sys.argv[2]), sys.argv[3:] or ["ctl", "blend3", "rt-blend", "soft", "rt-mi"])
    elif sys.argv[1] == "psnr":
        psnr()
    else:
        sys.exit(__doc__)
