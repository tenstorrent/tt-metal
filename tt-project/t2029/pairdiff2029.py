#!/usr/bin/env python3
"""Task 2029: playable pairs of a sparse arm's clip beside dense with difference videos. CPU only (fasth3-cpu).

  pairdiff2029.py <seed> <arm> <label>

Reads the lossless frames task 2011's tool reads (T2011_OUT/<arm>/s<seed>/frames.yuv) and writes into T2011_PRIV:
  pair-diff-D-vs-<arm>-s<seed>.mp4               dense left, arm right; under each its change from the frame before
  pair-diff-D-vs-<arm>-s<seed>-f000-023-slow.mp4 the first 24 frames of the same at 4 frames a second, no sound
  diff-<arm>-minus-D-s<seed>.mp4                 |arm - dense| of the same frame
Every difference is of Y, times 8, grey. All files are 1280 px wide.
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "t2011"))
import analyze2011 as a  # noqa: E402  (frames, labels and the frozen-masks rule of task 2011)

GAIN = 8
TMP = Path(os.environ.get("TMPDIR", "/home/smarton/fasth3/data/t2029/tmp"))
RAW = ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{a.W}x{a.H}"]
X264 = ["-c:v", "libx264", "-crf", "14", "-preset", "medium", "-pix_fmt", "yuv420p"]
FF = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-threads", "4"]


def grey(path, frames):
    """Write Y frames as a grey yuv420 stream."""
    uv = np.full((a.H // 2, a.W), 128, np.uint8).tobytes()
    with open(path, "wb") as f:
        for y in frames:
            f.write(y.tobytes())
            f.write(uv)


def boosted(x, y):
    return np.minimum(np.abs(x.astype(np.int16) - y.astype(np.int16)) * GAIN, 255).astype(np.uint8)


def change(clip):
    """|Y[t] - Y[t-1]| x GAIN per frame; frame 0 has no frame before it and is black."""
    yield np.zeros((a.H, a.W), np.uint8)
    for t in range(1, a.N):
        yield boosted(clip[t, :a.H], clip[t - 1, :a.H])


def main(seed, arm, label):
    seed = int(seed)
    a.frozen(seed)
    cd, ca = a.clip(a.DENSE, seed), a.clip(arm, seed)
    src = [str(a.OUT / k / f"s{seed}" / "frames.yuv") for k in (a.DENSE, arm)]
    tmp = [TMP / f"pairdiff-{k}-s{seed}-{os.getpid()}.yuv" for k in ("d", "a", "x")]
    lab = [a.PRIV / f"label{i}-{arm}-s{seed}-{os.getpid()}.png" for i in (1, 2, 3)]
    try:
        grey(tmp[0], change(cd))
        grey(tmp[1], change(ca))
        grey(tmp[2], (boosted(ca[t, :a.H], cd[t, :a.H]) for t in range(a.N)))
        a.strip([f"D: all dense, seed {seed}", f"{arm}: {label}"], 2 * a.W).save(lab[0])
        a.strip([f"D: change from the frame before, x{GAIN}", f"{arm}: change from the frame before, x{GAIN}"],
                2 * a.W).save(lab[1])
        a.strip([f"|{arm} - D| of the same frame, x{GAIN}, seed {seed}"], a.W).save(lab[2])
        grid = ("[0:v][1:v]hstack[top];[2:v][3:v]hstack[bot];[4:v]format=yuv420p[l1];[5:v]format=yuv420p[l2];"
                "[l1][top][l2][bot]vstack=inputs=4:shortest=1,scale=1280:-2:flags=lanczos[o]")
        wav = a.OUT / arm / f"s{seed}" / "audio.wav"
        for name, fps, frames, sound in ((f"pair-diff-D-vs-{arm}-s{seed}.mp4", a.FPS, a.N, wav.exists()),
                                         (f"pair-diff-D-vs-{arm}-s{seed}-f000-023-slow.mp4", 4, 24, False)):
            cmd = list(FF)
            for p in (*src, tmp[0], tmp[1]):
                cmd += RAW + ["-r", str(fps), "-i", str(p)]
            for p in lab[:2]:
                cmd += ["-loop", "1", "-framerate", str(fps), "-i", str(p)]
            cmd += (["-i", str(wav)] if sound else []) + ["-filter_complex", grid, "-map", "[o]"]
            cmd += ["-map", "6:a", "-c:a", "aac", "-b:a", "192k"] if sound else []
            subprocess.run(cmd + X264 + ["-frames:v", str(frames), str(a.PRIV / name)], check=True)
            print(a.PRIV / name)
        out = a.PRIV / f"diff-{arm}-minus-D-s{seed}.mp4"
        cmd = FF + RAW + ["-r", str(a.FPS), "-i", str(tmp[2]), "-loop", "1", "-framerate", str(a.FPS), "-i", str(lab[2])]
        cmd += ["-filter_complex", "[1:v]format=yuv420p[l];[l][0:v]vstack=shortest=1,scale=1280:-2:flags=lanczos[o]",
                "-map", "[o]"]
        subprocess.run(cmd + X264 + ["-frames:v", str(a.N), str(out)], check=True)
        print(out)
    finally:
        for p in (*tmp, *lab):
            p.unlink(missing_ok=True)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    main(*sys.argv[1:])
