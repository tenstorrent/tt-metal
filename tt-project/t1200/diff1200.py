#!/usr/bin/env python3
"""diff1200.py CLIP OUT.mp4: the frame-difference video of a clip (the model accuracy method; task #1140's
method1140.difference_video, frame by frame): each frame minus the one before, absolute value per colour channel,
times 8, the first frame black so it plays in step with the colour clip; encoded as the colour clip is (x264
veryfast crf 17). Prints the mean of the x8 difference over the two banner windows of banner1200.py and over the
whole frame, for frames 100-160 and 161-242. Reads the clip only; python -I; run through fasth3-cpu."""
import json, subprocess, sys
import numpy as np

FFMPEG, FFPROBE = "/usr/bin/ffmpeg", "/usr/bin/ffprobe"
X264 = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p"]  # the served stream recipe
WINDOWS = {"banner-l": (240, 40), "banner-r": (470, 40)}
S = 256


def main():
    clip, out = sys.argv[1], sys.argv[2]
    s = json.loads(subprocess.run([FFPROBE, "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "json", clip],
                                  capture_output=True, text=True, check=True).stdout)["streams"][0]
    w, h = int(s["width"]), int(s["height"])
    src = subprocess.Popen([FFMPEG, "-v", "error", "-i", clip, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE)
    dst = subprocess.Popen([FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-framerate", "24",
                            "-i", "pipe:0", "-threads", "4", *X264, out], stdin=subprocess.PIPE)
    prev, n, means = None, 0, []
    while True:
        raw = src.stdout.read(w * h * 3)
        if len(raw) < w * h * 3:
            break
        f = np.frombuffer(raw, np.uint8).reshape(h, w, 3).astype(np.int16)
        d = np.zeros((h, w, 3), np.uint8) if prev is None else np.clip(np.abs(f - prev) * 8, 0, 255).astype(np.uint8)
        dst.stdin.write(d.tobytes())
        row = {"all": float(d.mean())}
        if (w, h) == (1344, 768):
            for name, (x0, y0) in WINDOWS.items():
                row[name] = float(d[y0:y0 + S, x0:x0 + S].mean())
        means.append(row)
        prev, n = f, n + 1
    dst.stdin.close()
    assert src.wait() == 0 and dst.wait() == 0
    print(f"{out}: {n} frames")
    for lo, hi in ((24, 99), (100, 160), (161, n - 1)):
        part = means[lo:hi + 1]
        print(f"  frames {lo}-{hi}: mean x8 difference " + " ".join(f"{k} {np.mean([m[k] for m in part]):.1f}" for k in part[0]))


if __name__ == "__main__":
    main()
