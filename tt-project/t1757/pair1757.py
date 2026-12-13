# pair1757.py: 2x2 pair video from two raw yuv420p clips (top: colour left|right, bottom: frame-to-frame luma difference x8). Usage: pair1757.py <out.mp4> <left.yuv> "<left label>" <right.yuv> "<right label>" [--stills <dir>] [--w 1344 --h 768 --fps 24]
# Needs only python with av (PyAV), numpy and cv2; no ffmpeg command. CPU only, at most 4 threads.
import argparse
import os
import time

import av
import cv2
import numpy as np

FONT = cv2.FONT_HERSHEY_SIMPLEX
STILL_FRAMES = (24, 120)


def put(img, text, org, scale):
    """White text with a dark outline; shrinks to fit the image width."""
    thick = max(1, round(scale * 2))
    while scale > 0.3 and cv2.getTextSize(text, FONT, scale, thick)[0][0] > img.shape[1] - org[0] - 8:
        scale -= 0.05
    cv2.putText(img, text, org, FONT, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, text, org, FONT, scale, (255, 255, 255), thick, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("left")
    ap.add_argument("left_label")
    ap.add_argument("right")
    ap.add_argument("right_label")
    ap.add_argument("--stills")
    ap.add_argument("--w", type=int, default=1344)
    ap.add_argument("--h", type=int, default=768)
    ap.add_argument("--fps", type=int, default=24)
    a = ap.parse_args()
    t0 = time.time()
    cv2.setNumThreads(4)

    w, h = a.w, a.h
    fsize = w * h * 3 // 2
    cw, ch = 640, 2 * round(640 * h / w / 2)  # 640x366 for 1344x768
    paths, labels = (a.left, a.right), (a.left_label, a.right_label)
    counts = [os.path.getsize(p) // fsize for p in paths]
    n = min(counts)
    if n == 0 or counts[0] != counts[1] or any(os.path.getsize(p) % fsize for p in paths):
        print(f"pair1757: WARNING frame counts {counts} at {w}x{h} (using {n})")
    if n == 0:
        raise SystemExit("pair1757: no frames")
    files = [open(p, "rb") for p in paths]

    oc = av.open(a.out, "w")
    st = oc.add_stream("libx264", rate=a.fps)
    st.width, st.height, st.pix_fmt = 2 * cw, 2 * ch, "yuv420p"
    st.options = {"preset": "veryfast", "crf": "17"}
    st.codec_context.thread_count = 4

    name = os.path.splitext(os.path.basename(a.out))[0]
    if a.stills:
        os.makedirs(a.stills, exist_ok=True)
    prev = [None, None]
    for i in range(n):
        grid = np.empty((2 * ch, 2 * cw, 3), np.uint8)
        full = []
        for k in range(2):
            yuv = np.frombuffer(files[k].read(fsize), np.uint8).reshape(h * 3 // 2, w)
            rgb = cv2.cvtColor(yuv, cv2.COLOR_YUV2RGB_I420)  # BT.601 limited range
            full.append(rgb)
            y = yuv[:h].astype(np.int16)
            if prev[k] is None:
                diff = np.full((h, w), 128, np.uint8)
            else:
                diff = np.clip((y - prev[k]) * 8 + 128, 0, 255).astype(np.uint8)
            prev[k] = y
            top = cv2.resize(rgb, (cw, ch), interpolation=cv2.INTER_AREA)
            bot = cv2.cvtColor(cv2.resize(diff, (cw, ch), interpolation=cv2.INTER_AREA), cv2.COLOR_GRAY2RGB)
            put(top, labels[k], (8, 22), 0.6)
            put(bot, f"{labels[k]}: frame minus the one before, x8", (8, 22), 0.6)
            if k == 0:
                put(top, f"frame {i:03d}", (8, ch - 10), 0.6)
            grid[:ch, k * cw:(k + 1) * cw] = top
            grid[ch:, k * cw:(k + 1) * cw] = bot
        for p in st.encode(av.VideoFrame.from_ndarray(grid, format="rgb24")):
            oc.mux(p)
        if a.stills and i in STILL_FRAMES:
            row = np.hstack(full)
            put(row[:, :w], labels[0], (16, 44), 1.2)
            put(row[:, w:], labels[1], (16, 44), 1.2)
            cv2.imwrite(os.path.join(a.stills, f"{name}-f{i:03d}.png"), cv2.cvtColor(row, cv2.COLOR_RGB2BGR))
    for p in st.encode():
        oc.mux(p)
    oc.close()
    print(f"pair1757: wrote {a.out} {2 * cw}x{2 * ch} {n} frames in {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
