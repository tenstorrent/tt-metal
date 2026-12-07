#!/usr/bin/env python3
"""sat1449.py PICTURE CLIP...: per-frame colour of a clip against its start picture's TV-range copy (BT.601) and frame 0.

A clip is an .mp4 (decoded to its stored yuv420p values, no range stretch) or a raw .yuv with its .json beside
(`raw.shape` = [frames, H*3/2, W]). Per frame, over the frame minus a 16 px border (`full`), the fur window
(`subj`, BOX 100,330,320,240) and the still background (`still`: |frame 24 - frame 8| < 3 in a 5x5 mean, outside the
window): mean HSV saturation, mean chroma magnitude |(U,V)-128|, mean Y, U, V and R, G, B. Also the least-squares
gain of the frame's centred U and V on the picture's over the still pixels (a pure chroma gain reads > 1 there).
Prints one table per clip and appends one JSON line per clip to $SAT_JSONL when set."""
import json, math, os, subprocess, sys
import numpy as np
from PIL import Image

FR = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 48, 120]
M = 8  # border in chroma pixels (16 px of the frame)
BOX = [int(v) for v in os.environ.get("BOX", "100,330,320,240").split(",")]


def cover(img, w, h):
    s = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * s)), max(h, math.ceil(img.height * s))
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + w, y + h))


def half(a):
    return (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]) / 4


def picture_yuv(pic, w, h):
    """The picture as the tree exports a frame: BT.601 TV range, chroma as the 2x2 mean. Returns Y/2, U, V planes."""
    rgb = np.asarray(cover(Image.open(pic).convert("RGB"), w, h), dtype=np.float32) / 255
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 0.299 * r + 0.587 * g + 0.114 * b
    return (
        half(16 + 219 * y),
        half(128 + 224 * 0.5 * (b - y) / (1 - 0.114)),
        half(128 + 224 * 0.5 * (r - y) / (1 - 0.299)),
    )


def blur(a, k=5):
    c = np.cumsum(np.cumsum(np.pad(a, ((k, 0), (k, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def load(clip):
    if os.path.isdir(clip):  # a folder of RGB frames (a CPU reference's decode), exported as the tree exports a frame
        out = []
        for f in sorted(os.listdir(clip)):
            rgb = np.asarray(Image.open(os.path.join(clip, f)).convert("RGB"), dtype=np.float32) / 255
            r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
            y = 0.299 * r + 0.587 * g + 0.114 * b
            u, v = half(128 + 224 * 0.5 * (b - y) / (1 - 0.114)), half(128 + 224 * 0.5 * (r - y) / (1 - 0.299))
            h, w = y.shape
            out.append(
                np.concatenate([(16 + 219 * y).ravel(), u.ravel(), v.ravel()])
                .round()
                .astype(np.uint8)
                .reshape(h * 3 // 2, w)
            )
        return np.stack(out), w, h
    if clip.endswith(".yuv"):
        j = clip[:-4] + ".json"
        if not os.path.exists(j):  # <name>.<tag>.yuv (an extra decode of the same clip): the shape is in <name>.json
            j = clip[:-4].rsplit(".", 1)[0] + ".json"
        n, h32, w = json.load(open(j))["raw"]["shape"]
        return np.memmap(clip, np.uint8, "r", shape=(n, h32, w)), w, h32 * 2 // 3
    s = json.loads(
        subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height",
                "-of",
                "json",
                clip,
            ],
            capture_output=True,
            text=True,
        ).stdout
    )["streams"][0]
    w, h = int(s["width"]), int(s["height"])
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", clip, "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
        capture_output=True,
    ).stdout
    n = len(raw) // (w * h * 3 // 2)
    return np.frombuffer(raw, np.uint8)[: n * w * h * 3 // 2].reshape(n, h * 3 // 2, w), w, h


def planes(frame, w, h):
    f = frame.astype(np.float32)
    return half(f[:h]), f[h : h + h // 4].reshape(h // 2, w // 2), f[h + h // 4 :].reshape(h // 2, w // 2)


def stats(y, u, v, mask):
    cu, cv = u - 128, v - 128
    yy = 1.164 * (y - 16)
    rgb = np.clip(np.stack([yy + 1.596 * cv, yy - 0.392 * cu - 0.813 * cv, yy + 2.017 * cu]), 0, 255)
    mx, mn = rgb.max(0), rgb.min(0)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    out = {
        "sat": sat[mask].mean(),
        "chroma": np.hypot(cu, cv)[mask].mean(),
        "y": y[mask].mean(),
        "u": u[mask].mean(),
        "v": v[mask].mean(),
    }
    out.update({k: rgb[i][mask].mean() for i, k in enumerate("rgb")})
    return {k: float(x) for k, x in out.items()}


def gain(a, p, mask):
    a, p = a[mask] - 128, p[mask] - 128
    return float((a * p).sum() / (p * p).sum())


def main():
    pic, clips = sys.argv[1], sys.argv[2:]
    for clip in clips:
        vid, w, h = load(clip)
        n = len(vid)
        py, pu, pv = picture_yuv(pic, w, h)
        bx, by, bw, bh = BOX[0] * w // 2688, BOX[1] * h // 1536, BOX[2] * w // 2688, BOX[3] * h // 1536
        inner = np.zeros(py.shape, bool)
        inner[M:-M, M:-M] = True
        subj = np.zeros(py.shape, bool)
        subj[by : by + bh, bx : bx + bw] = True
        still = (
            (np.abs(blur(planes(vid[min(24, n - 1)], w, h)[0]) - blur(planes(vid[min(8, n - 1)], w, h)[0])) < 3)
            & inner
            & ~subj
        )
        masks = {"full": inner, "subj": subj, "still": still}
        ref = {k: stats(py, pu, pv, m) for k, m in masks.items()}
        frames = [f for f in FR if f < n] + [n - 1]
        rows = {}
        for f in frames:
            y, u, v = planes(vid[f], w, h)
            rows[f] = {k: stats(y, u, v, m) for k, m in masks.items()}
            rows[f]["gain_u"], rows[f]["gain_v"] = gain(u, pu, still), gain(v, pv, still)
        name = os.path.basename(clip.rstrip("/"))
        print(f"{name} frames {n} still {100 * still.mean():.0f}%")
        print("  frame          :", " ".join(f"{f:6d}" for f in frames))
        for k in masks:
            print(f"  sat/pic   {k:5s}:", " ".join(f"{rows[f][k]['sat'] / ref[k]['sat']:6.3f}" for f in frames))
        for k in masks:
            print(f"  sat/f0    {k:5s}:", " ".join(f"{rows[f][k]['sat'] / rows[0][k]['sat']:6.3f}" for f in frames))
        for k in masks:
            print(f"  chroma/pic {k:5s}:", " ".join(f"{rows[f][k]['chroma'] / ref[k]['chroma']:6.3f}" for f in frames))
        print("  gain U still   :", " ".join(f"{rows[f]['gain_u']:6.3f}" for f in frames))
        print("  gain V still   :", " ".join(f"{rows[f]['gain_v']:6.3f}" for f in frames))
        for c in "yuvrgb":
            print(f"  {c}-pic full     :", " ".join(f"{rows[f]['full'][c] - ref['full'][c]:+6.2f}" for f in frames))
        print(f"  y-pic still    :", " ".join(f"{rows[f]['still']['y'] - ref['still']['y']:+6.2f}" for f in frames))
        if os.environ.get("SAT_JSONL"):
            with open(os.environ["SAT_JSONL"], "a") as fh:
                fh.write(
                    json.dumps({"clip": clip, "frames": n, "still": float(still.mean()), "ref": ref, "rows": rows})
                    + "\n"
                )


if __name__ == "__main__":
    main()
