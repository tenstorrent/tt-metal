#!/usr/bin/env python3
"""pair1236.py <label> [<one pass clip> <two-pass clip>]: the look files and window numbers of the one pass against
two-pass pair of one model (task #1236). Reads the exports in two-pass-erosmax/clips (the measured files) and writes
  pairs/<label>-pair.mp4           colour [one pass | two-pass] at half size, each clip's frame-difference video under it
  crops/<label>-text.mp4           the sign-text window (1150,300,192) at playback size (1:1), colour over difference
  crops/<label>-text-x3.mp4        the same, three times the size (nearest neighbour)
  crops/<label>-leaves.mp4, -x3    the leaves window (0,270,192), the same
  sheets/<label>-open.png          frames 0, 8, 24, 120 of both clips beside the start picture
  crops/<label>-text-frames.png    the text window of the start picture and of both clips at 7 frames (1:1)
  crops/<label>-text-big.png       the same at 3 frames, twice the size
  crops/<label>-text-slices.png    lines through the text window over time (time runs down): wobble shows as wavy edges
  crops/<label>-text-slices-v.png  columns through the text window over time (time runs right)
  rows/pair-<label>.json           per window and clip: flicker (first.py's formula), Laplacian variance, the series
Difference video: |Y[t] - Y[t-1]| with the frame's (in a window: the window's) mean step removed, times 8.
The look videos are x264 crf 12 made from the decoded exports; the PNG files are the decoded export frames themselves."""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

X = Path(os.environ.get("T1236_X", "/home/smarton/fasth3/private/two-pass-erosmax"))
# T1236_PIC and T1236_WIN (JSON, with a "text" window) set another case's start picture and windows (the follow-up cells).
PIC = os.environ.get("T1236_PIC", "/home/smarton/fasth3/data/t1236/frames/ex4-first.png")
W, H, FPS, GAIN = 1344, 768, 24, 8
WIN = {"text": (1150, 300, 192), "leaves": (0, 270, 192)}
if os.environ.get("T1236_WIN"):
    WIN = {k: tuple(int(i) for i in v) for k, v in json.loads(os.environ["T1236_WIN"]).items()}
    assert "text" in WIN and all(len(v) == 3 for v in WIN.values()), WIN
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
SMALL = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)


def decode(path, pix):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", pix, "-"],
                         capture_output=True, check=True).stdout  # fmt: skip
    c = 1 if pix == "gray" else 3
    a = np.frombuffer(raw, np.uint8).reshape(-1, H, W, c)
    return a[..., 0] if c == 1 else a


def lap(f):
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())


def half(a):  # 2x2 mean
    a = a.astype(np.float32)
    return (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]) / 4


def diff(y, t, box=None):  # the difference picture of frame t against t-1, mean step removed, times GAIN
    if box:
        x0, y0, s = box
        a, b = y[t, y0:y0 + s, x0:x0 + s], y[max(t - 1, 0), y0:y0 + s, x0:x0 + s]
    else:
        a, b = y[t], y[max(t - 1, 0)]
    d = a.astype(np.float32) - b
    return np.clip(np.abs(d - d.mean()) * GAIN, 0, 255)


def grey3(a):
    return np.repeat(np.asarray(a, np.float32)[..., None], 3, 2)


def band(width, height, texts, font=FONT):  # a label band: texts = [(x, text)]
    im = Image.new("RGB", (width, height), (0, 0, 0))
    d = ImageDraw.Draw(im)
    for x, text in texts:
        d.text((x + 4, 3), text, fill=(255, 255, 255), font=font)
    return np.asarray(im, np.uint8)


def encode(frames, w, h, out, scale=1):
    tmp = out.with_suffix(".tmp.mp4")
    vf = ["-vf", f"scale=iw*{scale}:ih*{scale}:flags=neighbor"] if scale != 1 else []
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-threads", "4", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                          "-r", str(FPS), "-i", "-", *vf, "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "12",
                          "-pix_fmt", "yuv420p", str(tmp)], stdin=subprocess.PIPE)  # fmt: skip
    for f in frames:
        assert f.shape == (h, w, 3), (f.shape, w, h)
        p.stdin.write(np.clip(f, 0, 255).astype(np.uint8).tobytes())
    p.stdin.close()
    assert p.wait() == 0, out
    tmp.replace(out)


def save(arr, out):
    tmp = out.with_suffix(".tmp.png")
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).save(tmp)
    tmp.replace(out)


def cover(img, w, h):  # serving's cover_crop
    import math
    s = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * s)), max(h, math.ceil(img.height * s))
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + w, y + h))


def main():
    label = sys.argv[1]
    if len(sys.argv) > 3:
        names = sys.argv[2:4]
    else:
        names = []
        for arm in ("eu", "2p"):
            n = f"{label}-ex4s-10-f8-{arm}-s44"
            names.append(n if (X / "clips" / f"{n}.mp4").exists() else n + "-w")
    paths = [X / "clips" / f"{n}.mp4" for n in names]
    for p in paths:
        assert p.exists(), p
    fw = re.search(r"-f(\d+)-eu-", names[0])
    one_l = f"one pass: {fw.group(1) if fw else '?'} Euler forwards, serving's switches"
    two_l = "card's two-pass: 8 LCM at 896x512, upscaler, 3 LCM"
    ys = [decode(p, "gray") for p in paths]
    cs = [decode(p, "rgb24") for p in paths]
    n = min(len(y) for y in ys)
    pic = np.asarray(cover(Image.open(PIC).convert("RGB"), W, H), np.uint8)
    tag = label

    # 1. the pair video: colour at half size, each clip's difference video under it
    hw, hh, bh = W // 2, H // 2, 24
    top = band(W, bh, [(0, f"{label}  {one_l}"), (hw, f"{label}  {two_l}")])
    mid = band(W, bh, [(0, f"frame difference x{GAIN} (mean step removed), one pass"), (hw, f"frame difference x{GAIN}, two-pass")])

    def pair_frames():
        for t in range(n):
            col = np.concatenate([half(cs[0][t]), half(cs[1][t])], 1)
            dif = np.concatenate([grey3(half(diff(ys[0], t))), grey3(half(diff(ys[1], t)))], 1)
            yield np.concatenate([top, col, mid, dif], 0)

    encode(pair_frames(), W, bh + hh + bh + hh, X / "pairs" / f"{tag}-pair.mp4")

    # 2. the window crops at playback size, colour over difference; and enlarged
    rows = {"label": label, "clips": names, "frames": n, "windows": {}}
    for wname, (x0, y0, s) in WIN.items():
        ctop = band(2 * s, 16, [(0, "one pass"), (s, "two-pass")], SMALL)
        cmid = band(2 * s, 16, [(0, f"difference x{GAIN}"), (s, f"difference x{GAIN}")], SMALL)

        def crop_frames():
            for t in range(n):
                col = np.concatenate([cs[0][t, y0:y0 + s, x0:x0 + s], cs[1][t, y0:y0 + s, x0:x0 + s]], 1)
                dif = np.concatenate([grey3(diff(ys[0], t, (x0, y0, s))), grey3(diff(ys[1], t, (x0, y0, s)))], 1)
                yield np.concatenate([ctop, col, cmid, dif], 0)

        encode(crop_frames(), 2 * s, 32 + 2 * s, X / "crops" / f"{tag}-{wname}.mp4")
        encode(crop_frames(), 2 * s, 32 + 2 * s, X / "crops" / f"{tag}-{wname}-x3.mp4", scale=3)
        out = {}
        for arm, y in zip(("one_pass", "two_pass"), ys):
            win = y[:n, y0:y0 + s, x0:x0 + s].astype(np.float32)
            d = win[1:] - win[:-1]
            d = d - d.mean((1, 2), keepdims=True)
            series = np.abs(d).mean((1, 2))  # series[t]: frame t+1 against frame t
            hwin = (win[:, 0::2, 0::2] + win[:, 1::2, 0::2] + win[:, 0::2, 1::2] + win[:, 1::2, 1::2]) / 4
            dh = hwin[1:] - hwin[:-1]
            dh = dh - dh.mean((1, 2), keepdims=True)
            laps = [lap(win[t]) for t in range(n)]
            top5 = [int(i) for i in np.argsort(series[24:])[::-1][:5] + 24]
            out[arm] = {
                "static": round(float(series[24:].mean()), 3),  # first.py's number
                "static_median": round(float(np.median(series[24:])), 3),
                "static_p95": round(float(np.percentile(series[24:], 95)), 3),
                "static_half_size": round(float(np.abs(dh[24:]).mean()), 3),
                "static_frames_0_23": round(float(series[:24].mean()), 3),
                "lap_mean_24_on": round(float(np.mean(laps[24:])), 1),
                "lap": {str(t): round(laps[t], 1) for t in (0, 8, 24, 120, n - 1)},
                "drift_24_to_last": round(float(np.abs(win[n - 1] - win[24]).mean()), 2),
                "drift_24_to_120": round(float(np.abs(win[120] - win[24]).mean()), 2),
                "mean_luma": {str(t): round(float(win[t].mean()), 1) for t in (0, 8, 24, 120, n - 1)},
                "largest_steps": {str(t + 1): round(float(series[t]), 2) for t in top5},
                "series": [round(float(v), 3) for v in series],
            }
        gp = np.asarray(Image.fromarray(pic).convert("L"), np.float32)[y0:y0 + s, x0:x0 + s]
        out["picture_lap_full_range"] = round(lap(gp), 1)
        a, b = out["one_pass"], out["two_pass"]
        out["R_static"] = round(b["static"] / a["static"], 3)
        out["lap_ratio"] = round(b["lap_mean_24_on"] / a["lap_mean_24_on"], 3)
        rows["windows"][wname] = out

    # 3. the opening frames beside the start picture
    cw, ch = 448, 256
    fr = [0, 8, 24, 120]
    sheet = np.zeros((20 + len(fr) * (ch + 18), 3 * cw, 3), np.uint8)
    sheet[:20] = band(3 * cw, 20, [(0, "start picture (cover-cropped)"), (cw, one_l), (2 * cw, two_l)], SMALL)
    small = lambda a: np.asarray(Image.fromarray(a).resize((cw, ch), Image.LANCZOS))  # noqa: E731
    for i, t in enumerate(fr):
        yy = 20 + i * (ch + 18)
        sheet[yy:yy + 18] = band(3 * cw, 18, [(0, "start picture"), (cw, f"frame {t}"), (2 * cw, f"frame {t}")], SMALL)
        sheet[yy + 18:yy + 18 + ch] = np.concatenate([small(pic), small(cs[0][t]), small(cs[1][t])], 1)
    save(sheet, X / "sheets" / f"{tag}-open.png")

    # 4. the text window at 7 frames (1:1) and at 3 frames (twice the size)
    x0, y0, s = WIN["text"]
    fr = [0, 8, 24, 60, 120, 180, n - 1]
    sheet = np.zeros((3 * (s + 16), len(fr) * s, 3), np.uint8)
    for r, (name, src) in enumerate((("start picture", None), ("one pass", cs[0]), ("two-pass", cs[1]))):
        yy = r * (s + 16)
        sheet[yy:yy + 16] = band(len(fr) * s, 16, [(i * s, f"{name}" + ("" if src is None else f" f{t}")) for i, t in enumerate(fr)], SMALL)
        for i, t in enumerate(fr):
            cell = pic[y0:y0 + s, x0:x0 + s] if src is None else src[t, y0:y0 + s, x0:x0 + s]
            sheet[yy + 16:yy + 16 + s, i * s:(i + 1) * s] = cell
    save(sheet, X / "crops" / f"{tag}-text-frames.png")
    fr = [24, 120, n - 1]
    big = lambda a: np.repeat(np.repeat(a, 2, 0), 2, 1)  # noqa: E731
    sheet = np.zeros((len(fr) * (2 * s + 16), 3 * 2 * s, 3), np.uint8)
    for i, t in enumerate(fr):
        yy = i * (2 * s + 16)
        sheet[yy:yy + 16] = band(6 * s, 16, [(0, "start picture"), (2 * s, f"one pass f{t}"), (4 * s, f"two-pass f{t}")], SMALL)
        cells = [pic[y0:y0 + s, x0:x0 + s], cs[0][t, y0:y0 + s, x0:x0 + s], cs[1][t, y0:y0 + s, x0:x0 + s]]
        sheet[yy + 16:yy + 16 + 2 * s] = np.concatenate([big(c) for c in cells], 1)
    save(sheet, X / "crops" / f"{tag}-text-big.png")

    # 5. lines and columns through the text window over time
    offs = (48, 96, 144)
    cell_h = 2 * n
    sheet = np.zeros((2 * (cell_h + 16), 3 * 2 * s, 3), np.uint8)
    for r, (name, y) in enumerate((("one pass", ys[0]), ("two-pass", ys[1]))):
        yy = r * (cell_h + 16)
        sheet[yy:yy + 16] = band(6 * s, 16, [(i * 2 * s, f"{name}: line y={y0 + o}, x {x0}..{x0 + s}, time down") for i, o in enumerate(offs)], SMALL)
        for i, o in enumerate(offs):
            sl = y[:n, y0 + o, x0:x0 + s]  # (frames, s)
            sheet[yy + 16:yy + 16 + cell_h, i * 2 * s:(i + 1) * 2 * s] = grey3(big(sl))
    save(sheet, X / "crops" / f"{tag}-text-slices.png")
    sheet = np.zeros((2 * 3 * (s + 16), 2 * n, 3), np.uint8)
    k = 0
    for o in offs:
        for name, y in (("one pass", ys[0]), ("two-pass", ys[1])):
            yy = k * (s + 16)
            sheet[yy:yy + 16] = band(2 * n, 16, [(0, f"{name}: column x={x0 + o}, y {y0}..{y0 + s}, time runs right")], SMALL)
            sl = y[:n, y0:y0 + s, x0 + o].T  # (s, frames)
            sheet[yy + 16:yy + 16 + s] = grey3(np.repeat(sl, 2, 1))
            k += 1
    save(sheet, X / "crops" / f"{tag}-text-slices-v.png")

    tmp = X / "rows" / f"pair-{tag}.json.tmp"
    tmp.write_text(json.dumps(rows, indent=1))
    tmp.replace(X / "rows" / f"pair-{tag}.json")
    for wname, o in rows["windows"].items():
        print(f"PAIR1236 {label} {wname}: static one pass {o['one_pass']['static']} two-pass {o['two_pass']['static']} R {o['R_static']} | "
              f"Laplacian (frames 24 on) {o['one_pass']['lap_mean_24_on']} against {o['two_pass']['lap_mean_24_on']}, ratio {o['lap_ratio']} | "
              f"drift f24 to last {o['one_pass']['drift_24_to_last']} against {o['two_pass']['drift_24_to_last']}")  # fmt: skip


if __name__ == "__main__":
    main()
