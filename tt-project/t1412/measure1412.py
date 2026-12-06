#!/usr/bin/env python3
"""Task 1412: export, rows and crops of the 39-frame card-reference clip of old Eros.

A copy of task 1342's measure1342.py for a 39-frame clip. The chat's perframe.py, first.py and dark.py index frame
120 and stop on a short clip, so their arithmetic is copied here (cover, blur, lap word for word from
/home/smarton/chat-run/perframe.py) and applied to the frames that exist: detail at 0 1 2 4 8 12 16 24 32 38,
still pixels = |frame 38 - frame 8| < 3 in a 5x5 mean, flicker and the static windows over frames 8..38. Every clip,
Console's and the device clips too, is read on its first 39 frames. The Y plane is read as stored (perframe's way)
for every figure. No sharpen anywhere.

  measure1412.py export-png FRAMES NAME DST   PNG frames (CPU clip) -> yuv420p BT.601 limited range ->
                                              DST/NAME.lossless.mkv (ffv1, checked bit-exact) and DST/NAME.mp4 (raw export)
  measure1412.py rows PIC OUT.jsonl LABEL=CLIP...
  measure1412.py look OUT.jpg FRAME,FRAME PIC LABEL=CLIP...   2x crops of the fur window: a row per frame, a column per clip
  measure1412.py table ROWS.jsonl
"""
import hashlib
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

M = int(os.environ.get("MARGIN", "16"))
BOX = tuple(int(v) for v in os.environ.get("BOX", "100,330,320,240").split(","))
FR = [0, 1, 2, 4, 8, 12, 16, 24, 32, 38]
LAST = 38
BRIGHT = (0, 8, 24)
STATIC = {"sign": (1150, 300, 192), "leaves": (0, 270, 192)}
ENC = ("-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p "
       "-x264-params mbtree=0:colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv -r 24").split()
LOSSLESS = "-c:v ffv1 -level 3 -pix_fmt yuv420p -color_range tv -colorspace smpte170m -r 24".split()


def ff(*args, capture=False):
    return subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "4", *map(str, args)], capture_output=capture, check=True)


def cover(img, w, h):
    s = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * s)), max(h, math.ceil(img.height * s))
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + w, y + h))


def blur(a, k=5):
    c = np.cumsum(np.cumsum(np.pad(a, ((k, 0), (k, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def lap(f):
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())


def encode(yuv, w, h, dst, name):
    src = ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", 24, "-i", yuv, "-an"]
    for out, tmp, enc in ((Path(dst) / f"{name}.lossless.mkv", Path(dst) / f".{name}.tmp.mkv", LOSSLESS),
                          (Path(dst) / f"{name}.mp4", Path(dst) / f".{name}.tmp.mp4", ENC)):
        ff(*src, *enc, tmp)
        os.replace(tmp, out)
        print("export", out, out.stat().st_size, flush=True)
    back = ff("-i", Path(dst) / f"{name}.lossless.mkv", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-", capture=True).stdout
    a, b = hashlib.sha256(Path(yuv).read_bytes()).hexdigest(), hashlib.sha256(back).hexdigest()
    assert a == b, ("the lossless file does not give back the frames", a, b)
    print("lossless bit-exact", a, flush=True)


def probe(clip):
    s = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                   "stream=width,height,color_range", "-of", "json", clip],
                                  capture_output=True, text=True, check=True).stdout)["streams"][0]
    return int(s["width"]), int(s["height"]), s.get("color_range") == "pc"


def planes(clip, w, h):
    raw = ff("-i", clip, "-frames:v", LAST + 1, "-vf", "extractplanes=y", "-f", "rawvideo", "-pix_fmt", "gray", "-", capture=True).stdout
    n = len(raw) // (w * h)
    return np.frombuffer(raw, np.uint8)[:n * w * h].reshape(n, h, w).astype(np.float32)


def picture(pic, w, h, full):
    rgb = np.asarray(cover(Image.open(pic).convert("RGB"), w, h), dtype=np.float32)
    y601 = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return y601, (y601 if full else 16 + y601 * 219 / 255)


def rows(pic, out, pairs):
    with open(out, "a") as f:
        for pair in pairs:
            label, clip = pair.split("=", 1)
            w, h, full = probe(clip)
            Y = planes(clip, w, h)
            n = len(Y)
            assert n > LAST, (clip, n)
            y601, yp = picture(pic, w, h, full)
            rec = {"label": label, "clip": clip, "size": f"{w}x{h}", "frames_read": n, "last": LAST, "full_range": full, "box": list(BOX), "margin": M}
            bx, by, bw, bh = BOX
            bx, bw, by, bh = bx * w // 1344, bw * w // 1344, by * h // 768, bh * h // 768
            for key, sl in (("whole", (slice(M, h - M), slice(M, w - M))), ("fur", (slice(by, by + bh), slice(bx, bx + bw)))):
                Yk, ypk = Y[:, sl[0], sl[1]], yp[sl[0], sl[1]]
                still = np.abs(blur(Yk[LAST]) - blur(Yk[8])) < 3
                lp = lap(ypk)
                rec[key] = {
                    "detail": {str(i): round(lap(Yk[i]) / lp, 3) for i in FR},
                    "luma": {str(i): round(float((Yk[i] - ypk)[still].mean()), 2) for i in FR} if still.any() else None,
                    "bright": {str(i): round(float(Yk[i].mean() - ypk.mean()), 2) for i in BRIGHT},
                    "still_pct": round(100 * float(still.mean()), 1),
                    "flicker_8_last": round(float(np.mean([np.abs(Yk[i + 1] - Yk[i])[still].mean() for i in range(8, LAST)])), 3) if still.any() else None,
                }
            sx, sy = w / 1344.0, h / 768.0
            rec["static_8_last"] = {}
            for name, (x0, y0, S) in STATIC.items():  # first.py's arithmetic, frames 8..LAST
                a, b, q = int(x0 * sx), int(y0 * sy), int(S * sx)
                d = np.diff(Y[8:LAST + 1, b:b + q, a:a + q], axis=0)
                rec["static_8_last"][name] = round(float(np.abs(d - d.mean((1, 2), keepdims=True)).mean()), 3)
            b0, b8, bl = blur(Y[0]), blur(Y[8]), blur(Y[LAST])  # dark.py's fit, frames 0, 8, LAST
            still = np.abs(bl - b8) < 3
            fit = lambda x, y, m: [round(float(v), 3) for v in np.polyfit(x[m], y[m], 1)]
            rec["dark"] = {"mean_y": {str(i): round(float(Y[i].mean()), 2) for i in (0, 8, 24, LAST)},
                           "frame0_vs_picture_601_full": fit(blur(y601), b0, np.ones_like(still)),
                           "frame8_vs_frame0_still": fit(b0, b8, still), "last_vs_frame0_still": fit(b0, bl, still),
                           "still_pct": round(100 * float(still.mean()), 1)}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(label, "fur", " ".join(f"{i}:{rec['fur']['detail'][str(i)]:.2f}" for i in FR), flush=True)


def look(out, frames, pic, pairs):
    """One sheet: a row per frame, a column per clip, the start picture first; 2x crops of the fur window."""
    bx, by, bw, bh = BOX
    tw, th, cols = bw * 2, bh * 2, len(pairs) + 1
    sheet = Image.new("RGB", (tw * cols, (th + 22) * len(frames)), "black")
    draw = ImageDraw.Draw(sheet)
    start = cover(Image.open(pic).convert("RGB"), 1344, 768).crop((bx, by, bx + bw, by + bh))
    for r, frame in enumerate(frames):
        tiles = [("start picture", start)]
        for pair in pairs:
            label, clip = pair.split("=", 1)
            w, h, _ = probe(clip)
            raw = ff("-i", clip, "-vf", f"select='eq(n\\,{frame})'", "-vsync", "0", "-frames:v", 1, "-f", "rawvideo", "-pix_fmt", "rgb24", "-", capture=True).stdout
            img = Image.frombytes("RGB", (w, h), raw[:w * h * 3])
            tiles.append((f"{label} frame {frame}", img.crop((bx * w // 1344, by * h // 768, (bx + bw) * w // 1344, (by + bh) * h // 768))))
        for k, (label, tile) in enumerate(tiles):
            x, y = k * tw, r * (th + 22)
            draw.text((x + 4, y + 4), label, fill="white")
            sheet.paste(tile.resize((tw, th), Image.LANCZOS), (x, y + 22))
    sheet.save(out, quality=93)
    print("look", out, sheet.size, flush=True)


def table(path):
    recs = {}
    for line in open(path):
        r = json.loads(line)
        recs[r["label"]] = r  # the last row of a label wins
    print(f"BOX={','.join(map(str, BOX))} MARGIN={M}; detail against the start picture, frames {FR}")
    print(f"bright = mean Y of the frame minus the start picture's, all pixels of the region, frames {list(BRIGHT)}; last = frame {LAST}")
    for label, r in recs.items():
        d, f, wh = r["dark"], r["fur"], r["whole"]
        print(f"{label:22s} fur   " + " ".join(f"{f['detail'][str(i)]:5.2f}" for i in FR)
              + " | bright " + "/".join(f"{f['bright'][str(i)]:+.1f}" for i in BRIGHT) + f" | flicker 8..last {f['flicker_8_last']}")
        print(f"{'':22s} whole " + " ".join(f"{wh['detail'][str(i)]:5.2f}" for i in FR)
              + " | bright " + "/".join(f"{wh['bright'][str(i)]:+.1f}" for i in BRIGHT)
              + f" | sign {r['static_8_last']['sign']} leaves {r['static_8_last']['leaves']}"
              f" | Y8 = {d['frame8_vs_frame0_still'][0]:.3f}*Y0{d['frame8_vs_frame0_still'][1]:+.1f}, Ylast = {d['last_vs_frame0_still'][0]:.3f}*Y0{d['last_vs_frame0_still'][1]:+.1f}")


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "export-png":
        frames, name, dst = Path(a[0]), a[1], a[2]
        w, h = Image.open(sorted(frames.glob("*.png"))[0]).size
        yuv = Path(dst) / f".{name}.yuv"
        ff("-framerate", 24, "-i", frames / "%04d.png", "-vf", "scale=out_color_matrix=bt601:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p",
           "-f", "rawvideo", yuv)
        encode(yuv, w, h, dst, name)
        yuv.unlink()
    elif cmd == "rows":
        rows(a[0], a[1], a[2:])
    elif cmd == "look":
        look(a[0], [int(v) for v in a[1].split(",")], a[2], a[3:])
    elif cmd == "table":
        table(a[0])
    else:
        sys.exit(__doc__)
