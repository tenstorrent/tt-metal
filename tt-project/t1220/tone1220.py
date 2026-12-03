#!/usr/bin/env python3
"""tone1220.py LABEL=DIR [LABEL=DIR ...]: contrast and colour of each clip's last frame (DIR/c<k>.mp4, as a viewer gets
it), to set beside the detail measure D: luma mean, luma spread (standard deviation), HSV saturation mean, share of
pixels under 24 and over 232. Same formulas as task 1211's hf_stills.py (PIL L and HSV on the full frame). The first row
is the stream's first picture, cover-cropped to 1344x768. Read only on the clips; prints a table and, with env OUT, writes
the rows as json. CPU only: run through fasth3-cpu."""
import json, os, subprocess, sys
import numpy as np
from PIL import Image

FIRST = os.environ.get("REF", "/home/smarton/chat-int/deploy/monitor/mode_matrix_inputs/ex4/first.jpg")
KEYS = ("luma_mean", "luma_spread", "saturation", "dark_share", "bright_share")


def cover(img, w=1344, h=768):
    if img.size == (w, h):
        return img
    s = max(w / img.size[0], h / img.size[1]); rs = (round(img.size[0] * s), round(img.size[1] * s))
    l, t = (rs[0] - w) // 2, (rs[1] - h) // 2
    return img.resize(rs, Image.LANCZOS).crop((l, t, l + w, t + h))


def last_frame(clip):
    w, h = (int(x) for x in subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
                                           "-of", "csv=p=0", clip], capture_output=True, text=True, check=True).stdout.strip().split(",")[:2])
    for seek in (["-sseof", "-1"], []):  # the last second; the whole clip if that gave nothing
        raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "2", *seek, "-i", clip, "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
                             capture_output=True).stdout
        if len(raw) >= w * h * 3:
            return Image.fromarray(np.frombuffer(raw[-w * h * 3:], np.uint8).reshape(h, w, 3))
    raise RuntimeError(f"no frame decoded from {clip}")


def tone(im):
    y = np.asarray(im.convert("L"), np.float32); s = np.asarray(im.convert("HSV"), np.float32)[..., 1]
    return {"luma_mean": round(float(y.mean()), 1), "luma_spread": round(float(y.std()), 1), "saturation": round(float(s.mean()), 1),
            "dark_share": round(float((y < 24).mean()), 4), "bright_share": round(float((y > 232).mean()), 4)}


def main():
    table = {"first picture": [tone(cover(Image.open(FIRST).convert("RGB")))]}
    f = table["first picture"][0]
    print("first picture: luma mean %.1f, spread %.1f, saturation %.1f, under 24 %.1f%%, over 232 %.1f%%"
          % (f["luma_mean"], f["luma_spread"], f["saturation"], 100 * f["dark_share"], 100 * f["bright_share"]), flush=True)
    for arg in sys.argv[1:]:
        label, d = arg.split("=", 1)
        rows, k = [], 1
        while os.path.exists(f"{d}/c{k}.mp4"):
            rows.append(tone(last_frame(f"{d}/c{k}.mp4"))); k += 1
        if not rows:
            continue
        table[label] = rows
        print(f"{label}  ({len(rows)} clips, each clip's last frame)")
        print("  luma mean   " + " ".join(f"{r['luma_mean']:.0f}" for r in rows))
        print("  luma spread " + " ".join(f"{r['luma_spread']:.1f}" for r in rows))
        print("  saturation  " + " ".join(f"{r['saturation']:.0f}" for r in rows))
        print("  under 24 %  " + " ".join(f"{100 * r['dark_share']:.1f}" for r in rows))
        print("  over 232 %  " + " ".join(f"{100 * r['bright_share']:.1f}" for r in rows), flush=True)
    if os.environ.get("OUT"):
        tmp = os.environ["OUT"] + ".tmp"
        json.dump(table, open(tmp, "w"), indent=1); os.replace(tmp, os.environ["OUT"])


if __name__ == "__main__":
    main()
