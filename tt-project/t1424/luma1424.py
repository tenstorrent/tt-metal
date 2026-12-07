#!/usr/bin/env python3
"""luma1424.py <out dir> <tag> [pic:<name>=<picture>]... <name>=<clip.mp4>...
Task #1424, the R-dark row: /home/smarton/chat-run/dark.py reads frames 0, 8, 24 and 120 only (a 4 s clip has no
frame 120), so the curve over all frames is made here. Per clip and frame: mean, 5th and 95th percentile of the luma
plane as stored. Written: luma-<tag>.csv (one row a frame), luma-<tag>.png (the curves, pictures as dashed lines),
stills-<tag>.png (frames 8, 24 and 96 of each clip at half size) and one JSON line a clip on stdout: the mean at
frames 0, 8, 24, 96 and the last, the lowest frame, and the slope of a line fitted over frames 8 to the end, in grey
levels per second. A picture's luma is BT.601 of its cover crop, in the range of the first clip."""
import json, math, os, subprocess, sys
import numpy as np
from PIL import Image, ImageDraw

FR = (8, 24, 96)


def cover(img, w, h):
    s = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * s)), max(h, math.ceil(img.height * s))
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + w, y + h))


def probe(clip):
    s = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                   "stream=width,height,color_range,r_frame_rate", "-of", "json", clip],
                                  capture_output=True, text=True, check=True).stdout)["streams"][0]
    a, b = s["r_frame_rate"].split("/")
    return int(s["width"]), int(s["height"]), s.get("color_range") == "pc", float(a) / float(b)


def read(clip, w, h, fmt, vf):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-threads", "4", "-filter_threads", "4", "-i", clip, "-vf", vf,
                          "-vsync", "0", "-f", "rawvideo", "-pix_fmt", fmt, "-"], capture_output=True, check=True).stdout
    c = 3 if fmt == "rgb24" else 1
    n = len(raw) // (w * h * c)
    return np.frombuffer(raw, np.uint8)[:n * w * h * c].reshape((n, h, w, c) if c == 3 else (n, h, w))


def main(out, tag, items):
    os.makedirs(out, exist_ok=True)
    pics = [i[4:].split("=", 1) for i in items if i.startswith("pic:")]
    clips = [i.split("=", 1) for i in items if not i.startswith("pic:")]
    cols, rows, tiles, full0, size0 = {}, [], [], None, None
    for name, clip in clips:
        w, h, full, fps = probe(clip)
        if full0 is None:
            full0, size0 = full, (w, h)
        Y = read(clip, w, h, "gray", "extractplanes=y")
        m = Y.reshape(len(Y), -1).mean(1)
        p5, p95 = (np.percentile(Y.reshape(len(Y), -1)[:, ::7], q, axis=1) for q in (5, 95))
        cols[name] = (m, p5, p95)
        x = np.arange(8, len(m))
        r = {"name": name, "clip": clip, "n": int(len(m)), "fps": round(fps, 2), "range": "full" if full else "limited",
             "last": round(float(m[-1]), 2), "min": round(float(m.min()), 2), "min_at": int(m.argmin()),
             "slope_per_s": round(float(np.polyfit(x, m[8:], 1)[0] * fps), 2),
             "p5_last_minus_8": round(float(p5[-1] - p5[8]), 2), "p95_last_minus_8": round(float(p95[-1] - p95[8]), 2)}
        for i in (0,) + FR:
            if i < len(m):
                r[f"y{i}"] = round(float(m[i]), 2)
        rows.append(r)
        print(json.dumps(r), flush=True)
        sel = "+".join("eq(n\\,%d)" % i for i in FR if i < len(m))
        S = read(clip, w // 2, h // 2, "rgb24", f"select='{sel}',scale={w // 2}:{h // 2}")
        tiles.append((name, [(i, Image.fromarray(S[k]), float(m[i])) for k, i in enumerate(j for j in FR if j < len(m))]))
    lines = []
    for name, path in pics:
        rgb = np.asarray(cover(Image.open(path).convert("RGB"), *size0), dtype=np.float32)
        y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        y = float((y if full0 else 16 + y * 219 / 255).mean())
        lines.append((name, y))
        print(json.dumps({"picture": name, "path": path, "y": round(y, 2)}), flush=True)
    n = max(len(c[0]) for c in cols.values())
    with open(f"{out}/luma-{tag}.csv", "w") as f:
        f.write("frame," + ",".join(f"{k} mean,{k} p5,{k} p95" for k in cols) + "\n")
        for i in range(n):
            f.write(str(i) + "," + ",".join(",".join("%.2f" % c[j][i] if i < len(c[j]) else "" for j in range(3))
                                            for c in cols.values()) + "\n")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 5.5))
    for k, c in cols.items():
        ax.plot(c[0], label=k)
    for (k, y), ls in zip(lines, ("--", ":", "-.")):
        ax.axhline(y, ls=ls, color="gray", label=f"{k} (picture)")
    ax.set_xlabel("frame"); ax.set_ylabel("mean luma, as stored"); ax.set_title(f"task 1424 {tag}: mean luma per frame")
    ax.grid(alpha=0.3); ax.legend(fontsize=8, ncol=2)
    fig.tight_layout(); fig.savefig(f"{out}/luma-{tag}.png", dpi=110)
    tw, th = size0[0] // 2, size0[1] // 2
    sheet = Image.new("RGB", (tw * len(FR), (th + 22) * len(tiles)), "white")
    d = ImageDraw.Draw(sheet)
    for j, (name, fs) in enumerate(tiles):
        for k, (i, im, y) in enumerate(fs):
            sheet.paste(im, (k * tw, j * (th + 22) + 22))
            d.text((k * tw + 4, j * (th + 22) + 5), f"{name}  frame {i}  mean luma {y:.1f}", fill="black")
    sheet.save(f"{out}/stills-{tag}.png")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
