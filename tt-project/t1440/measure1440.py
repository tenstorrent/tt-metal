"""Rows of task #1440 by /home/smarton/fasth3/private/blur-olderos/twin/RULE.txt (CPU only).

Columns per seed and length: NOV (task #790's clip of 11-27), S (today as served), and at 158 frames L (today's
tree with the request of 11-29..12-03, low-res first steps on: outside the rule, a look). All figures on the
stored Y plane with perframe.py's arithmetic (sha256 6d89a871e4a7): 16-pixel border left out, detail = variance
of the 4-neighbour Laplacian, still = |blur5(Y[24]) - blur5(Y[8])| < 3, flicker = mean |Y[i+1] - Y[i]| on still
pixels for i = 24, 28, ...

    python -I measure1440.py <clips dir> <windows.json> <out dir> [<length> ...]
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

M, W, H = 16, 1344, 768
NOV = "/home/smarton/fasth3/data/t790/out/eros4_f{frames}/seed{seed}.mp4"
NOVPIC = "/home/smarton/fasth3/data/t1440/nov/f{frames}-s{seed}-n8.png"
PERFRAME = "/home/smarton/chat-run/perframe.py"
PF_FR = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 48, 120]
clips, wins, out = Path(sys.argv[1]), json.load(open(sys.argv[2])), Path(sys.argv[3])
lengths = [int(v) for v in sys.argv[4:]] or [243, 158]
(out / "crops").mkdir(parents=True, exist_ok=True)


def blur(a, k=5):
    c = np.cumsum(np.cumsum(np.pad(a, ((k, 0), (k, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def lap(f):
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())


def luma(path):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", "extractplanes=y", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
    n = len(raw) // (W * H)
    return np.frombuffer(raw, np.uint8)[: n * W * H].reshape(n, H, W)[:, M:-M, M:-M]


def rgb(path, frames):
    sel = "+".join(f"eq(n\\,{f})" for f in frames)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"select='{sel}'", "-vsync", "0", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(len(frames), H, W, 3)


def f32(y, i):
    return y[i].astype(np.float32)


def still(y, extra=()):
    base = blur(f32(y, 8))
    mask = np.abs(blur(f32(y, 24)) - base) < 3
    for i in extra:
        mask &= np.abs(blur(f32(y, i)) - base) < 3
    return mask


def flicker(y, mask):
    return float(np.mean([np.abs(f32(y, i + 1) - f32(y, i))[mask].mean() for i in range(24, len(y) - 1, 4)]))


def perframe(pic, clip, box):
    env = {"PATH": "/usr/bin:/bin", "MARGIN": str(M)}
    if box:
        env["BOX"] = ",".join(str(v) for v in box)
    text = subprocess.run([sys.executable, "-I", PERFRAME, pic, str(clip)], capture_output=True, text=True, env=env).stdout
    for line in text.splitlines():
        if line.strip().startswith("detail:"):
            vals = [float(v) for v in line.split(":", 1)[1].split()]
            return {f: vals[PF_FR.index(f)] for f in (8, 24, 120) if PF_FR.index(f) < len(vals)}
    return None


rows = []
for frames in lengths:
    at = [8, 24, 96] + ([120] if frames == 243 else [])
    for seed in range(5):
        cols = {"NOV": Path(NOV.format(frames=frames, seed=seed))}
        for arm in ("S", "L"):
            p = clips / f"{arm}-f{frames}-s{seed}.uf20.mp4"
            if p.exists():
                cols[arm] = p
        if len(cols) < 2:
            print(f"ROW f{frames} s{seed}: no clip of today", flush=True)
            continue
        x, y0, w, h = wins[f"f{frames}-s{seed}"]
        win = (slice(y0 - M, y0 - M + h), slice(x - M, x - M + w))
        Y = {k: luma(p) for k, p in cols.items()}
        row = {"frames": frames, "seed": seed, "window": [x, y0, w, h], "n": {k: len(v) for k, v in Y.items()}, "cols": {}}
        masks = {k: still(v) for k, v in Y.items()}
        strict = {k: still(v, (96, len(v) - 1)) for k, v in Y.items()}
        for k in cols:
            c = {"whole": {}, "window": {}, "like": {}}
            for f in at:
                a, b = f32(Y[k], f), f32(Y["NOV"], f)
                c["whole"][f] = lap(a)
                c["window"][f] = lap(a[win])
                c["like"][f] = float(np.corrcoef(blur(a)[win].ravel(), blur(b)[win].ravel())[0, 1])
            joint = masks[k] & masks["NOV"]
            c["still_share"] = float(masks[k].mean())
            c["joint_share"] = float(joint.mean())
            if joint.mean() >= 0.05:
                c["flicker"], c["flicker_nov"] = flicker(Y[k], joint), flicker(Y["NOV"], joint)
            js = strict[k] & strict["NOV"]
            c["strict_share"] = float(js.mean())
            if js.mean() >= 0.01:
                c["strict_flicker"], c["strict_flicker_nov"] = flicker(Y[k], js), flicker(Y["NOV"], js)
            pic = NOVPIC.format(frames=frames, seed=seed)
            c["perframe_window"] = perframe(pic, cols[k], [x, y0, w, h])
            c["perframe_whole"] = perframe(pic, cols[k], None)
            row["cols"][k] = c
        raw = clips / f"S-f{frames}-s{seed}.raw17.mp4"
        if raw.exists():
            yr = luma(raw)
            row["raw17"] = {"whole": {f: lap(f32(yr, f)) for f in at}, "window": {f: lap(f32(yr, f)[win]) for f in at}}
            del yr
        rows.append(row)
        # 2x crops: one line per frame, one column per clip, the subject window of the rule
        pics = {k: rgb(p, at) for k, p in cols.items()}
        sheet = Image.new("RGB", (2 * w * len(cols), (2 * h + 22) * len(at)), (0, 0, 0))
        draw = ImageDraw.Draw(sheet)
        for j, f in enumerate(at):
            for i, k in enumerate(cols):
                crop = Image.fromarray(pics[k][j][y0 : y0 + h, x : x + w]).resize((2 * w, 2 * h), Image.NEAREST)
                sheet.paste(crop, (i * 2 * w, j * (2 * h + 22) + 22))
                r = row["cols"][k]
                draw.text((i * 2 * w + 6, j * (2 * h + 22) + 5), f"{k}  f{frames} seed {seed} frame {f}  detail/NOV {r['window'][f] / row['cols']['NOV']['window'][f]:.2f}  like {r['like'][f]:.2f}", fill=(255, 255, 0))
        sheet.save(out / "crops" / f"f{frames}-s{seed}.png")
        small = Image.new("RGB", (w * len(cols), h * len(at)))
        for j, f in enumerate(at):
            for i, k in enumerate(cols):
                small.paste(Image.fromarray(pics[k][j][y0 : y0 + h, x : x + w]), (i * w, j * h))
        small.save(out / "crops" / f"small-f{frames}-s{seed}.png")
        print(f"ROW f{frames} s{seed}: {' '.join(cols)}", flush=True)
        del Y, pics
        (out / "rows.json").write_text(json.dumps(rows, indent=1))

# the table
L = []
for frames in lengths:
    mine = [r for r in rows if r["frames"] == frames]
    if not mine:
        continue
    at = [8, 24, 96] + ([120] if frames == 243 else [])
    for arm in ("S", "L"):
        got = [r for r in mine if arm in r["cols"]]
        if not got:
            continue
        L.append(f"{frames} frames, {arm} / NOV (x264 ultrafast crf 20 both sides), seeds {','.join(str(r['seed']) for r in got)}")
        L.append("  seed | subject window detail at " + " ".join(f"{f:>5}" for f in at) + " | like content " + " ".join(f"{f:>4}" for f in at) + " | whole frame " + " ".join(f"{f:>5}" for f in at) + " | still flicker today/NOV = ratio (joint still %) | strict mask ratio (%)")
        mean = {"window": {f: [] for f in at}, "whole": {f: [] for f in at}, "fl": [], "sfl": []}
        for r in got:
            c, n = r["cols"][arm], r["cols"]["NOV"]
            wr = {f: c["window"][f] / n["window"][f] for f in at}
            hr = {f: c["whole"][f] / n["whole"][f] for f in at}
            for f in at:
                mean["whole"][f].append(hr[f])
                if c["like"][f] >= 0.5:
                    mean["window"][f].append(wr[f])
            fl = "no row (joint still under 5 %)"
            if "flicker" in c:
                mean["fl"].append(c["flicker"] / c["flicker_nov"])
                fl = f"{c['flicker']:.2f}/{c['flicker_nov']:.2f} = {c['flicker'] / c['flicker_nov']:.3f} ({100 * c['joint_share']:.0f}%)"
            sf = "-"
            if "strict_flicker" in c:
                mean["sfl"].append(c["strict_flicker"] / c["strict_flicker_nov"])
                sf = f"{c['strict_flicker'] / c['strict_flicker_nov']:.3f} ({100 * c['strict_share']:.0f}%)"
            L.append(f"  {r['seed']:>4} | " + " " * 26 + " ".join(f"{wr[f]:5.2f}" + ("" if c["like"][f] >= 0.5 else "*") for f in at) + " | " + " " * 13 + " ".join(f"{c['like'][f]:4.2f}" for f in at) + " | " + " " * 12 + " ".join(f"{hr[f]:5.2f}" for f in at) + f" | {fl} | {sf}")
        mw = {f: (float(np.mean(v)) if v else None) for f, v in mean["window"].items()}
        mh = {f: float(np.mean(v)) for f, v in mean["whole"].items()}
        L.append("  mean | " + " " * 26 + " ".join("  n/a" if mw[f] is None else f"{mw[f]:5.2f}" for f in at) + " | " + " " * 13 + " " * (5 * len(at) - 1) + " | " + " " * 12 + " ".join(f"{mh[f]:5.2f}" for f in at) + " | " + (f"mean ratio {np.mean(mean['fl']):.3f} over {len(mean['fl'])} seeds" if mean["fl"] else "no flicker row") + " | " + (f"{np.mean(mean['sfl']):.3f}" if mean["sfl"] else "-"))
        L.append("  (* = like-content correlation under 0.5: content differs, left out of the mean, judged from crops)")
        vals = [v for v in mw.values() if v is not None]
        word = "no like-content frame" if not vals else "SOFTER on the numbers (crops decide)" if min(vals) <= 0.90 else "SHARPER on the numbers (crops decide)" if max(vals) >= 1.10 else "LEVEL"
        wword = "lower by 0.10 or more at a frame" if min(mh.values()) <= 0.90 else "higher by 0.10 or more at a frame" if max(mh.values()) >= 1.10 else "level"
        fword = "no row" if not mean["fl"] else "MORE FLICKER" if np.mean(mean["fl"]) >= 1.03 else "LESS FLICKER" if np.mean(mean["fl"]) <= 0.97 else "level"
        L.append(f"  first pass, {frames} frames {arm}: subject window {word}; whole frame {wword}; still-pixel flicker {fword}" + ("" if arm == "S" else "  [arm L is outside RULE.txt: a look at the removed default]"))
        pf = [r["cols"][arm].get("perframe_window") for r in got]
        pn = [r["cols"]["NOV"].get("perframe_window") for r in got]
        if all(pf) and all(pn):
            L.append("  support, perframe.py itself (picture = frame 8 of the NOV clip, BOX = the window), detail today/NOV per seed: " + "; ".join(" ".join(f"{f}:{a[f] / b[f]:.2f}" for f in a if f in b and b[f]) for a, b in zip(pf, pn)))
        if arm == "S" and all("raw17" in r for r in got):
            L.append("  support, raw export of today (veryfast crf 17 mbtree=0) / NOV, window detail per seed: " + "; ".join(" ".join(f"{f}:{r['raw17']['window'][f] / r['cols']['NOV']['window'][f]:.2f}" for f in at) for r in got))
        L.append("")
(out / "rows.txt").write_text("\n".join(L) + "\n")
print("\n".join(L))
print(f"MEASURE1440 done: {len(rows)} rows, {out}/rows.json rows.txt crops/")
