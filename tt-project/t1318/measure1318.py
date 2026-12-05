#!/usr/bin/env python
"""t1318: export and measure the one pass / two-pass pairs of 8 portrait and square cells on seeds 42, 44, 43.

  fasth3-cpu python -I measure1318.py measure [<cell> ...]   exports, rows (one json a pair), pair videos, sheets,
                                                             and the one-pass clip sharpened as serving exports it
  fasth3-cpu python -I measure1318.py sheets                 the per-cell sheets only (needs the exports)

The measures are RULE-SHAPES.txt's, taken with tt-project/t1253/measure1253.py's own functions (detail, luma, the two
flicker windows, the end-of-clip numbers) on this task's data and result folders; the export adds mbtree=0 (the served
stream recipe). Added here: the sound line as RULE-SHAPES-READING.txt reads it (longest run of samples at full scale in
one channel, after tt-project/t1312/runs1312.py), the two supporting figures of the rule's addition of 12-03 (block
shake after t1253/still1253.py, block step after a shift after t1253/move1253.py), how far each flicker window's
content drifts, a labelled pair video 1280 px wide and one sheet a cell with the three seeds.
Rows: /home/smarton/fasth3/data/t1318/rows/<cell>-s<seed>.json. Clips and sheets: two-pass-shapes/three-seeds/.
"""

import importlib.util
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

T = Path("/home/smarton/fasth3/tt-metal/tt-project")
_s = importlib.util.spec_from_file_location("measure1253", T / "t1253" / "measure1253.py")
m = importlib.util.module_from_spec(_s)
_s.loader.exec_module(m)
D = m.D = Path("/home/smarton/fasth3/data/t1318")
X = m.X = Path("/home/smarton/fasth3/private/two-pass-shapes/three-seeds")
m.ENC = (
    "-an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p "
    "-x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:mbtree=0 -r 24"
).split()
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
SEEDS = (42, 44, 43)
CELLS = {  # cell: (seconds, W, H, frames)
    "p768x1344-4s": (4, 768, 1344, 107),
    "p768x1344-5s": (5, 768, 1344, 124),
    "p768x1344-6s": (6, 768, 1344, 158),
    "p768x1344-8s": (8, 768, 1344, 192),
    "sq768x768-4s": (4, 768, 768, 107),
    "sq768x768-8s": (8, 768, 768, 192),
    "sq768x768-10s": (10, 768, 768, 243),
    "sq768x768-15s": (15, 768, 768, 362),
}
HAIR = {(768, 1344): (420, 760, 192), (768, 768): (0, 340, 192)}  # a native-size window (x0, y0, side) for the crops
FULL = 0.999  # "at full scale", the bound TABLE-SHAPES.txt counted its full-scale samples with
# serving's export filter on one-pass ErosMax and Mystic clips at its main aca13af825f1 (h3.py:237-239; run 4799):
# luma 5x5 at 0.5, colour untouched. Two-pass jobs are not sharpened there.
SHARP = "unsharp=5:5:0.5:5:5:0"


def names(cell, seed):
    sec, w, h, _ = CELLS[cell]
    return tuple(f"v1t-ex4s-{sec}-{w}x{h}-{a}-s{seed}" for a in ("f6-eu", "f8-2p"))


def runs(a):
    """Per channel: samples at full scale and the longest run of them in a row (the reading of (ii) c)."""
    a = a if a.ndim == 2 else a[:, None]
    out = []
    for ch in range(a.shape[1]):
        r = {}
        for thr in (FULL, 0.99):
            mask = np.abs(a[:, ch]) >= thr
            d = np.diff(np.concatenate(([0], mask.astype(np.int8), [0])))
            s, e = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
            r[f">={thr}"] = {"samples": int(mask.sum()), "longest_run": int((e - s).max()) if len(s) else 0}
        out.append(r)
    return out


def sound(a, mp4):
    a = a if a.ndim == 2 else a[:, None]
    raw = m.ff("-i", mp4, "-vn", "-f", "f32le", "-acodec", "pcm_f32le", "-ac", a.shape[1], "-", capture=True).stdout
    b = np.frombuffer(raw, np.float32).reshape(-1, a.shape[1])
    s = {
        "peak": round(float(np.abs(a).max()), 4),
        "rms": round(float(np.sqrt((a.astype(np.float64) ** 2).mean())), 4),
        "saved": runs(a),
        "mp4_peak": round(float(np.abs(b).max()), 4),
        "mp4": runs(b),
    }
    s["longest_run"] = max(c[f">={FULL}"]["longest_run"] for c in s["saved"])
    s["full_scale_samples"] = sum(c[f">={FULL}"]["samples"] for c in s["saved"])
    s["present"] = s["rms"] > 1e-4
    s["ok"] = bool(s["present"] and s["longest_run"] < 3)
    return s


def motion(mp4, w, h):
    """Block shake (still1253.py) and block step after a shift of up to 5 px (move1253.py), second half of the clip;
    and, per flicker window, how far its content drifts from frame 24 (largest mean |Y[t]-Y[24]|, every 12th frame)."""
    g = m.decode(mp4, "gray", w, h)
    n = len(g)
    r = {}
    sx, sy = w / 1344.0, h / 768.0
    for k, (x0, y0, s) in m.WINDOWS.items():
        a, b, q = int(x0 * sx), int(y0 * sy), int(s * sx)
        win = m.luma(g[24::12, b : b + q, a : a + q])
        r[f"drift_{k}"] = round(float(np.abs(win[1:] - win[0]).mean((1, 2)).max()), 1)
    y = m.luma(g[n // 2 :])
    del g
    bh, bw = h // 32, w // 32
    blk = lambda d: d[:, : bh * 32, : bw * 32].reshape(len(d), bh, 32, bw, 32).mean((2, 4))  # noqa: E731
    q = lambda a: [round(float(np.percentile(a, p)), 3) for p in (25, 50)]  # noqa: E731
    r["step_q25_med"] = q(np.median(blk(np.abs(y[1:] - y[:-1])), 0))
    r["shake_q25_med"] = q(np.median(blk(np.abs(y[1:-1] - 0.5 * (y[:-2] + y[2:]))), 0))
    M = 5
    bh, bw = (h - 2 * M) // 32, (w - 2 * M) // 32
    moved = []
    for t in range(1, len(y), 4):
        a = y[t][M : M + bh * 32, M : M + bw * 32]
        best = None
        for dy in range(-M, M + 1):
            for dx in range(-M, M + 1):
                e = np.abs(a - y[t - 1][M + dy : M + dy + bh * 32, M + dx : M + dx + bw * 32]).reshape(bh, 32, bw, 32).mean((1, 3))
                best = e if best is None else np.minimum(best, e)
        moved.append(best)
    r["moved_q25_med"] = q(np.median(np.stack(moved), 0))
    return r


def bar(text_l, text_r, mid, out):
    im = Image.new("RGB", (1280, 40), (0, 0, 0))
    d = ImageDraw.Draw(im)
    f, f2 = ImageFont.truetype(FONT, 22), ImageFont.truetype(FONT, 15)
    d.text((12, 7), text_l, font=f, fill=(255, 255, 255))
    d.text((652, 7), text_r, font=f, fill=(255, 255, 255))
    d.text((1268 - d.textlength(mid, font=f2), 12), mid, font=f2, fill=(190, 190, 190))
    d.line((640, 0, 640, 40), fill=(120, 120, 120))
    im.save(out)


def pairvideo(cell, seed, m1, m2, served=False):
    _, w, h, _ = CELLS[cell]
    left = "one-pass-sharpened-as-served" if served else "one-pass"
    out = X / "clips" / f"pair-{cell}-s{seed}-left-{left}-right-two-passes.mp4"
    if not out.exists():
        hh = 640 * h // w
        png, tmp = D / "tmp" / f"bar-{cell}-s{seed}.png", D / "tmp" / out.name
        bar("one pass (6), sharpened as served" if served else "one pass (6 forwards)", "two passes (8 + 3)", f"ErosMax {cell} seed {seed}", png)
        m.ff("-i", m1, "-i", m2, "-i", png, "-filter_complex",
             f"[0:v]scale=640:{hh}[a];[1:v]scale=640:{hh}[b];[a][b]hstack,pad=1280:{hh + 40}:0:40:black[v];[v][2:v]overlay=0:0",
             "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", tmp)  # fmt: skip
        os.replace(tmp, out)
    return out


def detail_verdict(one, two):
    """RULE-SHAPES.txt (iv) on detail and luma (the two measures that decide where the flicker windows are not still)."""
    worse, better = [], []
    for k in ("hair", "edge"):
        r = [two[k][i] / one[k][i] for i in (1, 2, 3)]
        if min(r) < 0.9:
            worse.append(f"{k} detail")
        elif min(r) > 1.1:
            better.append(f"{k} detail")
    d = [abs(two["luma"][i]) - abs(one["luma"][i]) for i in (1, 2, 3)]
    if max(d) > 2:
        worse.append("luma")
    elif max(d) < -2:
        better.append("luma")
    return ("worse: " + ", ".join(worse)) if worse else ("better: " + ", ".join(better)) if better else "same"


def pair(cell, seed):
    sec, w, h, frames = CELLS[cell]
    out = D / "rows" / f"{cell}-s{seed}.json"
    if out.exists():
        return json.loads(out.read_text())
    c1, c2 = names(cell, seed)
    err = [c for c in (c1, c2) if (D / "out" / "v1t" / f"{c}.error").exists()]
    if err or not all((D / "out" / "v1t" / f"{c}.json").exists() for c in (c1, c2)):
        return {"cell": cell, "seed": seed, "missing": True, "error_files": err}
    (r1, m1, _, a1), (r2, m2, _, a2) = m.clip("v1t", c1), m.clip("v1t", c2)
    pic = r2["pictures"]["image"]
    (one, y1), (two, y2) = m.measure(r1, m1, pic), m.measure(r2, m2, pic)
    n = min(len(y1), len(y2))
    mse = float(np.mean((y1[:n].astype(np.float32) - y2[:n]) ** 2))
    k = min(len(a1), len(a2))
    first = {
        "psnr_db": round(10 * math.log10(255.0**2 / mse), 2),
        "pcc": round(float(np.corrcoef(y1[:n:8].ravel(), y2[:n:8].ravel())[0, 1]), 4),
        "audio_cos": round(float((a1[:k] * a2[:k]).sum() / (np.linalg.norm(a1[:k]) * np.linalg.norm(a2[:k]) + 1e-9)), 4),
    }
    del y1, y2
    tag = f"{cell}-s{seed}"
    m.looks(tag, pic, (m1, m2), w, h, two["at"], two["frames"])
    log = r2.get("upscale_log") or []
    want = [f"low-res first stage: 8 of 8 forwards at latent {h * 2 // 3 // 16}x{w * 2 // 3 // 16}", f"learned latent upscale to {w // 16}x{h // 16}", "refine pass: 3 forwards from sigma 0.813"]
    row = {
        "cell": cell, "seed": seed, "size": [w, h], "asked_frames": frames, "picture": pic,
        "one": one, "two": two, "one_time": m.times(r1), "two_time": m.times(r2),
        "one_sound": sound(a1, m1), "two_sound": sound(a2, m2), "first_pass": first,
        "one_motion": motion(m1, w, h), "two_motion": motion(m2, w, h),
        "log_ok": len(log) == 3 and all(g.startswith(x) for g, x in zip(log, want)),
        "frames_ok": one["frames"] == frames and two["frames"] == frames and list(r1["size"]) == [w, h] and list(r2["size"]) == [w, h],
        "same_start_noise": r1["noise_sha256"][0] == r2["noise_sha256"][0],
        "noise_sha256": [r1["noise_sha256"], r2["noise_sha256"]],
        "host": [r1.get("host"), r2.get("host")],
        "one_steps": r1.get("step_s"), "two_steps": r2.get("step_s"),
        "detail_verdict": detail_verdict(one, two), "script_verdict": m.verdict(one, two),
        "clips": [m1.name, m2.name, pairvideo(cell, seed, m1, m2).name],
    }  # fmt: skip
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(row, indent=1) + "\n")
    os.replace(tmp, out)
    return row


def sharp(cell, seed):
    """The one-pass clip as serving exports it: the same lossless frames with SHARP in the x264 encode (the two-pass
    clip is not sharpened there). Its detail, luma, flicker windows and supporting figures, and the rule's detail and
    luma lines read against it. Kept apart from the pair's row: <cell>-s<seed>-sharp.json."""
    sec, w, h, _ = CELLS[cell]
    out, base = D / "rows" / f"{cell}-s{seed}-sharp.json", D / "rows" / f"{cell}-s{seed}.json"
    if out.exists():
        return json.loads(out.read_text())
    if not base.exists():
        return {"cell": cell, "seed": seed, "missing": True}
    row = json.loads(base.read_text())
    c1, _ = names(cell, seed)
    src = D / "out" / "v1t" / c1
    rec = json.loads(Path(f"{src}.json").read_text())
    mp4 = X / "clips" / f"erosmax-{sec}s-{w}x{h}-one-pass-f6-sharp-s{seed}.mp4"
    if not mp4.exists():
        tmp = D / "tmp" / mp4.name
        m.ff("-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", "24", "-i", f"{src}.yuv", "-vf", SHARP, *m.ENC, tmp)  # fmt: skip
        os.replace(tmp, mp4)
    one, _ = m.measure(rec, mp4, row["picture"])
    two = row["two"]
    r = {
        "cell": cell, "seed": seed, "filter": SHARP, "one_sharp": one, "one_sharp_motion": motion(mp4, w, h),
        "detail_verdict_served": detail_verdict(one, two), "script_verdict_served": m.verdict(one, two),
        "clips": [mp4.name, pairvideo(cell, seed, mp4, X / "clips" / row["clips"][1], served=True).name],
    }  # fmt: skip
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(r, indent=1) + "\n")
    os.replace(tmp, out)
    return r


def label(a, text):
    im = Image.fromarray(a)
    d = ImageDraw.Draw(im)
    f = ImageFont.truetype(FONT, 13)
    d.rectangle((0, 0, d.textlength(text, font=f) + 6, 17), fill=(0, 0, 0))
    d.text((3, 1), text, font=f, fill=(255, 255, 0))
    return np.asarray(im)


def sheets(cell):
    """One sheet a cell and kind, rows = seed x arm (one pass above two passes): open frames, last 8 frames, the
    flicker windows drawn on frames 24, n/2, n-1, and the native-size hair window enlarged 1.5x."""
    sec, w, h, n = CELLS[cell]
    at = [0, 8, 24, min(120, n - 1), n - 1]
    wf = [24, n // 2, n - 1]
    want = sorted(set(at) | set(wf) | set(range(n - 8, n)))
    tw, th = (224, 224) if w == h else (160, 280)
    x0, y0, s = HAIR[(w, h)]
    sx, sy = w / 1344.0, h / 768.0
    rows = {k: [] for k in ("open", "end", "win", "hair")}
    small = lambda a: np.asarray(Image.fromarray(a).resize((tw, th), Image.LANCZOS))  # noqa: E731
    for seed in SEEDS:
        P = np.asarray(Image.open(D / "frames" / f"ex4-first-{w}x{h}.png").convert("RGB"), np.uint8)
        for arm, name in zip(("one pass", "two passes"), ("one-pass-f6", "two-pass-f8")):
            mp4 = X / "clips" / f"erosmax-{sec}s-{w}x{h}-{name}-s{seed}.mp4"
            if not mp4.exists():
                continue
            f = dict(zip(want, m.decode(mp4, "rgb24", w, h, want)))
            tagl = f"s{seed} {arm}"
            rows["open"].append([label(small(P), f"{tagl}: picture")] + [label(small(f[t]), f"f{t}") for t in at])
            rows["end"].append([label(small(f[t]), f"{tagl} f{t}" if t == n - 8 else f"f{t}") for t in range(n - 8, n)])
            wr = []
            for t in wf:
                im = Image.fromarray(f[t])
                d = ImageDraw.Draw(im)
                for (k, (a, b, q)), col in zip(m.WINDOWS.items(), ((255, 0, 0), (0, 255, 0))):
                    d.rectangle((int(a * sx), int(b * sy), int(a * sx) + int(q * sx), int(b * sy) + int(q * sx)), outline=col, width=4)
                wr.append(label(small(np.asarray(im)), f"{tagl} f{t}" if t == 24 else f"f{t}"))
            rows["win"].append(wr)
            c = lambda a: a[y0 : y0 + s, x0 : x0 + s]  # noqa: E731
            rows["hair"].append([label(c(P), f"{tagl}: picture")] + [label(c(f[t]), f"f{t}") for t in at[1:4]])
    for k, r in rows.items():
        if r:
            a, b = (288, 288) if k == "hair" else (tw, th)
            m.tiles(r, a, b, X / "crops" / f"{cell}-{k}3.png")


def main():
    mode, cells = sys.argv[1], sys.argv[2:] or list(CELLS)
    for d in (D / "rows", D / "tmp", X / "clips", X / "crops"):
        d.mkdir(parents=True, exist_ok=True)
    for cell in cells:
        if mode == "measure":
            for seed in SEEDS:
                r = pair(cell, seed)
                print(f"{cell} s{seed}: " + ("MISSING " + str(r["error_files"]) if r.get("missing") else f"{r['detail_verdict']} | log {r['log_ok']} frames {r['frames_ok']} sound {r['two_sound']['ok']}"), flush=True)
                q = sharp(cell, seed)
                print(f"{cell} s{seed} one pass sharpened as served: " + ("MISSING" if q.get("missing") else q["detail_verdict_served"]), flush=True)
        sheets(cell)
        print(f"{cell}: sheets", flush=True)


if __name__ == "__main__":
    main()
