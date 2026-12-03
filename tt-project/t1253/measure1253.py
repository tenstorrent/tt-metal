#!/usr/bin/env python
"""t1253: export a stage's clips and measure each one pass / two-pass pair by RULE-SHAPES.txt.

  fasth3-cpu python -I measure1253.py <stage.json> <rows.json> > <table block.txt>

stage.json: {"pairs": [[label, one-pass clip, two-pass clip], ...], "singles": [[label, clip], ...]}
A clip is its name under /home/smarton/fasth3/data/t1253/out/<label>/, or [record json, exported mp4] for a clip
another task rendered and exported. Writes clips/ and crops/ under /home/smarton/fasth3/private/two-pass-shapes/.
Helpers after tt-project/t1236/pair1236.py (detail) and tt-project/t1260/measure1260.py (head move, flicker).
"""

import json
import math
import os
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
from PIL import Image

D = Path("/home/smarton/fasth3/data/t1253")
X = Path("/home/smarton/fasth3/private/two-pass-shapes")
MODEL = {"v1t": "erosmax", "v1tm025": "mystic"}
ARM = {"eu": "one-pass", "2p": "two-pass", "fb": "fallback-one-pass"}
HEAD = {(1344, 768): (240, 328, 224, 208)}  # task 1260's head window (x0, y0, w, h)
WINDOWS = {"text": (1150, 300, 192), "leaves": (0, 270, 192)}  # first.py's, at 1344x768
ENC = (
    "-an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p "
    "-x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv -r 24"
).split()


def ff(*args, capture=False):
    return subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "4", *map(str, args)], capture_output=capture, check=True)


def decode(path, pix, w, h, frames=None):
    vf = ["-vf", "select='" + "+".join(f"eq(n\\,{t})" for t in frames) + "'", "-vsync", "0"] if frames else []
    raw = ff("-i", path, *vf, "-f", "rawvideo", "-pix_fmt", pix, "-", capture=True).stdout
    if pix == "yuv420p":
        return np.ascontiguousarray(np.frombuffer(raw, np.uint8).reshape(-1, h * 3 // 2, w)[:, :h])
    a = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 1 if pix == "gray" else 3)
    return a[..., 0] if pix == "gray" else a


def luma(y8):  # TV-range Y plane -> 0..255
    return np.clip((y8.astype(np.float32) - 16.0) * (255.0 / 219.0), 0.0, 255.0)


def lap(f):
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())


def half(a):  # 2x2 mean
    return (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]) / 4


def shift(a0, yt, box):  # task 1260's rule h3
    x0, y0, w, h = box
    best = None
    for dy in range(-24, 25):
        for dx in range(-24, 25):
            m = float(np.mean((yt[y0 + dy : y0 + dy + h, x0 + dx : x0 + dx + w] - a0) ** 2))
            key = (m, dx * dx + dy * dy)
            if best is None or key < best[0]:
                best = (key, dx, dy)
    return best[1], best[2]


def clip(label, c):
    """The clip's record, its exported mp4 (made here when it is ours) and its sound figures."""
    if isinstance(c, list):
        rec, out = json.loads(Path(c[0]).read_text()), Path(c[1])
        aud = Path(c[0]).with_suffix("").with_suffix(".aud.npy") if c[0].endswith(".json") else None
        aud = Path(c[0][: -len(".json")] + ".aud.npy")
    else:
        src = D / "out" / label / c
        rec = json.loads(Path(f"{src}.json").read_text())
        aud = Path(f"{src}.aud.npy")
        _, sec, size, fw, arm, seed = c[len(label) + 1 :].split("-")[:6]
        out = X / "clips" / f"{MODEL[label]}-{sec}s-{size}-{ARM[arm]}-{fw}-{seed}.mp4"
    a = np.load(aud).astype(np.float32)
    if a.ndim == 2 and a.shape[0] <= 8 and a.shape[0] < a.shape[1]:
        a = a.T
    rate = int(rec["sampling_rate"])
    if not out.exists():
        w, h = rec["size"]
        v, wav, mux = (D / "tmp" / f"{c}.{e}" for e in ("v.mp4", "wav", "mux.mp4"))
        ff("-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", "24", "-i", f"{src}.yuv", *ENC, v)
        with wave.open(str(wav), "wb") as f:
            f.setnchannels(a.shape[1] if a.ndim == 2 else 1)
            f.setsampwidth(2)
            f.setframerate(rate)
            f.writeframes((np.clip(a, -1, 1) * 32767).astype("<i2").tobytes())
        ff("-i", v, "-i", wav, "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", mux)
        os.replace(mux, out)
    snd = {
        "seconds": round(len(a) / rate, 2),
        "peak": round(float(np.abs(a).max()), 3),
        "rms": round(float(np.sqrt((a**2).mean())), 4),
        "clipped_samples": int((np.abs(a) >= 0.999).sum()),
    }
    return rec, out, snd, a


def measure(rec, mp4, pic):
    w, h = rec["size"]
    y8 = decode(mp4, "yuv420p", w, h)
    n = len(y8)
    fr = [0, 8, 24, min(120, n - 1)]
    P = np.asarray(Image.open(pic).convert("RGB"), np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    lp, lph = lap(P), lap(half(P))
    L = {t: luma(y8[t]) for t in fr}
    row = {
        "frames": n,
        "at": fr,
        "hair": [round(lap(L[t]) / lp, 3) for t in fr],
        "edge": [round(lap(half(L[t])) / lph, 3) for t in fr],
        "luma": [round(float(L[t].mean() - P.mean()), 1) for t in fr],
    }
    g = decode(mp4, "gray", w, h)
    sx, sy = w / 1344.0, h / 768.0
    for k, (x0, y0, s) in WINDOWS.items():  # first.py's static number
        a, b, q = int(x0 * sx), int(y0 * sy), int(s * sx)
        d = g[24:, b : b + q, a : a + q].astype(np.float32)
        d = d[1:] - d[:-1]
        row[f"flicker_{k}"] = round(float(np.abs(d - d.mean((1, 2), keepdims=True)).mean()), 3)
    del g
    # the end of the clip and its edges: frame-to-frame step, frame luma, row and column means of the last 8 frames
    step = [float(np.abs(y8[t].astype(np.int16) - y8[t - 1]).mean()) for t in range(1, n)]
    mid = float(np.median(step[24 : n - 9]))
    row["end_step"] = [round(s / mid, 2) for s in step[-8:]]
    row["end_luma"] = [round(float(luma(y8[t]).mean() - P.mean()), 1) for t in range(n - 8, n)]
    tail = y8[-8:].astype(np.float32)
    for k, m in (("bottom_rows", tail.mean((0, 2))), ("right_cols", tail.mean((0, 1)))):
        j = np.abs(np.diff(m))
        row[k] = {"edge16_max_jump": round(float(j[-16:].max()), 2), "inside_p99_jump": round(float(np.percentile(j[16:-16], 99)), 2)}
    if (w, h) in HEAD:
        box = HEAD[(w, h)]
        x0, y0, bw, bh = box
        a0 = luma(y8[0])[y0 : y0 + bh, x0 : x0 + bw]
        sh = [(0, 0)] + [shift(a0, luma(y8[t]), box) for t in range(1, 13)]
        move = [math.hypot(dx, dy) for dx, dy in sh]
        row["head_shift"] = sh
        row["head_move"] = [round(m, 1) for m in move]
        row["head_pulse"] = round(max(move[1:7]) - min(move[7:13]), 1)
        row["head_luma"] = [round(float(luma(y8[t])[y0 : y0 + bh, x0 : x0 + bw].mean() - P[y0 : y0 + bh, x0 : x0 + bw].mean()), 1) for t in range(13)]
    return row, y8


def times(rec):
    sec = rec.get("sections_s") or {}
    r = {
        "render_s": rec.get("render_s"),
        "steps": len(rec.get("step_s") or []),
        "steps_sum_s": round(sum(rec.get("step_s") or []), 3),
        "sections_s": {k: round(v, 3) for k, v in sec.items()},
        "sections_sum_s": round(sum(sec.values()), 3),
        "cache_misses": sum((rec.get("program_cache_misses") or {}).values()),
        "log": rec.get("upscale_log"),
        "sampler": rec.get("sampler"),
        "forwards": rec.get("forwards"),
        "timed": rec.get("timed"),
    }
    if r["render_s"] is not None:
        r["residue_s"] = round(r["render_s"] - r["sections_sum_s"], 3)
    return r


def tiles(rows, tw, th, out):  # rows: lists of HxWx3 uint8 pictures
    sheet = Image.new("RGB", (tw * max(len(r) for r in rows), th * len(rows)))
    for j, r in enumerate(rows):
        for i, a in enumerate(r):
            sheet.paste(Image.fromarray(a).resize((tw, th), Image.LANCZOS if a.shape[1] > tw else Image.NEAREST), (i * tw, j * th))
    sheet.save(out)


def looks(tag, pic, arms, w, h, fr, n):
    """Sheets under crops/: the open frames, the head window, the last 8 frames, the bottom rows of the last frame."""
    P = np.asarray(Image.open(pic).convert("RGB"), np.uint8)
    want = sorted(set(fr) | set(range(n - 8, n)))
    rgb = [dict(zip(want, decode(mp4, "rgb24", w, h, want))) for mp4 in arms]
    tw, th = (448, 448 * h // w) if w >= h else (256 * w // h, 256)
    tiles([[P] + [a[t] for t in fr] for a in rgb], tw, th, X / "crops" / f"{tag}-open.png")
    tiles([[a[t] for t in range(n - 8, n)] for a in rgb], tw * 3 // 4, th * 3 // 4, X / "crops" / f"{tag}-end.png")
    tiles([[a[n - 1][-96:]] for a in rgb], w, 96, X / "crops" / f"{tag}-bottom.png")
    if (w, h) in HEAD:
        x0, y0, bw, bh = HEAD[(w, h)]
        c = lambda a: a[y0 : y0 + bh, x0 : x0 + bw]  # noqa: E731
        tiles([[c(P)] + [c(a[t]) for t in fr] for a in rgb], bw * 2, bh * 2, X / "crops" / f"{tag}-head.png")


def verdict(one, two):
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
    for k in ("flicker_text", "flicker_leaves"):
        if two[k] > 1.15 * one[k]:
            worse.append(f"{k[8:]} flicker (swims)")
    return ("worse: " + ", ".join(worse)) if worse else ("better: " + ", ".join(better)) if better else "same"


def line(name, m):
    f = lambda v: " ".join(f"{x:g}" for x in v)  # noqa: E731
    s = f"  {name}: hair {f(m['hair'])} | edge {f(m['edge'])} | luma {f(m['luma'])} | flicker text {m['flicker_text']} leaves {m['flicker_leaves']}\n"
    s += f"      last 8 frames: step/median {f(m['end_step'])}; luma {f(m['end_luma'])}; bottom rows jump {m['bottom_rows']['edge16_max_jump']} (inside p99 {m['bottom_rows']['inside_p99_jump']}), right columns {m['right_cols']['edge16_max_jump']} ({m['right_cols']['inside_p99_jump']})\n"
    if "head_pulse" in m:
        dip = "dip" if m["head_pulse"] >= 3 else "no dip"
        s += f"      head: pulse {m['head_pulse']} px ({dip}); move t=1..12 {f(m['head_move'][1:])}; head luma t=0..12 {f(m['head_luma'])}\n"
    return s


def tline(name, t, snd):
    s = f"  {name}: {t['render_s']} s a clip ({t['forwards']} forwards, {t['sampler']}); steps {t['steps_sum_s']} s over {t['steps']}; stages {t['sections_s']} = {t['sections_sum_s']} s; residue {t.get('residue_s')} s; compiled or traced again: {'yes' if t['cache_misses'] else 'no'}\n"
    ok = snd["rms"] > 1e-4 and snd["clipped_samples"] == 0 and snd["peak"] < 1.0
    s += f"      sound: {snd['seconds']} s, peak {snd['peak']}, rms {snd['rms']}, clipped samples {snd['clipped_samples']}: {'present, not clipped' if ok else 'CHECK'}\n"
    return s


def main():
    stage = json.loads(Path(sys.argv[1]).read_text())
    rows = {"pairs": [], "singles": []}
    for label, c1, c2 in stage.get("pairs", []):
        (r1, m1, s1, a1), (r2, m2, s2, a2) = clip(label, c1), clip(label, c2)
        w, h = r2["size"]
        pic = r2["pictures"]["image"]
        (one, y1), (two, y2) = measure(r1, m1, pic), measure(r2, m2, pic)
        tag = m2.stem.replace("-two-pass", "").replace("-f8", "")
        n = min(len(y1), len(y2))
        mse = float(np.mean((y1[:n].astype(np.float32) - y2[:n]) ** 2))
        k = min(len(a1), len(a2))
        first = {
            "psnr_db": round(10 * math.log10(255.0**2 / mse), 2),
            "pcc": round(float(np.corrcoef(y1[:n:8].ravel(), y2[:n:8].ravel())[0, 1]), 4),
            "audio_cos": round(float((a1[:k] * a2[:k]).sum() / (np.linalg.norm(a1[:k]) * np.linalg.norm(a2[:k]) + 1e-9)), 4),
        }
        del y1, y2
        looks(tag, pic, (m1, m2), w, h, two["at"], two["frames"])
        pair = X / "clips" / f"{tag}-pair-left-one-pass-right-two-pass.mp4"
        if not pair.exists():
            tmp = D / "tmp" / pair.name
            ff("-i", m1, "-i", m2, "-filter_complex", f"[0:v]scale={w // 2}:{h // 2}[a];[1:v]scale={w // 2}:{h // 2}[b];[a][b]hstack", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", tmp)
            os.replace(tmp, pair)
        row = {"tag": tag, "label": label, "size": [w, h], "one": one, "two": two, "one_time": times(r1), "two_time": times(r2),
               "one_sound": s1, "two_sound": s2, "first_pass": first, "verdict": verdict(one, two), "clips": [m1.name, m2.name, pair.name]}  # fmt: skip
        rows["pairs"].append(row)
        print(f"{tag}: {two['frames']} frames at {w}x{h}, measured at frames {two['at']}; start picture = 1.0 for detail, 0 for luma")
        print(f"  log: {row['two_time']['log']}")
        print(tline("one pass", row["one_time"], s1) + tline("two-pass", row["two_time"], s2), end="")
        print(line("one pass", one) + line("two-pass", two), end="")
        print(f"  two-pass against one pass: {row['verdict']} (first pass only: PSNR {first['psnr_db']} dB, PCC {first['pcc']}, audio cosine {first['audio_cos']})\n")
    for label, c in stage.get("singles", []):
        rec, mp4, snd, _ = clip(label, c)
        w, h = rec["size"]
        y8 = decode(mp4, "yuv420p", w, h)
        n = len(y8)
        fr = [0, 8, 24, min(120, n - 1)]
        tag = mp4.stem
        looks(tag, rec["pictures"]["image"], (mp4,), w, h, fr, n)
        rows["singles"].append({"tag": tag, "label": label, "size": [w, h], "frames": n, "time": times(rec), "sound": snd, "clips": [mp4.name]})
        print(f"{tag}: {n} frames at {w}x{h}\n  log: {rec.get('upscale_log')}\n" + tline("clip", times(rec), snd))
    Path(sys.argv[2]).write_text(json.dumps(rows, indent=1) + "\n")


if __name__ == "__main__":
    main()
