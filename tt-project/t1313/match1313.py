#!/usr/bin/env python3
"""match1313.py (task 1313, CPU only): brightness matches on the dim LightX2V reference clips of case ex4.

Reads the lossless yuv420p frames of clips other tasks kept, applies each match, exports and measures:
  L / median / H / 99th / C on the five frames of RULE-CPU.txt, on RULE-CPU.txt's own export (post1292.py's);
  clipped share, chroma at its limits and still-pixel flicker on the served stream recipe's export
  (sulphur's X264_ARGS: veryfast crf 17, bframes=0, mbtree=0, no sharpen).
Modes: run (rows to rows.jsonl, resumes), sheets (stills), table (rows-match.txt)."""
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H = 1344, 768
SIZE = W * H * 3 // 2
PICK = {158: [0, 40, 79, 120, 157], 141: [0, 35, 70, 105, 140], 124: [0, 31, 62, 93, 123]}
STILLS = [0, 40, 79, 120, 157]
D = "/home/smarton/fasth3/data"
OUT = "/home/smarton/fasth3/private/lx-ref-dark/match"
PICS = [f"{D}/t1275/frames/ex4-first.png", f"{D}/t1275/frames/ex4-last.png"]
FF = ["/usr/bin/ffmpeg", "-v", "error"]
COLOUR = "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv"
RULE_ENC = f"-an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params {COLOUR} -r 24".split()
STREAM_ENC = f"-an -c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params {COLOUR}:bframes=0:mbtree=0 -r 24".split()

# name: (lossless yuv, what it is, the 124-frame clip its level is read against)
CLIPS = {
    "l44": (f"{D}/t1227/out/lxd/lxd-fp-d-s44.yuv", "device job 477, 158 frames, seed 44, as served", "a44"),
    "pin": (f"{D}/t1292/out/pin/pin-fp-d-s44.yuv", "device job 574, 158 frames, seed 44, set like main", "a44"),
    "cpu158": (f"{D}/t1296/ref/ex4-158-s44/lossless.yuv", "CPU, authors' code, 158 frames, seed 44", "cpu124"),
    "l45": (f"{D}/t1292/out/brk/brk-bl-e-s45.yuv", "device job 582, 158 frames, seed 45", "a44"),
    "m44": (f"{D}/t1292/out/brk/brk-bm-d-s44.yuv", "device job 582, 141 frames, seed 44", "a44"),
    "a45": (f"{D}/t1292/out/brk/brk-ap-e-s45.yuv", "device job 582, 124 frames, seed 45", "a44"),
    "m45": (f"{D}/t1292/out/brk/brk-bm-e-s45.yuv", "device job 582, 141 frames, seed 45 (holds its level)", "a44"),
    "a44": (f"{D}/t1288/out/lxa/lxa-ap-d-s44.yuv", "device job 561, 124 frames, seed 44 (the level)", None),
    "cpu124": (f"{D}/t1296/ref/ex4-124-s44/lossless.yuv", "CPU, authors' code, 124 frames, seed 44 (the level)", None),
}
FULL = ["none", "b-off", "b-gain", "b-gainc", "b-ms", "b-gamma", "b-gammac", "a-off", "a-gain", "a-gainc", "a-gamma", "c1", "c2"]
SOME = ["none", "b-gain", "b-gainc", "b-gammac", "c2"]
MORE = ["a-gammac", "s-gammac"]  # added after the first rows: the curve toward what serving has (the pictures; frame 0 alone)
PLAN = {"l44": FULL + MORE, "pin": FULL + MORE, "cpu158": FULL + MORE, "l45": FULL + MORE, "m44": SOME + MORE, "a45": SOME + MORE,
        "m45": SOME + MORE, "a44": ["none"], "cpu124": ["none"]}
KEEP = {("l44", v) for v in ("none", "b-gain", "b-gainc", "b-gammac", "c1", "c2", "a-gammac", "s-gammac")} | {("a44", "none"), ("a45", "s-gammac"), ("m45", "s-gammac")}
WHAT = {
    "none": "as rendered",
    "b-off": "(b) offset only, luma, to the 124-frame clip's mean",
    "b-gain": "(b) gain about black (16), luma only, to the 124-frame clip's mean",
    "b-gainc": "(b) the same gain on luma and on chroma (about 128)",
    "b-ms": "(b) gain and offset, luma only, to the 124-frame clip's mean and spread",
    "b-gamma": "(b) a power curve between black and white, luma only, to the 124-frame clip's mean (not sulphur's)",
    "b-gammac": "(b) the power curve, and chroma scaled to the 124-frame clip's chroma level (not sulphur's)",
    "a-off": "(a) offset only, luma, to the two pictures' mean",
    "a-gain": "(a) gain about black (16), luma only, to the two pictures' mean",
    "a-gainc": "(a) the same gain on luma and on chroma (about 128)",
    "a-gamma": "(a) a power curve between black and white, luma only, to the two pictures' mean (not sulphur's)",
    "a-gammac": "(a) the power curve to the two pictures' mean, and chroma scaled to the pictures' chroma level (not sulphur's)",
    "s-gammac": "(a) the same curve and chroma gain fitted on frame 0 alone, lift only: what a stream could run (not sulphur's)",
    "c1": "(c) sulphur's ToneHold (182c889d5) with the first reference picture as the start picture",
    "c2": "(c) sulphur's luma match (5d106defd, the one LightX2V start-picture jobs run) with the first reference picture",
}

# sulphur's ref_fl_colour.rgb_to_yuv601: BT.601 limited range
_M = np.array([[65.481, 128.553, 24.966], [-37.797, -74.203, 112.0], [112.0, -93.786, -18.214]]) / 255.0
_O = np.array([16.0, 128.0, 128.0])


def load(path):
    a = np.fromfile(path, np.uint8)
    n = a.size // SIZE
    assert n in PICK and a.size == n * SIZE, (path, a.size)
    return a.reshape(n, H * 3 // 2, W)


def cover_crop(img, width, height):  # sulphur's
    if img.size == (width, height):
        return img
    import math
    scale = max(width / img.width, height / img.height)
    nw, nh = max(width, math.ceil(img.width * scale)), max(height, math.ceil(img.height * scale))
    x, y = (nw - width) // 2, (nh - height) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + width, y + height))


def picture_yuv(path):
    rgb = np.asarray(cover_crop(Image.open(path).convert("RGB"), W, H), dtype=np.float64)
    return rgb @ _M.T + _O


def chroma_level(run, step=1):
    c = run[::step, H:].astype(np.float32) - 128
    u, v = c[:, : H // 4].reshape(-1, H // 2, W // 2), c[:, H // 4:].reshape(-1, H // 2, W // 2)
    return float(np.sqrt(u * u + v * v).mean())


def levels(run):
    """Of the lossless frames: per-frame mean luma, the clip's mean, its spread (root of the mean frame variance), chroma level."""
    per = np.array([float(f[:H].mean()) for f in run])
    var = float(np.mean([float(f[:H].astype(np.float32).var()) for f in run]))
    return {"per": per, "mean": float(per.mean()), "spread": var ** 0.5, "f0": float(per[0]), "chroma": chroma_level(run)}


def to_lut(values):
    return np.clip(np.rint(values), 0, 255).astype(np.uint8)


def gamma_for(run, target):
    """The exponent g of y' = 16 + 219 * ((y - 16) / 219) ** g whose clip mean is the target (bisection on the histogram)."""
    hist = np.bincount(run[:, :H:2, ::2].ravel(), minlength=256).astype(np.float64)
    x = np.clip((np.arange(256) - 16) / 219.0, 0, 1)
    lo, hi = 0.2, 3.0
    for _ in range(50):
        g = (lo + hi) / 2
        if (hist * (16 + 219 * x ** g)).sum() / hist.sum() > target:
            lo = g
        else:
            hi = g
    return g, to_lut(16 + 219 * x ** g)


def tone_hold(run, pic_y):
    """sulphur's ToneHold.__call__ on a whole clip; returns the lifts it used."""
    off, drift, prev, lifts = 0.0, 0.0, None, []
    pic = np.clip(np.rint(pic_y), 0, 255)
    for n in range(run.shape[0]):
        y = run[n, :H]
        if n <= 16:
            small = y[::4, ::4].astype(np.int16)
            if n == 0:
                off = float(pic[::4, ::4].mean()) - float(small.mean())
            else:
                step = small - prev
                calm = np.abs(step) <= 8
                if calm.any():
                    drift += float(step[calm].mean())
            prev = small
        lift = int(round(max(-12.0, min(12.0, off - drift))))
        if lift > 0:
            np.minimum(y, 255 - lift, out=y)
            y += np.uint8(lift)
        elif lift < 0:
            np.maximum(y, -lift, out=y)
            y -= np.uint8(-lift)
        lifts.append(lift)
    return lifts


def fit_luma(x, y, scale=1.0):  # sulphur's
    x, y = np.asarray(x, np.float64).ravel(), np.asarray(y, np.float64).ravel()
    xm = x.mean()
    sxx = float(((x - xm) ** 2).sum())
    lim = 0.25 * scale
    if sxx <= 0.0:
        return 1.0, min(max(float(y.mean() - xm), -lim), lim), 1.0
    raw = float(((x - xm) * (y - y.mean())).sum() / sxx)
    a = min(max(raw, 0.80), 1.0)
    b = min(max(float(y.mean() - a * xm), -lim), lim)
    return a, b, raw


def apply(name, run, me, tgt, pics):
    """The match `name` on a copy of the lossless frames; returns (frames, the numbers it used as text)."""
    if name == "none":
        return run, ""
    run = run.copy()
    v = np.arange(256, dtype=np.float64)
    if name == "c1":
        lifts = tone_hold(run, pics["first_y"])
        return run, f"lift {lifts[0]:+d} at frame 0, {lifts[-1]:+d} from frame 16 (cap 12)"
    if name == "c2":
        pic = np.clip(np.rint(pics["first_y"][::4, ::4]), 0, 255)
        a, b, raw = fit_luma(pic, run[0, :H:4, ::4], 255)
        run[:, :H] = to_lut((v - b) / a)[run[:, :H]]
        return run, f"fit slope {raw:.3f} clamped to {a:.2f}, offset {b:+.1f}: y' = (y - ({b:.1f})) / {a:.2f}; white 235 from y {235 * a + b:.0f}"
    if name == "s-gammac":
        g, lut = gamma_for(run[:1], pics["mean"])
        cg = max(pics["chroma"] / chroma_level(run[:1]), 1.0)
        if g < 1:
            run[:, :H] = lut[run[:, :H]]
        run[:, H:] = to_lut(128 + cg * (v - 128))[run[:, H:]]
        return run, f"from frame 0 alone (luma {me['f0']:.1f}): exponent {min(g, 1.0):.3f}, chroma gain {cg:.2f}"
    t = tgt if name[0] == "b" else pics
    kind = name[2:]
    T, m = t["mean"], me["mean"]
    if kind == "off":
        run[:, :H] = to_lut(v + (T - m))[run[:, :H]]
        return run, f"offset {T - m:+.1f} (from frame 0 alone {T - me['f0']:+.1f})"
    if kind in ("gain", "gainc"):
        g = (T - 16) / (m - 16)
        run[:, :H] = to_lut(16 + g * (v - 16))[run[:, :H]]
        if kind == "gainc":
            run[:, H:] = to_lut(128 + g * (v - 128))[run[:, H:]]
        return run, f"gain {g:.3f} (from frame 0 alone {(T - 16) / (me['f0'] - 16):.3f}); white 235 from y {16 + 219 / g:.0f}"
    if kind == "ms":
        g = t["spread"] / me["spread"]
        run[:, :H] = to_lut(T + g * (v - m))[run[:, :H]]
        return run, f"gain {g:.3f}, offset {T - g * m:+.1f}; white 235 from y {m + (235 - T) / g:.0f}, black 16 up to y {m + (16 - T) / g:.0f}"
    if kind in ("gamma", "gammac"):
        g, lut = gamma_for(run, T)
        run[:, :H] = lut[run[:, :H]]
        if kind == "gamma":
            return run, f"exponent {g:.3f}"
        cg = t["chroma"] / me["chroma"]
        run[:, H:] = to_lut(128 + cg * (v - 128))[run[:, H:]]
        return run, f"exponent {g:.3f}, chroma gain {cg:.2f}"
    raise SystemExit(name)


def export(run, enc, path):
    subprocess.run(FF + ["-y", "-threads", "4", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", "24", "-i", "-", *enc, path],
                   input=run.tobytes(), check=True)


def decode(path):
    raw = subprocess.run(FF + ["-threads", "2", "-i", path, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H * 3 // 2, W)


def frame_stats(buf):  # post1296.py's
    y = buf[:H].astype(np.float32)
    c = buf[H:].astype(np.float32) - 128
    u, v = c[: H // 4], c[H // 4:]
    return [float(y.mean()), float(np.percentile(y, 50)), float(np.percentile(y, 95)), float(np.percentile(y, 99)),
            float(np.sqrt(u * u + v * v).mean())]


def five(run):
    rows = np.array([frame_stats(run[i]) for i in PICK[run.shape[0]]])
    L, med, Hh, p99, C = rows.mean(0)
    return {"L": L, "median": med, "H": Hh, "p99": p99, "C": C, "five": [round(float(x), 1) for x in rows[:, 0]],
            "all": float(np.mean([float(f[:H].mean()) for f in run]))}


def blur(x):  # method1151.py's 5x5 mean
    k = 5
    c = np.cumsum(np.cumsum(np.pad(x, ((k, 0), (k, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def still_mask(run):
    """Still pixels of the clip as rendered: 5x5-mean luma within 3 grey levels from frame 24 to 72 and within 6 from 72 to 120
    (method1151.py's mask moved off frame 8: the CPU clip's level is still falling there)."""
    b = {i: blur(run[i, :H].astype(np.float64)) for i in (24, 72, 120)}
    return (np.abs(b[72] - b[24]) < 3) & (np.abs(b[120] - b[72]) < 6)


def flicker(run, mask):
    """Mean change a frame of the still pixels' luma, frames 24 to the end, each frame's mean step removed (RULE.txt of
    task 1230: static_still)."""
    tot, prev = [], run[24, :H][mask].astype(np.int16)
    for i in range(25, run.shape[0]):
        cur = run[i, :H][mask].astype(np.int16)
        d = (cur - prev).astype(np.float32)
        tot.append(float(np.abs(d - d.mean()).mean()))
        prev = cur
    return float(np.mean(tot))


def to_rgb(frame, size=None):
    y = frame[:H].astype(np.float32) - 16
    c = frame[H:].astype(np.float32) - 128
    u = np.repeat(np.repeat(c[: H // 4].reshape(H // 2, W // 2), 2, 0), 2, 1)
    v = np.repeat(np.repeat(c[H // 4:].reshape(H // 2, W // 2), 2, 0), 2, 1)
    rgb = np.stack([1.164 * y + 1.596 * v, 1.164 * y - 0.392 * u - 0.813 * v, 1.164 * y + 2.017 * u], -1)
    img = Image.fromarray(np.clip(np.rint(rgb), 0, 255).astype(np.uint8))
    return img.resize(size, Image.LANCZOS) if size else img


def targets():
    ys = [picture_yuv(p) for p in PICS]
    sub = [y.reshape(H // 2, 2, W // 2, 2, 3).mean(axis=(1, 3)) for y in ys]
    return {"first_y": ys[0][..., 0], "mean": float(np.mean([y[..., 0].mean() for y in ys])),
            "spread": float(np.mean([y[..., 0].std() for y in ys])),
            "chroma": float(np.mean([np.sqrt((s[..., 1] - 128) ** 2 + (s[..., 2] - 128) ** 2).mean() for s in sub]))}


def run_all():
    os.makedirs(f"{OUT}/stills", exist_ok=True)
    os.makedirs(f"{OUT}/clips", exist_ok=True)
    rows_path = f"{OUT}/rows.jsonl"
    done = set()
    if os.path.exists(rows_path):
        done = {(r["clip"], r["match"]) for r in map(json.loads, open(rows_path))}
    pics = targets()
    print(f"pictures: mean luma {pics['mean']:.2f} spread {pics['spread']:.1f} chroma {pics['chroma']:.1f}", flush=True)
    lev = {}
    for name in ("a44", "cpu124"):
        lev[name] = levels(load(CLIPS[name][0]))
        print(f"{name}: lossless mean {lev[name]['mean']:.2f} spread {lev[name]['spread']:.1f} chroma {lev[name]['chroma']:.2f}", flush=True)
    for name, plan in PLAN.items():
        if all((name, m) in done for m in plan):
            continue
        src = load(CLIPS[name][0])
        me = lev.get(name) or levels(src)
        mask = still_mask(src)
        tgt = lev.get(CLIPS[name][2])
        for m in plan:
            if (name, m) in done:
                continue
            out, used = apply(m, src, me, tgt, pics)
            tmp = f"{OUT}/clips/.tmp-{name}-{m}.mp4"
            export(out, RULE_ENC, tmp)
            row = {"clip": name, "match": m, "frames": int(src.shape[0]), "used": used, "rule": five(decode(tmp)),
                   "lossless_mean": me["mean"], "lossless_f0": me["f0"], "still_share": float(mask.mean())}
            export(out, STREAM_ENC, tmp)
            dec = decode(tmp)
            y, c = dec[:, :H], dec[:, H:]
            row["stream"] = {"L": five(dec)["L"], "white": float((y >= 235).mean()), "black": float((y <= 16).mean()),
                             "at255": float((out[:, :H] == 255).mean()), "chroma_limit": float(((c <= 16) | (c >= 240)).mean()),
                             "flicker": flicker(dec, mask), "bytes": os.path.getsize(tmp)}
            row["white_lossless"] = float((out[:, :H] >= 235).mean())
            np.save(f"{OUT}/stills/{name}-{m}.npy", dec[[i for i in STILLS if i < dec.shape[0]] + ([dec.shape[0] - 1] if dec.shape[0] < 158 else [])])
            if (name, m) in KEEP:
                os.replace(tmp, f"{OUT}/clips/{name}-{m}-stream-crf17.mp4")
            else:
                os.remove(tmp)
            with open(rows_path, "a") as f:
                f.write(json.dumps(row) + "\n")
            r = row["rule"]
            print(f"{name} {m}: L {r['L']:.1f} H {r['H']:.1f} C {r['C']:.1f} white {row['stream']['white'] * 100:.2f}% "
                  f"flicker {row['stream']['flicker']:.3f} | {used}", flush=True)
    print("ROWS DONE", flush=True)


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def sheet(path, rows, tile, label_h=30):
    """rows: [(label, [frames])]; one row of tiles under each label."""
    cols = max(len(fr) for _, fr in rows)
    img = Image.new("RGB", (cols * tile[0], len(rows) * (tile[1] + label_h)), (20, 20, 20))
    draw = ImageDraw.Draw(img)
    for r, (label, frames) in enumerate(rows):
        draw.text((6, r * (tile[1] + label_h) + 4), label, fill=(255, 255, 255), font=font(20))
        for c, fr in enumerate(frames):
            img.paste(to_rgb(fr, tile), (c * tile[0], r * (tile[1] + label_h) + label_h))
    img.save(path, quality=90)


def sheets():
    rows = {(r["clip"], r["match"]): r for r in map(json.loads, open(f"{OUT}/rows.jsonl"))}

    def st(name, m):
        return np.load(f"{OUT}/stills/{name}-{m}.npy")

    def lab(name, m):
        r = rows[(name, m)]["rule"]
        return f"{name} {m}: L {r['L']:.1f} H {r['H']:.1f} C {r['C']:.1f}  frames 0 40 79 120 {'157' if rows[(name, m)]['frames'] == 158 else 'last'}"

    for name in ("l44", "pin", "cpu158", "l45"):
        ref = CLIPS[name][2]
        groups = [["none", "b-off", "b-gain", "b-gainc"], ["b-ms", "b-gamma", "b-gammac", "c2"], ["a-off", "a-gain", "a-gainc", "a-gamma", "c1"]]
        for n, g in enumerate(groups, 1):
            sheet(f"{OUT}/sheet-{name}-{n}.jpg", [(lab(name, m), list(st(name, m))) for m in g] + [(lab(ref, "none") + " (the 124-frame clip)", list(st(ref, "none")))],
                  (448, 256))
        if all(os.path.exists(f"{OUT}/stills/{name}-{m}.npy") for m in MORE):
            sheet(f"{OUT}/sheet-{name}-4.jpg", [(lab(name, m), list(st(name, m))) for m in ["none", "b-gammac"] + MORE]
                  + [(lab(ref, "none") + " (the 124-frame clip)", list(st(ref, "none")))], (448, 256))
            sheet(f"{OUT}/detail-{name}-f79-more.jpg", [(f"{name} none | {name} a-gammac | {name} s-gammac", [st(name, m)[2] for m in ["none"] + MORE])], (672, 384))
        det = [("none", "b-gain", "b-gainc"), ("b-gammac", "c2", None)]
        sheet(f"{OUT}/detail-{name}-f79.jpg",
              [(" | ".join((f"{name} {m}" if m else f"{ref} (124 frames)") for m in row), [st(name, m)[2] if m else st(ref, "none")[2] for m in row]) for row in det],
              (672, 384))
    for name in ("m44", "a45", "m45"):
        sheet(f"{OUT}/sheet-{name}.jpg", [(lab(name, m), list(st(name, m))) for m in SOME + MORE if (name, m) in rows] + [(lab("a44", "none") + " (the 124-frame clip)", list(st("a44", "none")))], (448, 256))
    print("SHEETS DONE")


def table():
    rows = [json.loads(x) for x in open(f"{OUT}/rows.jsonl")]
    base = {r["clip"]: r for r in rows if r["match"] == "none"}
    out = ["rows: L / median / H / 99th / C and the five frames' luma on RULE-CPU.txt's export; white = share of luma at or over 235,",
           "black = at or under 16, chroma = share of chroma samples at 16 or 240 and beyond, flicker = still-pixel flicker, all four on the",
           "stream-recipe export; 'x' = flicker against the same clip as rendered. Lines of RULE-CPU.txt: L 103, H 181, C 13.5.", ""]
    for name in PLAN:
        b = base[name]
        out.append(f"{name}: {CLIPS[name][1]}; lossless mean luma {b['lossless_mean']:.1f} (frame 0 {b['lossless_f0']:.1f}); still pixels {b['still_share'] * 100:.0f}% of the frame")
        for r in (x for x in rows if x["clip"] == name):
            q, s = r["rule"], r["stream"]
            ok = "".join(k if v else "-" for k, v in (("L", q["L"] >= 103), ("H", q["H"] >= 181), ("C", q["C"] >= 13.5)))
            out.append(f"  {r['match']:<9}| L {q['L']:6.1f} | med {q['median']:6.1f} | H {q['H']:6.1f} | 99th {q['p99']:6.1f} | C {q['C']:5.1f} | holds {ok} | "
                       f"five {' '.join(f'{x:.1f}' for x in q['five'])} | white {s['white'] * 100:5.2f}% black {s['black'] * 100:5.2f}% chroma {s['chroma_limit'] * 100:4.2f}% | "
                       f"flicker {s['flicker']:.3f} x{s['flicker'] / b['stream']['flicker']:.2f} | stream export L {s['L']:.1f}")
            if r["used"]:
                out.append(f"  {'':<9}  {WHAT[r['match']]}: {r['used']}")
        out.append("")
    open(f"{OUT}/rows-match.txt", "w").write("\n".join(out) + "\n")
    print("TABLE DONE", len(out), "lines")


if __name__ == "__main__":
    {"run": run_all, "sheets": sheets, "table": table}[sys.argv[1]]()
