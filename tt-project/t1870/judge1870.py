#!/usr/bin/env python3
"""judge1870.py (task 1870, ON the box, CPU only, nice 19): the reads of the five seed-42 clips of the Flash
first + last + voice hedgehog case, from the raw frames.yuv / audio.npy of each arm.

Adapted from tt-project/t1793/read1793.py (raw-frame reader, yuv -> rgb) and tt-project/t1809/judge1809.py's lines:
the measures themselves are h3_clip_measures' (picture_offsets, still_flicker, picture_luma, cover), imported from the
tree's tools folder and not rewritten. Levels are the clip's stored Y (tv range, 16-235); x 255/219 gives full range.

Use: judge1870.py <steps> <tree> <out dir> <pics dir> <clips dst> <reads dst> <sha first> <sha last> [x,y,w,h]
steps (comma list):
  rows    reads/rows-video.json: start picture offsets, last frame, still flicker, frame steps, pairs, sound level
  sheets  clips/sheet-<arm>-s42.jpg: pictures + 16 frames across the clip + the frames around the two largest steps
  lips    clips/lips-<arm>-s42.jpg: crops [x,y,w,h] of frames inside speech spans (reads/spans1870.json if there,
          else the sound envelope's spans) and of a quiet stretch
  open    clips/open-<arm>-s42.jpg: frames 0-8 beside the start picture, crop [x,y,w,h], and |frame - picture| x4
  diff    clips/diff-<arm>-<twin>-s42-x4.mp4: |arm - twin| luma x4 stacked under the arm's colour video
"""
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

STEPS, TREE = sys.argv[1].split(","), sys.argv[2]
OUT, PICS, CL, RD = (Path(p) for p in sys.argv[3:7])
SHA = {"first": sys.argv[7], "last": sys.argv[8]}
BOXES = [tuple(int(v) for v in b.split(",")) for b in (sys.argv[9] if len(sys.argv) > 9 else "448,216,448,336").split(":")]
BOX = BOXES[0]  # open: the first box; lips: every box, side by side in a cell
sys.path.insert(0, f"{TREE}/models/tt_dit/tests/models/ltx/tools")
import h3_clip_measures as hm  # noqa: E402

W, H, FPS, RATE = 1344, 768, 24, 32000
SEED = int(os.environ.get("T1870_SEED", "42"))  # 43, 44: the seeds job (arms <arm>s43, <arm>s44; T1870_ARMS names them)
ARMS = ("v6", "t6", "v4", "t4", "p6")
PAIRS = (("v6", "t6"), ("v4", "t4"), ("p6", "v6"))  # arm, the clip it is read against
ROWS = "rows-video.json"
if SEED != 42:
    ARMS = tuple(a for a in os.environ["T1870_ARMS"].split(",") if a)
    PAIRS = tuple((a, "t" + a[1:]) for a in ARMS if a[0] == "v" and "t" + a[1:] in ARMS)
    ROWS = f"rows-video-s{SEED}.json"
GAIN = 4
FONT = ImageFont.load_default(size=16)


def clip(arm):
    a = np.memmap(OUT / arm / f"s{SEED}" / "frames.yuv", dtype=np.uint8, mode="r")
    n = a.size // (W * H * 3 // 2)
    return a[: n * W * H * 3 // 2].reshape(n, H * 3 // 2, W)


def rgb_of(fr, half):
    """One stored frame (planar yuv420, BT.601, tv range) to RGB uint8, at 672x384 or at full size (read1793.py)."""
    y = fr[:H].astype(np.float32)
    u = fr[H:H + H // 4].reshape(H // 2, W // 2).astype(np.float32) - 128.0
    v = fr[H + H // 4:].reshape(H // 2, W // 2).astype(np.float32) - 128.0
    if half:
        y = y.reshape(H // 2, 2, W // 2, 2).mean((1, 3))
    else:
        u, v = (np.repeat(np.repeat(c, 2, 0), 2, 1) for c in (u, v))
    c, k = (y - 16.0) * (255.0 / 219.0), 255.0 / 224.0
    rgb = np.stack([c + 1.402 * k * v, c - 0.344136 * k * u - 0.714136 * k * v, c + 1.772 * k * u], -1)
    return np.clip(rgb + 0.5, 0, 255).astype(np.uint8)


def pics():
    got = {}
    for p in sorted(PICS.iterdir()):
        if p.suffix.lower() == ".png":
            h = hashlib.sha256(p.read_bytes()).hexdigest()
            for k, v in SHA.items():
                if h == v:
                    got[k] = p
    if set(got) != set(SHA):
        sys.exit("the pictures with the given sha256 are not both in %s (found %s)" % (PICS, sorted(got)))
    return got


def pic_rgb(p):
    return np.asarray(hm.cover(Image.open(p).convert("RGB"), W, H), dtype=np.uint8)


def psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return 99.0 if mse == 0 else round(10 * np.log10(255.0 ** 2 / mse), 3)


def db(x):
    return round(20 * np.log10(max(float(x), 1e-9)), 2)


def sound(arm):
    x = np.load(OUT / arm / f"s{SEED}" / "audio.npy", allow_pickle=False).astype(np.float64)
    if x.ndim == 2 and x.shape[0] > 8:
        x = x.T
    m = x.mean(0) if x.ndim == 2 else x
    n = m.size // 1600
    e = 20 * np.log10(np.sqrt((m[: n * 1600].reshape(n, 1600) ** 2).mean(1)) + 1e-9)  # 50 ms windows
    on = e > max(e.max() - 30.0, -50.0)
    spans, i = [], 0
    while i < n:
        if on[i]:
            j = i
            while j + 1 < n and (on[j + 1] or on[j + 1: j + 7].any()):
                j += 1
            if j - i + 1 >= 6:
                spans.append([round(i * 0.05, 2), round((j + 1) * 0.05, 2)])
            i = j + 1
        else:
            i += 1
    return {"dur_s": round(m.size / RATE, 3), "shape": list(x.shape), "rms_db": db(np.sqrt((m ** 2).mean())),
            "peak": round(float(np.abs(x).max()), 4), "peak_db": db(np.abs(x).max()),
            "clipped_share_pct": round(100.0 * float((np.abs(x) >= 0.999).mean()), 4),
            "quiet_floor_db": round(float(np.percentile(e, 10)), 2), "loud_windows_share": round(float(on.mean()), 3),
            "envelope_spans_s": spans}


def rows():
    P = pics()
    first_tv, last_tv = (hm.picture_luma(P[k], W, H, False) for k in ("first", "last"))
    first_rgb, last_rgb = pic_rgb(P["first"]), pic_rgb(P["last"])
    R = {"note": "levels are stored Y (tv range); x 255/219 = full-range grey levels; fps %d" % FPS,
         "pictures": {k: [str(v), SHA[k]] for k, v in P.items()}, "arms": {}, "pairs": {}}
    for arm in ARMS:
        c = clip(arm)
        y = np.ascontiguousarray(c[:, :H]).astype(np.float32)
        n = len(y)
        po = hm.picture_offsets(y, first_tv)
        at = {f: i for i, f in enumerate(po["frames"])}
        step = [float(np.abs(y[i + 1] - y[i]).mean()) for i in range(n - 1)]
        mean_y = [float(y[i].mean()) for i in range(n)]
        order = np.argsort(step)[::-1]
        m = 16
        r = {"frames": n,
             "first_luma_offset": {str(f): round(po["luma"][at[f]], 3) for f in (0, 8, 24, 120)},
             "first_detail_share": {str(f): round(float(po["detail"][at[f]]), 3) for f in (0, 8, 24, 120)},
             "still_share": round(po["still"], 4),
             "first_frame0_psnr_rgb": psnr(rgb_of(c[0], False), first_rgb),
             "last_psnr_rgb": psnr(rgb_of(c[n - 1], False), last_rgb),
             "last_psnr_y_stored": psnr(y[n - 1], last_tv),
             "last_luma_offset": round(float((y[n - 1] - last_tv)[m:-m, m:-m].mean()), 3),
             "arrive_psnr_y": {str(f): psnr(y[f], last_tv) for f in (120, 200, 224, 232, 236, 238, 240, 241, 242) if f < n},
             "leave_psnr_y": {str(f): psnr(y[f], first_tv) for f in (0, 1, 2, 4, 8, 16, 24) if f < n},
             "still_flicker": round(float(hm.still_flicker(y)), 4),
             "step_mean": round(float(np.mean(step)), 3), "step_median": round(float(np.median(step)), 3),
             "step_max": [[int(i), round(step[i], 2)] for i in order[:6]],
             "step_min": [[int(i), round(step[i], 3)] for i in order[::-1][:4]],
             "step_at_8k": round(float(np.mean([step[i] for i in range(0, n - 1, 8)])), 3),
             "step_series": [round(s, 2) for s in step],
             "mean_y_jump_max": round(float(np.max(np.abs(np.diff(mean_y)))), 3),
             "mean_y": [round(v, 1) for v in mean_y[::8]],
             "sound": sound(arm)}
        r["still_flicker_full"] = round(r["still_flicker"] * 255 / 219, 4)
        R["arms"][arm] = r
        print("ROW", arm, json.dumps({k: r[k] for k in ("first_luma_offset", "last_psnr_rgb", "last_luma_offset", "still_flicker", "step_max")}), flush=True)
        del y
    for a, b in PAIRS:
        ca, cb = clip(a), clip(b)
        n = min(len(ca), len(cb))
        ps, ad = [], []
        for i in range(n):
            d = ca[i, :H].astype(np.float32) - cb[i, :H]
            ad.append(float(np.abs(d).mean()))
            ps.append(psnr(ca[i, :H], cb[i, :H]))
        fa, fb = R["arms"][a]["still_flicker"], R["arms"][b]["still_flicker"]
        R["pairs"][f"{a}/{b}"] = {"flicker_ratio": round(fa / fb, 3), "psnr_y_mean": round(float(np.mean(ps)), 2),
                                  "psnr_y_frames_0_8": [round(p, 1) for p in ps[:9]], "psnr_y_every_24": [round(p, 1) for p in ps[::24]],
                                  "absdiff_mean": round(float(np.mean(ad)), 2), "absdiff_frames_0_8": [round(v, 2) for v in ad[:9]]}
        print("PAIR", a, b, json.dumps({k: v for k, v in R["pairs"][f"{a}/{b}"].items() if k != "psnr_y_every_24"}), flush=True)
    (RD / ROWS).write_text(json.dumps(R, indent=1) + "\n")


def cell(rgb, text, size):
    img = Image.fromarray(rgb).resize(size, Image.LANCZOS)
    d = ImageDraw.Draw(img)
    b = d.textbbox((4, 2), text, font=FONT)
    d.rectangle((b[0] - 3, b[1] - 2, b[2] + 3, b[3] + 2), fill=(0, 0, 0))
    d.text((4, 2), text, fill=(255, 255, 255), font=FONT)
    return img


def sheets():
    P = pics()
    R = json.loads((RD / ROWS).read_text())
    cw, ch = 336, 192
    for arm in ARMS:
        c = clip(arm)
        n = len(c)
        top = [k for k, _ in R["arms"][arm]["step_max"]]
        joins = [top[0]] + [k for k in top[1:] if abs(k - top[0]) > 3][:1]
        cells = [(pic_rgb(P["first"]), "first picture"), (rgb_of(c[0], True), f"{arm} f0"),
                 (rgb_of(c[n - 1], True), f"{arm} f{n - 1}"), (pic_rgb(P["last"]), "last picture")]
        cells += [(rgb_of(c[f], True), f"{arm} f{f}") for f in [int(round(v)) for v in np.linspace(0, n - 1, 16)]]
        for k in joins:
            cells += [(rgb_of(c[f], True), f"{arm} f{f} (step {k})") for f in (max(k - 1, 0), k, min(k + 1, n - 1), min(k + 2, n - 1))]
        sheet = Image.new("RGB", (4 * cw, (len(cells) + 3) // 4 * ch))
        for i, (rgb, text) in enumerate(cells):
            sheet.paste(cell(rgb, text, (cw, ch)), (i % 4 * cw, i // 4 * ch))
        sheet.save(CL / f"sheet-{arm}-s{SEED}.jpg", quality=86)
        print("SHEET", arm, joins, flush=True)


def crop(rgb):
    x, y, w, h = BOX
    return rgb[y:y + h, x:x + w]


def lips():
    R = json.loads((RD / ROWS).read_text())
    sp = RD / "spans1870.json"
    S = json.loads(sp.read_text()) if sp.exists() else {}
    cw, ch = 224, 168
    for arm in ARMS:
        c = clip(arm)
        n = len(c)
        spans = S.get(arm) or R["arms"][arm]["sound"]["envelope_spans_s"]
        src = "recognised words" if S.get(arm) else "sound envelope"
        spans = sorted(sorted(spans, key=lambda s: s[0] - s[1])[:3])
        cells, used = [], np.zeros(n, bool)
        for t0, t1 in R["arms"][arm]["sound"]["envelope_spans_s"] + [list(s) for s in spans]:
            used[max(int(t0 * FPS) - 2, 0): int(t1 * FPS) + 3] = True
        for t0, t1 in spans:  # 9 frames, every 2nd, from the middle of the span: 0.75 s of speech
            mid = int((t0 + t1) / 2 * FPS)
            a = max(min(max(mid - 9, int(t0 * FPS)), n - 18), 0)
            cells += [(f, f"f{f} speech {f / FPS:.2f}s") for f in range(a, a + 18, 2)]
        quiet = [f for f in range(n) if not used[f]]
        if len(quiet) >= 6:
            k = len(quiet) // 2
            cells += [(f, f"f{f} quiet {f / FPS:.2f}s") for f in quiet[k - 3: k + 3: 2]]
        if not cells:
            print("LIPS", arm, "no span", flush=True)
            continue
        nb = len(BOXES)
        sheet = Image.new("RGB", (3 * nb * cw, (len(cells) + 2) // 3 * ch))
        for i, (f, text) in enumerate(cells):
            rgb = rgb_of(c[f], False)
            for k, (x, y, w, h) in enumerate(BOXES):
                sheet.paste(cell(rgb[y:y + h, x:x + w], text if k == 0 else "", (cw, ch)), ((i % 3 * nb + k) * cw, i // 3 * ch))
        sheet.save(CL / f"lips-{arm}-s{SEED}.jpg", quality=88)
        print("LIPS", arm, src, spans, "boxes", BOXES, flush=True)


def opening():
    P = pics()
    first = pic_rgb(P["first"])
    cw = 268
    ch = cw * BOX[3] // BOX[2]
    for arm in ARMS:
        c = clip(arm)
        sheet = Image.new("RGB", (5 * cw, 4 * ch))
        sheet.paste(cell(crop(first), "first picture", (cw, ch)), (0, 0))
        for f in range(9):
            rgb = rgb_of(c[f], False)
            i = f + 1
            sheet.paste(cell(crop(rgb), f"{arm} f{f}", (cw, ch)), (i % 5 * cw, i // 5 * ch))
            d = np.clip(GAIN * np.abs(rgb.astype(np.int16) - first), 0, 255).astype(np.uint8)
            sheet.paste(cell(crop(d), f"|f{f} - picture| x{GAIN}", (cw, ch)), (i % 5 * cw, (2 + i // 5) * ch))
        sheet.save(CL / f"open-{arm}-s{SEED}.jpg", quality=90)
        print("OPEN", arm, "box", BOX, flush=True)


def diff():
    import torch

    spec = importlib.util.spec_from_file_location("video1870", f"{TREE}/models/tt_dit/utils/video.py")
    video = importlib.util.module_from_spec(spec)
    sys.modules["video1870"] = video
    spec.loader.exec_module(video)
    for a, b in PAIRS:
        dst = CL / f"diff-{a}-{b}-s{SEED}-x{GAIN}.mp4"
        if dst.exists() and dst.stat().st_size > 0:
            continue
        ca, cb = clip(a), clip(b)
        n = min(len(ca), len(cb))
        out = np.empty((n, 2 * H * 3 // 2, W), np.uint8)
        d = np.abs(ca[:n, :H].astype(np.int16) - cb[:n, :H].astype(np.int16))
        out[:, :H] = ca[:n, :H]
        out[:, H:2 * H] = np.clip(16 + GAIN * d, 16, 235).astype(np.uint8)
        for k in range(2):  # U then V: the arm's chroma on top, neutral under the difference
            src = ca[:n, H + k * H // 4: H + (k + 1) * H // 4].reshape(n, H // 2, W // 2)
            pl = np.concatenate([src, np.full_like(src, 128)], 1)
            out[:, 2 * H + k * H // 2: 2 * H + (k + 1) * H // 2] = pl.reshape(n, H // 2, W)
        wav = torch.from_numpy(np.load(OUT / a / f"s{SEED}" / "audio.npy"))
        tmp = CL / f"diff-{a}-{b}.tmp.mp4"
        video.export_video_audio_yuv(out, str(tmp), fps=FPS, audio=video.Audio(waveform=wav, sampling_rate=RATE))
        tmp.rename(dst)
        print("DIFF", a, b, n, dst.stat().st_size, flush=True)


CL.mkdir(parents=True, exist_ok=True)
RD.mkdir(parents=True, exist_ok=True)
for s in STEPS:
    {"rows": rows, "sheets": sheets, "lips": lips, "open": opening, "diff": diff}[s]()
print("JUDGE1870 DONE", ",".join(STEPS), flush=True)
