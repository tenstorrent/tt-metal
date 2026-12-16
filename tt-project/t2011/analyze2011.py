#!/usr/bin/env python3
"""Task 2011: reads of the Flash sparse schedule test. CPU only; run through harness/bin/fasth3-cpu.

  analyze2011.py sheet  <arm> <seed>              contact sheet of one clip (before the freeze: the dense arm only)
  analyze2011.py masks  <seed> <boxes.json>       freeze the region masks of a seed from its DENSE clip
  analyze2011.py rows   <seed> <arm> [<arm> ...]  per arm against dense: F per region and pair window, lamp traces,
                                                  PSNR and PCC of Y, mean luma, sound cosine
  analyze2011.py side   <seed> <arm> <label>      dense left, arm right, labelled, 1280 px wide, with the arm's sound
  analyze2011.py stills <seed> <arm> <frame> ...  dense | arm PNG of single frames
  analyze2011.py blind  <seed> <arm>              an unlabelled A/B pair (crops over time and a motion map); the key
                                                  goes to blind/key/<token>.json and is not printed

Frames are the pipeline's own yuv420 output (frames.yuv, uint8 [243, 1152, 1344], Y in rows 0-767): no codec between
the model and a number. F = mean |Y[t] - Y[t-1]| / 255 over a region and a window of frame pairs (pair t is frames
t-1 and t). The masks of a seed are frozen before a sparse arm of that seed is read: every read of a sparse arm
refuses to run without masks-s<seed>.json, and `masks` refuses to run twice for a seed.
"""
import hashlib
import json
import math
import os
import secrets
import subprocess
import sys
import time
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

W, H, N, FPS = 1344, 768, 243, 24
OUT = Path(os.environ.get("T2011_OUT", "/home/smarton/fasth3/data/t2011/out"))
PRIV = Path(os.environ.get("T2011_PRIV", "/home/smarton/fasth3/private/flash-sparse-schedule"))
DENSE = "D"
WINDOWS = {"1-242": (1, 242), "24-242": (24, 242), "1-23": (1, 23), "last48": (195, 242)}
STATIC = ("static_bg", "static_bg_left", "static_bg_right")
LAMPS = ("left_lamp", "right_lamp")
# Fixed before any sparse arm is read (they are written into the masks file at the freeze):
FLOOR = 0.25 / 255  # a dense F under this counts as a zero baseline: the ratio then divides by FLOOR
RATIO_FAIL = 1.10  # a static region fails over 1.10 x dense
BIAS_T = 2.0 / 255  # a lamp window's luma is 'off dense' in a frame when |arm - dense| is over 2 grey levels
ON_SPAN = 8.0 / 255  # a lamp 'switches' in dense when its window's luma moves by 8 grey levels or more


def clip(arm, seed):
    p = OUT / arm / f"s{seed}" / "frames.yuv"
    assert (p.parent / "done").exists(), f"no finished clip {p.parent}"
    return np.memmap(p, dtype=np.uint8, mode="r", shape=(N, H * 3 // 2, W))


def rgb(frame):
    """One yuv420 planar frame as RGB (BT.709, limited range)."""
    y = frame[:H].astype(np.float32)
    u = frame[H:H + H // 4].reshape(H // 2, W // 2).astype(np.float32).repeat(2, 0).repeat(2, 1) - 128
    v = frame[H + H // 4:].reshape(H // 2, W // 2).astype(np.float32).repeat(2, 0).repeat(2, 1) - 128
    y = (y - 16) * (255 / 219)
    u, v = u * (255 / 224), v * (255 / 224)
    out = np.stack([y + 1.5748 * v, y - 0.1873 * u - 0.4681 * v, y + 1.8556 * u], -1)
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def font(size):
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def strip(texts, width, height=44):
    """A label strip: one text per equal column."""
    im = Image.new("RGB", (width, height), (0, 0, 0))
    dr = ImageDraw.Draw(im)
    for i, t in enumerate(texts):
        dr.text((i * width // len(texts) + 12, 6), t, fill=(255, 255, 255), font=font(26))
    return im


def frozen(seed):
    j = PRIV / f"masks-s{seed}.json"
    assert j.exists(), f"the masks of seed {seed} are not frozen: run `masks {seed} <boxes.json>` first"
    z = np.load(PRIV / f"masks-s{seed}.npz")
    return json.loads(j.read_text()), {k: z[k] for k in z.files}


def guard(arm, seed):
    if arm != DENSE:
        frozen(seed)


def box_mask(b, grow=0):
    m = np.zeros((H, W), bool)
    if b:
        x0, y0, x1, y1 = b
        m[max(0, y0 - grow):min(H, y1 + grow), max(0, x0 - grow):min(W, x1 + grow)] = True
    return m


def series(Y, regions):
    """Per region the mean |dY| / 255 of each frame pair: out[k][t - 1] is pair t."""
    idx = {k: np.flatnonzero(m.ravel()) for k, m in regions.items()}
    out = {k: np.full(N - 1, np.nan) for k in regions}
    prev = np.asarray(Y[0], dtype=np.int16)
    for t in range(1, N):
        cur = np.asarray(Y[t], dtype=np.int16)
        d = np.abs(cur - prev).ravel()
        for k, ix in idx.items():
            if ix.size:
                out[k][t - 1] = float(d[ix].mean()) / 255
        prev = cur
    return out


def windows(s):
    return {w: (None if np.isnan(s[a - 1:b]).all() else round(float(np.nanmean(s[a - 1:b])), 6)) for w, (a, b) in WINDOWS.items()}


def trace(Y, m):
    ix = np.flatnonzero(m.ravel())
    return np.array([float(np.asarray(Y[t]).ravel()[ix].mean()) / 255 for t in range(N)])


def activity(Y, a=24, b=242):
    acc = np.zeros((H, W), np.float32)
    prev = np.asarray(Y[a - 1], dtype=np.int16)
    for t in range(a, b + 1):
        cur = np.asarray(Y[t], dtype=np.int16)
        acc += np.abs(cur - prev)
        prev = cur
    return acc / (b - a + 1) / 255


def sha_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 24), b""):
            h.update(blk)
    return h.hexdigest()


def cmd_sheet(arm, seed):
    guard(arm, int(seed))
    c = clip(arm, seed)
    idx = [0, 8, 24, 60, 120, 180, 220, 242]
    tw, th = 672, 384
    im = Image.new("RGB", (tw * 4, (th + 30) * 2), (0, 0, 0))
    dr = ImageDraw.Draw(im)
    for i, t in enumerate(idx):
        x, y = (i % 4) * tw, (i // 4) * (th + 30)
        im.paste(Image.fromarray(rgb(np.asarray(c[t]))).resize((tw, th), Image.LANCZOS), (x, y + 30))
        dr.text((x + 8, y + 4), f"{arm} seed {seed} frame {t}", fill=(255, 255, 255), font=font(20))
    PRIV.mkdir(parents=True, exist_ok=True)
    p = PRIV / f"sheet-{arm}-s{seed}.png"
    im.save(p)
    print(p)


def cmd_masks(seed, boxes_file):
    seed = int(seed)
    PRIV.mkdir(parents=True, exist_ok=True)
    j = PRIV / f"masks-s{seed}.json"
    assert not j.exists(), f"{j} exists: the masks of seed {seed} are frozen"
    boxes = json.loads(Path(boxes_file).read_text())
    c = clip(DENSE, seed)
    Y = c[:, :H]
    A = activity(Y)
    lamps = {k: box_mask(boxes.get(k)) for k in LAMPS}
    keep_out = np.zeros((H, W), bool)
    for b in list(boxes.get("subject") or []) + [boxes.get("face"), boxes.get("hands")]:
        keep_out |= box_mask(b, 16)
    for k in LAMPS:
        keep_out |= box_mask(boxes.get(k), 8)
    outside = ~keep_out
    assert outside.sum() > 20000, "the subject boxes leave no background"
    thr = float(np.median(A[outside]))
    bg = outside & (A <= thr)
    xs = np.arange(W)[None, :].repeat(H, 0)
    regions = {"static_bg": bg, "static_bg_left": bg & (xs < W // 2), "static_bg_right": bg & (xs >= W // 2),
               "left_lamp": lamps["left_lamp"], "right_lamp": lamps["right_lamp"], "face": box_mask(boxes.get("face")),
               "hands": box_mask(boxes.get("hands")), "detail": box_mask(boxes.get("detail")),
               "whole": np.ones((H, W), bool)}
    ser = series(Y, regions)
    lamp = {}
    for k in LAMPS:
        if regions[k].any():
            tr = trace(Y, regions[k])
            span = float(tr.max() - tr.min())
            lamp[k] = {"switches_in_dense": span >= ON_SPAN, "span": round(span, 5),
                       "on_threshold": round(float((tr.max() + tr.min()) / 2), 5) if span >= ON_SPAN else None,
                       "trace": [round(float(v), 5) for v in tr]}
    meta = {"seed": seed, "frozen_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "boxes": boxes,
            "made_from": f"the dense clip {OUT / DENSE / f's{seed}'} only (its frames' sha256 below) and the boxes file",
            "dense_frames_sha256": sha_file(OUT / DENSE / f"s{seed}" / "frames.yuv"),
            "static_bg_rule": "outside the subject, face and hands boxes (+16 px) and the lamp boxes (+8 px), and the "
                              "pixel's mean |dY| over pairs 24-242 of the dense clip at or under the median of that area",
            "activity_median": round(thr, 6), "floor": FLOOR, "ratio_fail": RATIO_FAIL, "bias_threshold": BIAS_T,
            "on_span": ON_SPAN, "windows": WINDOWS, "static_regions": STATIC,
            "area_px": {k: int(m.sum()) for k, m in regions.items()},
            "dense_F": {k: windows(ser[k]) for k in regions}, "lamps": lamp,
            "clips_present_at_freeze": sorted(str(p.parent.relative_to(OUT)) for p in OUT.glob("*/s*/done"))}
    np.savez_compressed(PRIV / f"masks-s{seed}.npz", **regions)
    fr = rgb(np.asarray(c[120])).astype(np.float32)
    tint = {"static_bg": (0, 255, 0), "left_lamp": (255, 255, 0), "right_lamp": (255, 128, 0), "face": (255, 0, 255),
            "hands": (0, 128, 255), "detail": (0, 255, 255)}
    for k, col in tint.items():
        m = regions[k]
        fr[m] = fr[m] * 0.6 + np.array(col, np.float32) * 0.4
    im = Image.fromarray(fr.astype(np.uint8))
    dr = ImageDraw.Draw(im)
    for k, col in tint.items():
        b = boxes.get(k)
        if b:
            dr.rectangle(b, outline=col, width=2)
            dr.text((b[0] + 4, b[1] + 2), k, fill=col, font=font(20))
    dr.text((8, H - 30), f"seed {seed}, dense frame 120; green = static background", fill=(255, 255, 255), font=font(20))
    im.save(PRIV / f"masks-s{seed}-overlay.png")
    j.write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: meta[k] for k in ("seed", "activity_median", "area_px", "dense_F")}, indent=1))
    print({k: {x: v[x] for x in ("switches_in_dense", "span", "on_threshold")} for k, v in lamp.items()})


def runs(flags):
    """Longest run of True and its start."""
    best = cur = start = 0
    at = None
    for i, f in enumerate(flags):
        if f:
            if cur == 0:
                start = i
            cur += 1
            if cur > best:
                best, at = cur, start
        else:
            cur = 0
    return best, at


def lamp_row(tr_a, tr_d, meta):
    diff = tr_a - tr_d
    off = np.abs(diff) > BIAS_T
    n, at = runs(off)
    row = {"bias_mean": round(float(diff.mean()), 5), "bias_mean_grey": round(float(diff.mean()) * 255, 2),
           "bias_sd": round(float(diff.std()), 5), "abs_mean": round(float(np.abs(diff).mean()), 5),
           "frames_off_dense": int(off.sum()), "longest_off_run_frames": n, "longest_off_run_s": round(n / FPS, 2),
           "longest_off_run_start": at,
           "longest_off_run_sign": (None if not n else ("brighter" if diff[at:at + n].mean() > 0 else "darker")),
           "span_arm": round(float(tr_a.max() - tr_a.min()), 5), "span_dense": meta["span"]}
    if meta["switches_in_dense"]:
        thr = meta["on_threshold"]
        on_a, on_d = tr_a > thr, tr_d > thr
        row["activation"] = {"dense_on_frames": int(on_d.sum()), "arm_on_frames": int(on_a.sum()),
                             "dense_switches": int(np.abs(np.diff(on_d.astype(int))).sum()),
                             "arm_switches": int(np.abs(np.diff(on_a.astype(int))).sum()),
                             "frames_state_differs": int((on_a != on_d).sum()),
                             "semantic_difference": bool(on_d.any() and not on_a.any())}
    else:
        row["activation"] = {"note": "no switching in dense", "arm_switches_by_its_own_span": bool(
            tr_a.max() - tr_a.min() >= ON_SPAN)}
    row["trace"] = [round(float(v), 5) for v in tr_a]
    return row


def psnr_pcc(Ya, Yd):
    se = np.zeros(N)
    sa = sd = saa = sdd = sad = 0.0
    for t in range(N):
        a = np.asarray(Ya[t], dtype=np.float64)
        d = np.asarray(Yd[t], dtype=np.float64)
        se[t] = ((a - d) ** 2).mean()
        sa += a.sum()
        sd += d.sum()
        saa += (a * a).sum()
        sdd += (d * d).sum()
        sad += (a * d).sum()
    n = float(N * H * W)
    var = (saa / n - (sa / n) ** 2) * (sdd / n - (sd / n) ** 2)
    pcc = (sad / n - sa / n * sd / n) / math.sqrt(var) if var > 0 else None
    per = 10 * np.log10(255.0 ** 2 / np.maximum(se, 1e-9))
    return {"psnr_y": round(float(10 * math.log10(255.0 ** 2 / max(se.mean(), 1e-9))), 2),
            "psnr_y_min_frame": [int(per.argmin()), round(float(per.min()), 2)],
            "psnr_y_frames_0_8_24_120_242": [round(float(per[t]), 2) for t in (0, 8, 24, 120, 242)],
            "pcc_y": None if pcc is None else round(float(pcc), 5)}


def sound(arm, seed):
    from scipy.signal import stft

    pa, pd = OUT / arm / f"s{seed}", OUT / DENSE / f"s{seed}"
    if not (pa / "audio.npy").exists() or not (pd / "audio.npy").exists():
        return {"unknown": "no audio.npy for one of the two clips"}
    a, d = np.load(pa / "audio.npy").astype(np.float64), np.load(pd / "audio.npy").astype(np.float64)
    a, d = np.atleast_2d(a), np.atleast_2d(d)
    n = min(a.shape[-1], d.shape[-1])
    a, d = a[..., :n], d[..., :n]
    try:
        with wave.open(str(pa / "audio.wav"), "rb") as f:
            rate = f.getframerate()
    except Exception:  # noqa: BLE001
        rate = 32000

    def cos(x, y):
        den = float(np.linalg.norm(x) * np.linalg.norm(y))
        return None if den == 0 else round(float((x * y).sum() / den), 4)

    def logmag(x):
        z = np.abs(stft(x.mean(0), fs=rate, nperseg=1024, noverlap=768)[2])
        return np.maximum(20 * np.log10(z + 1e-9), 20 * np.log10(z.max() + 1e-9) - 80)

    def db(x):
        r = float(np.sqrt((x ** 2).mean()))
        return None if r == 0 else round(20 * math.log10(r), 2)

    def side_mid(x):
        if x.shape[0] < 2:
            return None
        m, s = (x[0] + x[1]) / 2, (x[0] - x[1]) / 2
        rm, rs = float(np.sqrt((m ** 2).mean())), float(np.sqrt((s ** 2).mean()))
        return None if rm == 0 or rs == 0 else round(20 * math.log10(rs / rm), 2)

    la, ld = logmag(a), logmag(d)
    return {"rate": rate, "samples": n, "same_bytes": bool(np.array_equal(a, d)), "cos_wave": cos(a, d),
            "cos_logmag": cos(la - la.min(), ld - ld.min()), "rms_db": [db(a), db(d)],
            "side_to_mid_db": [side_mid(a), side_mid(d)], "order": "arm, dense"}


def cmd_rows(seed, *arms):
    seed = int(seed)
    meta, regions = frozen(seed)
    Yd = clip(DENSE, seed)[:, :H]
    sd = series(Yd, regions)
    td = {k: np.array(meta["lamps"][k]["trace"]) for k in meta["lamps"]}
    yd = np.array([float(np.asarray(Yd[t]).mean()) / 255 for t in range(N)])
    for arm in arms:
        Ya = clip(arm, seed)[:, :H]
        sa = series(Ya, regions)
        row = {"arm": arm, "seed": seed, "against": DENSE, "F": {}, "lamps": {}, "fail_static": []}
        for k in regions:
            if not regions[k].any():
                row["F"][k] = "not in frame"
                continue
            wa, wd = windows(sa[k]), windows(sd[k])
            row["F"][k] = {w: {"arm": wa[w], "dense": wd[w], "ratio": round(wa[w] / max(wd[w], FLOOR), 3),
                               "dense_under_floor": wd[w] < FLOOR} for w in WINDOWS}
            if k in STATIC:
                row["fail_static"] += [f"{k} {w} {row['F'][k][w]['ratio']}" for w in WINDOWS
                                       if row["F"][k][w]["ratio"] > RATIO_FAIL]
        for k in td:
            row["lamps"][k] = lamp_row(trace(Ya, regions[k]), td[k], meta["lamps"][k])
            row["lamps"][k]["F_in_window"] = row["F"][k]
        ya = np.array([float(np.asarray(Ya[t]).mean()) / 255 for t in range(N)])
        row["luma"] = {"arm_minus_dense_mean_grey": round(float((ya - yd).mean()) * 255, 2),
                       "at_8_24_120_grey": [round(float(ya[t] - yd[t]) * 255, 2) for t in (8, 24, 120)]}
        row.update(psnr_pcc(Ya, Yd))
        row["sound"] = sound(arm, seed)
        row["series"] = {k: [round(float(v), 6) for v in sa[k]] for k in STATIC + LAMPS if regions[k].any()}
        (PRIV / f"rows-{arm}-s{seed}.json").write_text(json.dumps(row, indent=1))
        print(f"== {arm} seed {seed} against {DENSE}: PSNR-Y {row['psnr_y']} dB, PCC {row['pcc_y']}, static fail: "
              f"{row['fail_static'] or 'none'}")
        for k, v in row["F"].items():
            if isinstance(v, dict):
                print(f"  F {k:16s} " + "  ".join(f"{w} {v[w]['arm']:.5f}/{v[w]['dense']:.5f} x{v[w]['ratio']}"
                                                  f"{'*' if v[w]['dense_under_floor'] else ''}" for w in WINDOWS))
            else:
                print(f"  F {k:16s} {v}")
        for k, v in row["lamps"].items():
            print(f"  lamp {k}: bias {v['bias_mean_grey']} grey (sd {round(v['bias_sd'] * 255, 2)}), off dense in "
                  f"{v['frames_off_dense']} frames, longest run {v['longest_off_run_frames']} frames "
                  f"({v['longest_off_run_s']} s, {v['longest_off_run_sign']}); activation {v['activation']}")
        print(f"  luma {row['luma']}; sound {row['sound']}")
    print("(* dense under the floor: the ratio divides by the floor)")


def cmd_side(seed, arm, label):
    seed = int(seed)
    frozen(seed)
    lab = PRIV / f"label-{arm}-s{seed}.png"
    strip([f"D: all dense, seed {seed}", f"{arm}: {label}"], 2 * W).save(lab)
    out = PRIV / f"side-D-vs-{arm}-s{seed}.mp4"
    raw = ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", str(FPS)]
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-threads", "4"]
    cmd += raw + ["-i", str(OUT / DENSE / f"s{seed}" / "frames.yuv")] + raw + ["-i", str(OUT / arm / f"s{seed}" / "frames.yuv")]
    cmd += ["-loop", "1", "-framerate", str(FPS), "-i", str(lab)]
    wav = OUT / arm / f"s{seed}" / "audio.wav"
    if wav.exists():
        cmd += ["-i", str(wav)]
    cmd += ["-filter_complex", "[0:v][1:v]hstack[v];[2:v]format=yuv420p[l];[l][v]vstack=shortest=1,"
                               "scale=1280:-2:flags=lanczos[o]", "-map", "[o]"]
    if wav.exists():
        cmd += ["-map", "3:a", "-c:a", "aac", "-b:a", "192k"]
    cmd += ["-c:v", "libx264", "-crf", "14", "-preset", "medium", "-pix_fmt", "yuv420p", "-frames:v", str(N), str(out)]
    subprocess.run(cmd, check=True)
    lab.unlink()
    print(out)


def cmd_stills(seed, arm, *frames):
    seed = int(seed)
    frozen(seed)
    cd, ca = clip(DENSE, seed), clip(arm, seed)
    for t in map(int, frames):
        im = Image.new("RGB", (2 * W, H + 44))
        im.paste(strip([f"D dense, seed {seed}, frame {t}", f"{arm}, seed {seed}, frame {t}"], 2 * W), (0, 0))
        im.paste(Image.fromarray(rgb(np.asarray(cd[t]))), (0, 44))
        im.paste(Image.fromarray(rgb(np.asarray(ca[t]))), (W, 44))
        p = PRIV / f"still-D-vs-{arm}-s{seed}-f{t:03d}.png"
        im.save(p)
        print(p)


def cmd_blind(seed, arm):
    seed = int(seed)
    meta, _ = frozen(seed)
    tok = secrets.token_hex(3)
    a_is = "arm" if secrets.randbits(1) else "dense"
    clips = {"A": clip(arm if a_is == "arm" else DENSE, seed), "B": clip(DENSE if a_is == "arm" else arm, seed)}
    b = PRIV / "blind"
    (b / "key").mkdir(parents=True, exist_ok=True)
    cw, ch = 448, 256
    corners = meta["boxes"].get("blind_crops")
    if not corners:
        corners = []
        for k in LAMPS:
            bx = meta["boxes"].get(k) or [W // 2 - 8, H // 2 - 8, W // 2 + 8, H // 2 + 8]
            corners.append([(bx[0] + bx[2]) // 2 - cw // 2, (bx[1] + bx[3]) // 2 - ch // 2])
    corners = [[min(max(0, x), W - cw), min(max(0, y), H - ch)] for x, y in corners][:2]
    idx = [1, 12, 23, 60, 120, 180, 220, 242]
    heat = []
    for name, c in clips.items():
        im = Image.new("RGB", (cw * 4, (ch + 24) * 2 * len(corners)), (0, 0, 0))
        dr = ImageDraw.Draw(im)
        for r, (x0, y0) in enumerate(corners):
            for i, t in enumerate(idx):
                x, y = (i % 4) * cw, (r * 2 + i // 4) * (ch + 24)
                im.paste(Image.fromarray(rgb(np.asarray(c[t]))[y0:y0 + ch, x0:x0 + cw]), (x, y + 24))
                dr.text((x + 6, y + 2), f"{name} crop {r + 1} frame {t}", fill=(255, 255, 255), font=font(18))
        im.save(b / f"{tok}-{name}.png")
        m = np.clip(activity(c[:, :H]) / (8.0 / 255), 0, 1) ** 0.5
        heat.append(Image.fromarray((m * 255).astype(np.uint8)).convert("RGB").resize((W // 2, H // 2), Image.BILINEAR))
    im = Image.new("RGB", (W, H // 2 + 44))
    im.paste(strip(["A: mean |dY| over pairs 24-242 (white = 8 grey levels)", "B: same scale"], W), (0, 0))
    im.paste(heat[0], (0, 44))
    im.paste(heat[1], (W // 2, 44))
    im.save(b / f"{tok}-motion.png")
    (b / "key" / f"{tok}.json").write_text(json.dumps({"token": tok, "arm": arm, "seed": seed, "A": a_is,
                                                       "crops": corners, "frames": idx}))
    print(f"blind pair {tok}: {b}/{tok}-A.png {b}/{tok}-B.png {b}/{tok}-motion.png (key not printed)")


if __name__ == "__main__":
    cmds = {"sheet": cmd_sheet, "masks": cmd_masks, "rows": cmd_rows, "side": cmd_side, "stills": cmd_stills,
            "blind": cmd_blind}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        sys.exit(__doc__)
    cmds[sys.argv[1]](*sys.argv[2:])
