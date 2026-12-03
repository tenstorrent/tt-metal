#!/usr/bin/env python3
"""measure1249.py [rows|look|all]: the rows of tt-project/t1249/RULE-SPLIT.txt for task #1249's four arms, and the
look files beside them. CPU only; reads the served exports in stream-split/clips (the measured files), the lossless
frames the blx04 job kept (<name>.yuv, rows (a) and (b) beside the export's) and the job's records (<name>.json).
  rows: rows/rows-split.json and the text printed (rows (a)-(f), the rule's words by the numbers alone)
  look: pairs/quad.mp4 (the four arms, colour, half size), sheets/open.png, sheets/last.png, sheets/last8-<arm>.png,
        crops/fur-f<k>.png, crops/fur.mp4, crops/text.mp4, crops/leaves.mp4, crops/text-frames.png, crops/text-slices.png
The words that need the look (window still, hedgehog moved, swim, broken) are not decided here."""
import json
import os
import re
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter

X = Path(os.environ.get("T1249_X") or "/home/smarton/fasth3/private/stream-split")
O = Path(os.environ.get("T1249_O") or "/home/smarton/fasth3/data/t1249/out/v1ts")
PIC = Path("/home/smarton/fasth3/data/t1236/frames")
L, W, H, FPS, GAIN = "v1ts", 1344, 768, 24, 8
ARMS = [("one pass 4", "f4-eu"), ("4+2", "f4r2-2p"), ("3+3", "f3r3-2p"), ("6+2", "f6r2-2p")]
FRAMES = (0, 8, 24, 120)
CURVE = (0, 1, 2, 3, 4, 5, 6, 8, 12, 16, 24, 48, 120, 180)
FUR, TEXT, LEAVES = (256, 464, 176), (1150, 300, 192), (0, 270, 192)
FONT = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 14)
SMALL = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", 11)


def name(tok, warm=False):
    return f"{L}-ex4fl-10-{tok}-s44" + ("-w" if warm else "")


def clip(tok, warm=False):
    return X / ("warmup" if warm else "clips") / f"{name(tok, warm)}.mp4"


def decode(path, pix):
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", pix, "-"],
                         capture_output=True, check=True).stdout  # fmt: skip
    if pix == "yuv420p":
        return np.frombuffer(raw, np.uint8).reshape(-1, H * 3 // 2, W)[:, :H]
    c = 1 if pix == "gray" else 3
    a = np.frombuffer(raw, np.uint8).reshape(-1, H, W, c)
    return a[..., 0] if c == 1 else a


def luma(y8):  # TV-range Y plane -> 0..255 float
    return np.clip((y8.astype(np.float32) - 16.0) * (255.0 / 219.0), 0.0, 255.0)


def picture(which):
    im = Image.open(PIC / f"ex4-{which}.png").convert("RGB")
    assert im.size == (W, H), im.size
    a = np.asarray(im, np.float32)
    return a @ np.array([0.299, 0.587, 0.114], np.float32), np.asarray(im, np.uint8)


def bands(y):  # the hair band and the edge band of one frame, squared
    b1 = gaussian_filter(y, 0.8, mode="reflect", truncate=4.0)
    b3 = gaussian_filter(y, 3.0, mode="reflect", truncate=4.0)
    return (y - b1) ** 2, (b1 - b3) ** 2


def regions(a):
    x0, y0, s = FUR
    return {"whole": float(a.mean()), "fur": float(a[y0:y0 + s, x0:x0 + s].mean())}


def detail(y):
    h, e = bands(y)
    return {"hair": regions(h), "edge": regions(e)}


def share(d, ref):
    return {b: {r: round(d[b][r] / ref[b][r], 3) for r in ("whole", "fur")} for b in ("hair", "edge")}


def lap(f):
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())


def flicker(g, box):  # first.py's number in a window: frames 24..last, the window's mean step removed
    x0, y0, s = box
    win = g[:, y0:y0 + s, x0:x0 + s].astype(np.float32)
    d = win[1:] - win[:-1]
    d = d - d.mean((1, 2), keepdims=True)
    series = np.abs(d).mean((1, 2))
    n = len(win)
    return {"static": round(float(series[24:].mean()), 3), "static_median": round(float(np.median(series[24:])), 3),
            "static_p95": round(float(np.percentile(series[24:], 95)), 3),
            "static_frames_0_23": round(float(series[:24].mean()), 3),
            "lap_mean_24_on": round(float(np.mean([lap(win[t]) for t in range(24, n)])), 1),
            "drift_24_to_120": round(float(np.abs(win[120] - win[24]).mean()), 2),
            "drift_24_to_last": round(float(np.abs(win[n - 1] - win[24]).mean()), 2),
            "largest_steps": {str(int(t) + 25): round(float(series[24:][t]), 2) for t in np.argsort(series[24:])[::-1][:5]}}  # fmt: skip


def cost(r, enc):
    st, sec, dp = r["step_s"], r.get("sections_s") or {}, r.get("decode_profile") or {}
    c = {"render_s": r["render_s"], "before": r["to_denoise_s"], "text_encode": sec.get("encoder"),
         "picture_encode": sec.get("vae_encode"), "sound_decode": sec.get("audio"), "video_decode": sec.get("vae"),
         "decode_device": dp.get("device"), "decode_blend": dp.get("blend"), "steps": st, "export": enc.get(r["name"]),
         "host": r.get("host"), "warnings": r.get("warnings"), "misses": r.get("program_cache_misses")}  # fmt: skip
    if r["arm"] == "2p":
        nl = r.get("lowres_forwards") or (len(st) - r.get("refine_forwards", 0))
        low, ref = st[:nl], st[nl:]
        c["p1_n"], c["p1_fw"] = len(low), round(statistics.median(low[1:]), 3)
        c["p1_setup"] = round(low[0] - c["p1_fw"], 3)
        c["p2_n"] = len(ref)
        c["p2_fw"] = round(statistics.mean(ref[1:]), 3) if len(ref) > 1 else None
        up = None
        for line in r.get("upscale_log") or []:
            m = re.search(r"learned latent upscale to [^:]*: ([0-9.]+) s", line)
            if m:
                up = float(m.group(1))
        c["upscaler"] = up
        c["p2_first_extra"] = round(ref[0] - (c["p2_fw"] or 0), 3) if ref else None  # the upscaler and pass 2's set-up
        c["p2_setup"] = round(c["p2_first_extra"] - (up or 0), 3) if ref else None
        c["lowres_latent"] = r.get("lowres_latent")
    else:
        c["p1_n"], c["p1_fw"] = len(st), round(statistics.median(st[1:]), 3)
        c["p1_setup"] = round(st[0] - c["p1_fw"], 3)
    tail = r["render_s"] - r["to_denoise_s"] - sum(st)
    c["before_other"] = round(r["to_denoise_s"] - (sec.get("encoder") or 0) - (sec.get("vae_encode") or 0), 3)
    c["after_steps"] = round(tail, 3)
    c["residue_after"] = round(tail - (sec.get("audio") or 0) - (sec.get("vae") or 0), 3)
    c["line"] = "within" if r["render_s"] <= 9.5 else "at the line" if r["render_s"] <= 9.7 else f"over by {r['render_s'] - 9.5:.2f} s"
    return c


def rows_of(path, yuv, first, last, full):
    """Rows (a)-(e) of one clip: `path` the export, `yuv` the lossless frames or None."""
    y8 = decode(path, "yuv420p")
    n = len(y8)
    out = {"frames": n, "export": {}, "curve_fur_hair": {}, "luma": {}}
    for k in FRAMES:
        y = luma(y8[k])
        out["export"][str(k)] = share(detail(y), first["detail"])
        out["luma"][str(k)] = round(float(y.mean() - first["mean"]), 2)
    for k in CURVE:
        out["curve_fur_hair"][str(k)] = round(regions(bands(luma(y8[k]))[0])["fur"] / first["detail"]["hair"]["fur"], 3)
    if yuv is not None and yuv.exists():
        raw = np.memmap(yuv, np.uint8, "r")
        assert raw.size % (W * H * 3 // 2) == 0, (yuv, raw.size)
        raw = raw.reshape(-1, H * 3 // 2, W)
        out["lossless_frames"] = len(raw)
        out["lossless"] = {str(k): share(detail(luma(np.asarray(raw[k, :H]))), first["detail"]) for k in FRAMES}
        out["lossless_luma"] = {str(k): round(float(luma(np.asarray(raw[k, :H])).mean() - first["mean"]), 2) for k in FRAMES}
        del raw
    g = decode(path, "gray")
    out["gray_is_scaled"] = bool(abs(float(g[24].mean()) - float(luma(y8[24]).mean())) < 0.6)
    out["text"], out["leaves"] = flicker(g, TEXT), flicker(g, LEAVES)
    if not full:
        return out
    # (e) the last frame against the last picture, and the last 8 frame pairs
    e = {}
    for k in (n - 1, n - 2, n - 9, n - 25):
        f = luma(y8[k])
        mse = float(((f - last["y"]) ** 2).mean())
        e[str(k)] = {"psnr": round(10 * np.log10(255.0**2 / max(mse, 1e-9)), 2), "offset": round(float(f.mean() - last["mean"]), 2)}
    e["last_frame"] = n - 1
    e["shares_against_last_picture"] = share(detail(luma(y8[n - 1])), last["detail"])
    ys = np.stack([luma(y8[k]) for k in range(n - 33, n)])  # 33 frames: 32 pairs, the last 8 and the 24 before
    d = ys[1:] - ys[:-1]
    s = d.mean((1, 2))
    dd = np.abs(d - s[:, None, None]).mean((1, 2))
    med = float(np.median(dd[:24]))
    e["d_median_24_before"] = round(med, 3)
    e["d_last8"] = [round(float(v), 3) for v in dd[24:]]
    e["s_last8"] = [round(float(v), 2) for v in s[24:]]
    e["jump"] = bool((dd[24:] > 2 * med).any() or (np.abs(s[24:]) > 1.5).any())
    out["last"] = e
    return out


def do_rows():
    fy, _ = picture("first")
    ly, _ = picture("last")
    first = {"y": fy, "mean": float(fy.mean()), "detail": detail(fy)}
    last = {"y": ly, "mean": float(ly.mean()), "detail": detail(ly)}
    enc = {}
    p = X / "rows" / f"encode-{L}.txt"
    if p.exists():
        for line in p.read_text().splitlines():
            a = line.split()
            enc[a[0]] = float(a[1])
    res = {"picture": {"first": {"mean": round(first["mean"], 2), "detail": first["detail"]},
                       "last": {"mean": round(last["mean"], 2), "detail": last["detail"],
                                "against_first": {"psnr": round(10 * np.log10(255.0**2 / float(((ly - fy) ** 2).mean())), 2)}}},
           "arms": {}}  # fmt: skip
    for arm, tok in ARMS:
        if not clip(tok).exists():
            res["arms"][arm] = {"missing": f"no export of {name(tok)}"}
            continue
        r = json.loads((O / f"{name(tok)}.json").read_text())
        a = rows_of(clip(tok), O / f"{name(tok)}.yuv", first, last, True)
        a["name"], a["cost"] = name(tok), cost(r, enc)
        a["record"] = {k: r.get(k) for k in ("forwards", "arm", "sampler", "seed", "lowres_forwards", "lowres_latent", "refine_forwards",
                                             "video_sigmas", "refine_video_sigmas", "audio_sigmas", "refine_audio_sigmas", "noise_sha256",
                                             "request_env", "warnings", "crc32", "timed", "pictures", "upscale_log", "sampler_log",
                                             "sol_schedule", "dense_flags", "step_cache_default", "latent_sha256", "trace_captures")}  # fmt: skip
        if clip(tok, True).exists():
            rw = json.loads((O / f"{name(tok, True)}.json").read_text())
            w = rows_of(clip(tok, True), None, first, last, False)
            a["warmup"] = {"export": w["export"], "luma": w["luma"], "text": w["text"]["static"], "leaves": w["leaves"]["static"],
                           "crc32": rw.get("crc32"), "same_frames_as_timed": rw.get("crc32") == r.get("crc32"),
                           "render_s": rw.get("render_s"), "step_s": rw.get("step_s"), "misses": rw.get("program_cache_misses")}  # fmt: skip
        res["arms"][arm] = a
    tmp = X / "rows" / "rows-split.json.tmp"
    tmp.write_text(json.dumps(res, indent=1))
    tmp.replace(X / "rows" / "rows-split.json")
    report(res)


def report(res):
    arms = {k: v for k, v in res["arms"].items() if "missing" not in v}
    for k, v in res["arms"].items():
        if "missing" in v:
            print(f"ROW1249 {k}: {v['missing']}")
    one = arms.get("one pass 4")
    f3 = lambda v: f"{v:.2f}"  # noqa: E731
    for src in ("export", "lossless"):
        for b in ("hair", "edge"):
            for reg in ("fur", "whole"):
                print(f"ROW1249 {b} share against the start picture, {reg}, {src}: " + " | ".join(
                    f"{k}: " + " ".join(f"f{t} {f3(a[src][str(t)][b][reg])}" for t in FRAMES) for k, a in arms.items() if src in a))
    print("ROW1249 luma offset against the start picture (export): " + " | ".join(
        f"{k}: " + " ".join(f"f{t} {a['luma'][str(t)]:+.1f}" for t in FRAMES) for k, a in arms.items()))
    print("ROW1249 fur-window hair share, frame by frame (export): " + " | ".join(
        f"{k}: " + " ".join(f"{t}:{f3(v)}" for t, v in a["curve_fur_hair"].items()) for k, a in arms.items()))
    for wn in ("text", "leaves"):
        print(f"ROW1249 {wn} flicker (frames 24 on): " + " | ".join(
            f"{k}: {a[wn]['static']}" + (f" (R {a[wn]['static'] / one[wn]['static']:.2f})" if one and a is not one else "")
            + f" lap {a[wn]['lap_mean_24_on']}" + (f" (x{a[wn]['lap_mean_24_on'] / one[wn]['lap_mean_24_on']:.2f})" if one and a is not one else "")
            + f" drift24-last {a[wn]['drift_24_to_last']}" for k, a in arms.items()))
    for k, a in arms.items():
        e = a["last"]
        n = e["last_frame"]
        sh = e["shares_against_last_picture"]
        print(f"ROW1249 last frame {k}: f{n} PSNR {e[str(n)]['psnr']} dB offset {e[str(n)]['offset']:+.1f} | f{n - 1} {e[str(n - 1)]['psnr']} dB "
              f"{e[str(n - 1)]['offset']:+.1f} | f{n - 8} {e[str(n - 8)]['psnr']} dB {e[str(n - 8)]['offset']:+.1f} | f{n - 24} {e[str(n - 24)]['psnr']} dB "
              f"{e[str(n - 24)]['offset']:+.1f} | hair fur {sh['hair']['fur']} whole {sh['hair']['whole']} edge fur {sh['edge']['fur']} whole "
              f"{sh['edge']['whole']} | last 8 pairs d {e['d_last8']} (median of the 24 before {e['d_median_24_before']}) s {e['s_last8']} "
              f"-> {'jump' if e['jump'] else 'no jump'} by the numbers")  # fmt: skip
    for k, a in arms.items():
        c = a["cost"]
        if a["record"]["arm"] == "2p":
            fw = (f"first pass {c['p1_n']} x {c['p1_fw']} = {c['p1_n'] * c['p1_fw']:.2f} + set-up {c['p1_setup']} + upscaler {c['upscaler']} + refine "
                  f"set-up {c['p2_setup']} + refine {c['p2_n']} x {c['p2_fw']} = {c['p2_n'] * (c['p2_fw'] or 0):.2f}")
        else:
            fw = f"forwards {c['p1_n']} x {c['p1_fw']} = {c['p1_n'] * c['p1_fw']:.2f} + set-up {c['p1_setup']}"
        print(f"ROW1249 seconds {k} (blx04): pipeline call {c['render_s']} = text encode {c['text_encode']} + picture encode {c['picture_encode']} + "
              f"other before the forwards {c['before_other']} + {fw} + sound decode {c['sound_decode']} + video decode {c['video_decode']} "
              f"(device {c['decode_device']}, joining {c['decode_blend']}) + residue {c['residue_after']} | steps {c['steps']} | {c['line']} | "
              f"export encode on the host {c['export']} | host {c['host']} | warnings {c['warnings']} | misses {c['misses']}")  # fmt: skip
        w = a.get("warmup")
        if w:
            print(f"ROW1249 warm-up {k}: render {w['render_s']} s, steps {w['step_s']}, same frames as the timed render: {w['same_frames_as_timed']}; "
                  f"fur hair f8 {w['export']['8']['hair']['fur']} f24 {w['export']['24']['hair']['fur']} (timed {a['export']['8']['hair']['fur']} "
                  f"{a['export']['24']['hair']['fur']}); text {w['text']} (timed {a['text']['static']}); leaves {w['leaves']} (timed {a['leaves']['static']})")  # fmt: skip
        rec = a["record"]
        print(f"ROW1249 record {k}: sampler {rec['sampler']} forwards {rec['forwards']} lowres {rec['lowres_forwards']} at {rec['lowres_latent']} refine "
              f"{rec['refine_forwards']} | video sigmas {rec['video_sigmas']} refine {rec['refine_video_sigmas']} | noise {rec['noise_sha256']} | "
              f"crc32 {rec['crc32']} | frames export {a['frames']} lossless {a.get('lossless_frames')} | gray decode scaled {a['gray_is_scaled']}")  # fmt: skip
    if not one:
        return
    # the rule's words, by the numbers alone (export)
    o = one["export"]
    k1 = lambda a: all(a["export"][t]["hair"][r] >= 0.75 for t in ("8", "24") for r in ("fur", "whole"))  # noqa: E731
    print(f"WORD1249 one pass 4: K1 {'passes: the texture loss is not confirmed on this clip' if k1(one) else 'fails: loses hair-scale texture'} "
          f"(fur f8 {o['8']['hair']['fur']} f24 {o['24']['hair']['fur']}, whole f8 {o['8']['hair']['whole']} f24 {o['24']['hair']['whole']}); "
          f"seconds {one['cost']['render_s']} ({one['cost']['line']})")
    oe = one["last"]
    on = oe["last_frame"]
    for k, a in arms.items():
        if a is one:
            continue
        x = a["export"]
        ratios = [x[t]["hair"]["fur"] / o[t]["hair"]["fur"] for t in ("8", "24")]
        k2 = "holds" if min(ratios) >= 1.15 else "softer than one pass 4" if min(ratios) < 0.90 else "same as one pass 4"
        er = min(x[t]["edge"][r] / o[t]["edge"][r] for t in ("8", "24") for r in ("fur", "whole"))
        over = [f"f{t} {r} {x[str(t)]['hair'][r]}" for t in FRAMES for r in ("fur", "whole") if x[str(t)]["hair"][r] > 1.30]
        soft0 = x["0"]["hair"]["fur"] < 0.90 * o["0"]["hair"]["fur"]
        R = a["text"]["static"] / one["text"]["static"]
        word = "removed" if R <= 0.60 else "reduced" if R <= 0.85 else "no change" if R < 1.15 else "worse"
        lr = a["text"]["lap_mean_24_on"] / one["text"]["lap_mean_24_on"]
        if lr < 0.80 and R <= 0.85:
            word = "lower flicker, but softer lettering"
        lv = a["leaves"]["static"] / one["leaves"]["static"]
        lum = [abs(a["luma"][t]) - abs(one["luma"][t]) for t in ("8", "24", "120")]
        e = a["last"]
        n = e["last_frame"]
        meets = e[str(n)]["psnr"] >= oe[str(on)]["psnr"] - 1.0 and abs(e[str(n)]["offset"]) <= abs(oe[str(on)]["offset"]) + 2.0
        c1 = k1(a) and k2 != "softer than one pass 4" and er >= 0.90
        c2 = k2 == "holds" or (k1(a) and not k1(one))
        c3 = word != "worse" and lv <= 1.15 and max(lum) <= 2.0 and not soft0 and meets and not (e["jump"] and not oe["jump"])
        c4 = a["cost"]["render_s"] <= 9.7
        print(f"WORD1249 {k}: K1 {'holds' if k1(a) else 'fails'}; K2 {k2} (fur hair x{ratios[0]:.2f} at f8, x{ratios[1]:.2f} at f24 of one pass 4's); "
              f"edge scale {'softer' if er < 0.90 else 'not softer'} (lowest ratio {er:.2f}); over-sharp {over or 'no'}; soft start {'yes' if soft0 else 'no'} "
              f"(f0 fur {x['0']['hair']['fur']} against {o['0']['hair']['fur']}); sign text R {R:.2f} -> {word} (Laplacian x{lr:.2f}); leaves x{lv:.2f} -> "
              f"{'swims by the number' if lv > 1.15 else 'no swim by the number'}; luma further by {max(lum):+.1f} at most; last frame "
              f"{'meets' if meets else 'does not meet'} the last picture as well as one pass 4 ({e[str(n)]['psnr']} dB {e[str(n)]['offset']:+.1f} against "
              f"{oe[str(on)]['psnr']} dB {oe[str(on)]['offset']:+.1f}); jump {e['jump']} (one pass 4 {oe['jump']}); seconds {a['cost']['render_s']} "
              f"({a['cost']['line']}) | by the numbers, before the look: 1 {c1} 2 {c2} 3 {c3} 4 {c4}")  # fmt: skip


# ---- the look files ----
def band(width, height, texts, font=FONT):
    im = Image.new("RGB", (width, height), (0, 0, 0))
    d = ImageDraw.Draw(im)
    for x, text in texts:
        d.text((x + 4, 2), text, fill=(255, 255, 255), font=font)
    return np.asarray(im, np.uint8)


def half(a):
    a = a.astype(np.float32)
    return (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]) / 4


def grey3(a):
    return np.repeat(np.asarray(a, np.float32)[..., None], 3, 2)


def big(a, k):
    return np.repeat(np.repeat(a, k, 0), k, 1)


def encode(frames, w, h, out):
    tmp = out.with_suffix(".tmp.mp4")
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-threads", "4", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                          "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "12",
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


def do_look():
    for d in ("pairs", "sheets", "crops"):
        (X / d).mkdir(exist_ok=True)
    have = [(arm, tok) for arm, tok in ARMS if clip(tok).exists()]
    labels = [arm if arm == "one pass 4" else f"split {arm}" for arm, _ in have]
    cs = [decode(clip(tok), "rgb24") for _, tok in have]
    ys = [decode(clip(tok), "gray") for _, tok in have]
    n = min(len(c) for c in cs)
    _, fpic = picture("first")
    _, lpic = picture("last")
    k = len(cs)

    def dif(y, t, box=None):
        if box:
            x0, y0, s = box
            a, b = y[t, y0:y0 + s, x0:x0 + s], y[max(t - 1, 0), y0:y0 + s, x0:x0 + s]
        else:
            a, b = y[t], y[max(t - 1, 0)]
        d = a.astype(np.float32) - b
        return np.clip(np.abs(d - d.mean()) * GAIN, 0, 255)

    # 1. the four arms, colour, half size, two by two
    hw, hh, bh = W // 2, H // 2, 20
    cells = list(range(k)) + [None] * (4 - k)

    def quad():
        for t in range(n):
            rows = []
            for r in (0, 2):
                rows.append(band(W, bh, [(i * hw, labels[c] if c is not None else "") for i, c in enumerate(cells[r:r + 2])]))
                rows.append(np.concatenate([half(cs[c][t]) if c is not None else np.zeros((hh, hw, 3)) for c in cells[r:r + 2]], 1))
            yield np.concatenate(rows, 0)

    encode(quad(), W, 2 * (bh + hh), X / "pairs" / "quad.mp4")

    # 2. frames 0, 8, 24, 120 of every arm beside the start picture
    cw, ch = 448, 256
    small = lambda a: np.asarray(Image.fromarray(a).resize((cw, ch), Image.LANCZOS))  # noqa: E731
    sheet = np.zeros((len(FRAMES) * (ch + 18), (k + 1) * cw, 3), np.uint8)
    for i, t in enumerate(FRAMES):
        yy = i * (ch + 18)
        sheet[yy:yy + 18] = band((k + 1) * cw, 18, [(0, "start picture")] + [((j + 1) * cw, f"{labels[j]} frame {t}") for j in range(k)], SMALL)
        sheet[yy + 18:yy + 18 + ch] = np.concatenate([small(fpic)] + [small(c[t]) for c in cs], 1)
    save(sheet, X / "sheets" / "open.png")

    # 3. the last frame of every arm beside the last picture, the difference to it under each
    lg = np.asarray(Image.fromarray(lpic).convert("L"), np.float32)
    sheet = np.zeros((2 * (ch + 18), (k + 1) * cw, 3), np.uint8)
    sheet[:18] = band((k + 1) * cw, 18, [(0, "last picture")] + [((j + 1) * cw, f"{labels[j]} frame {n - 1}") for j in range(k)], SMALL)
    sheet[18:18 + ch] = np.concatenate([small(lpic)] + [small(c[n - 1]) for c in cs], 1)
    sheet[18 + ch:36 + ch] = band((k + 1) * cw, 18, [((j + 1) * cw, "|last frame - last picture| x4 (grey)") for j in range(k)], SMALL)
    difs = [np.clip(np.abs(y[n - 1].astype(np.float32) - lg) * 4, 0, 255).astype(np.uint8) for y in ys]
    sheet[36 + ch:] = np.concatenate([np.zeros((ch, cw, 3), np.uint8)] + [small(np.repeat(d[..., None], 3, 2)) for d in difs], 1)
    save(sheet, X / "sheets" / "last.png")

    # 4. the last 8 frames of each arm
    for j, (arm, tok) in enumerate(have):
        sw, sh_ = 336, 192
        sm = lambda a: np.asarray(Image.fromarray(a).resize((sw, sh_), Image.LANCZOS))  # noqa: E731
        sheet = np.zeros((2 * (sh_ + 16), 4 * sw, 3), np.uint8)
        for r in range(2):
            fr = [n - 8 + 4 * r + i for i in range(4)]
            yy = r * (sh_ + 16)
            sheet[yy:yy + 16] = band(4 * sw, 16, [(i * sw, f"{labels[j]} frame {t}") for i, t in enumerate(fr)], SMALL)
            sheet[yy + 16:yy + 16 + sh_] = np.concatenate([sm(cs[j][t]) for t in fr], 1)
        save(sheet, X / "sheets" / f"last8-{tok}.png")

    # 5. the fur window, twice the size: one sheet a frame, and the video
    x0, y0, s = FUR
    for t in (*FRAMES, n - 1):
        ref = lpic if t == n - 1 else fpic
        top = band((k + 1) * 2 * s, 16, [(0, "last picture" if t == n - 1 else "start picture")] + [((j + 1) * 2 * s, f"{labels[j]} f{t}") for j in range(k)], SMALL)
        row = np.concatenate([big(ref[y0:y0 + s, x0:x0 + s], 2)] + [big(c[t, y0:y0 + s, x0:x0 + s], 2) for c in cs], 1)
        save(np.concatenate([top, row], 0), X / "crops" / f"fur-f{t}.png")

    def crop_video(box, scale, with_dif):
        bx, by, bs = box
        z = bs * scale
        top = band((k + 1) * z, 16, [(0, "start picture")] + [((j + 1) * z, labels[j]) for j in range(k)], SMALL)
        mid = band((k + 1) * z, 16, [((j + 1) * z, f"difference x{GAIN}") for j in range(k)], SMALL)
        pc = big(fpic[by:by + bs, bx:bx + bs], scale)
        for t in range(n):
            col = np.concatenate([pc] + [big(c[t, by:by + bs, bx:bx + bs], scale) for c in cs], 1)
            if not with_dif:
                yield np.concatenate([top, col], 0)
                continue
            dd = np.concatenate([np.zeros((z, z, 3), np.float32)] + [grey3(big(dif(y, t, box), scale)) for y in ys], 1)
            yield np.concatenate([top, col, mid, dd], 0)

    encode(crop_video(FUR, 2, False), (k + 1) * 2 * s, 16 + 2 * s, X / "crops" / "fur.mp4")
    for wn, box in (("text", TEXT), ("leaves", LEAVES)):
        encode(crop_video(box, 1, True), (k + 1) * box[2], 32 + 2 * box[2], X / "crops" / f"{wn}.mp4")

    # 6. the text and leaves windows at 6 frames (1:1), and lines through the text window over time
    for wn, (bx, by, bs) in (("text", TEXT), ("leaves", LEAVES)):
        fr = [0, 24, 60, 120, 180, n - 1]
        sheet = np.zeros(((k + 1) * (bs + 16), len(fr) * bs, 3), np.uint8)
        for r in range(k + 1):
            yy = r * (bs + 16)
            lab = "start picture" if r == 0 else labels[r - 1]
            sheet[yy:yy + 16] = band(len(fr) * bs, 16, [(i * bs, lab + ("" if r == 0 else f" f{t}")) for i, t in enumerate(fr)], SMALL)
            for i, t in enumerate(fr):
                sheet[yy + 16:yy + 16 + bs, i * bs:(i + 1) * bs] = fpic[by:by + bs, bx:bx + bs] if r == 0 else cs[r - 1][t, by:by + bs, bx:bx + bs]
        save(sheet, X / "crops" / f"{wn}-frames.png")
    bx, by, bs = TEXT
    offs = (48, 96, 144)
    sheet = np.zeros((len(offs) * (n + 16), k * 2 * bs, 3), np.uint8)
    for r, o in enumerate(offs):
        yy = r * (n + 16)
        sheet[yy:yy + 16] = band(k * 2 * bs, 16, [(j * 2 * bs, f"{labels[j]}: line y={by + o}, time runs down") for j in range(k)], SMALL)
        sheet[yy + 16:yy + 16 + n] = np.concatenate([grey3(np.repeat(y[:n, by + o, bx:bx + bs], 2, 1)) for y in ys], 1)
    save(sheet, X / "crops" / "text-slices.png")
    print(f"LOOK1249 written for {labels}: pairs/quad.mp4 sheets/open.png sheets/last.png sheets/last8-*.png crops/fur-f*.png crops/fur.mp4 "
          "crops/text.mp4 crops/leaves.mp4 crops/text-frames.png crops/leaves-frames.png crops/text-slices.png")


def do_brief():  # one compact line of the first rows, for a progress note (numbers only)
    res = json.loads((X / "rows" / "rows-split.json").read_text())
    arms = {k: v for k, v in res["arms"].items() if "missing" not in v}
    one = arms.get("one pass 4")
    j = lambda f: "; ".join(f"{k} {f(a)}" for k, a in arms.items())  # noqa: E731
    four = lambda a, b, r: "/".join(f"{a['export'][str(t)][b][r]:.2f}" for t in FRAMES)  # noqa: E731
    out = ["task #1249 first rows, numbers only, before the look (every time is blx04's; none measured on a Beanfield box). "
           "Seconds per clip: " + j(lambda a: f"{a['cost']['render_s']} ({a['cost']['line']})") + ".",
           "Hair-scale share of the start picture, fur window, frames 0/8/24/120: " + j(lambda a: four(a, "hair", "fur")) + ".",
           "Whole frame: " + j(lambda a: four(a, "hair", "whole")) + ".",
           "Edge-scale share, fur window: " + j(lambda a: four(a, "edge", "fur")) + ".",
           "Luma offset (grey levels): " + j(lambda a: "/".join(f"{a['luma'][str(t)]:+.1f}" for t in FRAMES)) + ".",
           "Sign-text flicker: " + j(lambda a: f"{a['text']['static']}" + (f" (x{a['text']['static'] / one['text']['static']:.2f})" if one and a is not one else "")) + ".",
           "Last frame against the last picture: " + j(lambda a: f"{a['last'][str(a['last']['last_frame'])]['psnr']} dB, {a['last'][str(a['last']['last_frame'])]['offset']:+.1f}") + ".",
           "Missing: " + (", ".join(k for k, v in res["arms"].items() if "missing" in v) or "none") + ". The look and the pick follow."]
    print(" ".join(out))


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "all"
    if what in ("rows", "all"):
        do_rows()
    if what in ("look", "all"):
        do_look()
    if what == "brief":
        do_brief()
