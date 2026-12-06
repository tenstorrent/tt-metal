#!/usr/bin/env python3
"""measure1402.py (task 1402): the measures and tables of RULE-SCENE2.txt, the Mystic full-file recipe against served
Mystic text-only on two more start-picture scenes.

  motion <scene>       M2w / M2s of every exported clip of the scene (task 1400's M2) -> motion-<scene>.json
  track <scene>        task 1400's tracker on the subject window at frames 8 / 24 / 120: shift, correlation, detail and
                       luma of the moved window, whole-frame luma inside MARGIN -> track-<scene>.json
  pair <out> <lt> <a> <rt> <b>   side-by-side pair (1280 px), each side's frame difference x8 directly below
  crops <scene> <seed> 2x crops of the subject window (moved with the tracker) at 8 / 24 / 120, picture and arms
  table <scene>        the rows, the rule's five lines and the verdict per export -> stdout, verdict-<scene>.json
  dark <clip> <picture> <out.json> [x,y,w,h]   luma against the picture per frame and per 4x3 region (the s43 read)

Scenes: A (ex6, orbit: the subject window follows the camera), B (ex1, still camera: perframe.py's fixed windows).
Exports: asserved (decides) and raw (beside). Roots can be moved for a test with T1402_R / T1402_D / T1402_SEEDS."""
import json
import math
import os
import subprocess
import sys

import numpy as np

R = os.environ.get("T1402_R", "/home/smarton/fasth3/private/blur-textonly/mystic-fullfile/scene2")
D = os.environ.get("T1402_D", "/home/smarton/fasth3/data/t1402")
SEEDS = tuple(int(x) for x in os.environ.get("T1402_SEEDS", "42,43,44").split(","))
ARMS = {"served": ("mys", "text"), "recipe": ("lxf", "r4tree"), "third": ("lxf", "r4text")}
LABEL = {"served": "served Mystic v1tm025, 8 small + 3 full LCM, text-only (key 0)",
         "recipe": "recipe v1nm025 + LightX2V 1.0, 4 small + 3 full LCM, tree's request (key 1)",
         "third": "recipe files, 4 small + 3 full LCM, text-only (key 0): rows only"}
EXPORTS = ("asserved", "raw")
ELABEL = {"asserved": "AS SERVED (ToneHold, frame-0 pin, hqdn3d + unsharp, x264 veryfast crf 17): this export decides",
          "raw": "RAW (x264 veryfast crf 17 of the lossless frames): beside, decides nothing"}
M = 16
SC = {
    "A": {"case": "ex6", "what": "woman and yak, prompted slow orbit", "DET": (780, 240, 220, 300), "SUBJ": (230, 60, 800, 560),
          "DET2": (250, 130, 220, 300), "STILL": None, "tracked": True},
    "B": {"case": "ex1", "what": "FreshMart store front with the owl, still camera", "DET": (590, 525, 90, 155),
          "SUBJ": (560, 500, 150, 190), "DET2": (510, 440, 440, 80), "STILL": (300, 60, 660, 170), "tracked": False},
    # test only (T1402_R / T1402_D point at a temp folder): the hedgehog clips already on disk
    "H": {"case": "ex4", "what": "hedgehog (test of the scripts)", "DET": (520, 200, 300, 300), "SUBJ": (400, 100, 560, 560),
          "DET2": None, "STILL": (40, 40, 400, 120), "tracked": os.environ.get("T1402_H_TRACKED") == "1"},
}
TFR = (8, 24, 120)
LFR = (0, 8, 24, 120)
FOUND = 0.30
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


def name(scene, arm, seed):
    label, tok = ARMS[arm]
    return f"{label}-{SC[scene]['case']}-10-{tok}-s{seed}"


def mp4(scene, arm, seed, exp):
    return f"{R}/clips/{name(scene, arm, seed)}-{exp}.mp4"


def rec(scene, arm, seed):
    return load(f"{D}/out/{ARMS[arm][0]}/{name(scene, arm, seed)}.json")


def pic(scene):
    return f"{D}/frames/{SC[scene]['case']}-first.png"


def load(path):
    return json.load(open(path)) if os.path.exists(path) else {}


def save(path, d):
    json.dump(d, open(path + ".tmp", "w"), indent=1)
    os.replace(path + ".tmp", path)


def clips(scene):
    for exp in EXPORTS:
        for arm in ARMS:
            for s in SEEDS:
                if os.path.exists(mp4(scene, arm, s, exp)):
                    yield f"{name(scene, arm, s)}-{exp}", mp4(scene, arm, s, exp)


# ---------------------------------------------------------------- motion (task 1400's M2)
def motion(scene):
    import cv2

    out = f"{R}/motion-{scene}.json"
    d = load(out)
    x, y, w, h = [int(round(v / 6)) for v in SC[scene]["SUBJ"]]  # 1344x768 -> 224x128
    for n, clip in clips(scene):
        if n in d:
            continue
        cap = cv2.VideoCapture(clip)
        keep, k, prev, dw, ds = {}, 0, None, [], []
        while True:
            ok, img = cap.read()
            if not ok:
                break
            g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (224, 128), interpolation=cv2.INTER_AREA).astype(np.float64)
            if prev is not None:
                a = np.abs(g - prev)
                dw.append(float(a.mean()))
                ds.append(float(a[y:y + h, x:x + w].mean()))
            prev = g
            if k in (0, 120, 239):
                keep[k] = g
            k += 1
        cap.release()
        third = len(dw) // 3
        d[n] = {"frames": k, "M2w": round(float(np.mean(dw)), 4), "M2s": round(float(np.mean(ds)), 4),
                "M2w_thirds": [round(float(np.mean(dw[i * third:(i + 1) * third])), 3) for i in range(3)],
                "subj_224": [x, y, w, h],
                "corr": {str(f): round(float(np.corrcoef(keep[0].ravel(), keep[f].ravel())[0, 1]), 4) for f in (120, 239) if f in keep}}
        print("motion", n, json.dumps(d[n]), flush=True)
        save(out, d)


# ---------------------------------------------------------------- tracker (task 1400's, with the window's luma added)
def cover(img, w, h):
    from PIL import Image

    s = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * s)), max(h, math.ceil(img.height * s))
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + w, y + h))


def lap(f):
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())


def read_y(clip):
    """the clip's Y plane as stored: perframe.py's reading"""
    s = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height,color_range",
                                   "-of", "json", clip], capture_output=True, text=True).stdout)["streams"][0]
    w, h, full = int(s["width"]), int(s["height"]), s.get("color_range") == "pc"
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", clip, "-vf", "extractplanes=y", "-f", "rawvideo", "-pix_fmt", "gray", "-"],
                         capture_output=True).stdout
    n = len(raw) // (w * h)
    return np.frombuffer(raw, np.uint8)[:n * w * h].reshape(n, h, w), w, h, full


def pic_y(path, w, h, full):
    from PIL import Image

    rgb = np.asarray(cover(Image.open(path).convert("RGB"), w, h), dtype=np.float32)
    yp = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    return yp if full else 16 + yp * 219 / 255


def down4(a):
    h, w = a.shape
    return a[:h // 4 * 4, :w // 4 * 4].reshape(h // 4, 4, w // 4, 4).mean((1, 3))


def find(p4, f4, box, W, H):
    """best shift (dx, dy in px) of the window by zero-mean normalised correlation on the 4x box-averaged planes:
    dx over the whole width the window fits in (16 px margin), dy -48..48, both in steps of 8 px"""
    bx, by, bw, bh = box
    t = p4[by // 4:(by + bh) // 4, bx // 4:(bx + bw) // 4]
    t = t - t.mean()
    ts = math.sqrt(float((t * t).sum()))
    best = (-2.0, 0, 0)
    dx0 = -((bx - M) // 8) * 8
    for dy in range(-48, 49, 8):
        if not M <= by + dy <= H - M - bh:
            continue
        for dx in range(dx0, W - M - bw - bx + 1, 8):
            x, y = (bx + dx) // 4, (by + dy) // 4
            v = f4[y:y + t.shape[0], x:x + t.shape[1]]
            v = v - v.mean()
            vs = math.sqrt(float((v * v).sum()))
            c = float((t * v).sum()) / (ts * vs) if ts > 0 and vs > 0 else -1.0
            if c > best[0]:
                best = (c, dx, dy)
    return best


def track(scene):
    out = f"{R}/track-{scene}.json"
    d = load(out)
    box = SC[scene]["DET"]
    bx, by, bw, bh = box
    for n, clip in clips(scene):
        if n in d:
            continue
        Y, w, h, full = read_y(clip)
        assert (w, h) == (1344, 768), (w, h)
        yp = pic_y(pic(scene), w, h, full)
        pwin = yp[by:by + bh, bx:bx + bw]
        p4, lp, mp = down4(yp), lap(pwin), float(pwin.mean())
        row = {"frames": int(len(Y)), "box": list(box), "margin": M, "full_range": full, "tracked": {}, "fixed": {}, "luma_whole": {}}
        for f in TFR:
            yf = Y[f].astype(np.float32)
            c, dx, dy = find(p4, down4(yf), box, w, h)
            win = yf[by + dy:by + dy + bh, bx + dx:bx + dx + bw]
            fix = yf[by:by + bh, bx:bx + bw]
            row["tracked"][str(f)] = {"dx": dx, "dy": dy, "corr": round(c, 3), "detail": round(lap(win) / lp, 4),
                                      "luma": round(float(win.mean()) - mp, 2)}
            row["fixed"][str(f)] = {"detail": round(lap(fix) / lp, 4), "luma": round(float(fix.mean()) - mp, 2)}
        for f in LFR:
            row["luma_whole"][str(f)] = round(float(Y[f][M:-M, M:-M].astype(np.float32).mean() - yp[M:-M, M:-M].mean()), 2)
        d[n] = row
        print("track", n, json.dumps(row["tracked"]), flush=True)
        save(out, d)


# ---------------------------------------------------------------- pair video and crops
def clean(s):
    import re

    return re.sub(r"[^A-Za-z0-9 +._=/()-]", "", s)


def pair(out, lt, left, rt, right):
    """task 1361's pair video with the frame difference times 8 (the spec's figure) instead of times 4"""
    tile = "scale=640:366,format=yuv420p"
    box = "fontfile=%s:fontsize=18:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=4:x=8:y=8" % FONT
    diff = "format=gray,tblend=all_mode=difference,lutyuv=y='clip(val*8,0,255)',format=yuv420p"

    def txt(s):
        return "drawtext=%s:text='%s'" % (box, clean(s))

    fc = (
        f"[0:v]{tile},split[l0][l1];[1:v]{tile},split[r0][r1];"
        f"[l0]{txt(lt)}[lt];[r0]{txt(rt)}[rt];"
        f"[l1]{diff},{txt('frame minus previous x8 ' + lt)}[ld];[r1]{diff},{txt('frame minus previous x8 ' + rt)}[rd];"
        "[lt][rt]hstack=inputs=2[top];[ld][rd]hstack=inputs=2[bot];[top][bot]vstack=inputs=2[v]"
    )
    tmp = out + ".tmp.mp4"
    cmd = ["ffmpeg", "-v", "error", "-y", "-threads", "4", "-i", left, "-i", right, "-filter_complex", fc, "-map", "[v]",
           "-an", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p",
           "-x264-params", "mbtree=0", "-movflags", "+faststart", tmp]
    subprocess.run(cmd, check=True)
    os.replace(tmp, out)
    print("pair video", out, os.path.getsize(out), flush=True)


def crops(scene, seed):
    """2x crops of the subject window at 8 / 24 / 120 (as-served export): the picture's window, then each arm's window
    moved by the tracker's shift (scene B: the fixed window; a window the tracker did not find is drawn at its best guess
    and labelled so)"""
    import cv2

    out = f"{R}/crops/{scene}-subject-s{seed}.png"
    bx, by, bw, bh = SC[scene]["DET"]
    trk = load(f"{R}/track-{scene}.json")
    p = cv2.cvtColor(np.asarray(cover(__import__("PIL.Image").Image.open(pic(scene)).convert("RGB"), 1344, 768)), cv2.COLOR_RGB2BGR)
    rows = []
    for f in TFR:
        cells = [("start picture", p[by:by + bh, bx:bx + bw])]
        for arm in ARMS:
            clip = mp4(scene, arm, seed, "asserved")
            if not os.path.exists(clip):
                continue
            cap = cv2.VideoCapture(clip)
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            img = None
            for _ in range(f + 1):
                ok, fr = cap.read()
                if not ok:
                    break
                img = fr
            cap.release()
            t = trk.get(f"{name(scene, arm, seed)}-asserved", {}).get("tracked", {}).get(str(f), {})
            dx, dy = (t.get("dx", 0), t.get("dy", 0)) if SC[scene]["tracked"] else (0, 0)
            lab = f"{arm} f{f}" + (f" dx{dx} dy{dy}" if SC[scene]["tracked"] else "")
            if SC[scene]["tracked"] and t.get("corr", 1) < FOUND:
                lab += " NOT FOUND"
            cells.append((lab, img[by + dy:by + dy + bh, bx + dx:bx + dx + bw]))
        tiles = []
        for lab, c in cells:
            z = cv2.resize(c, (bw * 2, bh * 2), interpolation=cv2.INTER_CUBIC)
            cv2.rectangle(z, (0, 0), (bw * 2, 20), (0, 0, 0), -1)
            cv2.putText(z, lab, (4, 15), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(z)
        rows.append(np.hstack(tiles))
    wmax = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, wmax - r.shape[1]), (0, 0))) for r in rows]
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cv2.imwrite(out, np.vstack(rows))
    print("crops", out, np.vstack(rows).shape[:2], flush=True)


# ---------------------------------------------------------------- the seed-43 read: where a darkening sits
def dark(clip, picture, out, box=None):
    """luma against the start picture: whole frame (inside MARGIN) at every 8th frame, and at frames 8 / 24 / 60 / 120 /
    180 / last in a 4x3 grid of regions and in the given window; correlation of each frame with frame 0 at 1/8 size
    (a scene change shows as a step)"""
    Y, w, h, full = read_y(clip)
    yp = pic_y(picture, w, h, full)
    n = len(Y)
    fr = sorted({f for f in (0, 8, 24, 60, 120, 180, n - 1) if f < n})
    d = {"clip": clip, "frames": n, "full_range": full, "margin": M, "whole": {}, "grid": {}, "corr0": {}, "step": {}}
    small = lambda a: a[: h // 8 * 8, : w // 8 * 8].reshape(h // 8, 8, w // 8, 8).mean((1, 3))  # noqa: E731
    s0 = small(Y[0].astype(np.float32))
    pm = float(yp[M:-M, M:-M].mean())
    for f in range(0, n, 8):
        yf = Y[f].astype(np.float32)
        d["whole"][str(f)] = round(float(yf[M:-M, M:-M].mean()) - pm, 2)
        d["corr0"][str(f)] = round(float(np.corrcoef(s0.ravel(), small(yf).ravel())[0, 1]), 4)
    # the largest change of whole-frame mean luma between neighbouring frames, and where
    mw = Y[:, M:-M, M:-M].reshape(n, -1).mean(1)
    k = int(np.abs(np.diff(mw)).argmax())
    d["step"] = {"largest_frame_to_frame_change": round(float(np.abs(np.diff(mw)).max()), 3), "at_frame": k + 1,
                 "mean_luma_first_last": [round(float(mw[0]), 2), round(float(mw[-1]), 2)],
                 "mean_luma_at": {str(f): round(float(mw[f]), 2) for f in fr}}
    gh, gw = (h - 2 * M) // 3, (w - 2 * M) // 4
    for f in fr:
        yf = Y[f].astype(np.float32)
        g = [[round(float(yf[M + r * gh:M + (r + 1) * gh, M + c * gw:M + (c + 1) * gw].mean()
                          - yp[M + r * gh:M + (r + 1) * gh, M + c * gw:M + (c + 1) * gw].mean()), 1) for c in range(4)] for r in range(3)]
        d["grid"][str(f)] = g
        if box:
            x, y, bw, bh = box
            d.setdefault("box", {"xywh": list(box)})[str(f)] = round(float(yf[y:y + bh, x:x + bw].mean() - yp[y:y + bh, x:x + bw].mean()), 2)
    save(out, d)
    print(json.dumps({"clip": os.path.basename(clip), "whole": {k: d["whole"][k] for k in ("8", "24", "120") if k in d["whole"]},
                      "grid120": d["grid"].get("120"), "step": d["step"]}), flush=True)


# ---------------------------------------------------------------- table
def pf(scene, win, n):
    """perframe.py's output for a clip and window: {'still': %, 'flicker': f, 'detail': {frame: v}, 'luma': {frame: v}}"""
    p = f"{R}/pf/{scene}/{win}/{n}.txt"
    if not os.path.exists(p):
        return None
    out, fr = {}, []
    for ln in open(p):
        t = ln.split()
        if "flicker" in t:
            out["still"] = float(t[t.index("still") + 1].rstrip("%"))
            out["flicker"] = float(t[t.index("flicker") + 1])
        elif t[:2] == ["frame", ":"]:
            fr = [int(v) for v in t[2:]]
        elif t[:1] == ["detail:"]:
            out["detail"] = dict(zip(fr, [float(v) for v in t[1:]]))
        elif t[:2] == ["luma", ":"]:
            out["luma"] = dict(zip(fr, [float(v) for v in t[2:]]))
    return out or None


def bands(n):
    """bands.py's rows of a clip: {'finest': [f0, f8, f24, f120], 'mid': [...]}"""
    p = f"{R}/bands/{n}.txt"
    out = {}
    if os.path.exists(p):
        for ln in open(p):
            t = ln.split()
            if t[:1] in (["finest"], ["mid"]):
                out[t[0]] = [float(t[i]) for i in (2, 4, 6, 8) if i < len(t)]
    return out


def mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def f2(v, nd=2, w=7):
    return ("%*.*f" % (w, nd, v)) if v is not None else " " * (w - 1) + "-"


def rows(scene, arm, exp):
    """per seed: the rule's figures of one arm under one export (a seed with a missing measure is left out)"""
    mot, trk, out = load(f"{R}/motion-{scene}.json"), load(f"{R}/track-{scene}.json"), {}
    for s in SEEDS:
        n = f"{name(scene, arm, s)}-{exp}"
        mo, tr, w, b, bg = mot.get(n), trk.get(n), pf(scene, "whole", n), pf(scene, "subj", n), load(f"{R}/bg/{n}.json")
        if not (mo and tr and w and b and bg):
            continue
        r = {"n": n, "corr": {f: tr["tracked"][str(f)]["corr"] for f in TFR}, "shift": {f: (tr["tracked"][str(f)]["dx"], tr["tracked"][str(f)]["dy"]) for f in TFR}}
        if SC[scene]["tracked"]:
            ok = {f: tr["tracked"][str(f)]["corr"] >= FOUND for f in TFR}
            r["lw"] = {f: tr["luma_whole"][str(f)] for f in TFR}
            r["ls"] = {f: tr["tracked"][str(f)]["luma"] if ok[f] else None for f in TFR}
            r["det"] = {f: tr["tracked"][str(f)]["detail"] if ok[f] else None for f in TFR}
            r["notfound"] = [f for f in TFR if not ok[f]]
        else:
            r["lw"] = {f: w["luma"].get(f) for f in TFR}
            r["ls"] = {f: b["luma"].get(f) for f in TFR}
            r["det"] = {f: b["detail"].get(f) for f in TFR}
            r["notfound"] = []
        r["fixed"] = {"luma": {f: b["luma"].get(f) for f in TFR}, "detail": {f: b["detail"].get(f) for f in TFR},
                      "whole_luma_pf": {f: w["luma"].get(f) for f in TFR}, "still_pct": b.get("still"), "still_pct_whole": w.get("still")}
        r["fs"], r["fw"], r["kept"], r["M2w"], r["M2s"] = b["flicker"], w["flicker"], bg["kept_min"], mo["M2w"], mo["M2s"]
        r["kept_all"] = [bg.get(k) for k in ("kept_25", "kept_50", "kept_75", "kept_100")]
        st = pf(scene, "still", n)
        r["fstill"] = st["flicker"] if st else None
        d2 = pf(scene, "det2", n)
        r["det2"] = d2
        out[s] = r
    return out


def near(r, s):
    """line (a) in one cell: the recipe's offset is within 2.0 grey levels of served's, or nearer the picture"""
    return abs(r - s) <= 2.0 or abs(r) < abs(s)


def judge(scene, S, C):
    """the rule's five lines of RULE-SCENE2.txt for served rows S and recipe rows C (same export); None: seeds missing"""
    seeds = [s for s in SEEDS if s in S and s in C]
    if len(seeds) < len(SEEDS) or len(SEEDS) < 3:
        return {"verdict": "INCOMPLETE", "seeds": seeds}
    L, fail = {}, []
    cells = []
    for key, lab in (("lw", "whole frame"), ("ls", "subject window")):
        for f in TFR:
            ms, mr = mean(S[s][key][f] for s in seeds), mean(C[s][key][f] for s in seeds)
            okm = ms is not None and mr is not None and near(mr, ms)
            k = 0
            for s in seeds:
                a, b = S[s][key][f], C[s][key][f]
                if b is None:  # not found in the recipe's clip: the seed counts against the recipe
                    continue
                k += 1 if a is None else int(near(b, a))  # not found in served's clip: the seed counts against served
            cells.append({"cell": f"{lab} f{f}", "served": ms, "recipe": mr, "mean_ok": okm, "seeds_ok": k, "pass": bool(okm and k >= 2)})
    L["a"] = {"pass": all(c["pass"] for c in cells), "cells": cells}
    cells = []
    for f in TFR:
        ms, mr = mean(S[s]["det"][f] for s in seeds), mean(C[s]["det"][f] for s in seeds)
        cells.append({"cell": f"subject detail f{f}", "served": ms, "recipe": mr, "pass": ms is not None and mr is not None and mr >= ms - 0.3})
    L["b"] = {"pass": all(c["pass"] for c in cells), "cells": cells}
    cells = []
    for key, lab in (("fs", "subject-window flicker"), ("fw", "whole-frame flicker")):
        ms, mr = mean(S[s][key] for s in seeds), mean(C[s][key] for s in seeds)
        cells.append({"cell": lab, "served": ms, "recipe": mr, "pct": 100 * (mr / ms - 1) if ms else None, "pass": mr < ms * 1.03})
    L["c"] = {"pass": all(c["pass"] for c in cells), "cells": cells}
    ms, mr = mean(S[s]["kept"] for s in seeds), mean(C[s]["kept"] for s in seeds)
    L["d"] = {"pass": ms - mr < 0.005, "cells": [{"cell": "kept_min", "served": ms, "recipe": mr, "pass": ms - mr < 0.005}]}
    cells = []
    for key in ("M2w", "M2s"):
        ms, mr = mean(S[s][key] for s in seeds), mean(C[s][key] for s in seeds)
        cells.append({"cell": key, "served": ms, "recipe": mr, "pct": 100 * (mr / ms - 1) if ms else None, "pass": mr >= ms * 0.8})
    L["e"] = {"pass": all(c["pass"] for c in cells), "cells": cells}
    fail = [k for k in "abcde" if not L[k]["pass"]]
    lost = {arm: [s for s in seeds if X[s]["notfound"]] for arm, X in (("served", S), ("recipe", C))}
    m2w = L["e"]["cells"][0]
    why = ""
    if not fail:
        verdict = "HOLDS"
    else:
        verdict = "MISSES"
    if scene == "A":
        if any(len(v) >= 2 for v in lost.values()):
            verdict, why = "NOT DECIDED", "the tracker does not find the subject at a frame of line (a) or (b) in 2 or 3 seeds of an arm: " + json.dumps(lost)
        elif fail and set(fail) <= {"c", "d"} and m2w["recipe"] > 1.2 * m2w["served"]:
            verdict, why = "NOT DECIDED", ("line " + " and ".join(f"({k})" for k in fail) + " fails while the recipe's M2w is "
                                           f"{m2w['pct']:+.0f}% against served's (more than 20% above)")
    return {"verdict": verdict, "why": why, "fail": fail, "lines": L, "not_found": lost, "seeds": seeds}


NAMES = {"a": "brightness", "b": "detail", "c": "flicker", "d": "kept", "e": "motion"}


def print_arm(scene, arm, X, exp):
    tr = SC[scene]["tracked"]
    print(f"  {arm}: {LABEL[arm]}")
    print("    seed | luma whole f8    f24   f120 | luma subj f8    f24   f120 | detail subj f8  f24   f120 | flick subj  whole"
          + ("   still" if SC[scene]["STILL"] else "") + " | kept_min |   M2w    M2s")
    for s in list(X) + ["mean"]:
        g = (lambda k, f=None: X[s][k] if f is None else X[s][k][f]) if s != "mean" else (
            lambda k, f=None: mean(X[q][k] if f is None else X[q][k][f] for q in X))
        ln = f"    {str(s):>4} |      " + " ".join(f2(g("lw", f)) for f in TFR) + " |     " + " ".join(f2(g("ls", f)) for f in TFR)
        ln += " |       " + " ".join(f2(g("det", f), 3) for f in TFR) + " |    " + f2(g("fs"), 3) + f2(g("fw"), 3)
        if SC[scene]["STILL"]:
            ln += f2(g("fstill"), 3, 8)
        ln += " |  " + f2(g("kept"), 3) + " | " + f2(g("M2w"), 3) + f2(g("M2s"), 3)
        print(ln)
    if tr:
        print("    tracker (dx,dy px / correlation) per seed at f8, f24, f120: " + "; ".join(
            f"s{s} " + " ".join(f"({X[s]['shift'][f][0]},{X[s]['shift'][f][1]})/{X[s]['corr'][f]:.2f}" for f in TFR) for s in X))
        print("    perframe.py fixed DET window (decides nothing on A): luma " + "; ".join(
            f"s{s} " + " ".join(f2(X[s]["fixed"]["luma"][f], 2, 6) for f in TFR) for s in X))
        print("                                                       detail " + "; ".join(
            f"s{s} " + " ".join(f2(X[s]["fixed"]["detail"][f], 3, 6) for f in TFR) for s in X))
        print("    perframe.py whole-frame luma on its still pixels (decides nothing on A): " + "; ".join(
            f"s{s} " + " ".join(f2(X[s]["fixed"]["whole_luma_pf"][f], 2, 6) for f in TFR) + f" (still {X[s]['fixed']['still_pct_whole']}%)" for s in X))
    else:
        print("    tracker's shift of the subject window (dx,dy px / correlation) at f8, f24, f120, reported: " + "; ".join(
            f"s{s} " + " ".join(f"({X[s]['shift'][f][0]},{X[s]['shift'][f][1]})/{X[s]['corr'][f]:.2f}" for f in TFR) for s in X))
        print("    still pixels perframe.py used: subject window " + ", ".join(f"s{s} {X[s]['fixed']['still_pct']}%" for s in X)
              + "; whole frame " + ", ".join(f"s{s} {X[s]['fixed']['still_pct_whole']}%" for s in X))
    print("    kept at 25/50/75/100% per seed: " + "; ".join(f"s{s} " + "/".join(f"{v:.3f}" for v in X[s]["kept_all"]) for s in X))
    d2 = {s: X[s]["det2"] for s in X if X[s]["det2"]}
    if d2:
        print(f"    DET2 {','.join(map(str, SC[scene]['DET2']))} (fixed window, reported): detail f8/f24/f120 " + "; ".join(
            f"s{s} " + "/".join(f2(d2[s]["detail"].get(f), 3, 5).strip() for f in TFR) for s in d2)
            + " | luma " + "; ".join(f"s{s} " + "/".join(f2(d2[s]["luma"].get(f), 2, 5).strip() for f in TFR) for s in d2)
            + " | flicker " + "; ".join(f"s{s} {d2[s]['flicker']}" for s in d2))
    bd = {s: bands(X[s]["n"]) for s in X}
    if any(bd.values()):
        for k, lab in (("finest", "hair-scale (finest)"), ("mid", "edge-scale (mid)   ")):
            vals = [bd[s].get(k) for s in X if bd[s].get(k)]
            mm = [mean(v[i] for v in vals) for i in range(4)] if vals else []
            print(f"    bands.py {lab} share of the picture's, whole frame inside MARGIN, f0/f8/f24/f120: " + "; ".join(
                f"s{s} " + "/".join(f"{v:.2f}" for v in bd[s].get(k, [])) for s in X) + " | mean " + "/".join(f"{v:.2f}" for v in mm))


def print_lines(J, decides):
    tag = "" if decides else "  (raw export: as the lines would read, decides nothing)"
    for k in "abcde":
        ln = J["lines"][k]
        print(f"  ({k}) {NAMES[k]:<10} {'PASS' if ln['pass'] else 'FAIL'}{tag}")
        for c in ln["cells"]:
            extra = ""
            if "seeds_ok" in c:
                extra = f"  mean {'ok' if c['mean_ok'] else 'NOT ok'}, seeds ok {c['seeds_ok']} of 3"
            if c.get("pct") is not None:
                extra = f"  recipe {c['pct']:+.1f}% of served's"
            print(f"        {c['cell']:<24} served {f2(c['served'], 3, 8)}  recipe {f2(c['recipe'], 3, 8)}  "
                  f"difference {f2(None if c['served'] is None or c['recipe'] is None else c['recipe'] - c['served'], 3, 8)}"
                  f"  {'pass' if c['pass'] else 'FAIL'}{extra}")


def seconds(scene):
    """seconds per clip of each arm from the job's own records, with the reconcile line"""
    print("SECONDS PER CLIP (from each job's own record; device jobs on blx04, one model load a job)")
    for arm in ARMS:
        recs = [(s, rec(scene, arm, s)) for s in SEEDS]
        recs = [(s, r) for s, r in recs if r]
        if not recs:
            continue
        print(f"  {arm}:")
        for s, r in recs:
            st, sec = r.get("step_s", []), r.get("sections_s", {})
            ns = int(r.get("lowres_forwards") or r.get("forwards") or 0)
            small, full = st[:ns], st[ns:]
            ss = float(np.median(small[1:])) if len(small) > 1 else None
            sf = mean(full[1:]) if len(full) > 1 else None
            setup = (small[0] - ss if ss is not None else 0) + (full[0] - sf if sf is not None else 0)
            other = {k: v for k, v in sec.items() if k != "denoising"}
            total = sum(st) + sum(other.values())
            print(f"    s{s}: whole clip {r.get('render_s')} s"
                  + (" (first clip of its process: not a steady time)" if r.get("first_clip_of_process") else "")
                  + (" (untimed: the arm's first clip)" if not r.get("timed") and not r.get("first_clip_of_process") else "")
                  + f" = {len(small)} small x {f2(ss, 3, 1).strip()} + {len(full)} full x {f2(sf, 3, 1).strip()}"
                  f" + set-up of the two passes with the latent upscale {setup:.3f} (forwards together {sum(st):.3f}; the denoising section reads {sec.get('denoising')})"
                  + " + " + " + ".join(f"{k} {v}" for k, v in other.items())
                  + f" = {total:.3f}; residue {r.get('render_s', 0) - total:+.3f} s (time between the stages)"
                  + (f"; warnings {r['warnings']}" if r.get("warnings") else ""))
        steady = [r["render_s"] for s, r in recs if r.get("timed", not r.get("first_clip_of_process"))]
        if steady:
            print(f"    mean of the {len(steady)} timed clips (not the first of their process or of their arm): {mean(steady):.2f} s")


def table(scene):
    sc = SC[scene]
    recs = {arm: {s: rec(scene, arm, s) for s in SEEDS} for arm in ARMS}
    r0 = next((r for arm in ("recipe", "served") for r in recs[arm].values() if r), {})
    print(f"ROWS mystic-scene2 {scene}: {sc['case']}, {sc['what']} (task 1402, order o497)")
    print(f"written {subprocess.run(['date', '+%Y-%m-%d %H:%M %Z'], env={**os.environ, 'TZ': 'America/Los_Angeles'}, capture_output=True, text=True).stdout.strip()}"
          f"; rule: {R}/RULE-SCENE2.txt (written before any clip existed)")
    print(f"start picture {pic(scene)}; prompt {sc['case']} of {D}/cases.json; 10 s, 1344x768, seeds {', '.join(map(str, SEEDS))}, same noise per seed in every arm")
    print(f"both arms rendered on one tree: ltx-rt {r0.get('commit', '4357e651603e')} (so both are decoded by the same code; on the hedgehog the recipe's clips were decoded before the chunk cross-fade change 988af3f8762d and served's after it)")
    print(f"windows (x,y,w,h), MARGIN={M}: subject {'DET' if sc['tracked'] else 'BOX'} {','.join(map(str, sc['DET']))}"
          + (" (follows the camera: task 1400's tracker, zero-mean normalised correlation on 4x box-averaged luma, whole width and 48 px up and down in 8 px steps; under 0.30 = not found)" if sc["tracked"] else " (fixed, still camera)")
          + f"; motion SUBJ {','.join(map(str, sc['SUBJ']))}" + (f"; STILL {','.join(map(str, sc['STILL']))}" if sc["STILL"] else "; no still region (orbit)")
          + (f"; DET2 {','.join(map(str, sc['DET2']))}" if sc["DET2"] else ""))
    print("how text-only was requested: MINIMAX_H3_PROMPT_KEYFRAMES=0 on the request (the picture is the VAE start frame alone; the prompt is encoded without it); the recipe's arm sends the tree's request (picture also in the prompt)")
    print("no TT Console clip of this picture exists on disk (bounded search of the project's folders: only hedgehog clips), so there is no TT Console row")
    print()
    verdicts = {}
    for exp in EXPORTS:
        X = {arm: rows(scene, arm, exp) for arm in ARMS}
        if not any(X.values()):
            continue
        print("=" * 150)
        print(f"EXPORT {ELABEL[exp]}")
        for arm in ARMS:
            if X[arm]:
                print_arm(scene, arm, X[arm], exp)
        J = judge(scene, X["served"], X["recipe"])
        verdicts[exp] = J
        if J["verdict"] == "INCOMPLETE":
            print(f"  lines not read: seeds with both arms measured: {J['seeds']}")
            continue
        print(f"  LINES, recipe against served, 3-seed means ({'this export decides' if exp == 'asserved' else 'beside'}):")
        print_lines(J, exp == "asserved")
        print(f"  {'VERDICT' if exp == 'asserved' else 'as the verdict would read on raw (decides nothing)'}: {J['verdict']}"
              + (f" ({J['why']})" if J["why"] else "") + (f"; lines failed: {', '.join('(' + k + ') ' + NAMES[k] for k in J['fail'])}" if J["fail"] else ""))
        if X["third"] and X["served"]:
            J3 = judge(scene, X["served"], X["third"])
            if J3["verdict"] != "INCOMPLETE":
                print(f"  third arm against served, the same lines (outside the rule): " + ", ".join(
                    f"({k}) {'pass' if J3['lines'][k]['pass'] else 'FAIL'}" for k in "abcde"))
        print()
    print("=" * 150)
    seconds(scene)
    print()
    print("MODEL CARD: see the note below the tables (task 1396 read the author's setup).")
    save(f"{R}/verdict-{scene}.json", {"scene": scene, "decides": "asserved", **{e: v for e, v in verdicts.items()}})


if __name__ == "__main__":
    a = sys.argv[1:]
    if a[0] == "motion":
        motion(a[1])
    elif a[0] == "track":
        track(a[1])
    elif a[0] == "pair":
        pair(*a[1:6])
    elif a[0] == "crops":
        crops(a[1], int(a[2]))
    elif a[0] == "table":
        table(a[1])
    elif a[0] == "dark":
        dark(a[1], a[2], a[3], tuple(int(x) for x in a[4].split(",")) if len(a) > 4 else None)
    else:
        raise SystemExit(__doc__)
