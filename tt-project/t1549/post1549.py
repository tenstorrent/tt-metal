#!/usr/bin/env python3
"""Task #1549: the served decode ("off", today's bytes) against the HiFi4 decode ("default") of the same latent, per latent.
Reads <latent>-off.yuv and <latent>-default.yuv (raw planar yuv420 uint8, [T,1152,1344]) and writes only under
/home/smarton/fasth3/private/mystic-ref/decode-1549/ (clips/, rows/, diff/, pairs/, ROWS-1549.txt).

Run, from /home/smarton/fasth3/tt-metal, one latent at a time (CPU only, one process; a rerun skips what is already made):
  TTP_TASK_ID=1549 tt-project/harness/bin/fasth3-cpu python_env/bin/python -I <this file> <latent> [key=value ...]
One more pair later (st-off.yuv / st-default.yuv beside the others, a still window named by hand), one command:
  TTP_TASK_ID=1549 tt-project/harness/bin/fasth3-cpu python_env/bin/python -I <this file> st still=X,Y,192 what="static camera, 4 s"
It makes the clips, rows, raw numbers, stack and pair videos and the map of that latent, then rewrites ROWS-1549.txt from every
cached latent. Keys: still=x,y,S (the background window, which then carries the verdict; without it the leaves window is
checked: it counts as still at a share >= 0.80 of pixels that stay put, else the nearest window at >= 0.95 replaces it, and
if there is none the line reads "no still window"); what=<text>; authors=<mp4> (the authors' decode of the same latent: adds the first-frames rows);
dir=<folder of the yuv files>; only=enc,rows,raw,first,videos (a part of the steps); force=1|measures|raw|first (redo rows).
`<this file> table` rewrites ROWS-1549.txt alone.

Conventions are task 1546's (tt-project/t1546/post1546.py, map1546.py, imported): the rows are measured on the x264 clip of
the yuv (libx264 veryfast crf 17 mbtree=0, 24 fps), read back with `-pix_fmt gray` (which stretches 16-235 to 0-255), with
post1546.measures: flicker of the text window (1150,300,192) and the leaves window (0,270,192), sharp = variance of the
4-neighbour Laplacian of the text window, luma = mean grey. First frames: perframe1420.py's definitions (Y as stored, the start
picture's BT.601 luma mapped to 16-235, a 16-pixel margin left out, detail = variance of the Laplacian over the picture's,
still pixels = |frame 24 - frame 8| < 3 in a 5x5 mean); here the still pixels are those still in all three clips, and the
5x5 mean is summed in float64. "Raw" numbers are the yuv file's own planes (Y 16-235), before any encode."""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

for _d in (Path(__file__).resolve().parent.parent / "t1546", Path("/home/smarton/fasth3/tt-metal/tt-project/t1546")):
    if (_d / "post1546.py").exists():
        sys.path.insert(0, str(_d))
        break
import post1546 as p1  # noqa: E402
from map1546 import grey, signed  # noqa: E402

SRC = Path("/home/smarton/fasth3/data/t1549/out/O")
P = Path("/home/smarton/fasth3/private/mystic-ref/decode-1549")
P46 = Path("/home/smarton/fasth3/private/mystic-ref/decode/clips")
PIC = "/home/smarton/fasth3/data/t1418/frames/ex4-first.png"
A107 = "/home/smarton/fasth3/data/t1513/A/A-s44.mp4"  # the authors' decode of the O latent, all 107 frames (t1513/encA.sh)
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
W, H = p1.W, p1.H
TEXT, LEAVES = p1.WINS
MODES = (("off", "served"), ("default", "HiFi4"))
ORDER = ("ref", "o", "hf", "m10", "em")
LAT = {
    "ref": {"what": "authors' CPU latent, Mystic seed 44, 4 s", "authors": [("ref-s44.mp4", p1.REF)], "t46": ("served", "hifi4"), "fixed": True},
    "o": {"what": "task 1513's device latent of arm O, Mystic seed 44, 4 s", "authors": [("A-s44-f0-48.mp4", p1.A48), ("A-s44.mp4", A107)],
          "extra": [(24, 49)], "t46": ("o-served", "o-hifi4"), "fixed": True},  # fmt: skip
    "hf": {"what": "HyperFlow on base H3, 4 s"},
    "m10": {"what": "Mystic, 10 s"},
    "em": {"what": "ErosMax, 10 s"},
}
EXPECT = {  # task 1546's rows (ROWS-1546.txt): text, leaves, sharp, luma
    ("ref", "off", "24-106"): (0.4205, 0.2555, 169.80, 118.84),
    ("ref", "default", "24-106"): (0.3990, 0.2515, 167.23, 118.65),
    ("o", "off", "24-48"): (0.4151, 0.2795, 167.89, 119.92),
    ("o", "default", "24-48"): (0.3885, 0.2797, 165.30, 119.71),
    ("o", "off", "24-106"): (0.4522, 0.2857, 170.02, 119.20),
    ("o", "default", "24-106"): (0.4310, 0.2797, 167.50, 118.98),
}
FR = (0, 1, 2, 4, 8, 16, 24)
M = 16
WALL = ("wall", 480, 256, 192)  # a flat patch of the back wall: an extra row, never the verdict
LEAVES_MIN = 0.80  # the leaves window is still background when this share of its pixels stays put (1546's two clips read 0.86 and 0.83)
STILL_MIN = 0.95  # the same share for another window (wall, or the one that replaces the leaves window)


def clip(lat, mode):
    return P / "clips" / f"t49-{lat}-{mode}.mp4"


def save_json(dst, obj):
    tmp = dst.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(dst)


def rname(lo, hi):
    return f"{lo}-{hi - 1}"


def cut(y, win, lo, hi):
    _, x0, y0, S = win
    return y[lo:hi, y0 : y0 + S, x0 : x0 + S]


def win_flick(y, win, lo, hi):  # post1546.flick's formula, any window; also the per-pixel map and the per-step series (map1546.maps)
    w = cut(y, win, lo, hi)
    d = w[1:] - w[:-1]
    d = np.abs(d - d.mean((1, 2), keepdims=True))
    return float(d.mean()), d.mean(0), d.mean((1, 2))


def blur(a, k=5):  # perframe1420.py's 5x5 mean, summed in float64
    c = np.cumsum(np.cumsum(np.pad(a.astype(np.float64), ((k, 0), (k, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def lap(f):  # perframe1420.py's
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())


def frame_masks(y, lo, hi):
    """[(t, mask)] at every 8th frame after lo and at the last: the pixels that are as at frame lo (|5x5 mean of frame t - of
    frame lo| < 3 grey levels)."""
    b0 = blur(y[lo])
    return [(t, np.abs(blur(y[t]) - b0) < 3) for t in sorted(set(range(lo + 8, hi, 8)) | {hi - 1})]


def share(masks, win):
    """How still a window is: the lowest share, over those frames, of its pixels that are as at the first frame."""
    _, x0, y0, S = win
    return min(float(m[y0 : y0 + S, x0 : x0 + S].mean()) for _, m in masks)


def nearest_still(masks, f24, S=192, step=32):
    """The window of side S, on a grid of `step`, clear of the text window, that is still (>= STILL_MIN, or the best there is),
    has at least half the leaves window's detail in frame 24 (variance of the Laplacian) and is nearest to the leaves window."""
    _, tx, ty, ts = TEXT
    _, lx, ly, _ = LEAVES
    cands = []
    for y0 in range(0, H - S + 1, step):
        for x0 in range(0, W - S + 1, step):
            if x0 < tx + ts and tx < x0 + S and y0 < ty + ts and ty < y0 + S:
                continue
            if lap(f24[y0 : y0 + S, x0 : x0 + S]) >= 0.5 * lap(f24[ly : ly + S, lx : lx + S]):
                cands.append((share(masks, ("", x0, y0, S)), x0, y0))
    best = max(c[0] for c in cands)
    good = [c for c in cands if c[0] >= min(STILL_MIN, best)]
    s, x0, y0 = min(good, key=lambda c: (c[1] - lx) ** 2 + (c[2] - ly) ** 2)
    return ("still", x0, y0, S), s


def vcat(rows):
    w = max(r.shape[1] for r in rows)
    return np.concatenate([np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0))) for r in rows], 0)


def make_map(dst, wins, ys, ya, yr, lo, hi):
    """map1546.py's picture. With a reference: top reference | served | HiFi4 (x150), bottom served - ref | HiFi4 - ref |
    HiFi4 - served (x600). Without: top served | HiFi4, bottom HiFi4 - served | black. Red: more flicker, blue: less."""
    rows, res = [], {"frames": [lo, hi - 1], "png": str(dst)}
    for win in wins:
        ms, s, fs = win_flick(ys, win, lo, hi)
        ma, a, fa = win_flick(ya, win, lo, hi)
        res[win[0]] = {"served": round(ms, 4), "HiFi4": round(ma, 4), "pixels where HiFi4 < served": round(float((a < s).mean()), 3),
                       "frame steps where HiFi4 < served": f"{int((fa < fs).sum())} of {fa.size}"}  # fmt: skip
        if yr is not None:
            mr, r, fr = win_flick(yr, win, lo, hi)
            res[win[0]].update({"authors": round(mr, 4), "frame steps where served > authors": f"{int((fs > fr).sum())} of {fs.size}",
                                "frame steps where HiFi4 > authors": f"{int((fa > fr).sum())} of {fa.size}"})  # fmt: skip
            top, bot = [grey(r), grey(s), grey(a)], [signed(s - r), signed(a - r), signed(a - s)]
        else:
            top, bot = [grey(s), grey(a)], [signed(a - s), np.zeros(s.shape + (3,), np.uint8)]
        rows.append(np.concatenate([np.concatenate(top, 1), np.concatenate(bot, 1)], 0))
    img = Image.fromarray(vcat(rows))
    img.resize((img.width * 2, img.height * 2), Image.NEAREST).save(dst)
    return res


def step_enc(lat, src):
    for mode, _ in MODES:
        p1.enc(clip(lat, mode), "yuv420p", src / f"{lat}-{mode}.yuv")


def step_rows(lat, cfg, src, still_arg):
    dst = P / "rows" / f"measures-{lat}.json"
    if dst.exists() and json.loads(dst.read_text()).get("still_arg") == still_arg:
        return
    y = {mode: p1.gray(clip(lat, mode)) for mode, _ in MODES}
    T = y["off"].shape[0]
    assert T >= 107 and y["default"].shape[0] == T, (T, y["default"].shape)
    ranges = [(24, 107)] + ([(24, T)] if T > 107 else []) + [tuple(r) for r in cfg.get("extra", [])]
    masks = {rname(lo, hi): frame_masks(y["off"], lo, hi) for lo, hi in ranges}
    whole = rname(24, T)
    wins, note = [TEXT, LEAVES, WALL], ""
    if still_arg:
        x0, y0, S = (int(v) for v in still_arg.split(","))
        wins.append(("still", x0, y0, S))
        note = "named by hand"
    elif not cfg.get("fixed") and share(masks[whole], LEAVES) < LEAVES_MIN:
        win, s = nearest_still(masks[whole], y["off"][24])
        wins.append(win)
        note = f"chosen in place of the leaves window: the nearest still window with at least half its detail (share {s:.3f} over frames {whole})"
    res = {"latent": lat, "what": cfg.get("what", ""), "frames": T, "still_arg": still_arg, "still_note": note,
           "windows": {w[0]: list(w[1:]) for w in wins}, "ranges": {}, "crc32": {}, "same_mp4_as_1546": {}}  # fmt: skip
    for mode, _ in MODES:
        res["crc32"][mode] = p1.crc_file(src / f"{lat}-{mode}.yuv")
    for (mode, _), t46 in zip(MODES, cfg.get("t46", ())):
        res["same_mp4_as_1546"][mode] = p1.crc_file(clip(lat, mode)) == p1.crc_file(P46 / f"t46-{t46}.mp4")
    for lo, hi in ranges:
        mk = masks[rname(lo, hi)]
        r = {"still_share": {w[0]: round(share(mk, w), 4) for w in wins}, "frame_still_share": round(min(float(m.mean()) for _, m in mk), 4)}
        for mode, _ in MODES:
            m = p1.measures(y[mode], lo, hi)
            m["win"] = {w[0]: {"flick": win_flick(y[mode], w, lo, hi)[0], "luma": float(cut(y[mode], w, lo, hi).mean(dtype=np.float64))} for w in wins}
            r[mode] = m
        res["ranges"][rname(lo, hi)] = r
    res["profile"] = {w[0]: [[t, round(float(m[w[2] : w[2] + w[3], w[1] : w[1] + w[3]].mean()), 3)] for t, m in masks[whole]] for w in wins}
    # the windows on frames 24, 106 and the last of the served clip, half size, for the eye
    panes = []
    for t in sorted({24, 106, T - 1}):
        im = Image.fromarray(np.clip(y["off"][t], 0, 255).astype(np.uint8)).convert("RGB")
        dr = ImageDraw.Draw(im)
        for (n, x0, y0, S), col in zip(wins, ((255, 255, 0), (0, 255, 0), (255, 0, 255), (0, 255, 255))):
            dr.rectangle([x0, y0, x0 + S - 1, y0 + S - 1], outline=col, width=4)
        panes.append(np.asarray(im.resize((W // 2, H // 2), Image.BILINEAR)))
    Image.fromarray(np.concatenate(panes, 1)).save(P / "pairs" / f"t49-{lat}-windows.png")
    # maps
    mwins = wins
    refs = cfg.get("authors", [])
    yr = {n: p1.gray(c) for n, c in refs}
    res["maps"] = []
    if lat == "o":  # 1546's: frames 24-48 against the authors' 49 frames, and the whole clip against the authors' 107 frames
        res["maps"].append(make_map(P / "pairs" / "t49-map-o.png", mwins, y["off"], y["default"], yr[refs[0][0]], 24, 49))
        res["maps"].append(make_map(P / "pairs" / "t49-map-o-whole.png", mwins, y["off"], y["default"], yr[refs[1][0]], 24, 107))
    else:
        r0 = yr[refs[0][0]] if refs else None
        hi = T if r0 is None else min(T, r0.shape[0])
        res["maps"].append(make_map(P / "pairs" / f"t49-map-{lat}.png", mwins, y["off"], y["default"], r0, 24, hi))
    save_json(dst, res)


def step_raw(lat, src):
    dst = P / "rows" / f"raw-{lat}.json"
    if dst.exists():
        return
    a = np.memmap(src / f"{lat}-off.yuv", np.uint8, "r").reshape(-1, H * 3 // 2, W)
    b = np.memmap(src / f"{lat}-default.yuv", np.uint8, "r").reshape(-1, H * 3 // 2, W)
    T = a.shape[0]
    assert b.shape[0] == T
    cnt, sd, dmap, per = np.zeros(256), np.zeros(256), np.zeros((H, W)), []
    for t in range(T):
        ya = a[t, :H].astype(np.int16)
        d = b[t, :H].astype(np.int16) - ya
        cnt += np.bincount(ya.ravel(), minlength=256)
        sd += np.bincount(ya.ravel(), weights=d.ravel(), minlength=256)
        dmap += d
        du = b[t, H : H + H // 4].astype(np.int16) - a[t, H : H + H // 4]
        dv = b[t, H + H // 4 :].astype(np.int16) - a[t, H + H // 4 :]
        per.append({"dY": float(d.mean()), "absdY": float(np.abs(d).mean()), "lower": float((d < 0).mean()), "higher": float((d > 0).mean()),
                    "dU": float(du.mean()), "dV": float(dv.mean()), "Y_served": float(ya.mean())})  # fmt: skip
    dy = np.array([p["dY"] for p in per])
    n = cnt.sum()
    x = np.arange(256) - 128.0
    xm, dm = (cnt * x).sum() / n, sd.sum() / n
    slope = (sd * x).sum() / n - xm * dm
    slope /= (cnt * x * x).sum() / n - xm * xm
    icpt = dm - slope * xm
    cum = np.cumsum(cnt) - cnt / 2
    dec = np.minimum(9, (10 * cum / n).astype(int))
    deciles = []
    for q in range(10):
        k = (dec == q) & (cnt > 0)
        if k.any():
            lv = np.nonzero(k)[0]
            deciles.append({"decile": q, "levels": [int(lv[0]), int(lv[-1])], "Y_served": float((cnt[k] * np.arange(256)[k]).sum() / cnt[k].sum()),
                            "dY": float(sd[k].sum() / cnt[k].sum()), "share": float(cnt[k].sum() / n)})  # fmt: skip
    dmap /= T
    grid = dmap.reshape(3, H // 3, 4, W // 4).mean((1, 3))
    Image.fromarray(signed(dmap)).save(P / "pairs" / f"t49-{lat}-ydiff-mean.png")
    rng = {"all": (0, T), "0-8": (0, 9), "24-106": (24, 107)}
    if T > 107:
        rng[rname(24, T)] = (24, T)
    res = {"latent": lat, "frames": T, "dY": {k: float(dy[lo:hi].mean()) for k, (lo, hi) in rng.items()},
           "dY_frame": {"min": float(dy.min()), "argmin": int(dy.argmin()), "max": float(dy.max()), "argmax": int(dy.argmax()), "mean": float(dy.mean()),
                        "f0": float(dy[0]), "f1": float(dy[1]), "f24": float(dy[24]), "f106": float(dy[106]), "last": float(dy[-1])},
           "dY_by_phase17": [float(dy[np.arange(T) % 17 == k].mean()) for k in range(17)],
           "absdY": float(np.mean([p["absdY"] for p in per])), "lower": float(np.mean([p["lower"] for p in per])), "higher": float(np.mean([p["higher"] for p in per])),
           "dU": float(np.mean([p["dU"] for p in per])), "dV": float(np.mean([p["dV"] for p in per])),
           "fit": {"a": float(icpt), "b": float(slope), "at_Y16": float(icpt - 112 * slope), "at_Y235": float(icpt + 107 * slope)},
           "deciles": deciles, "grid_3x4": grid.round(4).tolist(), "grid_min": float(grid.min()), "grid_max": float(grid.max()),
           "leaves_window_dY": float(dmap[LEAVES[2] : LEAVES[2] + LEAVES[3], LEAVES[1] : LEAVES[1] + LEAVES[3]].mean()),
           "text_window_dY": float(dmap[TEXT[2] : TEXT[2] + TEXT[3], TEXT[1] : TEXT[1] + TEXT[3]].mean()), "per_frame": per}  # fmt: skip
    # the rows on the raw Y plane (16-235, no encode, no stretch): does the encode make or hide the ratios?
    res["raw_rows"] = {}
    for k, (lo, hi) in rng.items():
        if k in ("all", "0-8"):
            continue
        m = [p1.measures(z[:, :H].astype(np.float32), lo, hi) for z in (a, b)]
        res["raw_rows"][k] = {"off": m[0], "default": m[1]}
    save_json(dst, res)


def ystored(c):  # perframe1420.py's read: the Y plane as stored
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(c), "-vf", "extractplanes=y", "-f", "rawvideo", "-pix_fmt", "gray", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W)


def tsharp(f):  # post1546.measures' sharp, one frame
    _, x0, y0, S = TEXT
    w = np.asarray(f[y0 : y0 + S, x0 : x0 + S], np.float32)
    return float((4 * w[1:-1, 1:-1] - w[:-2, 1:-1] - w[2:, 1:-1] - w[1:-1, :-2] - w[1:-1, 2:]).var())


def step_first(lat, cfg, src):
    refs = cfg.get("authors", [])
    dst = P / "rows" / f"first-{lat}.json"
    if not refs or dst.exists():
        return
    rgb = np.asarray(Image.open(PIC).convert("RGB"), np.float32)
    assert rgb.shape == (H, W, 3), rgb.shape
    yp = 16 + (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]) * 219 / 255
    Y = {"served": ystored(clip(lat, "off")), "HiFi4": ystored(clip(lat, "default")), "authors": ystored(refs[0][1])}
    still = np.ones((H - 2 * M, W - 2 * M), bool)
    for v in Y.values():
        still &= np.abs(blur(v[24, M:-M, M:-M]) - blur(v[8, M:-M, M:-M])) < 3
    ypm = yp[M:-M, M:-M]
    lp, tp = lap(ypm), tsharp(yp)
    res = {"latent": lat, "authors": refs[0][0], "picture_mean_Y": float(ypm.mean()), "still_share": float(still.mean()), "frames": list(FR), "rows": {}, "luma": []}
    for k, v in Y.items():
        fm = [v[f, M:-M, M:-M].astype(np.float32) for f in FR]
        res["rows"][k] = {"luma_whole": [float((f - ypm).mean()) for f in fm], "luma_still": [float((f - ypm)[still].mean()) for f in fm],
                          "detail": [lap(f) / lp for f in fm], "text_sharp": [tsharp(v[f]) / tp for f in FR]}  # fmt: skip
    raw = {mode: np.memmap(src / f"{lat}-{mode}.yuv", np.uint8, "r").reshape(-1, H * 3 // 2, W) for mode, _ in MODES}
    for i, (an, ap) in enumerate(refs):
        ya = Y["authors"] if i == 0 else ystored(ap)
        for lo, hi in ((0, 9), (24, min(107, ya.shape[0]))):
            mean = lambda z: float(z[lo:hi, :H].mean(dtype=np.float64))  # noqa: E731
            r = {"authors_clip": an, "frames": rname(lo, hi), "authors": mean(ya), "served": mean(Y["served"]), "HiFi4": mean(Y["HiFi4"]),
                 "served_raw": mean(raw["off"]), "HiFi4_raw": mean(raw["default"])}  # fmt: skip
            r["closer"] = "served" if abs(r["served"] - r["authors"]) < abs(r["HiFi4"] - r["authors"]) else "HiFi4"
            r["closer_raw"] = "served" if abs(r["served_raw"] - r["authors"]) < abs(r["HiFi4_raw"] - r["authors"]) else "HiFi4"
            res["luma"].append(r)
    save_json(dst, res)


def dt(text):
    return f"drawtext=fontfile={FONT}:text='{text}':x=20:y=20:fontsize=40:fontcolor=white:box=1:boxcolor=black@0.6:boxborderw=10"


def step_videos(lat):
    """diff/t49-<latent>-stack.mp4: post1546.pairs' stack (the colour clip over its frame-to-frame difference x8), served left,
    HiFi4 right. pairs/t49-<latent>-pair.mp4: the two colour clips side by side. Labels are drawn after the difference is taken."""
    ins = ["-i", str(clip(lat, "off")), "-i", str(clip(lat, "default"))]
    labs = (f"{lat} served (off)", f"{lat} HiFi4 (default)")
    fc = ""
    for i, lab in enumerate(labs):
        fc += (f"[{i}:v]format=gbrp,split=2[c{i}][a{i}];[a{i}]split=2[p{i}][q{i}];[q{i}]tpad=start=1:start_mode=clone[r{i}];"
               f"[p{i}][r{i}]blend=all_mode=difference:shortest=1,lutrgb=r=val*8:g=val*8:b=val*8,{dt(lab + ' frame difference x8')}[d{i}];[c{i}]{dt(lab)}[t{i}];")  # fmt: skip
    fc += "[t0][t1]hstack=inputs=2:shortest=1[top];[d0][d1]hstack=inputs=2:shortest=1[bot];[top][bot]vstack=inputs=2:shortest=1[s]"
    fp = f"[0:v]{dt(labs[0])}[l];[1:v]{dt(labs[1])}[r];[l][r]hstack=inputs=2:shortest=1[s]"
    for dst, f in ((P / "diff" / f"t49-{lat}-stack.mp4", fc), (P / "pairs" / f"t49-{lat}-pair.mp4", fp)):
        if dst.exists() and dst.stat().st_size:
            continue
        tmp = dst.with_suffix(".tmp.mp4")
        subprocess.run(p1.FF + ["-filter_threads", "4"] + ins + ["-filter_complex", f, "-map", "[s]"] + p1.X264 + [str(tmp)], check=True)
        tmp.replace(dst)


def table():
    names = [p.stem[9:] for p in (P / "rows").glob("measures-*.json")]
    names = [n for n in ORDER if n in names] + sorted(n for n in names if n not in ORDER)
    Mz = {n: json.loads((P / "rows" / f"measures-{n}.json").read_text()) for n in names}
    load = lambda kind, n: json.loads(f.read_text()) if (f := P / "rows" / f"{kind}-{n}.json").exists() else None  # noqa: E731
    R = {n: load("raw", n) for n in names}
    F = {n: load("first", n) for n in names}
    L = []
    say = L.append
    say("Task 1549: the served decode (off = today's bytes) against the HiFi4 decode (default) of the same latent, 1344x768.")
    say("Rows are task 1546's (post1546.measures), measured on the x264 clip of the yuv (veryfast crf 17 mbtree=0), not on the raw yuv,")
    say("read back as 0-255 grey (16-235 stretched): flicker of the text (1150,300,192) and leaves (0,270,192) windows, sharp =")
    say("variance of the Laplacian of the text window, luma = mean grey.")
    say("")
    for n in names:
        say(f"{n:4s} {Mz[n]['what']}, {Mz[n]['frames']} frames; yuv crc32 off {Mz[n]['crc32']['off']}, default {Mz[n]['crc32']['default']}")
    say("")
    say(f"{'row':12s} {'frames':>7s} {'text':>7s} {'leaves':>7s} {'sharp':>8s} {'luma':>7s}  check against task 1546")
    for n in names:
        for rn, r in Mz[n]["ranges"].items():
            for mode, _ in MODES:
                m = r[mode]
                e = EXPECT.get((n, mode, rn))
                chk = ""
                if e:
                    got = (f"{m['text']:.4f}", f"{m['leaves']:.4f}", f"{m['sharp']:.2f}", f"{m['luma']:.2f}")
                    want = (f"{e[0]:.4f}", f"{e[1]:.4f}", f"{e[2]:.2f}", f"{e[3]:.2f}")
                    chk = "reproduces " + "/".join(want) if got == want else "DOES NOT reproduce " + "/".join(want)
                say(f"{n + '-' + mode:12s} {rn:>7s} {m['text']:7.4f} {m['leaves']:7.4f} {m['sharp']:8.2f} {m['luma']:7.2f}  {chk}")
    same = {n: Mz[n]["same_mp4_as_1546"] for n in names if Mz[n]["same_mp4_as_1546"]}
    if same:
        say("x264 clips byte for byte task 1546's: " + "; ".join(f"{n} off {'yes' if v.get('off') else 'NO'}, default {'yes' if v.get('default') else 'NO'}" for n, v in same.items()))
    say("")
    say("Background line per latent: flicker of the background window HiFi4 / served (passes at <= 1.005) and luma HiFi4 - served, whole")
    say("frame and in that window (passes within 0.5 grey levels). Still share = the lowest share, over every 8th frame and the last, of a")
    say("window's pixels that are as at frame 24 (|5x5 mean of frame t - of frame 24| < 3 grey levels, served clip); 'frame' = the whole frame's.")
    say(f"The leaves window is taken as still background at a share >= {LEAVES_MIN:.2f} (task 1546's two clips, ref and o, read 0.86 and 0.83 and keep it);")
    say(f"under that, the nearest window with a share >= {STILL_MIN:.2f} and at least half the leaves window's detail replaces it ('still'). 'wall' =")
    say(f"a flat patch of the back wall ({','.join(str(v) for v in WALL[1:])}): an extra row, not part of the verdict, read only where its share is >= {STILL_MIN:.2f}.")
    verdicts = {}
    for n in names:
        wins = Mz[n]["windows"]
        if "still" in wins:
            say(f"{n}: other window 'still' = ({','.join(str(v) for v in wins['still'])}), {Mz[n]['still_note']}")
        for rn, r in Mz[n]["ranges"].items():
            o, d = r["off"], r["default"]
            dl = d["luma"] - o["luma"]
            parts = []
            for w in [k for k in wins if k != "text"]:
                ro = d["win"][w]["flick"] / o["win"][w]["flick"]
                dw = d["win"][w]["luma"] - o["win"][w]["luma"]
                sh = r["still_share"][w]
                is_still = sh >= (LEAVES_MIN if w == "leaves" else STILL_MIN) or bool(w == "still" and Mz[n]["still_arg"]) or bool(w == "leaves" and LAT.get(n, {}).get("fixed"))
                ok = ro <= 1.005 and abs(dl) <= 0.5 and abs(dw) <= 0.5
                if w != "wall":
                    parts.append((w, is_still, ok))
                say(f"{n:4s} {rn:>7s} {w:6s} flicker {d['win'][w]['flick']:.4f} / {o['win'][w]['flick']:.4f} = {ro:.4f} {'pass' if ro <= 1.005 else 'FAIL'}; luma whole {dl:+.3f} "
                    f"window {dw:+.3f} {'pass' if abs(dl) <= 0.5 and abs(dw) <= 0.5 else 'FAIL'}; still share {sh:.3f} ({'still' if is_still else 'NOT still'}; frame {r['frame_still_share']:.3f})")  # fmt: skip
            use = next((p for p in (reversed(parts) if Mz[n]["still_arg"] else parts) if p[1]), None)
            bad = [p[0] for p in parts if not p[2]]
            v = f"{'PASS' if use[2] else 'FAIL'} ({use[0]} window)" if use else "no still window; " + (f"FAIL in {', '.join(bad)}" if bad else "every window measured passes")
            verdicts[f"{n} {rn}"] = v
            say(f"{n:4s} {rn:>7s} text   flicker {d['text']:.4f} / {o['text']:.4f} = {d['text'] / o['text']:.4f}; sharp {d['sharp'] / o['sharp']:.4f}; background line: {v}")
        pr = Mz[n].get("profile", {}).get("leaves", [])
        if pr:
            pr = pr[:: max(1, len(pr) // 10)] + ([pr[-1]] if (len(pr) - 1) % max(1, len(pr) // 10) else [])
            say(f"{n:4s} leaves window, share of pixels as at frame 24 (frame: share): " + "  ".join(f"{t}: {s:.2f}" for t, s in pr))
    say("background verdicts: " + json.dumps(verdicts))
    say("")
    say("Flicker maps (pairs/t49-map-*.png): frame steps where HiFi4 flickers less than served:")
    for n in names:
        for mp in Mz[n].get("maps", []):
            say(f"{n:4s} frames {mp['frames'][0]}-{mp['frames'][1]}: " + "; ".join(
                f"{w} {mp[w]['frame steps where HiFi4 < served']} (pixels {mp[w]['pixels where HiFi4 < served']})" for w in Mz[n]["windows"]) + f"  {Path(mp['png']).name}")  # fmt: skip
    say("")
    say("First frames (perframe1420.py's definitions; Y as stored 16-235; served and HiFi4 from the x264 clips encoded as the authors' clip is;")
    say("luma = mean Y minus the start picture's; still = pixels still in all three clips; detail and text sharp = variance of the Laplacian")
    say("(whole frame less a 16-pixel margin; text window) over the start picture's):")
    for n in names:
        f = F[n]
        if not f:
            continue
        say(f"{n}: authors' decode {f['authors']}; start picture mean Y {f['picture_mean_Y']:.2f}; still pixels {100 * f['still_share']:.0f} % of the frame")
        say(f"  {'frame':28s}" + "".join(f"{x:8d}" for x in f["frames"]))
        for key, lab, fmt in (("luma_whole", "luma, whole frame", "%+8.2f"), ("luma_still", "luma, still pixels", "%+8.2f"), ("detail", "detail / picture", "%8.3f"), ("text_sharp", "text sharp / picture", "%8.3f")):
            for k in ("served", "HiFi4", "authors"):
                say(f"  {lab + ' ' + k:28s}" + "".join(fmt % x for x in f["rows"][k][key]))
    say("")
    say("Where the luma difference sits: raw yuv (no encode), Y as stored (16-235; one level here is 1.164 of the rows' grey levels), HiFi4 - served:")
    for n in names:
        r = R[n]
        if not r:
            continue
        pf, ft = r["dY_frame"], r["fit"]
        say(f"{n:4s} mean dY " + ", ".join(f"{k} {v:+.4f}" for k, v in r["dY"].items()) + f"; per frame min {pf['min']:+.4f} (f{pf['argmin']}) mean {pf['mean']:+.4f} max {pf['max']:+.4f} (f{pf['argmax']}); "
            f"f0 {pf['f0']:+.4f} f1 {pf['f1']:+.4f} f24 {pf['f24']:+.4f} f106 {pf['f106']:+.4f} last {pf['last']:+.4f}")  # fmt: skip
        say(f"     dU {r['dU']:+.4f} dV {r['dV']:+.4f}; mean |dY| {r['absdY']:.4f}; pixels lower {100 * r['lower']:.1f} % higher {100 * r['higher']:.1f} %; fit dY = a + b*(Y-128): a {ft['a']:+.4f} b {ft['b']:+.6f} "
            f"(black Y=16 {ft['at_Y16']:+.4f}, white Y=235 {ft['at_Y235']:+.4f}); 3x4 grid of the frame {r['grid_min']:+.4f} to {r['grid_max']:+.4f}; leaves window {r['leaves_window_dY']:+.4f}, text window {r['text_window_dY']:+.4f}")  # fmt: skip
        say("     by decile of served Y (mean Y: dY): " + "  ".join(f"{d['Y_served']:.0f}: {d['dY']:+.3f}" for d in r["deciles"]))
        say("     by frame mod 17: " + " ".join(f"{v:+.3f}" for v in r["dY_by_phase17"]))
        for rn, rr in r["raw_rows"].items():
            o, d = rr["off"], rr["default"]
            say(f"     raw-Y rows {rn}: text {d['text']:.4f} / {o['text']:.4f} = {d['text'] / o['text']:.4f}; leaves {d['leaves']:.4f} / {o['leaves']:.4f} = {d['leaves'] / o['leaves']:.4f}; "
                f"sharp {d['sharp']:.2f} / {o['sharp']:.2f}; luma {d['luma']:.3f} - {o['luma']:.3f} = {d['luma'] - o['luma']:+.3f}")  # fmt: skip
    say("")
    say("Mean luma against the authors' decode (Y as stored; the authors' mp4 decoded, against our x264 clip encoded alike; 'raw' = our yuv before the encode):")
    for n in names:
        for r in (F[n] or {}).get("luma", []):
            say(f"{n:4s} {r['authors_clip']:16s} frames {r['frames']:>6s}: authors {r['authors']:.3f}; served {r['served']:.3f} ({r['served'] - r['authors']:+.3f}), HiFi4 {r['HiFi4']:.3f} ({r['HiFi4'] - r['authors']:+.3f}): "
                f"{r['closer']} closer; raw served {r['served_raw']:.3f} ({r['served_raw'] - r['authors']:+.3f}), HiFi4 {r['HiFi4_raw']:.3f} ({r['HiFi4_raw'] - r['authors']:+.3f}): {r['closer_raw']} closer")  # fmt: skip
    tmp = P / "ROWS-1549.tmp"
    tmp.write_text("\n".join(L) + "\n")
    tmp.replace(P / "ROWS-1549.txt")
    print("\n".join(L))


def main():
    args = sys.argv[1:]
    if not args:
        sys.exit(__doc__)
    lat, opts = args[0], dict(a.split("=", 1) for a in args[1:])
    for d in ("clips", "rows", "diff", "pairs"):
        (P / d).mkdir(parents=True, exist_ok=True)
    only = opts.get("only", "enc,rows,raw,first,videos").split(",")
    if lat != "table":
        cfg = dict(LAT.get(lat, {"what": "added later"}))
        if "what" in opts:
            cfg["what"] = opts["what"]
        if "authors" in opts:
            cfg["authors"] = [(Path(opts["authors"]).name, opts["authors"])]
        src = Path(opts.get("dir", SRC))
        for k in ("measures", "raw", "first"):
            if opts.get("force") in ("1", k):
                (P / "rows" / f"{k}-{lat}.json").unlink(missing_ok=True)
        steps = {"enc": lambda: step_enc(lat, src), "rows": lambda: step_rows(lat, cfg, src, opts.get("still")), "raw": lambda: step_raw(lat, src),
                 "first": lambda: step_first(lat, cfg, src), "videos": lambda: step_videos(lat)}  # fmt: skip
        for s in ("enc", "rows", "raw", "first", "videos"):
            if s in only:
                steps[s]()
                print(f"{lat}: {s} done", flush=True)
    if lat == "table" or "rows" in only:
        table()


if __name__ == "__main__":
    main()
