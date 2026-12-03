#!/usr/bin/env python3
"""Task 1273: the alley plants under the moving camera, from clips on disk, CPU only.

The rule was written first: /home/smarton/fasth3/private/full-steps/plants/RULE-PLANTS.txt.
and its addition RULE-PLANTS-AMEND-1.txt (windows by segment), both before any clip was measured.
  plants1273.py segstills [arms]  proposed boxes per segment and the check pictures (segcheck-<arm>-*.png)
  plants1273.py boxes             freeze the checked boxes: BOXES-PLANTS.json and its sha256
  plants1273.py measure [arms]    the fits, residuals, null clips and sheets -> measure.json, sheet-<arm>.png
  plants1273.py table             TABLE-NUMBERS.txt from measure.json
Run as: tt-project/harness/bin/fasth3-cpu ./python_env/bin/python -I tt-project/t1273/plants1273.py <step>
"""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter

cv2.setNumThreads(4)
W, H, NF = 1344, 768, 243
P = Path("/home/smarton/fasth3/private")
OUT = P / "full-steps/plants"
FLAGS = "scale=flags=accurate_rnd+full_chroma_int"
EXPORT = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-x264-params",
          "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv", "-r", "24"]
ARMS = {  # key: (label, colour clip, difference video on disk)
    "E": ("base H3 full, our defaults off", "full-steps/clips/h3-alley-10-f49-d-s6.mp4",
          "full-steps/diff/diff-h3-alley-10-f49-d-s6.mp4"),
    "D": ("ErosMax full (v1n), our defaults off", "full-steps/clips/v1n-alley-10-f49-d-s6.mp4",
          "full-steps/diff/diff-v1n-alley-10-f49-d-s6.mp4"),
    "T": ("ErosMax full + Mystic 0.25 (v1nm025), landed head", "full-steps/clips/v1nm025-alley-10-f49-t-s6.mp4",
          "full-steps/diff/diff-v1nm025-alley-10-f49-t-s6.mp4"),
    "SM": ("Sulphur 3 on tt-metal main ef845e9eb28a", "sulphur3/clips/s3h-alley-10-f49-e-s6.mp4",
           "sulphur3/diff/s3h-alley-10-f49-e-s6.mp4"),
    "SD": ("Sulphur 3 on ltx-rt b6a097564b9a, speed defaults off (not the tip)",
           "sulphur3/clips/s3-alley-10-f49-d-s6.mp4", "sulphur3/diff/s3-alley-10-f49-d-s6.mp4"),
    "SA": ("Sulphur 3 on ltx-rt b6a097564b9a, tree defaults (not the tip)",
           "sulphur3/clips/s3-alley-10-f49-a-s6.mp4", "sulphur3/diff/s3-alley-10-f49-a-s6.mp4"),
}
RECORD_BOXES = {"plants": [384, 400, 192], "wall": [848, 96, 192]}  # full-steps/windows.json
SHEET_FRAMES = (0, 8, 24, 120)
FIRST = 24  # the rule: pairs run over frames 24..242
GROW = 48
C = ((W - 1) / 2.0, (H - 1) / 2.0)


def ffraw(args):
    return subprocess.run(["ffmpeg", "-v", "error"] + args, capture_output=True, check=True).stdout


def decode_y(path):
    raw = ffraw(["-i", str(path), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"])
    return np.ascontiguousarray(np.frombuffer(raw, np.uint8).reshape(-1, H * 3 // 2, W)[:, :H])


def decode_yuv_frame(path, n):
    raw = ffraw(["-i", str(path), "-vf", f"select='eq(n,{n})'", "-vsync", "0", "-f", "rawvideo",
                 "-pix_fmt", "yuv420p", "-"])
    a = np.frombuffer(raw, np.uint8)
    y = a[:W * H].reshape(H, W)
    u = a[W * H:W * H * 5 // 4].reshape(H // 2, W // 2)
    v = a[W * H * 5 // 4:W * H * 3 // 2].reshape(H // 2, W // 2)
    return y, u, v


def decode_rgb(path, frames):
    sel = "+".join(f"eq(n,{n})" for n in frames)
    raw = ffraw(["-i", str(path), "-vf", f"select='{sel}',{FLAGS}", "-vsync", "0", "-f", "rawvideo",
                 "-pix_fmt", "rgb24", "-"])
    a = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
    assert len(a) == len(frames), (path, len(a))
    return dict(zip(frames, a))


def lum(y8):
    return np.clip((y8.astype(np.float32) - 16.0) * (255.0 / 219.0), 0.0, 255.0)


def warp(src, p, c, region, interp, border=cv2.BORDER_REPLICATE):
    """dst(x) = src(c + q (x - c) + e) over region (x0, y0, w, h)."""
    q, ex, ey = p
    x0, y0, w, h = region
    m = np.array([[q, 0, c[0] * (1 - q) + ex + q * x0], [0, q, c[1] * (1 - q) + ey + q * y0]], np.float64)
    return cv2.warpAffine(src, m, (w, h), flags=interp | cv2.WARP_INVERSE_MAP, borderMode=border)


def fit(prev, cur, c, region, p0, iters=30, prior=0.05):
    """Zoom q about c plus shift e so that cur(x) ~ prev(c + q (x - c) + e) on region; Gauss-Newton with a weak
    pull to p0 (the weight of a 0.05 grey-level-per-pixel gradient), so a flat box stays at its start."""
    x0, y0, w, h = region
    p = np.array(p0, np.float64)
    p0 = p.copy()
    xs = (np.arange(w, dtype=np.float64) + x0 - c[0])[None, :]
    ys = (np.arange(h, dtype=np.float64) + y0 - c[1])[:, None]
    tgt = cur[y0:y0 + h, x0:x0 + w].astype(np.float64)
    half = 0.5 * float(np.hypot(w, h))
    lam = w * h * prior ** 2 * np.array([half ** 2, 1.0, 1.0])
    for _ in range(iters):
        wp = warp(prev, p, c, region, cv2.INTER_LINEAR)
        gx = cv2.Sobel(wp, cv2.CV_64F, 1, 0, ksize=3, scale=1 / 8)
        gy = cv2.Sobel(wp, cv2.CV_64F, 0, 1, ksize=3, scale=1 / 8)
        r = (tgt - wp)[2:-2, 2:-2].ravel()
        j = np.stack([(gx * xs + gy * ys)[2:-2, 2:-2].ravel(), gx[2:-2, 2:-2].ravel(), gy[2:-2, 2:-2].ravel()], 1)
        a = j.T @ j + np.diag(lam)
        d = np.linalg.solve(a, j.T @ r - lam * (p - p0))
        p += d
        if abs(d[0]) * half < 2e-3 and float(np.hypot(d[1], d[2])) < 2e-3:
            return p, True
    return p, False


def to_centre(p, c_from, c_to):
    """The same map written about another centre."""
    q, ex, ey = p
    return np.array([q, ex + (q - 1) * (c_to[0] - c_from[0]), ey + (q - 1) * (c_to[1] - c_from[1])])


def inverse(p):
    q, ex, ey = p
    return np.array([1.0 / q, -ex / q, -ey / q])


def level(img, f):
    return img if f == 1 else cv2.resize(img, (W // f, H // f), interpolation=cv2.INTER_AREA)


def global_fit(pyr_prev, pyr_cur):
    """Whole-frame fit at 1/4 then 1/2 size; returns the full-size map about C, ok, the 1/2-size residual."""
    p = np.array([1.0, 0.0, 0.0])
    ok = False
    for f in (4, 2):
        o = (f - 1) / 2.0
        c = ((C[0] - o) / f, (C[1] - o) / f)
        region = (8 // f * 2, 8 // f * 2, W // f - 2 * (8 // f * 2), H // f - 2 * (8 // f * 2))
        pl, ok = fit(pyr_prev[f], pyr_cur[f], c, region, [p[0], p[1] / f, p[2] / f], prior=0.0)
        p = np.array([pl[0], pl[1] * f, pl[2] * f])
    wp = warp(pyr_prev[2], pl, c, region, cv2.INTER_LINEAR)
    x0, y0, w, h = region
    res = float(np.abs(pyr_cur[2][y0:y0 + h, x0:x0 + w] - wp).mean())
    return p, ok, res


def mabs(r):
    return float(np.abs(r - r.mean()).mean())

# ---- RULE-PLANTS-AMEND-1.txt: windows by segment ----
SEGS = [(24, 48), (48, 72), (72, 96), (96, 120), (120, 144), (144, 168), (168, 192), (192, 216), (216, 242)]
EDGES = [24, 48, 72, 96, 120, 144, 168, 192, 216, 242]
S = 192
HERE = Path(__file__).resolve().parent


def decode_all(path):
    raw = ffraw(["-i", str(path), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"])
    return np.frombuffer(raw, np.uint8).reshape(-1, H * 3 // 2, W)


def prep(y8):
    """Luma, blurred luma and the whole-frame fit of every pair (t = later frame)."""
    n = len(y8)
    L = [lum(y) for y in y8]
    LB = [cv2.GaussianBlur(x, (0, 0), 1.5) for x in L]
    g = [np.array([1.0, 0.0, 0.0])] * n
    gok = np.zeros(n, bool)
    gres = np.full(n, np.nan)
    prev = {2: level(LB[0], 2), 4: level(LB[0], 4)}
    for t in range(1, n):
        cur = {2: level(LB[t], 2), 4: level(LB[t], 4)}
        g[t], gok[t], gres[t] = global_fit(prev, cur)
        prev = cur
    med = float(np.nanmedian(gres[1:]))
    q = np.array([x[0] for x in g])
    sh = np.array([float(np.hypot(x[1], x[2])) for x in g])
    ok = gok & (np.abs(q - 1) <= 0.02) & (sh <= 8.0) & (np.nan_to_num(gres, nan=0.0) <= 4 * med)
    ok[0] = False
    return {"n": n, "L": L, "LB": LB, "g": g, "ok": ok, "gres": gres, "med": med}


def local(pp, box, t, back=False):
    """Frame t-1 (back: t+1) warped onto frame t by the box-local fit, started from the whole-frame fit."""
    x0, y0, s = box
    gx0, gy0 = max(x0 - GROW, 0), max(y0 - GROW, 0)
    grown = (gx0, gy0, min(x0 + s + GROW, W) - gx0, min(y0 + s + GROW, H) - gy0)
    cb = (x0 + (s - 1) / 2.0, y0 + (s - 1) / 2.0)
    o = t + 1 if back else t - 1
    p0 = to_centre(inverse(pp["g"][t + 1]) if back else pp["g"][t], C, cb)
    p, ok = fit(pp["LB"][o], pp["LB"][t], cb, grown, p0)
    return warp(pp["L"][o], p, cb, (x0, y0, s, s), cv2.INTER_LANCZOS4), ok


def b2_crop(pp, box, t):
    x0, y0, s = box
    r2 = pp["L"][t][y0:y0 + s, x0:x0 + s] - 0.5 * (local(pp, box, t)[0] + local(pp, box, t, back=True)[0])
    return r2 - r2.mean()


def measure_box(pp, box, lo, hi):
    """One box over pairs lo+1..hi (t = later frame) and centres lo+1..hi-1 (B2, with B1 at the same centres)."""
    x0, y0, s = box
    sl = (slice(y0, y0 + s), slice(x0, x0 + s))
    out = {"box": list(box), "lo": lo, "hi": hi, "raw": [], "A": [], "B1": [], "G": [], "ok1": [],
           "B2": [], "B1c": [], "ok2": []}
    fwd, okf = {}, {}
    for t in range(lo + 1, hi + 1):
        fwd[t], okf[t] = local(pp, box, t)
        cur = pp["L"][t][sl]
        out["raw"].append(mabs(cur - pp["L"][t - 1][sl]))
        out["A"].append(mabs(cur - warp(pp["L"][t - 1], pp["g"][t], C, (x0, y0, s, s), cv2.INTER_LANCZOS4)))
        out["B1"].append(mabs(cur - fwd[t]))
        gy_, gx_ = np.gradient(cur)
        out["G"].append(float((np.abs(gx_) + np.abs(gy_)).mean() / 2))
        out["ok1"].append(bool(pp["ok"][t] and okf[t]))
    for t in range(lo + 1, hi):
        bwd, okb = local(pp, box, t, back=True)
        r2 = pp["L"][t][sl] - 0.5 * (fwd[t] + bwd)
        out["B2"].append(mabs(r2))
        out["B1c"].append(out["B1"][t - lo - 1])
        out["ok2"].append(bool(pp["ok"][t] and okf[t] and pp["ok"][t + 1] and okb))
    return out


def pool(parts):
    """Means over all kept pairs of the given per-segment results of one kind of box."""
    if not parts:
        return None
    ok1 = np.concatenate([np.array(p["ok1"], bool) for p in parts])
    ok2 = np.concatenate([np.array(p["ok2"], bool) for p in parts])
    r = {"pairs": int(len(ok1)), "left_out": int((~ok1).sum()), "centres": int(len(ok2)),
         "centres_left_out": int((~ok2).sum())}
    for k, ok in (("raw", ok1), ("A", ok1), ("B1", ok1), ("G", ok1), ("B2", ok2), ("B1c", ok2)):
        v = np.concatenate([np.array(p[k], np.float64) for p in parts])[ok]
        r[k] = float(v.mean()) if len(v) else None
    r["rho"] = r["B2"] / r["B1c"] if r["B2"] is not None else None
    r["F"] = r["B2"] / r["G"] if r["B2"] is not None else None
    return r


def make_null(raw, pp, lo, hi, dst):
    """The segment's middle frame moved along the segment's median fitted push-in, 12 frames each way."""
    ts = [t for t in range(lo + 1, hi + 1) if pp["ok"][t]] or list(range(lo + 1, hi + 1))
    q, ex, ey = (float(np.median([pp["g"][t][i] for t in ts])) for i in range(3))
    mid = (lo + hi) // 2
    y = raw[mid, :H]
    u = raw[mid, H:H + H // 4].reshape(H // 2, W // 2)
    v = raw[mid, H + H // 4:].reshape(H // 2, W // 2)
    c2 = ((W / 2 - 1) / 2.0, (H / 2 - 1) / 2.0)
    out = bytearray()
    for k in range(-12, 13):
        qk = q ** k
        geo = k if abs(q - 1) < 1e-9 else (qk - 1) / (q - 1)
        for pl, c, f in ((y, C, 1.0), (u, c2, 0.5), (v, c2, 0.5)):
            hh, ww = pl.shape
            out += warp(np.ascontiguousarray(pl), (qk, ex * geo * f, ey * geo * f), c, (0, 0, ww, hh),
                        cv2.INTER_LANCZOS4, cv2.BORDER_REFLECT).tobytes()
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}",
                    "-r", "24", "-i", "-"] + EXPORT + [str(dst)], input=bytes(out), check=True)
    return {"q": q, "ex": ex, "ey": ey, "frames": 25, "source_frame": mid, "path": str(dst)}


def bands_rms(y, box):
    x0, y0, s = box
    b1 = gaussian_filter(y, 0.8, mode="reflect", truncate=4.0)
    b3 = gaussian_filter(y, 3.0, mode="reflect", truncate=4.0)
    sl = (slice(y0, y0 + s), slice(x0, x0 + s))
    return float(np.sqrt(((y - b1)[sl] ** 2).mean())), float(np.sqrt(((b1 - b3)[sl] ** 2).mean()))


def diff_index(diff_y, y8):
    """Which frame of the difference video shows frame f minus frame f-1: offset o with index = f + o."""
    f = 60
    mine = np.abs(lum(y8[f]) - lum(y8[f - 1]))[::4, ::4].ravel()
    best = None
    for o in (-1, 0):
        d = lum(diff_y[f + o])[::4, ::4].ravel()
        cc = float(np.corrcoef(mine, d)[0, 1])
        if best is None or cc > best[1]:
            best = (o, cc)
    return best


def tile(a):
    return Image.fromarray(a if a.ndim == 3 else np.stack([a] * 3, -1))


def x8(r):
    return np.clip(np.abs(r) * 8.0, 0, 255).astype(np.uint8)


def sheet(title, cols, path):
    """cols: dicts with title, boxes {plants, wall}, rgb (frame), drgb (frame or None), crop {plants, wall}."""
    s, pad, top = S, 4, 44
    rows = [("plants", "colour"), ("plants", "difference video on disk x8"), ("plants", "compensated 2nd diff x8"),
            ("wall", "colour"), ("wall", "difference video on disk x8"), ("wall", "compensated 2nd diff x8")]
    im = Image.new("RGB", (len(cols) * (s + pad) + pad, top + len(rows) * (s + pad + 12)), (24, 24, 24))
    dr = ImageDraw.Draw(im)
    dr.text((pad, 2), title, fill=(255, 255, 255))
    for ci, c in enumerate(cols):
        dr.text((pad + ci * (s + pad), 16), c["title"], fill=(255, 255, 0))
        dr.text((pad + ci * (s + pad), 29), f"P{c['boxes']['plants'][:2]} W{(c['boxes']['wall'] or ['-'])[:2]}",
                fill=(200, 200, 200))
    for ri, (bn, kind) in enumerate(rows):
        yy = top + ri * (s + pad + 12)
        dr.text((pad, yy), f"{bn}: {kind}", fill=(160, 255, 160))
        for ci, c in enumerate(cols):
            if c["boxes"][bn] is None:
                continue
            x0, y0, _ = c["boxes"][bn]
            t = None
            if kind == "colour":
                t = tile(c["rgb"][y0:y0 + s, x0:x0 + s])
            elif kind.startswith("difference"):
                t = tile(c["drgb"][y0:y0 + s, x0:x0 + s]) if c["drgb"] is not None else None
            elif c["crop"].get(bn) is not None:
                t = tile(x8(c["crop"][bn]))
            if t is not None:
                im.paste(t, (pad + ci * (s + pad), yy + 12))
    im.save(path)


def foliage(rgb):
    """A rough leaf mask (green and finely textured without one direction) and the gradient energy; only to
    propose boxes, which are then checked by eye."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    green = (hsv[..., 0] >= 28) & (hsv[..., 0] <= 90) & (hsv[..., 1] >= 45) & (hsv[..., 2] >= 30)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8)
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8)
    jxx, jyy, jxy = (cv2.GaussianBlur(a, (0, 0), 6) for a in (gx * gx, gy * gy, gx * gy))
    en = jxx + jyy
    coh = np.sqrt((jxx - jyy) ** 2 + 4 * jxy ** 2) / (en + 1e-6)
    m = (green & (en > 2.0) & (coh < 0.6)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    blue = ((hsv[..., 0] >= 95) & (hsv[..., 0] <= 130) & (hsv[..., 1] >= 80)).astype(np.float32)
    notwall = ((hsv[..., 1] >= 70) | (hsv[..., 2] <= 90)).astype(np.float32)  # shutters, doors, flowers, shade
    return m.astype(np.float32), en, np.minimum(blue + notwall, 1.0)


def boxmean(a):
    ii = cv2.integral(a.astype(np.float64))
    ys = np.arange(0, H - S + 1, 16)
    xs = np.arange(0, W - S + 1, 16)
    Y, X = np.meshgrid(ys, xs, indexing="ij")
    return (ii[Y + S, X + S] - ii[Y, X + S] - ii[Y + S, X] + ii[Y, X]) / (S * S)


def propose(fa, fb):
    ma, ea, xa = foliage(fa)
    mb, eb, xb = foliage(fb)
    cov = np.minimum(boxmean(ma), boxmean(mb))
    edge = np.ones(cov.shape, bool)  # boxes stay 16 pixels off the frame edge: the fits read past the box
    edge[1:36, 1:72] = False
    cov[edge] = -1.0
    iy, ix = np.unravel_index(np.argmax(cov), cov.shape)
    plants = [int(ix * 16), int(iy * 16), S]
    pc = (float(boxmean(ma)[iy, ix]), float(boxmean(mb)[iy, ix]))
    k = np.ones((25, 25), np.uint8)
    bad = np.maximum(boxmean(cv2.dilate(ma, k) + xa), boxmean(cv2.dilate(mb, k) + xb))
    plain = np.maximum(boxmean(ea), boxmean(eb))
    plain[bad > 0.03] = np.inf
    plain[edge] = np.inf
    plain[29:, :] = np.inf  # y0 > 448: the ground
    wall = None
    if np.isfinite(plain).any():
        iy, ix = np.unravel_index(np.argmin(plain), plain.shape)
        wall = [int(ix * 16), int(iy * 16), S]
    return plants, pc, wall


def step_segstills(only=None):
    ov_path = HERE / "box-overrides.json"
    ov = json.loads(ov_path.read_text()) if ov_path.exists() else {}
    prop_path = OUT / "boxes-proposed.json"
    allp = json.loads(prop_path.read_text()) if prop_path.exists() else {}
    for arm, (label, clip, _) in ARMS.items():
        if only and arm not in only:
            continue
        fr = decode_rgb(P / clip, EDGES)
        segs = []
        for lo, hi in SEGS:
            plants, pc, wall = propose(fr[lo], fr[hi])
            o = ov.get(arm, {}).get(f"{lo}-{hi}", {})
            src = "auto"
            if "plants" in o:
                plants, src = o["plants"], "by hand"
            if "wall" in o:
                wall, src = o["wall"], "by hand"
            if plants is not None:
                pc = tuple(float(boxmean(foliage(fr[f])[0])[plants[1] // 16, plants[0] // 16]) for f in (lo, hi))
            segs.append({"lo": lo, "hi": hi, "plants": plants, "wall": wall, "mask_cover": list(pc), "from": src})
        allp[arm] = segs
        # overview: every edge frame at 1/3 size, boxes of the segment starting there (bright) and ending there
        im = Image.new("RGB", (4 * 448, 3 * 256), (0, 0, 0))
        for i, f in enumerate(EDGES):
            t = Image.fromarray(fr[f]).resize((448, 256), Image.LANCZOS)
            d = ImageDraw.Draw(t)
            for gx in range(0, W, S):
                d.line([(gx / 3, 0), (gx / 3, 256)], fill=(70, 70, 70))
                d.text((gx / 3 + 2, 12), str(gx), fill=(255, 255, 0))
            for gy in range(S, H, S):
                d.line([(0, gy / 3), (448, gy / 3)], fill=(70, 70, 70))
                d.text((2, gy / 3 + 2), str(gy), fill=(255, 255, 0))
            for si, sg in enumerate(segs):
                for bn, c_start, c_end in (("plants", (0, 255, 0), (0, 200, 255)), ("wall", (255, 0, 0), (255, 160, 0))):
                    if sg[bn] is None or f not in (sg["lo"], sg["hi"]):
                        continue
                    x0, y0, s = sg[bn]
                    start = f == sg["lo"]
                    d.rectangle([x0 / 3, y0 / 3, (x0 + s) / 3, (y0 + s) / 3], outline=c_start if start else c_end,
                                width=2 if start else 1)
            d.text((200, 0), f"{arm} frame {f}", fill=(255, 255, 255))
            im.paste(t, ((i % 4) * 448, (i // 4) * 256))
        ImageDraw.Draw(im).text((2 * 448 + 8, 2 * 256 + 8), "start of a segment: plants green, wall red\n"
                                "end of a segment: plants cyan, wall orange", fill=(255, 255, 255))
        im.save(OUT / f"segcheck-{arm}-frames.png")
        pad, top = 4, 28
        im = Image.new("RGB", (9 * (S + pad) + pad, top + 4 * (S + pad)), (24, 24, 24))
        d = ImageDraw.Draw(im)
        for si, sg in enumerate(segs):
            xx = pad + si * (S + pad)
            d.text((xx, 2), f"{sg['lo']}-{sg['hi']} P{sg['plants'][:2] if sg['plants'] else '-'} "
                   f"{sg['mask_cover'][0]:.2f}/{sg['mask_cover'][1]:.2f}", fill=(255, 255, 0))
            d.text((xx, 14), f"W{sg['wall'][:2] if sg['wall'] else '-'} {sg['from']}", fill=(255, 160, 160))
            for ri, (bn, f) in enumerate((("plants", sg["lo"]), ("plants", sg["hi"]), ("wall", sg["lo"]),
                                          ("wall", sg["hi"]))):
                if sg[bn] is None:
                    continue
                x0, y0, s = sg[bn]
                im.paste(Image.fromarray(fr[f][y0:y0 + s, x0:x0 + s]), (xx, top + ri * (S + pad)))
        im.save(OUT / f"segcheck-{arm}-crops.png")
        print(arm, " ".join(f"{sg['lo']}:P{sg['plants'][:2] if sg['plants'] else None}"
                            f"({sg['mask_cover'][0]:.2f}/{sg['mask_cover'][1]:.2f})W{sg['wall'][:2] if sg['wall'] else None}"
                            for sg in segs), flush=True)
    prop_path.write_text(json.dumps(allp, indent=1))


def step_boxes():
    """Freeze the checked boxes: BOXES-PLANTS.json and its sha256, before any residual is computed."""
    dst = OUT / "BOXES-PLANTS.json"
    assert not dst.exists(), "BOXES-PLANTS.json is already written and is not changed"
    assert not (OUT / "measure.json").exists()
    allp = json.loads((OUT / "boxes-proposed.json").read_text())
    notes = json.loads((HERE / "box-notes.json").read_text())
    doc = {"written": subprocess.run(["date", "+%Y-%m-%d %H:%M %Z"], capture_output=True, text=True,
                                     env={"TZ": "America/Los_Angeles"}).stdout.strip(),
           "rule": "RULE-PLANTS.txt + RULE-PLANTS-AMEND-1.txt (windows by segment)",
           "record_boxes": RECORD_BOXES, "record_boxes_meet_the_first_rule": False,
           "notes": notes,
           "arms": {a: {"segments": [dict({k: sg[k] for k in ("lo", "hi", "plants", "wall", "from")},
                                          meets=f"{sg['lo']}-{sg['hi']}" in notes["meets"][a]) for sg in segs],
                        "kept_plants_segments": len(notes["meets"][a])}
                    for a, segs in allp.items()}}
    assert all(set(v) <= {f"{lo}-{hi}" for lo, hi in SEGS} for v in notes["meets"].values())
    dst.write_text(json.dumps(doc, indent=1) + "\n")
    h = hashlib.sha256(dst.read_bytes()).hexdigest()
    (OUT / "BOXES-PLANTS.sha256").write_text(f"{h}  BOXES-PLANTS.json\n")
    print(h, {a: v["kept_plants_segments"] for a, v in doc["arms"].items()})


def sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def step_measure(only=None):
    """Fits, residuals, null clips and sheets of each arm in the frozen boxes -> measure.json, pairs-, sheet-."""
    import os
    import time
    boxes = json.loads((OUT / "BOXES-PLANTS.json").read_text())["arms"]
    mp = OUT / "measure.json"
    res = json.loads(mp.read_text()) if mp.exists() else {}
    for arm, (label, clip, diff) in ARMS.items():
        if (only and arm not in only) or arm in res:
            continue
        t0 = time.time()
        raw = decode_all(P / clip)
        assert len(raw) == NF, (arm, len(raw))
        y8 = raw[:, :H]
        pp = prep(y8)
        segs = boxes[arm]["segments"]
        g = np.array(pp["g"][FIRST + 1:])
        out = {"label": label, "clip": str(P / clip), "sha256": sha_file(P / clip),
               "camera": {"zoom_per_frame_median": float(np.median(g[:, 0])),
                          "zoom_24_to_242": float(np.prod(g[:, 0])),
                          "shift_px_per_frame_median": float(np.median(np.hypot(g[:, 1], g[:, 2]))),
                          "whole_frame_pairs_left_out": int((~pp["ok"][FIRST + 1:]).sum()),
                          "whole_frame_residual_median": pp["med"]},
               "segments": []}
        pairs, keep_null = {}, {}
        for sg in segs:
            lo, hi = sg["lo"], sg["hi"]
            nul = make_null(raw, pp, lo, hi, OUT / f"null-{arm}-{lo}.mp4")
            npp = prep(decode_all(nul["path"])[:, :H])
            if lo in (120, 216):
                keep_null[lo] = npp
            row = {"lo": lo, "hi": hi, "meets": sg["meets"], "plants": sg["plants"], "wall": sg["wall"], "null": nul}
            for bn in ("plants", "wall"):
                if sg[bn] is None:
                    continue
                m = measure_box(pp, sg[bn], lo, hi)
                n = measure_box(npp, sg[bn], 0, 24)
                pairs[f"{lo}-{hi}/{bn}"] = {"clip": m, "null": n}
                row[bn + "_clip"], row[bn + "_null"] = pool([m]), pool([n])
            out["segments"].append(row)
            print(arm, lo, hi, f"{time.time() - t0:.0f}s", flush=True)

        def pl(kind, which, sel):
            return pool([pairs[f"{x['lo']}-{x['hi']}/{kind}"][which] for x in segs if sel(x) and x[kind] is not None])

        for name, sel in (("kept", lambda x: x["meets"]), ("all9", lambda x: True)):
            out[name] = {"segments": [f"{x['lo']}-{x['hi']}" for x in segs if sel(x)],
                         "plants": pl("plants", "clip", sel), "plants_null": pl("plants", "null", sel),
                         "wall": pl("wall", "clip", sel), "wall_null": pl("wall", "null", sel)}
        out["early"] = {"box": segs[0]["plants"], "plants": pool([measure_box(pp, segs[0]["plants"], 0, 24)]),
                        "wall": pool([measure_box(pp, segs[0]["wall"], 0, 24)]) if segs[0]["wall"] else None}
        frames = list(SHEET_FRAMES) + [216]
        seg_of = {0: segs[0], 8: segs[0], 24: segs[0], 120: segs[4], 216: segs[8]}
        out["detail"] = {}
        for f in frames:
            sg = seg_of[f]
            d = {"segment": f"{sg['lo']}-{sg['hi']}", "meets": sg["meets"], "box": sg["plants"]}
            d["hair"], d["edge"] = bands_rms(lum(y8[f]), sg["plants"])
            if sg["wall"]:
                d["wall_hair"], d["wall_edge"] = bands_rms(lum(y8[f]), sg["wall"])
            out["detail"][str(f)] = d
        dy = decode_y(P / diff)
        off, cc = diff_index(dy, y8)
        out["disk_difference"] = {"path": str(P / diff), "frames": int(len(dy)), "offset": off, "corr": cc}
        del dy
        didx = {f: max(f, 1) + off for f in frames}
        drgb = decode_rgb(P / diff, sorted(set(didx.values())))
        rgb = decode_rgb(P / clip, frames)
        cols = []
        for f in frames:
            sg = seg_of[f]
            bx = {"plants": sg["plants"], "wall": sg["wall"]}
            cols.append({"title": f"frame {f}" + (" (2nd diff at 1)" if f == 0 else "") + (" *" if sg["meets"] else ""),
                         "boxes": bx, "rgb": rgb[f], "drgb": drgb[didx[f]],
                         "crop": {bn: b2_crop(pp, b, max(f, 1)) for bn, b in bx.items() if b is not None}})
            if f in (120, 216):
                nrgb = decode_rgb(OUT / f"null-{arm}-{f}.mp4", [12])[12]
                cols.append({"title": f"null {sg['lo']}-{sg['hi']}, frame 12", "boxes": bx, "rgb": nrgb, "drgb": None,
                             "crop": {bn: b2_crop(keep_null[f], b, 12) for bn, b in bx.items() if b is not None}})
        sheet(f"{arm}: {label} | boxes: seg 24-48 at frames 0, 8, 24; seg 120-144 at 120; seg 216-242 at 216 | "
              "* = foliage fills half of the box", cols, OUT / f"sheet-{arm}.png")
        (OUT / f"pairs-{arm}.json").write_text(json.dumps(pairs))
        out["seconds"] = time.time() - t0
        res[arm] = out
        tmp = mp.with_suffix(".tmp")
        tmp.write_text(json.dumps(res, indent=1))
        os.replace(tmp, mp)
        k, a9 = out["kept"], out["all9"]
        for name, x in (("kept", k), ("all9", a9)):
            if x["plants"] and x["plants"]["B2"]:
                print(arm, name, len(x["segments"]), "B2", f"{x['plants']['B2']:.3f}", "null",
                      f"{x['plants_null']['B2']:.3f}", "N", f"{x['plants']['B2'] / x['plants_null']['B2']:.2f}",
                      "rho", f"{x['plants']['rho']:.2f}", "F", f"{x['plants']['F']:.3f}",
                      "left out", x["plants"]["centres_left_out"], "/", x["plants"]["centres"], flush=True)
        print(arm, "done", f"{out['seconds']:.0f}s", flush=True)
    print("MEASURE DONE", sorted(res), flush=True)


def fm(x, n=2):
    return "-" if x is None else f"{x:.{n}f}"


def div(a, b):
    return None if a is None or b in (None, 0) else a / b


def figures(x):
    """One row of figures from a pooled set (kept segments, all nine, or one segment)."""
    pc, pn, wc = x.get("plants"), x.get("plants_null"), x.get("wall")
    g = lambda d, k: None if d is None else d.get(k)
    return {"pA": g(pc, "A"), "wA": g(wc, "A"), "rA": div(g(pc, "A"), g(wc, "A")), "raw": g(pc, "raw"),
            "B1": g(pc, "B1"), "B2": g(pc, "B2"), "rho": g(pc, "rho"), "G": g(pc, "G"), "F": g(pc, "F"),
            "nB2": g(pn, "B2"), "N": div(g(pc, "B2"), g(pn, "B2")), "wB2": g(wc, "B2"),
            "rW": div(g(pc, "B2"), g(wc, "B2")), "wN": div(g(wc, "B2"), g(x.get("wall_null"), "B2")),
            "out": None if pc is None else f"{pc['centres_left_out']}/{pc['centres']}",
            "share": None if pc is None else pc["centres_left_out"] / max(pc["centres"], 1)}


def step_table():
    res = json.loads((OUT / "measure.json").read_text())
    now = subprocess.run(["date", "+%Y-%m-%d %H:%M %Z"], capture_output=True, text=True,
                         env={"TZ": "America/Los_Angeles"}).stdout.strip()
    L = [f"TABLE-NUMBERS.txt  (task 1273; numbers only; written {now})",
         "Luma grey levels of 0-255 per pixel, mean absolute value in a 192-px box, pairs of consecutive frames.",
         "raw: frame t minus t-1, no warp.   A: after the whole-frame zoom+shift fit (the spec's residual).",
         "B1: after the box-local zoom+shift fit.   B2: frame t minus the mean of its two neighbours, each warped",
         "onto t by its own box-local fit (motion cancels to first order; what is left is change in time).",
         "rho = B2/B1.   G: texture (mean gradient).   F = B2/G.   null: the same box in a clip made of ONE frame",
         "of the segment moved along the segment's fitted push-in and exported the same way (no flicker in it by",
         "construction).   N = B2 / null B2.   p/w: plants over wall.   rB, rF: the arm's B2 and F over base H3's.",
         ""]
    hdr = (f"{'arm':<4}{'segs':>5}{'plantsA':>8}{'wallA':>7}{'A p/w':>7}{'A/E':>6}{'raw':>6}{'B1':>6}{'B2':>6}"
           f"{'rho':>6}{'G':>6}{'F':>7}{'nullB2':>7}{'N':>6}{'wallB2':>7}{'wallN':>6}{'B2 p/w':>7}{'rB':>6}{'rF':>6}"
           f"{'left out':>9}")
    for name, title in (("kept", "KEPT SEGMENTS (foliage fills half of the box at both ends; the addition's arm "
                         "figure)"), ("all9", "ALL NINE SEGMENTS, best box of each (information only; most boxes "
                                      "are under half foliage)")):
        L += [title, hdr]
        e = figures(res["E"][name]) if "E" in res else {}
        for arm, r in res.items():
            f = figures(r[name])
            L.append(f"{arm:<4}{len(r[name]['segments']):>5}{fm(f['pA']):>8}{fm(f['wA']):>7}{fm(f['rA']):>7}"
                     f"{fm(div(f['pA'], e.get('pA'))):>6}{fm(f['raw']):>6}{fm(f['B1']):>6}{fm(f['B2']):>6}"
                     f"{fm(f['rho']):>6}{fm(f['G']):>6}{fm(f['F'], 3):>7}{fm(f['nB2']):>7}{fm(f['N']):>6}"
                     f"{fm(f['wB2']):>7}{fm(f['wN']):>6}{fm(f['rW']):>7}{fm(div(f['B2'], e.get('B2'))):>6}"
                     f"{fm(div(f['F'], e.get('F'))):>6}{f['out'] or '-':>9}")
        L.append("")
    L += ["BY SEGMENT (* = kept)",
          f"{'arm':<4}{'segment':<9}{'plants box':<12}{'A':>6}{'B1':>6}{'B2':>6}{'rho':>6}{'F':>7}{'nullB2':>7}"
          f"{'N':>6}{'out':>6}   {'wall box':<12}{'A':>6}{'B2':>6}{'nullB2':>7}"]
    for arm, r in res.items():
        for sg in r["segments"]:
            f = figures({"plants": sg.get("plants_clip"), "plants_null": sg.get("plants_null"),
                         "wall": sg.get("wall_clip"), "wall_null": sg.get("wall_null")})
            wn = sg.get("wall_null")
            L.append(f"{arm:<4}{str(sg['lo']) + '-' + str(sg['hi']) + ('*' if sg['meets'] else ''):<9}"
                     f"{str(sg['plants'][:2]):<12}{fm(f['pA']):>6}{fm(f['B1']):>6}{fm(f['B2']):>6}{fm(f['rho']):>6}"
                     f"{fm(f['F'], 3):>7}{fm(f['nB2']):>7}{fm(f['N']):>6}{f['out'] or '-':>6}   "
                     f"{str(sg['wall'][:2]) if sg['wall'] else '-':<12}{fm(f['wA']):>6}{fm(f['wB2']):>6}"
                     f"{fm(wn['B2'] if wn else None):>7}")
    L += ["", "WITH THE LEFT-OUT PAIRS COUNTED IN (information only; a pair is left out when its whole-frame or box-local",
          "fit had not settled to 0.002 px in 30 rounds; here its figure is taken as the fit ended)",
          f"{'arm':<4}{'set':<6}{'left out':>9}{'share':>7}{'B2':>7}{'nullB2':>7}{'N':>6}{'rho':>6}{'B2 kept-only':>13}"]
    for arm, r in res.items():
        pr = json.loads((OUT / f"pairs-{arm}.json").read_text())
        for name in ("kept", "all9"):
            ks = [k + "/plants" for k in r[name]["segments"]]
            if not ks:
                continue
            cat = lambda which, key: np.concatenate([np.array(pr[k][which][key], np.float64) for k in ks])
            b2, b1, nb2 = cat("clip", "B2"), cat("clip", "B1c"), cat("null", "B2")
            x = r[name]["plants"]
            L.append(f"{arm:<4}{name:<6}{str(x['centres_left_out']) + '/' + str(x['centres']):>9}"
                     f"{x['centres_left_out'] / x['centres']:>7.0%}{b2.mean():>7.2f}{nb2.mean():>7.2f}"
                     f"{b2.mean() / nb2.mean():>6.2f}{b2.mean() / b1.mean():>6.2f}{x['B2']:>13.2f}")
    L += ["", "CAMERA (whole-frame fit, frames 24-242)",
          f"{'arm':<4}{'zoom/frame':>11}{'zoom 24-242':>12}{'shift px/frame':>15}{'pairs left out':>15}"]
    for arm, r in res.items():
        c = r["camera"]
        L.append(f"{arm:<4}{c['zoom_per_frame_median']:>11.5f}{c['zoom_24_to_242']:>12.3f}"
                 f"{c['shift_px_per_frame_median']:>15.2f}{c['whole_frame_pairs_left_out']:>15}")
    L += ["", "DETAIL in the plants box (rms, grey levels): hair = finer than a 0.8-px blur, edge = between the "
          "0.8-px and 3-px blurs", f"{'arm':<4}{'frame':>6}  {'box of':<9}{'hair':>6}{'edge':>6}{'wall hair':>10}"
          f"{'wall edge':>10}"]
    for arm, r in res.items():
        for f, d in r["detail"].items():
            L.append(f"{arm:<4}{f:>6}  {d['segment'] + ('*' if d['meets'] else ''):<9}{d['hair']:>6.2f}"
                     f"{d['edge']:>6.2f}{fm(d.get('wall_hair')):>10}{fm(d.get('wall_edge')):>10}")
    L += ["", "FRAMES 0-24 in the box of segment 24-48 (information; the rule's pairs start at frame 24)",
          f"{'arm':<4}{'box':<12}{'A':>6}{'B1':>6}{'B2':>6}{'rho':>6}{'F':>7}{'out':>7}"]
    for arm, r in res.items():
        x = r["early"]["plants"]
        L.append(f"{arm:<4}{str(r['early']['box'][:2]):<12}{fm(x['A']):>6}{fm(x['B1']):>6}{fm(x['B2']):>6}"
                 f"{fm(x['rho']):>6}{fm(x['F'], 3):>7}{str(x['centres_left_out']) + '/' + str(x['centres']):>7}")
    L += ["", "CLIPS (all: libx264 veryfast crf 17 yuv420p, 24 fps, 243 frames, 1344x768)"]
    for arm, r in res.items():
        d = r["disk_difference"]
        L += [f"{arm}: {r['label']}", f"    {r['clip']}  sha256 {r['sha256']}",
              f"    difference video on disk: {d['path']} ({d['frames']} frames; frame f minus f-1 is at index "
              f"f{d['offset']:+d}, corr {d['corr']:.2f})"]
    L += ["ST: Sulphur 3 on the ltx-rt tip: no 10 s alley clip on disk; not measured.", ""]
    (OUT / "TABLE-NUMBERS.txt").write_text("\n".join(L))
    print("\n".join(L[9:9 + 2 + len(res) + 3 + len(res)]))
    i = L.index("CAMERA (whole-frame fit, frames 24-242)")
    j = next(k for k, v in enumerate(L) if v.startswith("WITH THE LEFT-OUT"))
    print("\n".join(L[j:i + 2 + len(res)]))
    print("...", len(L), "lines ->", OUT / "TABLE-NUMBERS.txt")


if __name__ == "__main__":
    step = sys.argv[1]
    if step == "segstills":
        step_segstills(sys.argv[2:] or None)
    elif step == "boxes":
        step_boxes()
    elif step == "measure":
        step_measure(sys.argv[2:] or None)
    elif step == "table":
        step_table()
