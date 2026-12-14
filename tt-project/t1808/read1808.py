# t1808 read (CPU, on the box, nice 19; from tt-project/t1793/read1793.py). Raw frames.yuv only. Rule: RULE.txt, RULE-a2.txt.
# Usage: read1808.py <Q = /mnt/raid/smarton/fasth3-t1793> <tools dir> <voice|sheet>
#  voice: arms b, bt, a2, at: frames, raw luma at frames 0/8/24/120 (b, bt: against the start picture), still-area
#         flicker (the tree's still_flicker), the pair's flicker on the pixels still in both clips, and how much of
#         the two still areas is shared; a look grid per seed.
#  sheet: arms sm (marked sheet + first + last), smt (1793's plain twin), sm0 (1793's cell with the ginger sheet):
#         share of blue-fur pixels (hue 190..260, sat > 0.38, value > 0.25) at the look frames, whole frame and best
#         240x180 window, the ginger share beside it, look grids and crops; the noise hashes of sm against smt.
# Writes <Q>/out/t1808/read/<set>/: rows.jsonl, look-*.jpg, crops.jpg, noise.json.
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

Q, TOOLS, SET = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
sys.path.insert(0, TOOLS)
import h3_clip_measures as hm  # noqa: E402

W, H, M = 1344, 768, 16
SEEDS = (42, 43, 44)
LOOK = (8, 24, 60, 120, 180, 235)
RD = Q / "out" / "t1808" / "read" / SET
FONT = ImageFont.load_default(size=18)
ARMS = {
    "b": (Q / "out/t1808/vref/b", "voice"),
    "bt": (Q / "out/t1808/vfl/bt", "voice"),
    "a2": (Q / "out/t1808/vpic/a2", "voice"),
    "at": (Q / "out/t1808/vfl/at", "voice"),
    "sm": (Q / "out/t1808/sheet/sm", "pics"),
    "smt": (Q / "out/pics/fl", "pics"),
    "sm0": (Q / "out/pics/ref", "pics"),
}


def clip(arm, seed):
    p = ARMS[arm][0] / f"s{seed}"
    if not (p / "done").exists() or not (p / "frames.yuv").exists():
        return None
    a = np.memmap(p / "frames.yuv", dtype=np.uint8, mode="r")
    n = a.size // (W * H * 3 // 2)
    return a[: n * W * H * 3 // 2].reshape(n, H * 3 // 2, W)


def full(y):
    return (y - 16.0) * (255.0 / 219.0)


def inner(a):
    return a[..., M:-M, M:-M]


def rgb_of(fr):
    y = fr[:H].astype(np.float32)
    u = fr[H:H + H // 4].reshape(H // 2, W // 2).astype(np.float32) - 128.0
    v = fr[H + H // 4:].reshape(H // 2, W // 2).astype(np.float32) - 128.0
    u, v = (np.repeat(np.repeat(c, 2, 0), 2, 1) for c in (u, v))
    c, k = (y - 16.0) * (255.0 / 219.0), 255.0 / 224.0
    rgb = np.stack([c + 1.402 * k * v, c - 0.344136 * k * u - 0.714136 * k * v, c + 1.772 * k * u], -1)
    return np.clip(rgb + 0.5, 0, 255).astype(np.uint8)


def hsv(rgb):
    a = rgb.astype(np.float32) / 255.0
    mx, mn = a.max(-1), a.min(-1)
    d = mx - mn
    dd = np.maximum(d, 1e-6)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    h = np.where(mx == r, ((g - b) / dd) % 6.0, np.where(mx == g, (b - r) / dd + 2.0, (r - g) / dd + 4.0)) * 60.0
    return np.where(d == 0, 0.0, h), np.where(mx > 0, d / np.maximum(mx, 1e-6), 0.0), mx


def blue(rgb):
    h, s, v = hsv(rgb)
    return (h >= 190) & (h <= 260) & (s > 0.38) & (v > 0.25)


def ginger(rgb):
    h, s, v = hsv(rgb)
    return (h >= 8) & (h <= 52) & (s > 0.38) & (v > 0.25)


def best_window(mask, w=240, h=180):
    ii = np.pad(mask.astype(np.int64).cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    ys, xs = np.arange(0, mask.shape[0] - h + 1, 8), np.arange(0, mask.shape[1] - w + 1, 8)
    a = (ii[np.ix_(ys + h, xs + w)] - ii[np.ix_(ys, xs + w)] - ii[np.ix_(ys + h, xs)] + ii[np.ix_(ys, xs)]) / float(w * h)
    i, j = np.unravel_index(int(a.argmax()), a.shape)
    return float(a[i, j]), [int(xs[j]), int(ys[i]), w, h]


def tag(img, text):
    d = ImageDraw.Draw(img)
    box = d.textbbox((6, 4), text, font=FONT)
    d.rectangle((box[0] - 4, box[1] - 3, box[2] + 4, box[3] + 3), fill=(0, 0, 0))
    d.text((6, 4), text, fill=(255, 255, 255), font=FONT)
    return img


def grid(items, path, cols, size, quality=88):
    rows = -(-len(items) // cols)
    sheet = Image.new("RGB", (cols * size[0], rows * size[1]))
    for i, (img, text) in enumerate(items):
        sheet.paste(tag(img.convert("RGB").resize(size, Image.BILINEAR), text), ((i % cols) * size[0], (i // cols) * size[1]))
    sheet.save(path, quality=quality)


def out(row):
    with open(RD / "rows.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")
    print("T1808 READ", json.dumps(row)[:900], flush=True)


def voice():
    first_tv = hm.picture_luma(Q / "in/voice/first.png", W, H, False)
    start = float(inner(hm.picture_luma(Q / "in/voice/first.png", W, H, True)).mean())
    for seed in SEEDS:
        ys, items = {}, []
        for arm in ("b", "bt", "a2", "at"):
            fr = clip(arm, seed)
            if fr is None:
                out({"arm": arm, "seed": seed, "error": "no clip"})
                continue
            y = fr[:, :H].astype(np.float32)
            ys[arm] = y
            n = len(y)
            row = {"arm": arm, "seed": seed, "frames": n, "start_level": start,
                   "level": {k: float(inner(full(y[k])).mean()) for k in (0, 8, 24, 120, n - 1)},
                   "flicker": float(hm.still_flicker(y)), "still_share": float(hm.still_mask(hm.trim(y, M)[0]).mean())}
            if arm in ("b", "bt"):
                po = hm.picture_offsets(y, first_tv)
                at = po["frames"].index
                row["start_luma"] = {k: row["level"][k] - start for k in (0, 8, 24, 120)}
                row["detail"] = {f: float(po["detail"][at(f)]) for f in (0, 4, 8, 24)}
            out(row)
            for f in (8, 120, 235):
                items.append((Image.fromarray(rgb_of(fr[min(f, n - 1)])), f"{arm} s{seed} f{f}"))
        grid(items, RD / f"look-s{seed}.jpg", 3, (448, 256))
        for cell, twin in (("b", "bt"), ("a2", "at")):
            if cell not in ys or twin not in ys:
                continue
            a, b = hm.trim(ys[cell], M)[0], hm.trim(ys[twin], M)[0]
            ma, mb = hm.still_mask(a), hm.still_mask(b)
            both = ma & mb
            row = {"pair": f"{cell}/{twin}", "seed": seed, "still_cell": float(ma.mean()), "still_twin": float(mb.mean()),
                   "still_both": float(both.mean()), "shared_of_union": float(both.sum() / max((ma | mb).sum(), 1))}
            if both.sum() > 1000:
                for name, c in ((cell, a), (twin, b)):
                    row[f"flicker_both_{name}"] = float(np.mean([np.abs(c[i + 1] - c[i])[both].mean() for i in range(24, len(c) - 1, 4)]))
            out(row)
        del ys


def sheet():
    first = np.asarray(Image.open(Q / "in/pics/first.png").convert("RGB").resize((W, H), Image.BILINEAR))
    last = np.asarray(Image.open(Q / "in/pics/last.png").convert("RGB").resize((W, H), Image.BILINEAR))
    marked = Image.open(Q / "in/t1808/sheet.png").convert("RGB")
    out({"picture": "first", "blue": float(blue(first).mean()), "blue_win": best_window(blue(first))[0], "ginger": float(ginger(first).mean())})
    out({"picture": "last", "blue": float(blue(last).mean()), "blue_win": best_window(blue(last))[0], "ginger": float(ginger(last).mean())})
    out({"picture": "marked sheet", "blue": float(blue(np.asarray(marked)).mean()), "ginger": float(ginger(np.asarray(marked)).mean())})
    noise = {}
    for arm in ("sm", "smt"):
        p = ARMS[arm][0] / "results.jsonl"
        for line in (p.read_text().splitlines() if p.exists() else []):
            r = json.loads(line)
            if r.get("kind") == "clip":
                noise[f"{arm}-s{r['seed']}"] = {**{k: (r.get("noise") or {}).get(k) for k in ("hooked", "video", "audio", "cond_anchor", "sheet", "cond_rows")},
                                                "seq": r.get("seq"), "wall_s": r.get("wall_s"), "frames": r.get("frames")}
    for s in SEEDS:
        a, b = noise.get(f"sm-s{s}"), noise.get(f"smt-s{s}")
        noise[f"same-s{s}"] = bool(a and b and all(a[k] == b[k] and a[k] for k in ("video", "audio", "cond_anchor")))
    (RD / "noise.json").write_text(json.dumps(noise, indent=1))
    print("T1808 NOISE", json.dumps({k: v for k, v in noise.items() if k.startswith("same")}), flush=True)
    crops = []
    for seed in SEEDS:
        best = None
        for arm in ("sm", "smt", "sm0"):
            fr = clip(arm, seed)
            if fr is None:
                out({"arm": arm, "seed": seed, "error": "no clip"})
                continue
            n, items, row = len(fr), [], {"arm": arm, "seed": seed, "frames": len(fr), "blue": {}, "blue_win": {}, "ginger": {}, "win": {}}
            for f in LOOK:
                rgb = rgb_of(fr[min(f, n - 1)])
                bm = blue(rgb)
                share, win = best_window(bm)
                row["blue"][f], row["blue_win"][f], row["win"][f] = float(bm.mean()), share, win
                row["ginger"][f] = float(ginger(rgb).mean())
                items.append((Image.fromarray(rgb), f"{arm} s{seed} f{f}"))
                if arm == "sm" and (best is None or share > best[0]):
                    best = (share, f, win)
            out(row)
            grid(items, RD / f"look-{arm}-s{seed}.jpg", 3, (672, 384))
        if best is None:
            continue
        _, f, (x, y, w, h) = best
        x, y = max(0, min(x - 60, W - 360)), max(0, min(y - 45, H - 270))
        crops.append((marked.crop((502, 0, 860, 287)), "marked sheet"))
        for arm in ("sm", "smt", "sm0"):
            fr = clip(arm, seed)
            if fr is not None:
                crops.append((Image.fromarray(rgb_of(fr[min(f, len(fr) - 1)])).crop((x, y, x + 360, y + 270)), f"{arm} s{seed} f{f}"))
    if crops:
        grid(crops, RD / "crops.jpg", 4, (480, 360), quality=90)


def sheetf():
    # still-area flicker of the sheet cell against its twin of the same seed (RULE.txt, sheet lines), as for the voice pairs
    for seed in SEEDS:
        ys = {}
        for arm in ("sm", "smt"):
            fr = clip(arm, seed)
            if fr is None:
                out({"arm": arm, "seed": seed, "error": "no clip"})
                continue
            y = fr[:, :H].astype(np.float32)
            ys[arm] = hm.trim(y, M)[0]
            out({"arm": arm, "seed": seed, "frames": len(y), "flicker": float(hm.still_flicker(y)), "still_share": float(hm.still_mask(ys[arm]).mean())})
            del y
        if len(ys) == 2:
            a, b = ys["sm"], ys["smt"]
            ma, mb = hm.still_mask(a), hm.still_mask(b)
            both = ma & mb
            row = {"pair": "sm/smt", "seed": seed, "still_cell": float(ma.mean()), "still_twin": float(mb.mean()),
                   "still_both": float(both.mean()), "shared_of_union": float(both.sum() / max((ma | mb).sum(), 1))}
            if both.sum() > 1000:
                for name, c in (("sm", a), ("smt", b)):
                    row[f"flicker_both_{name}"] = float(np.mean([np.abs(c[i + 1] - c[i])[both].mean() for i in range(24, len(c) - 1, 4)]))
            out(row)
        del ys


RD.mkdir(parents=True, exist_ok=True)
{"voice": voice, "sheet": sheet, "sheetf": sheetf}[SET]()
print(f"T1808 READ {SET} over", flush=True)
