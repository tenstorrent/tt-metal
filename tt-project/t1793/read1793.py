# t1793 read (CPU, on the box, nice 19): task 1789's reader (read1789.py) for the two Flash cells, tag voice (no sheet:
# no fur figure, the pair's left panel is the start picture) and tag pics (task 1789's sheet). Cell = mode ref, plain
# twin = mode fl, seeds 42-44, from the raw frames.yuv. Rule: tt-project/t1793/RULE.txt.
# Usage: read1793.py <out/<tag>> <in/<tag>> <tools dir> <voice|pics> [--no-pairs]
# Writes <out/<tag>>/read/: <mode>-s<seed>.json, look frames (JPEG q92), look-<mode>-s<seed>.jpg, crops.jpg,
# <mode>-s<seed>-strip.jpg, pair-s<seed>.mp4 (sheet | twin | cell), noise.json, rows.md.
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT, IN, TOOLS, TAG = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
sys.path.insert(0, TOOLS)
import h3_clip_measures as hm  # noqa: E402

try:
    import av
except Exception:  # noqa: BLE001
    av = None

W, H = 1344, 768
SEEDS = (42, 43, 44)
LOOK = (8, 24, 60, 120, 180, 235)
M = 16
PW, PH = 672, 384
RD = OUT / "read"
FONT = ImageFont.load_default(size=18)
HAS_LAST = True
HAS_SHEET = TAG == "pics"
NAMES = {
    "voice": ("HyperFlow Flash (6 forwards)", "voice + first + last (ref2va weights)", "plain first + last twin (fl2va weights)"),
    "pics": ("HyperFlow Flash (6 forwards)", "sheet + first + last (ref2va weights)", "plain first + last twin (fl2va weights)"),
}
MODEL, CELL_NAME, TWIN_NAME = NAMES[TAG]
BOX = (540, 30, 760, 235)  # the sheet cat's box (x0, y0, x1, y1)


def clip(mode, seed):
    p = OUT / mode / f"s{seed}"
    if not (p / "done").exists() or not (p / "frames.yuv").exists():
        return None
    a = np.memmap(p / "frames.yuv", dtype=np.uint8, mode="r")
    n = a.size // (W * H * 3 // 2)
    return a[: n * W * H * 3 // 2].reshape(n, H * 3 // 2, W)


def full(y):
    return (y - 16.0) * (255.0 / 219.0)


def inner(a):
    return a[..., M:-M, M:-M]


def rgb_of(fr, half):
    """One stored frame (planar yuv420, BT.601, tv range) to RGB uint8, at 672x384 or at full size."""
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


def hsv(rgb):
    a = rgb.astype(np.float32) / 255.0
    mx, mn = a.max(-1), a.min(-1)
    d = mx - mn
    dd = np.maximum(d, 1e-6)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    h = np.where(mx == r, ((g - b) / dd) % 6.0, np.where(mx == g, (b - r) / dd + 2.0, (r - g) / dd + 4.0)) * 60.0
    return np.where(d == 0, 0.0, h), np.where(mx > 0, d / np.maximum(mx, 1e-6), 0.0), mx


def fur(rgb):
    h, s, v = hsv(rgb)
    return (h >= 8) & (h <= 52) & (s > 0.38) & (v > 0.25)


def hist(rgb):
    """Hue x saturation counts (18 x 8 bins) of the pixels with saturation > 0.15 and value > 0.2."""
    h, s, v = hsv(rgb)
    k = (s > 0.15) & (v > 0.2)
    return np.histogram2d(h[k], s[k], bins=(18, 8), range=((0, 360), (0, 1)))[0]


def integral(mask):
    return np.pad(mask.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))


def shares(ii, w, h):
    """Share of set pixels in every w x h window at stride 16."""
    ys, xs = np.arange(0, H - h + 1, 16), np.arange(0, W - w + 1, 16)
    a = ii[np.ix_(ys + h, xs + w)] - ii[np.ix_(ys, xs + w)] - ii[np.ix_(ys + h, xs)] + ii[np.ix_(ys, xs)]
    return a / float(w * h), ys, xs


def fur_figure(look_rgb, first_ii, p):
    """The rule's first pass: the window with the largest fur share over the start picture's, and its figure."""
    best = None
    for f, rgb in look_rgb.items():
        ii = integral(fur(rgb))
        for w, h in ((160, 120), (240, 180), (320, 240)):
            a, ys, xs = shares(ii, w, h)
            b, _, _ = shares(first_ii, w, h)
            d = a - b
            i, j = np.unravel_index(int(d.argmax()), d.shape)
            if best is None or d[i, j] > best["gain"]:
                best = {"gain": float(d[i, j]), "frame": int(f), "win": [int(xs[j]), int(ys[i]), w, h],
                        "share": float(a[i, j]), "share_start": float(b[i, j])}
    x, y, w, h = best["win"]
    q = hist(look_rgb[best["frame"]][y:y + h, x:x + w]) / float(w * h)
    best["figure"] = float(np.minimum(p, q).sum())
    return best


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


def measure(fr, pics):
    y = fr[:, :H].astype(np.float32)
    n = len(y)
    po = hm.picture_offsets(y, pics["first_tv"])
    at = po["frames"].index
    start = float(inner(pics["first_full"]).mean())
    row = {"frames": n,
           "start_luma": {k: float(inner(full(y[k])).mean() - start) for k in (0, 8, 24, 120)},
           "last_level": float(inner(full(y[n - 1])).mean()), "start_level": start,
           "flicker": float(hm.still_flicker(y)), "still": po["still"],
           "detail": {f: float(po["detail"][at(f)]) for f in (0, 4, 8, 24)}}
    if HAS_LAST:
        row["last_luma"] = row["last_level"] - float(inner(pics["last_full"]).mean())
    return row


def pair(seed, cell, twin, sheet):
    """sheet | plain twin | cell, labelled, 24 frames a second."""
    n = min(len(cell), len(twin))
    bar = Image.new("RGB", (3 * PW, 28))
    d = ImageDraw.Draw(bar)
    for i, text in enumerate(("the sheet (reference pictures)" if HAS_SHEET else "start picture", f"{MODEL} {TWIN_NAME}, seed {seed}",
                              f"{MODEL} {CELL_NAME}, seed {seed}")):
        d.text((i * PW + 6, 3), text[:70], fill=(255, 255, 255), font=FONT)
    bar = np.asarray(bar)
    ref = np.asarray(sheet.convert("RGB").resize((PW, PH), Image.BILINEAR))
    tmp = RD / f"pair-s{seed}.tmp.mp4"
    with av.open(str(tmp), "w") as box:
        st = box.add_stream("libx264", rate=24)
        st.width, st.height, st.pix_fmt, st.options = 3 * PW, PH + 28, "yuv420p", {"crf": "20", "preset": "veryfast"}
        for i in range(n):
            fr = np.concatenate([bar, np.concatenate([ref, rgb_of(twin[i], True), rgb_of(cell[i], True)], 1)], 0)
            for p in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(fr), format="rgb24")):
                box.mux(p)
        for p in st.encode():
            box.mux(p)
    tmp.rename(RD / f"pair-s{seed}.mp4")


def noise_check():
    rows = {}
    for mode in ("ref", "fl"):
        p = OUT / mode / "results.jsonl"
        for line in (p.read_text().splitlines() if p.exists() else []):
            r = json.loads(line)
            if r.get("kind") == "clip":
                rows[(mode, r["seed"])] = r
    out = {}
    for s in SEEDS:
        a, b = rows.get(("ref", s)), rows.get(("fl", s))
        if not a or not b:
            out[s] = "missing"
            continue
        na, nb = a.get("noise") or {}, b.get("noise") or {}
        same = {k: na.get(k) == nb.get(k) and na.get(k) is not None for k in ("video", "audio")}
        same["anchors"] = na.get("cond_anchor") == nb.get("cond_anchor") and na.get("cond_anchor") is not None
        out[s] = {"same": same, "hooked": na.get("hooked"), "forwards": [a.get("forwards"), b.get("forwards")],
                  "frames": [a.get("frames"), b.get("frames")], "seq": [a.get("seq"), b.get("seq")],
                  "cell": {k: na.get(k) for k in ("video", "audio", "cond_anchor", "sheet", "cond_rows")},
                  "twin": {k: nb.get(k) for k in ("video", "audio", "cond_anchor", "cond_rows")}}
    (RD / "noise.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    RD.mkdir(parents=True, exist_ok=True)
    (RD / "look").mkdir(exist_ok=True)
    first = Image.open(IN / "first.png").convert("RGB")
    sheet = Image.open(IN / "sheet.png").convert("RGB") if HAS_SHEET else first
    pics = {"first_full": hm.picture_luma(IN / "first.png", W, H, True), "first_tv": hm.picture_luma(IN / "first.png", W, H, False)}
    if HAS_LAST:
        pics["last_full"] = hm.picture_luma(IN / "last.png", W, H, True)
        last = Image.open(IN / "last.png").convert("RGB")
    first_ii = integral(fur(np.asarray(first.resize((W, H), Image.BILINEAR))))
    cat = sheet.crop(BOX)
    p = hist(np.asarray(cat))
    p = p / max(p.sum(), 1.0)
    noise = noise_check()
    print("NOISE", json.dumps({s: (v if isinstance(v, str) else {**v["same"], "hooked": v["hooked"]}) for s, v in noise.items()}))
    crops, lines = [], []
    for seed in SEEDS:
        got, figs = {}, {}
        for mode in ("ref", "fl"):
            fr = clip(mode, seed)
            if fr is None:
                print(f"READ {TAG} {mode} s{seed}: no clip")
                continue
            got[mode] = fr
            n = len(fr)
            look = {}
            for f in LOOK:
                lp = RD / "look" / f"{mode}-s{seed}-f{f:03d}.jpg"
                if not lp.exists():
                    Image.fromarray(rgb_of(fr[min(f, n - 1)], False)).save(lp, quality=92)
                look[f] = np.asarray(Image.open(lp).convert("RGB"))
            jp = RD / f"{mode}-s{seed}.json"
            if jp.exists():
                row = json.loads(jp.read_text())
            else:
                row = {"tag": TAG, "mode": mode, "seed": seed, **measure(fr, pics), "fur": fur_figure(look, first_ii, p) if HAS_SHEET else
                       {"figure": float("nan"), "gain": float("nan"), "frame": LOOK[0], "win": [0, 0, 160, 120]}}
                jp.write_text(json.dumps(row))
                row = json.loads(jp.read_text())
            figs[mode] = row
            name = CELL_NAME if mode == "ref" else TWIN_NAME
            grid([(Image.fromarray(look[f]), f"{MODEL} {name} s{seed} frame {f}") for f in LOOK],
                 RD / f"look-{mode}-s{seed}.jpg", 3, (PW, PH))
            items = [(first, "start picture")] + [(Image.fromarray(rgb_of(fr[k], True)), f"frame {k}")
                                                  for k in (0, 8, n // 4, n // 2, 3 * n // 4, n - 1)]
            items.append((last, "last picture") if HAS_LAST else (sheet, "the sheet"))
            grid(items, RD / f"{mode}-s{seed}-strip.jpg", 4, (448, 256), 85)
            print(f"READ {TAG} {mode} s{seed}: start_luma {json.dumps({k: round(v, 1) for k, v in row['start_luma'].items()})}"
                  f" last {round(row.get('last_luma', row['last_level']), 1)} flicker {row['flicker']:.2f}"
                  f" fur {row['fur']['figure']:.3f} gain {row['fur']['gain']:.3f} f{row['fur']['frame']} win {row['fur']['win']}")
        if len(got) == 2:
            c, t = figs["ref"], figs["fl"]
            x, y, w, h = c["fur"]["win"]
            f = c["fur"]["frame"]
            cl = Image.open(RD / "look" / f"ref-s{seed}-f{f:03d}.jpg")
            tl = Image.open(RD / "look" / f"fl-s{seed}-f{f:03d}.jpg")
            x2, y2, w2, h2 = t["fur"]["win"]
            tl2 = Image.open(RD / "look" / f"fl-s{seed}-f{t['fur']['frame']:03d}.jpg")
            crops += [(cat, "sheet: the cat"), (cl.crop((x, y, x + w, y + h)), f"cell s{seed} f{f} best window"),
                      (tl.crop((x, y, x + w, y + h)), f"twin s{seed} f{f} same window"),
                      (tl2.crop((x2, y2, x2 + w2, y2 + h2)), f"twin s{seed} f{t['fur']['frame']} its best window")]
            sl = lambda r: " / ".join(f"{r['start_luma'][k]:+.1f}" for k in ("0", "8", "24", "120"))  # noqa: E731
            end = (lambda r: f"{r['last_luma']:+.1f}") if HAS_LAST else (lambda r: f"level {r['last_level']:.1f}")
            lines.append(f"| {seed} | {sl(c)} | {sl(t)} | {end(c)} | {end(t)} | {c['flicker']:.2f} | {t['flicker']:.2f} "
                         f"| {c['fur']['figure']:.3f} | {t['fur']['figure']:.3f} |")
            if av is not None and "--no-pairs" not in sys.argv and not (RD / f"pair-s{seed}.mp4").exists():
                pair(seed, got["ref"], got["fl"], sheet)
                print(f"READ {TAG} pair s{seed} written")
    if crops and HAS_SHEET:
        grid(crops, RD / "crops.jpg", 4, (320, 240), 90)
    head = ("| seed | cell luma vs start picture at 0 / 8 / 24 / 120 | twin, same | cell last frame | twin last frame "
            "| flicker cell | flicker twin | fur figure cell | fur figure twin |\n|---|---|---|---|---|---|---|---|---|\n")
    (RD / "rows.md").write_text(head + "\n".join(lines) + "\n")
    print(head + "\n".join(lines))
    print(f"READ {TAG} done")


main()
