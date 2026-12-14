# t1802 read (CPU, on the box, nice 19; from tt-project/t1789/read1789.py): LightX2V with a reference sheet and one
# anchored picture, seeds 42-44, from the raw frames.yuv. Rule: tt-project/t1802/RULE-forwards.txt (the look decides).
#   tw     plain start-only twin, 4 forwards            task 1789's clip (out/lx-st/fl), read again
#   st4    sheet + start picture, 4 forwards (control)  task 1789's clip (out/lx-st/ref), read again
#   st8    sheet + start picture, 8 forwards            this task
#   last4  sheet + last picture only, 4 forwards        this task
#   lasttw plain last-picture-only twin, 4 forwards     this task (extra; may be missing)
# Usage: read1802.py <t1802 out dir> <t1789 out/lx-st dir> <in dir> <tools dir> [--no-pairs]
# Writes <out>/read/: <arm>-s<seed>.json, look/<arm>-s<seed>-f<frame>.jpg, fwd-s<seed>.jpg (tw / st4 / st8),
# last-s<seed>.jpg (lasttw / last4), crops.jpg, fwd-s<seed>.mp4, last-s<seed>.mp4, noise.json, rows.md.
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

OUT, P1789, IN, TOOLS = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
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
PW, PH = 448, 256
RD = OUT / "read"
FONT = ImageFont.load_default(size=16)
ARMS = {
    "tw": (P1789 / "fl", "plain start-only twin, 4 fwd (task 1789)"),
    "st4": (P1789 / "ref", "sheet + start, 4 fwd (task 1789)"),
    "st8": (OUT / "st8", "sheet + start, 8 fwd"),
    "last4": (OUT / "last4", "sheet + last only, 4 fwd"),
    "lasttw": (OUT / "lasttw", "plain last-only twin, 4 fwd"),
}
BOX = (540, 30, 760, 235)  # the sheet cat's box (x0, y0, x1, y1)


def clip(arm, seed):
    p = ARMS[arm][0] / f"s{seed}"
    if not (p / "done").exists() or not (p / "frames.yuv").exists():
        return None
    a = np.memmap(p / "frames.yuv", dtype=np.uint8, mode="r")
    n = a.size // (W * H * 3 // 2)
    return a[: n * W * H * 3 // 2].reshape(n, H * 3 // 2, W)


def inner(a):
    return a[..., M:-M, M:-M]


def rgb_of(fr, size):
    """One stored frame (planar yuv420, BT.601, tv range) to RGB uint8 at full size, or resized to `size`."""
    y = fr[:H].astype(np.float32)
    u = fr[H:H + H // 4].reshape(H // 2, W // 2).astype(np.float32) - 128.0
    v = fr[H + H // 4:].reshape(H // 2, W // 2).astype(np.float32) - 128.0
    u, v = (np.repeat(np.repeat(c, 2, 0), 2, 1) for c in (u, v))
    c, k = (y - 16.0) * (255.0 / 219.0), 255.0 / 224.0
    rgb = np.stack([c + 1.402 * k * v, c - 0.344136 * k * u - 0.714136 * k * v, c + 1.772 * k * u], -1)
    rgb = np.clip(rgb + 0.5, 0, 255).astype(np.uint8)
    return rgb if size is None else np.asarray(Image.fromarray(rgb).resize(size, Image.BILINEAR))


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
    h, s, v = hsv(rgb)
    k = (s > 0.15) & (v > 0.2)
    return np.histogram2d(h[k], s[k], bins=(18, 8), range=((0, 360), (0, 1)))[0]


def integral(mask):
    return np.pad(mask.astype(np.int32).cumsum(0).cumsum(1), ((1, 0), (1, 0)))


def shares(ii, w, h):
    ys, xs = np.arange(0, H - h + 1, 16), np.arange(0, W - w + 1, 16)
    a = ii[np.ix_(ys + h, xs + w)] - ii[np.ix_(ys, xs + w)] - ii[np.ix_(ys + h, xs)] + ii[np.ix_(ys, xs)]
    return a / float(w * h), ys, xs


def fur_figure(look_rgb, pic_ii, p):
    """First pass for 'reference held': the window with the largest ginger-fur share over the anchored picture's."""
    best = None
    for f, rgb in look_rgb.items():
        ii = integral(fur(rgb))
        for w, h in ((160, 120), (240, 180), (320, 240)):
            a, ys, xs = shares(ii, w, h)
            b, _, _ = shares(pic_ii, w, h)
            d = a - b
            i, j = np.unravel_index(int(d.argmax()), d.shape)
            if best is None or d[i, j] > best["gain"]:
                best = {"gain": float(d[i, j]), "frame": int(f), "win": [int(xs[j]), int(ys[i]), w, h],
                        "share": float(a[i, j]), "share_pic": float(b[i, j])}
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


def levels(fr):
    """Mean luma of every frame, full range, the 16-pixel border left out."""
    out = np.empty(len(fr))
    for i in range(0, len(fr), 16):
        out[i:i + 16] = fr[i:i + 16, M:H - M, M:W - M].mean(axis=(1, 2), dtype=np.float64)
    return (out - 16.0) * (255.0 / 219.0)


def measure(fr, start, lastp):
    n = len(fr)
    lv = levels(fr)
    k = int(lv.argmin())
    return {"frames": n, "start_level": start, "lastpic_level": lastp, "f0_level": float(lv[0]), "last_level": float(lv[n - 1]),
            "vs_start": {f: float(lv[f] - start) for f in (0, 8, 24, 120)},
            "vs_own0": {f: float(lv[f] - lv[0]) for f in (8, 24, 120)},
            "last_vs_lastpic": float(lv[n - 1] - lastp), "last_vs_own0": float(lv[n - 1] - lv[0]),
            "min": {"frame": k, "vs_start": float(lv[k] - start), "vs_own0": float(lv[k] - lv[0])},
            "mid_vs_start": float(lv[60:181].mean() - start), "mid_vs_own0": float(lv[60:181].mean() - lv[0]),
            "curve": [round(float(v), 1) for v in lv[::8]],
            "flicker": float(hm.still_flicker(fr[:, :H].astype(np.float32)))}


def pair(path, panels, still=None):
    """Panels side by side (an optional still picture first), labelled, 24 frames a second."""
    n = min(len(fr) for _, fr in panels)
    cols = len(panels) + (1 if still else 0)
    bar = Image.new("RGB", (cols * PW, 26))
    d = ImageDraw.Draw(bar)
    for i, text in enumerate(([still[0]] if still else []) + [t for t, _ in panels]):
        d.text((i * PW + 6, 3), text[:52], fill=(255, 255, 255), font=FONT)
    bar = np.asarray(bar)
    pic = [np.asarray(still[1].convert("RGB").resize((PW, PH), Image.BILINEAR))] if still else []
    tmp = path.with_suffix(".tmp.mp4")
    with av.open(str(tmp), "w") as box:
        st = box.add_stream("libx264", rate=24)
        st.width, st.height, st.pix_fmt, st.options = cols * PW, PH + 26, "yuv420p", {"crf": "20", "preset": "veryfast"}
        for i in range(n):
            fr = np.concatenate([bar, np.concatenate(pic + [rgb_of(c[i], (PW, PH)) for _, c in panels], 1)], 0)
            for p in st.encode(av.VideoFrame.from_ndarray(np.ascontiguousarray(fr), format="rgb24")):
                box.mux(p)
        for p in st.encode():
            box.mux(p)
    tmp.rename(path)


def noise_check():
    rows = {}
    for arm, (d, _) in ARMS.items():
        p = d / "results.jsonl"
        for line in (p.read_text().splitlines() if p.exists() else []):
            r = json.loads(line)
            if r.get("kind") == "clip":
                rows[(arm, r["seed"])] = r
    out = {}
    for s in SEEDS:
        base = (rows.get(("st4", s)) or {}).get("noise") or {}
        out[s] = {"st4": {k: base.get(k) for k in ("video", "audio", "cond_anchor", "sheet", "cond_rows")}}
        for arm in ("tw", "st8", "last4", "lasttw"):
            r = rows.get((arm, s))
            if not r:
                out[s][arm] = "missing"
                continue
            na = r.get("noise") or {}
            keys = ("video", "audio", "cond_anchor") + (("sheet",) if arm in ("st8", "last4") else ())
            out[s][arm] = {"same_as_st4": {k: na.get(k) == base.get(k) and na.get(k) is not None for k in keys},
                           "hooked": na.get("hooked"), "forwards": r.get("forwards"), "frames": r.get("frames"),
                           "seq": r.get("seq"), "grid": r.get("grid"), "noise": {k: na.get(k) for k in keys + ("cond_rows",)}}
    (RD / "noise.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    RD.mkdir(parents=True, exist_ok=True)
    (RD / "look").mkdir(exist_ok=True)
    first, last, sheet = (Image.open(IN / f"{n}.png").convert("RGB") for n in ("first", "last", "sheet"))
    start = float(inner(hm.picture_luma(IN / "first.png", W, H, True)).mean())
    lastp = float(inner(hm.picture_luma(IN / "last.png", W, H, True)).mean())
    pic_ii = {"first": integral(fur(np.asarray(first.resize((W, H), Image.BILINEAR)))),
              "last": integral(fur(np.asarray(last.resize((W, H), Image.BILINEAR))))}
    cat = sheet.crop(BOX)
    p = hist(np.asarray(cat))
    p = p / max(p.sum(), 1.0)
    noise = noise_check()
    for s, v in noise.items():
        print("NOISE", s, json.dumps({a: (x if isinstance(x, str) else x.get("same_as_st4")) for a, x in v.items() if a != "st4"}))
    g = next((x.get("grid") for v in noise.values() for a, x in v.items() if a == "st8" and isinstance(x, dict)), None)
    print("GRID st8", json.dumps(g)[:600])
    g = next((x.get("grid") for v in noise.values() for a, x in v.items() if a == "last4" and isinstance(x, dict)), None)
    print("GRID last4", json.dumps(g)[:400])
    crops, rows = [], {}
    for seed in SEEDS:
        got = {}
        for arm, (_, name) in ARMS.items():
            fr = clip(arm, seed)
            if fr is None:
                print(f"READ {arm} s{seed}: no clip")
                continue
            got[arm] = fr
            n = len(fr)
            look = {}
            for f in LOOK:
                lp = RD / "look" / f"{arm}-s{seed}-f{f:03d}.jpg"
                if not lp.exists():
                    Image.fromarray(rgb_of(fr[min(f, n - 1)], None)).save(lp, quality=92)
                look[f] = np.asarray(Image.open(lp).convert("RGB"))
            jp = RD / f"{arm}-s{seed}.json"
            if not jp.exists():
                anchored = "last" if arm.startswith("last") else "first"
                jp.write_text(json.dumps({"arm": arm, "seed": seed, **measure(fr, start, lastp),
                                          "fur": fur_figure(look, pic_ii[anchored], p)}))
            row = rows[(arm, seed)] = json.loads(jp.read_text())
            fmt = lambda d: " / ".join(f"{v:+.1f}" for v in d.values())  # noqa: E731
            print(f"READ {arm} s{seed}: vs start picture 0/8/24/120 {fmt(row['vs_start'])} | vs own frame 0 at 8/24/120 "
                  f"{fmt(row['vs_own0'])} | last frame vs last picture {row['last_vs_lastpic']:+.1f} | darkest f{row['min']['frame']} "
                  f"{row['min']['vs_start']:+.1f} | mid {row['mid_vs_start']:+.1f} | flicker {row['flicker']:.2f} | fur "
                  f"{row['fur']['figure']:.3f} gain {row['fur']['gain']:.3f} f{row['fur']['frame']}")
        for name, arms, lead in (("fwd", ("tw", "st4", "st8"), (first, "start picture")),
                                 ("last", ("lasttw", "last4"), (last, "last picture"))):
            have = [a for a in arms if a in got]
            if not have:
                continue
            items = []
            for a in have:
                fr = got[a]
                frames = LOOK if name == "fwd" else (0,) + LOOK + (len(fr) - 1,)
                items += [(Image.fromarray(rgb_of(fr[min(f, len(fr) - 1)], (PW, PH))), f"{a} s{seed} f{f}") for f in frames]
            cols = len(LOOK) if name == "fwd" else len(LOOK) + 2
            grid(items, RD / f"{name}-s{seed}.jpg", cols, (384, 216) if name == "fwd" else (336, 192), 86)
            vp = RD / f"{name}-s{seed}.mp4"
            if av is not None and "--no-pairs" not in sys.argv and not vp.exists():
                pair(vp, [(f"{ARMS[a][1]}, s{seed}", got[a]) for a in have], (lead[1], lead[0]))
                print(f"READ {name} s{seed} video written")
        for a in ("st4", "st8", "last4", "lasttw"):
            if (a, seed) in rows:
                x, y, w, h = rows[(a, seed)]["fur"]["win"]
                f = rows[(a, seed)]["fur"]["frame"]
                im = Image.open(RD / "look" / f"{a}-s{seed}-f{f:03d}.jpg")
                crops.append((im.crop((x, y, x + w, y + h)), f"{a} s{seed} f{f}"))
    if crops:
        grid([(cat, "sheet: the cat")] + crops, RD / "crops.jpg", 5, (320, 240), 90)
    v = lambda a, s, key, ks: " / ".join(f"{rows[(a, s)][key][k]:+.1f}" for k in ks) if (a, s) in rows else "-"  # noqa: E731
    x = lambda a, s, key: f"{rows[(a, s)][key]:.2f}" if (a, s) in rows else "-"  # noqa: E731
    out = ["| seed | twin vs start picture at 8 / 24 / 120 | 4 forwards (task 1789's clip) | 8 forwards | flicker twin / 4 / 8 |",
           "|---|---|---|---|---|"]
    for s in SEEDS:
        out.append(f"| {s} | {v('tw', s, 'vs_start', ('8', '24', '120'))} | {v('st4', s, 'vs_start', ('8', '24', '120'))} "
                   f"| {v('st8', s, 'vs_start', ('8', '24', '120'))} | {x('tw', s, 'flicker')} / {x('st4', s, 'flicker')} / {x('st8', s, 'flicker')} |")
    out += ["", "| seed | last only vs own frame 0 at 8 / 24 / 120 | plain last-only twin, same | last frame vs last picture: cell / twin | flicker cell / twin |",
            "|---|---|---|---|---|"]
    for s in SEEDS:
        e = lambda a: f"{rows[(a, s)]['last_vs_lastpic']:+.1f}" if (a, s) in rows else "-"  # noqa: E731
        out.append(f"| {s} | {v('last4', s, 'vs_own0', ('8', '24', '120'))} | {v('lasttw', s, 'vs_own0', ('8', '24', '120'))} "
                   f"| {e('last4')} / {e('lasttw')} | {x('last4', s, 'flicker')} / {x('lasttw', s, 'flicker')} |")
    (RD / "rows.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))
    print("READ t1802 done")


main()
