"""Task 1760: task 1756's read1760.py with the second moving-camera picture (pier), the mean luma over frames 100-140
beside frame 120, and the luma fit against the start picture on still pixels (the method of the model accuracy
method's dark.py, with the picture in the clip's range as x). Read on the box's host CPUs (nice 19, python -I).

  read1760.py luma  <tools dir> <label out dir> <first.jpg> <man|woman|pier> <rows.jsonl>

  read1760.py clips <tools dir> <label out dir> <first.jpg> <last.jpg> <man|woman> <rows.jsonl> <stills dir>
  read1760.py bg    <tools dir> <v1t out dir> <card out dir> <rows.jsonl>
  read1760.py sheet <v1t stills dir> <card stills dir> <sheets dir>

clips: per timed clip the Y plane as stored (PyAV) through the tree's own h3_clip_measures (first_frames,
picture_offsets, still_flicker, window_flicker with the rule's windows), frame 0 and the last frame against the
pictures at 32x18, and from wav/<name>.npy the sound's own quality (RMS dBFS, clipped share, noise floor).
Stills (frames 0, 8, 24, 120, last) are saved for the seed-44 clips. bg: h3_bg_stability.pair(v1t, card) per clip.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

WIN = {
    "man": {"wl": (16, 40, 192, 192), "wr": (1120, 470, 192, 192)},
    "woman": {"wl": (16, 100, 192, 192), "wr": (1110, 290, 192, 192)},
    "pier": {"wl": (16, 40, 192, 192), "wr": (1120, 470, 192, 192)},
}
STILLS = (0, 8, 24, 120)
BAND = tuple(range(100, 141))
FITF = (0, 8, 24, 120)


def blur5(a):
    k = 5
    c = np.cumsum(np.cumsum(np.pad(a.astype(np.float64), ((k, 0), (k, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def extra(H, fr, py, pic):
    """fr: frame number -> Y plane as stored; py: the start picture's luma in the clip's range (TV: 16 + 0.859 x).
    luma_m100_140: mean over frames 100-140 of the offset from the picture on the tree's still pixels (its mask and
    16 px trim). fit: dark.py's still pixels (5x5 means, |f24 - f8| < 3 and |f120 - f24| < 6) and per frame the line
    Y[frame] = gain * picture + offset on them, the mean offset, and the line's value at picture 30 and 220.
    whole: whole-frame mean luma minus the picture's. win_off: the same in the rule's two windows."""
    out = {}
    t = {f: a[16:-16, 16:-16] for f, a in fr.items()}
    pt = py[16:-16, 16:-16]
    sm = H.still_mask(t)
    band = [f for f in BAND if f in t]
    if 120 in t and sm.any():
        out["luma120"] = round(float((t[120] - pt)[sm].mean()), 2)
    if band and sm.any():
        out["luma_m100_140"] = round(float(np.mean([(t[f] - pt)[sm].mean() for f in band])), 2)
    out["whole"] = {str(f): round(float(fr[f].mean() - py.mean()), 2) for f in FITF if f in fr}
    if band:
        out["whole_m100_140"] = round(float(np.mean([fr[f].mean() for f in band]) - py.mean()), 2)
    if all(f in fr for f in FITF):
        b = {f: blur5(fr[f]) for f in FITF}
        x = blur5(py)
        still = (np.abs(b[24] - b[8]) < 3) & (np.abs(b[120] - b[24]) < 6)
        fit = {"still": round(float(still.mean()), 3)}
        if still.sum() > 1000:
            for f in FITF:
                g, o = np.polyfit(x[still], b[f][still], 1)
                fit[str(f)] = {
                    "gain": round(float(g), 4),
                    "offset": round(float(o), 2),
                    "mean": round(float((b[f] - x)[still].mean()), 2),
                    "dark30": round(float(g * 30 + o - 30), 2),
                    "bright220": round(float(g * 220 + o - 220), 2),
                }
        out["fit"] = fit
        ws = {}
        for name, win in WIN[pic].items():
            sl = H.window(win, fr[0].shape[1], fr[0].shape[0])
            ws[name] = {str(f): round(float((fr[f][sl] - py[sl]).mean()), 2) for f in FITF}
        out["win_off"] = ws
    return out


def read_some(path, idx):
    import av

    c = av.open(str(path))
    s = c.streams.video[0]
    full = int(s.codec_context.color_range or 0) == 2
    out, top = {}, max(idx)
    for i, f in enumerate(c.decode(s)):
        if i in idx:
            if f.format.name.startswith("yuv"):
                p = f.planes[0]
                a = np.frombuffer(p, np.uint8).reshape(-1, p.line_size)[: f.height, : f.width]
            else:
                a = f.to_ndarray(format="gray")
            out[i] = a.astype(np.float32)
        if i >= top:
            break
    c.close()
    return out, full


def luma(tools, out, first, pic, dst):
    H = tool(tools, "h3_clip_measures")
    out, done = Path(out), set()
    if Path(dst).exists():
        done = {json.loads(l)["name"] for l in Path(dst).read_text().splitlines() if l.strip()}
    for p in sorted((out / "clips").glob("*.mp4")):
        if p.stem in done or "-part-" in p.stem:
            continue
        fr, full = read_some(p, set(FITF) | set(BAND))
        h, w = fr[0].shape
        row = {"label": out.name, "name": p.stem, "full": full, **extra(H, fr, H.picture_luma(first, w, h, full), pic)}
        with open(dst, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({k: row.get(k) for k in ("label", "name", "luma120", "luma_m100_140")}), flush=True)


def tool(tools, name):
    spec = importlib.util.spec_from_file_location(name, str(Path(tools) / (name + ".py")))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def read(path, want):
    import av

    c = av.open(str(path))
    s = c.streams.video[0]
    full = int(s.codec_context.color_range or 0) == 2
    ys, keep, fmt, f = [], {}, None, None
    for i, f in enumerate(c.decode(s)):
        fmt = f.format.name
        if fmt.startswith("yuv"):
            p = f.planes[0]
            a = np.frombuffer(p, np.uint8).reshape(-1, p.line_size)[: f.height, : f.width]
        else:
            a = f.to_ndarray(format="gray")
        ys.append(a.astype(np.float32))
        if want and i in STILLS:
            keep[i] = f.to_image()
    if want and f is not None:
        keep["last"] = f.to_image()
    c.close()
    return np.stack(ys), full, fmt, keep


def small(a):
    from PIL import Image

    return np.asarray(Image.fromarray(a.astype(np.float32), "F").resize((32, 18), Image.BOX), np.float32).ravel()


def sound(path):
    x = np.load(str(path), allow_pickle=False).astype(np.float64)
    if x.ndim == 2:
        ax = int(np.argmin(x.shape))
        peak, mono = np.abs(x).max(ax), x.mean(ax)
    else:
        peak, mono = np.abs(x), x
    n = len(mono) // 1600
    fr = 20 * np.log10(np.sqrt((mono[: n * 1600].reshape(n, 1600) ** 2).mean(1)) + 1e-9)
    q = np.sort(fr)[: max(1, n // 10)]
    return {
        "wav_s": round(len(mono) / 32000, 2),
        "rms_db": round(float(20 * np.log10(np.sqrt((mono**2).mean()) + 1e-9)), 2),
        "peak": round(float(peak.max()), 4),
        "clipped": round(float((peak >= 0.999).mean()), 5),
        "floor_db": round(float(q.mean()), 2),
    }


def clips(tools, out, first, last, pic, dst, stills):
    H = tool(tools, "h3_clip_measures")
    out, done = Path(out), set()
    if Path(dst).exists():
        done = {json.loads(l)["name"] for l in Path(dst).read_text().splitlines() if l.strip()}
    for p in sorted((out / "clips").glob("*.mp4")):
        if p.stem in done or "-part-" in p.stem:
            continue
        want = p.stem.endswith("-s44")
        y, full, fmt, keep = read(p, want)
        n, h, w = y.shape
        py, ly = H.picture_luma(first, w, h, full), H.picture_luma(last, w, h, full)
        ff, po = H.first_frames(y, py), H.picture_offsets(y, py)
        at = {f: i for i, f in enumerate(po["frames"])}
        row = {
            "label": out.name,
            "name": p.stem,
            "frames": n,
            "size": [w, h],
            "fmt": fmt,
            "full": full,
            "r0": round(float(np.corrcoef(small(y[0]), small(py))[0, 1]), 4),
            "r_last": round(float(np.corrcoef(small(y[-1]), small(ly))[0, 1]), 4),
            "last_off": round(float((y[-1] - ly)[16:-16, 16:-16].mean()), 2),
            "soft": {str(f): round(ff["soft"][f], 4) for f in (0, 8, 24) if f in ff["soft"]},
            "detail": {str(f): round(po["detail"][at[f]], 4) for f in (0, 8, 24, 120) if f in at},
            "luma": {str(f): round(po["luma"][at[f]], 2) for f in (0, 8, 24, 120) if f in at},
            "still": round(po["still"], 3),
            "still_flicker": round(H.still_flicker(y), 4),
            **{k: round(v, 4) for k, v in H.window_flicker(y, WIN[pic]).items()},
            **extra(H, {f: y[f] for f in set(FITF) | set(BAND) if f < n}, py, pic),
        }
        w_ = out / "wav" / (p.stem + ".npy")
        if w_.exists():
            row["sound"] = sound(w_)
        for k, im in keep.items():
            d = Path(stills)
            d.mkdir(parents=True, exist_ok=True)
            im.save(str(d / ("%s-f%s.jpg" % (p.stem, k))), quality=92)
        with open(dst, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({k: row[k] for k in ("label", "name", "frames", "r0", "r_last", "still_flicker")}), flush=True)
        del y


def bg(tools, v1t, card, dst):
    B = tool(tools, "h3_bg_stability")
    done = set()
    if Path(dst).exists():
        done = {json.loads(l)["name"] for l in Path(dst).read_text().splitlines() if l.strip()}
    for p in sorted((Path(v1t) / "clips").glob("*.mp4")):
        q = Path(card) / "clips" / p.name
        if p.stem in done or not q.exists():
            continue
        r = B.pair(str(p), str(q))
        d, a = r.get("dense", {}), r.get("arm", {})
        row = {
            "name": p.stem,
            "valid": r.get("valid"),
            "why": r.get("why") or d.get("why") or a.get("why"),
            "v1t_swim": d.get("swim_mean"),
            "card_swim": a.get("swim_mean"),
            "card_own_swim": a.get("own", {}).get("swim_mean"),
            "ratio_mean": r.get("ratio_mean"),
            "ratio_own": r.get("ratio_own"),
            "v1t_static": d.get("static_frac"),
            "card_static": a.get("static_frac"),
            "mask_iou": a.get("mask_iou"),
            "v1t_cam": d.get("cam_px"),
            "card_cam": a.get("cam_px"),
        }
        with open(dst, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps(row), flush=True)


def sheet(sv, sc, dst):
    """Per seed-44 arm one sheet: a row per frame; small whole frames (v1t over card), then 2x crops v1t | card."""
    from PIL import Image, ImageDraw

    Path(dst).mkdir(parents=True, exist_ok=True)
    arms = sorted({p.name.rsplit("-f", 1)[0] for p in Path(sv).glob("*-f0.jpg")})
    box = (504, 160, 840, 352)
    for arm in arms:
        rows = []
        for k in (*STILLS, "last"):
            a, b = Path(sv) / ("%s-f%s.jpg" % (arm, k)), Path(sc) / ("%s-f%s.jpg" % (arm, k))
            if not (a.exists() and b.exists()):
                continue
            ia, ib = Image.open(a).convert("RGB"), Image.open(b).convert("RGB")
            row = Image.new("RGB", (336 + 672 * 2, 384))
            row.paste(ia.resize((336, 192), Image.LANCZOS), (0, 0))
            row.paste(ib.resize((336, 192), Image.LANCZOS), (0, 192))
            row.paste(ia.crop(box).resize((672, 384), Image.LANCZOS), (336, 0))
            row.paste(ib.crop(box).resize((672, 384), Image.LANCZOS), (1008, 0))
            ImageDraw.Draw(row).text((4, 4), "%s f%s: v1t top / left, card bottom / right" % (arm, k), fill=(255, 255, 0))
            rows.append(row)
        if rows:
            im = Image.new("RGB", (1680, 384 * len(rows)))
            for i, r in enumerate(rows):
                im.paste(r, (0, 384 * i))
            im.save(str(Path(dst) / (arm + ".jpg")), quality=88)
            print("sheet", arm, len(rows), flush=True)


if __name__ == "__main__":
    {"clips": clips, "bg": bg, "sheet": sheet, "luma": luma}[sys.argv[1]](*sys.argv[2:])
