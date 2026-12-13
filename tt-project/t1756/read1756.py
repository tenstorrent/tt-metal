"""Task 1756: picture and sound-quality rows of the card-file jobs, read on the box's host CPUs (nice 19, python -I).

  read1756.py clips <tools dir> <label out dir> <first.jpg> <last.jpg> <man|woman> <rows.jsonl> <stills dir>
  read1756.py bg    <tools dir> <v1t out dir> <card out dir> <rows.jsonl>
  read1756.py sheet <v1t stills dir> <card stills dir> <sheets dir>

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
}
STILLS = (0, 8, 24, 120)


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
    {"clips": clips, "bg": bg, "sheet": sheet}[sys.argv[1]](*sys.argv[2:])
