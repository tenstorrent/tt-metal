#!/usr/bin/env python3
"""read1785.py: the clip reads of task 1785 on a CPU host (the lane box's CPUs at nice 19, never the project host).
  read1785.py clips <tools dir> <process dir> <first picture> <last picture> <out.jsonl> <stills dir>
  read1785.py refvid <clip.mp4> <first frame> <frames> <out dir>    stills of the span and its sound as ref.npy (32 kHz)
  read1785.py sheet <title> <first picture> <last picture> <reference stills dir or -> <twin stills> <cell stills> <out.jpg>
Decode and sound rows are task 1760's read1760.py (beside this file); the picture measures are the tree's
h3_clip_measures. R3 is read on raw/<name>/frames.yuv with rule1543.py's formula.
"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SHEETF = (24, 60, 120, 180)


def _mod(path, name):
    spec = importlib.util.spec_from_file_location(name, str(path))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def rnd(o, k=4):
    if isinstance(o, dict):
        return {str(a): rnd(b, k) for a, b in o.items()}
    if isinstance(o, (list, tuple)):
        return [rnd(a, k) for a in o]
    if isinstance(o, (float, np.floating)):
        return round(float(o), k)
    return o


def clips(tools, proc, first, last, dst, stills):
    R = _mod(HERE / "read1760.py", "read1760")
    H = R.tool(tools, "h3_clip_measures")
    R.STILLS = (0,) + SHEETF
    proc, stills, done = Path(proc), Path(stills), set()
    stills.mkdir(parents=True, exist_ok=True)
    if Path(dst).exists():
        done = {json.loads(l)["name"] for l in Path(dst).read_text().splitlines() if l.strip()}
    for p in sorted((proc / "clips").glob("*.mp4")):
        if p.stem.startswith("w") or p.stem in done:
            continue
        y, full, fmt, keep = R.read(p, True)
        n, h, w = y.shape
        py, ly = H.picture_luma(first, w, h, full), H.picture_luma(last, w, h, full)
        ff, po = H.first_frames(y, py), H.picture_offsets(y, py)
        at = {f: i for i, f in enumerate(po["frames"])}
        d = (y[-1] - ly)[16:-16, 16:-16]
        row = {
            "label": proc.name, "name": p.stem, "frames": int(n), "size": [int(w), int(h)], "full": bool(full), "fmt": fmt,
            "r0": float(np.corrcoef(R.small(y[0]), R.small(py))[0, 1]),
            "r_last": float(np.corrcoef(R.small(y[-1]), R.small(ly))[0, 1]),
            "last_off": float(d.mean()), "last_psnr": float(10 * np.log10(255.0**2 / max(float((d * d).mean()), 1e-9))),
            "mean_y": {f: float(y[f].mean()) for f in (0, 8, 24, 120, n - 1) if f < n},
            "soft": {f: ff["soft"][f] for f in (0, 8, 24) if f in ff["soft"]},
            "detail": {f: po["detail"][at[f]] for f in (0, 8, 24, 120) if f in at},
            "luma": {f: po["luma"][at[f]] for f in (0, 8, 24, 120) if f in at},
            "still": po["still"], "still_flicker": H.still_flicker(y),
        }
        raw = proc / "raw" / p.stem / "frames.yuv"
        if raw.exists() and raw.stat().st_size % (h * 3 // 2 * w) == 0:
            m = np.memmap(raw, np.uint8).reshape(-1, h * 3 // 2, w)
            k = m.shape[0]
            ym = {i: float(m[i, :h].mean()) for i in (0, 8, 24, 120, k - 1) if i < k}
            e = (ym[0] + ym[k - 1]) / 2
            row["raw"] = {"frames": int(k), "y": ym, "ends": e, "r3": {i: ym[i] - e for i in (8, 24, 120) if i in ym}}
        else:
            row["raw"] = {"error": "no frames.yuv" if not raw.exists() else f"size {raw.stat().st_size} is not whole frames"}
        npy = proc / "wav" / (p.stem + ".npy")
        if npy.exists():
            row["sound"] = R.sound(npy)
        for i, im in keep.items():
            im.convert("RGB").resize((448, 256)).save(stills / f"{p.stem}-f{i}.jpg", quality=90)
        row = rnd(row)
        with open(dst, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(json.dumps({a: row.get(a) for a in ("label", "name", "frames", "luma", "last_psnr")} | {"r3": row["raw"].get("r3")}), flush=True)


def refvid(clip, start, frames, out):
    import av

    start, frames, out = int(start), int(frames), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    c = av.open(str(clip))
    want = {start: "a", start + frames // 2: "b", start + frames - 1: "c"}
    for i, f in enumerate(c.decode(c.streams.video[0])):
        if i in want:
            f.to_image().convert("RGB").resize((448, 256)).save(out / f"ref-{want[i]}-f{i}.jpg", quality=90)
        if i >= start + frames:
            break
    c.close()
    c = av.open(str(clip))
    rs, parts = av.AudioResampler(format="flt", layout="mono", rate=32000), []
    for f in c.decode(c.streams.audio[0]):
        o = rs.resample(f)
        for g in o if isinstance(o, list) else ([o] if o is not None else []):
            parts.append(g.to_ndarray().ravel())
    c.close()
    x = np.concatenate(parts).astype(np.float32)
    a, b = int(round(start / 24 * 32000)), int(round((start + frames) / 24 * 32000))
    np.save(out / "ref.npy", x[a:b])
    print(json.dumps({"clip": str(clip), "sound_s": round(x.size / 32000, 3), "span_s": [round(a / 32000, 3), round(b / 32000, 3)],
                      "rms": round(float(np.sqrt(np.mean(x[a:b] ** 2))), 5)}))


def sheet(title, first, last, ref, twin, cell, dst):
    from PIL import Image, ImageDraw, ImageFont

    try:
        font = ImageFont.load_default(size=20)
    except TypeError:
        font = ImageFont.load_default()
    tw, th, lab = 448, 256, 28
    twin, cell = Path(twin), Path(cell)
    seeds = sorted({p.name.split("-f")[0].split("-s")[-1] for p in cell.glob("*-f24.jpg")})
    rows = [[("start picture", first), ("last picture", last)]]
    if ref != "-":
        rows[0] += [(f"reference clip {p.stem.split('-')[-1]}", p) for p in sorted(Path(ref).glob("ref-*.jpg"))[:2]]
    for s in seeds:
        for name, d in (("twin (first + last only)", twin), ("cell (with the reference)", cell)):
            fs = sorted((p for p in d.glob(f"*-s{s}-f*.jpg") if p.stem.split("-f")[-1].isdigit()), key=lambda p: int(p.stem.split("-f")[-1]))
            rows.append([(f"{name} seed {s} frame {p.stem.split('-f')[-1]}", p) for p in fs if int(p.stem.split("-f")[-1]) in SHEETF])
    img = Image.new("RGB", (4 * tw, lab + len(rows) * (th + lab)), "white")
    dr = ImageDraw.Draw(img)
    dr.text((6, 3), title, fill="black", font=font)
    for r, cells in enumerate(rows):
        for c, (text, p) in enumerate(cells[:4]):
            x, y0 = c * tw, lab + r * (th + lab)
            dr.text((x + 6, y0 + 3), text, fill="black", font=font)
            img.paste(Image.open(p).convert("RGB").resize((tw, th)), (x, y0 + lab))
    img.save(dst, quality=88)
    print(json.dumps({"sheet": str(dst), "rows": len(rows), "seeds": seeds}))


if __name__ == "__main__":
    {"clips": clips, "refvid": refvid, "sheet": sheet}[sys.argv[1]](*sys.argv[2:])
