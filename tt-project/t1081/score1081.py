#!/usr/bin/env python3
"""t1081 scorer: the VAE decode arms of drive_t1081.py (blx04 job labels o10, o4, lofi, d10), each beside the default
decode of the same latents. From t1066/score1066.py (rule parts, limits and tools unchanged).
  harness/bin/fasth3-cpu $PY -I t1081/score1081.py work [stages]   the CPU stages; resumable; a slice of about 5 minutes,
        exit 3 = more left (fasth3-cpu's one place a task is free between slices: the chain's lossless copies need it)
        stages: measure,frames,bg4,bg10,pairs,pages (default: all, in this order); stream (every clip's stream export);
        dddd4,bgd4 and dddd10,bgd10 (the added cells of message id 2086: shimmer of the dddd and ddds clips, their background rows)
  ... dddd 4s|10s [job text]   the added cell's table (dddd-vs-ddds-<len>.txt, .json) and the text of its result note
  ... lists     vbench.list for `fasth3-score --local --list` (control and arm of a pair next to each other)
  ... judge     RULE.txt with AMENDMENT.txt applied: verdict.json, TABLE.txt
  ... brief     one line a cell from verdict.json, for a note
export (message id 2086; AMENDMENT.txt, amendment 3): every measure reads the clip's stream export, x264 veryfast crf 17, no
sharpen, no scaling, made here from the crc-checked x264 qp 0 copy of the frames the VAE gave (export1081.py). The playable
pairs are made from those lossless copies with the same recipe. No ultrafast crf 20 file is read but for its sound.
Rule: /home/smarton/fasth3/private/streaming/cuts/RULE.txt (task 1066, written before any clip existed), with
/home/smarton/fasth3/private/streaming/vae-cuts/AMENDMENT.txt (method only, written before any clip of this task).
Writes only under /home/smarton/fasth3/private/streaming/vae-cuts and /home/smarton/fasth3/data/t1081."""
import contextlib
import io
import json
import math
import os
import re
import runpy
import statistics
import subprocess
import sys
import time
import zlib

if not sys.flags.isolated:  # other people's tools are run below: never with the caller's PYTHON* settings on the path
    os.execv(sys.executable, [sys.executable, "-I", *sys.argv])
sys.dont_write_bytecode = True
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if (HERE / "shim" / "ffmpeg").exists():  # every ffmpeg the tools start runs with one thread
    os.environ["PATH"] = f"{HERE / 'shim'}:{os.environ['PATH']}"
SHA = "ad0eadcc6592"
DATA = Path(os.environ.get("T1081_DATA") or "/home/smarton/fasth3/data/t1081")  # T1081_DATA: a test's own folder
EXP = DATA / "exports"
STR = DATA / "stream"  # amendment 3: each clip as a stream sends it (x264 veryfast crf 17), made from EXP
DEST = Path(os.environ.get("T1081_DEST") or "/home/smarton/fasth3/private/streaming/vae-cuts")  # T1081_DEST: a test's own folder
OLD = Path("/home/smarton/fasth3/data/t1066")  # task 1066's clips: read only
OLDOUT = OLD / "out" / "8f79ff9811f4-b"
TOOLS = Path("/home/smarton/chat-run")
LABELS = ("o10", "o4", "lofi", "d10")
W, H = 1344, 768
DIMS = ("subject_consistency", "background_consistency", "imaging_quality")
CELLS = {  # cell: arm stem, control stem, pairs it must hold, the arm in words, left and right label of a pair
    "overlap32-10s-20seeds": ("fl4-o32-10s", "fl4-o64-10s", 20, "H3_VAE_TILE_OVERLAP=32", "overlap 64 (default)", "overlap 32"),
    "overlap32-4s-20seeds": ("fl4-o32-4s", "fl4-o64-4s", 20, "H3_VAE_TILE_OVERLAP=32", "overlap 64 (default)", "overlap 32"),
    "lofi-10s": ("fl4-lofi-10s", "fl4-def-10s", 4, "H3_VAE_DECODER_MM_FIDELITY=lofi", "default decode", "lofi decode"),
    "lofi-4s": ("fl4-lofi-4s", "fl4-def-4s", 4, "H3_VAE_DECODER_MM_FIDELITY=lofi", "default decode", "lofi decode"),
}  # fmt: skip
PROMPT = {"4": "hedgehog", "1": "owl", "a": "alley-face"}
# tile borders of the decode in the frame (task 1066's seamcols.py): columns of overlap 32, of overlap 64, rows of both
COLS32 = ((208, 256), (416, 464), (640, 672), (864, 896), (1088, 1120))
COLS64 = ((176, 256), (352, 432), (528, 608), (704, 784), (896, 960), (1088, 1152))
ROWS = ((160, 256), (336, 416), (512, 592))
SEG, K = 64, 4
KEPT_TEXT_S = 0.1  # a text stage under this took a kept encode (prompt reuse); the encoder itself takes 0.34 s or more
EXPORT = ("export: every clip and pair is made from the lossless frames the VAE gave (crc-checked x264 qp 0 copies) with x264 veryfast crf 17, "
          "no sharpen (the served stream recipe); every measure reads that export, both sides of a comparison alike; no ultrafast crf 20 "
          "file is measured or shown (message id 2086)")  # fmt: skip
T0, SLICE = time.time(), float(os.environ.get("T1081_SLICE_S", "300"))


class More(Exception):
    pass


def tick():
    if time.time() - T0 > SLICE:
        raise More


def now():
    return time.strftime("%H:%M PST", time.gmtime(time.time() - 8 * 3600))


def rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()] if Path(path).exists() else []


def key_of(name):
    return re.search(r"-(c[0-9a-z]+-s\d+)$", name).group(1)


def records():
    """The last good record of every kept clip whose lossless copy is there."""
    out = {}
    for label in LABELS:
        d = DATA / "out" / f"{SHA}-{label}"
        for r in rows(d / "results.jsonl"):
            if r.get("warm_up") or r.get("error") or "crc32" not in r or not (EXP / f"{r['name']}.mp4").exists():
                continue
            if os.environ.get("T1081_ONLY") and not re.search(os.environ["T1081_ONLY"], r["name"]):
                continue  # a test of the stages on a few clips
            r["key"] = key_of(r["name"])
            r["stem"], r["dir"], r["case"] = r["name"][: -len(r["key"]) - 1], d, r["key"][1:].split("-")[0]
            out[r["name"]] = r
    return out


def pairs_of(recs, only=None):
    """(arm, control, cell) of every pair on disk: cell by cell, clip by clip."""
    out = []
    for cell, (a, c, *_) in CELLS.items():
        if only and cell != only:
            continue
        for name in sorted(n for n, r in recs.items() if r["stem"] == a):
            ctl = recs.get(f"{c}-{recs[name]['key']}")
            if ctl is not None:
                out.append((recs[name], ctl, cell))
    return out


def long(r):
    return r["frames"] > 200


def window(r, kind="fur"):
    """AMENDMENT.txt: the fur window of cases 4 and 1, the face window of case a, as [x, y, w, h]."""
    if kind == "face":
        return [684, 372, 192, 192] if r["case"] == "a" else None
    return {"4": [288, 480, 96, 96], "1": [288, 384, 96, 96] if long(r) else [336, 384, 96, 96]}.get(r["case"])


def dense_of(r):
    """The all-dense 4-forward clip of the same prompt, seed, frames and length, rendered in this task (AMENDMENT.txt,
    amendment 2: no 8-forward clip is a reference here, task 1066's neither)."""
    return EXP / f"fl4-dense-{'10s' if long(r) else '4s'}-{r['key']}.mp4"


def sound_of(r):
    """The file that holds the clip's sound: the decode's own /v1 export, or for a decode of task 1066's rows that clip."""
    if r.get("sound") == "the clip's own":
        return r["dir"] / f"{r['name']}.mp4"
    return OLDOUT / f"fl4-ctl-{'10s' if long(r) else '4s'}-{r['key']}.mp4"


def spath(name):
    """The clip as a stream sends it (amendment 3): x264 veryfast crf 17, no sharpen, no sound, made once from its lossless
    copy (whose frames export1081.py checked against the crc of the frames the VAE gave)."""
    out = STR / f"{name}.mp4"
    if not out.exists():
        tick()
        STR.mkdir(exist_ok=True)
        part = STR / f"{name}.part.mp4"
        subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-y", "-threads", "2", "-i", str(EXP / f"{name}.mp4"), "-an", "-c:v", "libx264",
                        "-preset", "veryfast", "-threads", "4", "-crf", "17", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(part)],
                       check=True)  # fmt: skip
        part.rename(out)
    return out


def load(r):
    """The clip's frames as its stream export gives them (amendment 3): frames x (H*3/2*W)."""
    raw = subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-threads", "2", "-i", str(spath(r["name"])), "-f", "rawvideo",
                          "-pix_fmt", "yuv420p", "-"], capture_output=True, check=True).stdout  # fmt: skip
    return np.frombuffer(raw, np.uint8).reshape(-1, W * H * 3 // 2)


def luma(y):
    return y[:, : W * H].reshape(-1, H, W)


def rgb(y, idx):
    """Frames idx (yuv420p, BT.601 limited range, as the pipeline writes them) as uint8 RGB."""
    out = []
    for i in idx:
        f = y[i].astype(np.float32)
        l = (f[: W * H].reshape(H, W) - 16) * (255 / 219)
        u, v = ((f[a : a + W * H // 4].reshape(H // 2, W // 2).repeat(2, 0).repeat(2, 1) - 128) * (255 / 224)
                for a in (W * H, W * H * 5 // 4))  # fmt: skip
        x = np.stack([l + 1.402 * v, l - 0.344136 * u - 0.714136 * v, l + 1.772 * u], -1)
        out.append(np.clip(x + 0.5, 0, 255).astype(np.uint8))
    return np.stack(out)


def run_tool(name, *args):
    """The chat agent's script, run as it is with its own command line, in this process; the JSON lines it prints."""
    argv, out = sys.argv, io.StringIO()
    sys.argv = [str(TOOLS / name), *map(str, args)]
    try:
        with contextlib.redirect_stdout(out):
            runpy.run_path(str(TOOLS / name), run_name="__main__")
    finally:
        sys.argv = argv
    return [json.loads(x) for x in out.getvalue().splitlines() if x.startswith("{")]


def b1(rec):
    return [float(v) for v in re.split("[/=]", rec["b1"])[:2]]  # flicker F, amount A of the 1-3 px band


def pcm(path):
    raw = subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-threads", "1", "-i", str(path), "-vn", "-f", "s16le", "-acodec",
                          "pcm_s16le", "-"], capture_output=True).stdout  # fmt: skip
    return np.frombuffer(raw[: len(raw) // 2 * 2], dtype=np.int16)


def sound(path):
    """Integrated loudness and true peak (ffmpeg ebur128), the share of 16-bit samples at full scale."""
    p = subprocess.run(["/usr/bin/ffmpeg", "-v", "info", "-nostats", "-threads", "1", "-i", str(path), "-vn", "-af", "ebur128=peak=true",
                        "-f", "null", "-"], capture_output=True, text=True)  # fmt: skip
    tail = p.stderr[p.stderr.rfind("Summary:") :]
    i, pk = re.search(r"I:\s+(-?[\d.]+) LUFS", tail), re.search(r"Peak:\s+(-?[\d.]+|-?inf) dBFS", tail)
    x = pcm(path)
    return {"lufs": float(i.group(1)) if i else None, "true_peak_dbfs": float(pk.group(1)) if pk and "inf" not in pk.group(1) else None,
            "full_scale_pct": round(100 * float((np.abs(x.astype(np.int32)) >= 32767).mean()), 4) if x.size else None,
            "samples": int(x.size), "pcm_crc32": f"{zlib.crc32(x.tobytes()):08x}", "from": str(path)}  # fmt: skip


def psnr(x, y):
    mse = float(np.mean((x.astype(np.float32) - y.astype(np.float32)) ** 2))
    return 99.0 if mse == 0 else round(10 * math.log10(255.0**2 / mse), 2)


def gray(a):
    return a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114


def kept(r, y):
    """Luma PSNR of the clip's first frame against the given start frame, of its final frame against the given last frame."""
    from PIL import Image

    out, fr = {}, rgb(y, [0, len(y) - 1])
    for k, i in (("image", 0), ("last_image", 1)):
        f = (r.get("frame_files") or {}).get(k)
        if f:
            given = np.asarray(Image.open(DATA / "frames" / f).convert("RGB").resize((W, H)), np.float32)
            out[{"image": "start_db", "last_image": "last_db"}[k]] = psnr(gray(fr[i].astype(np.float32)), gray(given))
    return out


def measured():
    return {(r["name"], r["kind"]): r for r in rows(DEST / "measures.jsonl")}


def put(rec, name, kind, t0, have):
    rec.update(name=name, kind=kind, at=now(), took_s=round(time.time() - t0, 1))
    with (DEST / "measures.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")
    have[(name, kind)] = rec
    print("measured", name, kind, {k: v for k, v in rec.items() if k not in ("name", "kind", "at", "per_frame")}, now(), flush=True)


def st_measure(recs):
    """Rule parts 2, 3 and 6 on every clip of every pair (the tools read the stream export; the sound its own file)."""
    have = measured()
    for r, c, _ in pairs_of(recs):
        for x in (c, r):
            w = window(x)
            for kind in ("whole", "win", "shimmer", "sound"):
                if (x["name"], kind) in have or (kind == "win" and not w):
                    continue
                path = spath(x["name"])
                tick()
                t0 = time.time()
                if kind == "whole":
                    f, a = b1(run_tool("bandnoise.py", path)[0])
                    rec = {"F": f, "A": a}
                elif kind == "win":
                    f, a = b1(run_tool("bandnoise.py", f"{path}@{w[0]}:{w[1]}:{w[2]}:{w[3]}")[0])
                    rec = {"F": f, "A": a, "win": w}
                elif kind == "shimmer":
                    m = run_tool("shimmer.py", path)[0]
                    rec = {k: m[k] for k in ("frames", "shimmer", "shimmer_p90", "noise_rms", "detail")}
                else:
                    rec = sound(sound_of(x))
                put(rec, x["name"], kind, t0, have)


def steps(d):
    """d: frames x H x W (arm - control); the step across each vertical edge, per frame, in 64-row pieces
    (edge index e: between columns e+K and e+K+1). From task 1066's seamlook.py."""
    c = np.cumsum(d, axis=2, dtype=np.float32)
    after = (c[:, :, 2 * K :] - c[:, :, K:-K]) / K
    before = (c[:, :, K:-K] - c[:, :, : -2 * K]) / K
    st = after - before
    f, h, w = st.shape
    return st[:, : h // SEG * SEG].reshape(f, h // SEG, SEG, w).mean(2)


def inside(n, bands):
    x = np.arange(n) + K
    return np.any([(x >= lo) & (x <= hi) for lo, hi in bands], 0)


def at_bands(q, bands, others=()):
    """Of a profile of steps along one axis: the largest in each border band, the median and 95th centile elsewhere."""
    x = np.arange(len(q)) + K
    rest = q[~inside(len(q), [*bands, *others])]
    return ([round(float(q[(x >= lo) & (x <= hi)].max()), 3) for lo, hi in bands], round(float(np.median(rest)), 3),
            round(float(np.percentile(rest, 95)), 3))  # fmt: skip


def st_frames(recs):
    """A pair's frame work in one pass over its two stream exports: first pass (rule 1), frames kept (7), the step of
    arm minus control across the tile borders, and the stills (default above arm): five frames, fur or face crops, the
    place of the largest border step at 1:1 and at 8x contrast, three border places at 1:1."""
    from PIL import Image, ImageDraw

    have, S = measured(), DEST / "pairs" / "stills"
    S.mkdir(parents=True, exist_ok=True)
    (DEST / "seams").mkdir(exist_ok=True)
    for r, c, cell in pairs_of(recs):
        name = r["name"]
        if (name, "seam") in have:
            continue
        tick()
        t0, (_, _, _, _, left, right) = time.time(), CELLS[cell]
        ya, yb = load(c), load(r)
        la, lb = luma(ya), luma(yb)
        n = min(len(la), len(lb))
        ps, acc, dmap, per = [], np.zeros(5), np.zeros((H, W), np.float64), []
        for i in range(n):
            ps.append(psnr(la[i], lb[i]))
            x, y = lb[i].astype(np.float64), la[i].astype(np.float64)
            acc += (x.sum(), y.sum(), (x * x).sum(), (y * y).sum(), (x * y).sum())
            dd = np.abs(x - y)
            dmap += dd
            per.append(float(dd.mean()))
        k = n * H * W
        cov, vx, vy = acc[4] / k - acc[0] * acc[1] / k**2, acc[2] / k - (acc[0] / k) ** 2, acc[3] / k - (acc[1] / k) ** 2
        x, y = pcm(sound_of(r)).astype(np.float64), pcm(sound_of(c)).astype(np.float64)
        m = min(x.size, y.size)
        den = math.sqrt(float((x[:m] ** 2).sum()) * float((y[:m] ** 2).sum())) if m else 0
        put({"psnr_db": round(statistics.mean(ps), 2), "psnr_min_db": min(ps), "identical_frames": sum(p == 99.0 for p in ps), "frames": n,
             "pcc": round(float(cov / math.sqrt(vx * vy)), 5), "sound_cosine": round(float((x[:m] * y[:m]).sum()) / den, 4) if den else None,
             "sound_identical": bool(x.size == y.size and np.array_equal(x, y)), "same_latents": r.get("latent_sha256") == c.get("latent_sha256"),
             "against": c["name"]}, name, "first", t0, have)  # fmt: skip
        for q, yq in ((c, ya), (r, yb)):
            if (q["name"], "kept") not in have:
                put(kept(q, yq), q["name"], "kept", time.time(), have)
        # the step of arm minus control across vertical and horizontal edges, every 4th frame
        d = lb[:n:4].astype(np.float32) - la[:n:4].astype(np.float32)
        sc, sr = steps(d), steps(np.ascontiguousarray(d.transpose(0, 2, 1)))
        mc, mr = np.abs(sc.mean(0)), np.abs(sr.mean(0))  # the step that stays in place over time: pieces x edges
        qc, qr = mc.mean(0), mr.mean(0)
        np.savez_compressed(DEST / "seams" / f"{name}.npz", qc=qc, qr=qr, mc=mc, mr=mr)
        o32 = "o32" in r["stem"]
        cb, cfloor, c95 = at_bands(qc, COLS32, COLS64) if o32 else at_bands(qc, COLS64)
        rb, rfloor, r95 = at_bands(qr, ROWS)
        mm = np.where(inside(mc.shape[1], COLS32)[None, :], mc, -1.0) if o32 else mc
        p, e = (int(v) for v in np.unravel_index(mm.argmax(), mm.shape))
        fi = int(np.abs(sc[:, p, e]).argmax())
        pr, er = (int(v) for v in np.unravel_index(mr.argmax(), mr.shape))
        dmap /= n
        cols, rws = dmap.mean(0), dmap.mean(1)
        seam = {"against": c["name"], "mean_abs_diff": round(float(dmap.mean()), 3),
                "column_peak_over_median": round(float(cols.max() / max(np.median(cols), 1e-6)), 2), "column_peak_x": int(cols.argmax()),
                "row_peak_over_median": round(float(rws.max() / max(np.median(rws), 1e-6)), 2), "row_peak_y": int(rws.argmax()),
                "frame_peak_over_median": round(max(per) / max(statistics.median(per), 1e-6), 2), "frame_peak": int(np.argmax(per)),
                "col_bands": cb, "col_elsewhere": cfloor, "col_elsewhere_p95": c95, "row_bands": rb, "row_elsewhere": rfloor,
                "row_elsewhere_p95": r95, "col_piece_max": round(float(mm[p, e]), 2), "col_piece_at": [e + K, p * SEG, 4 * fi],
                "col_any_frame_max": round(float(np.abs(sc).max()), 2), "row_piece_max": round(float(mr[pr, er]), 2),
                "row_piece_at": [pr * SEG, er + K], "row_any_frame_max": round(float(np.abs(sr).max()), 2)}  # fmt: skip
        del d, sc, sr
        # stills: five frames, default above arm
        idx = [0, n // 4, n // 2, 3 * n // 4, n - 1]
        fa, fb = rgb(ya, idx), rgb(yb, idx)
        sheet = Image.new("RGB", (5 * 448, 2 * 256))
        dr = ImageDraw.Draw(sheet)
        for row, (who, fr) in enumerate(((left, fa), (right, fb))):
            for col, i in enumerate(idx):
                sheet.paste(Image.fromarray(fr[col]).resize((448, 256), Image.LANCZOS), (col * 448, row * 256))
                dr.rectangle([col * 448, row * 256, col * 448 + 250, row * 256 + 13], fill=(0, 0, 0))
                dr.text((col * 448 + 3, row * 256 + 1), f"{who} {r['key']} frame {i}", fill=(255, 255, 255))
        sheet.save(S / f"{name}_look.png")
        for kind, size in (("face", 2), ("fur", 3)):
            w = window(r, kind)
            if not w:
                continue
            x0, y0, ww, hh = w
            sheet = Image.new("RGB", (5 * ww * size, 2 * hh * size))
            for row, fr in enumerate((fa, fb)):
                for col in range(5):
                    crop = Image.fromarray(fr[col][y0 : y0 + hh, x0 : x0 + ww]).resize((ww * size, hh * size), Image.LANCZOS)
                    sheet.paste(crop, (col * ww * size, row * hh * size))
            sheet.save(S / f"{name}_{kind}.png")
        # the place of the largest step at a border of the arm, in the frame where it is largest: 1:1 and 8x contrast
        fr4 = 4 * fi
        cx, cy = e + K, p * SEG + SEG // 2
        x0, y0 = min(max(cx - 64, 0), W - 128), min(max(cy - 64, 0), H - 128)
        ca, cb_ = la[fr4, y0 : y0 + 128, x0 : x0 + 128].astype(np.float32), lb[fr4, y0 : y0 + 128, x0 : x0 + 128].astype(np.float32)
        mid = float(ca.mean())
        tiles = [ca, cb_, np.clip((ca - mid) * 8 + 128, 0, 255), np.clip((cb_ - mid) * 8 + 128, 0, 255)]
        sheet = Image.new("RGB", (4 * 512, 512))
        dr = ImageDraw.Draw(sheet)
        for j, (t, who) in enumerate(zip(tiles, (left, right, left + " x8 contrast", right + " x8 contrast"))):
            sheet.paste(Image.fromarray(t.astype(np.uint8)).resize((512, 512), Image.NEAREST).convert("RGB"), (j * 512, 0))
            dr.rectangle([j * 512, 0, j * 512 + 330, 13], fill=(0, 0, 0))
            dr.text((j * 512 + 3, 1), f"{who} {r['key']} f{fr4} x{x0}+128 y{y0}+128, edge x={cx}", fill=(255, 255, 255))
        sheet.save(S / f"{name}_seam.png")
        ra, rb_ = rgb(ya, [fr4])[0], rgb(yb, [fr4])[0]
        by = min(max(cy - 128, 0), H - 256)
        centres = [(lo + hi) // 2 for lo, hi in ((COLS32[0], COLS32[1], COLS32[3]) if o32 else (COLS64[0], COLS64[2], COLS64[4]))]
        sheet = Image.new("RGB", (3 * 256, 2 * 256))
        dr = ImageDraw.Draw(sheet)
        for j, bx in enumerate(centres):
            for row, (fr, who) in enumerate(((ra, left), (rb_, right))):
                sheet.paste(Image.fromarray(fr[by : by + 256, bx - 128 : bx + 128]), (j * 256, row * 256))
                dr.rectangle([j * 256, row * 256, j * 256 + 200, row * 256 + 13], fill=(0, 0, 0))
                dr.text((j * 256 + 3, row * 256 + 1), f"{who} {r['key']} f{fr4} border x={bx}", fill=(255, 255, 255))
        sheet.save(S / f"{name}_borders.png")
        del ya, yb, la, lb
        put(seam, name, "seam", t0, have)  # written last: the pair is done


def swims(x):
    """Rule part 4 on one background row: (None, why) when the pair does not count, else (the clip is outside or not, '')."""
    if not x or not x.get("valid"):
        return None, "no valid background row"
    cd, ca = x["dense"].get("cam_px", 0), x["arm"].get("cam_px", 0)
    if min(cd, ca) < 0.5 or max(cd, ca) > 3 * min(cd, ca):
        return None, f"camera under 0.5 px a frame or over 3x apart (dense {cd:.2f}, clip {ca:.2f} px)"
    return bool(x.get("ratio_own", x.get("ratio_mean", 1)) - 1 > 0.5 or x["arm"]["static_frac"] < 0.7 * x["dense"]["static_frac"]), ""


def st_bg(recs, want_long, served_only=False):
    """Rule part 4: t990/bgstab.py on each control and each arm against the all-dense clip, one dense clip a run.
    served_only: only the served (ddds, default decode) clips of the 20-seed cells: the added cells' rows, made first."""
    (DEST / "bg").mkdir(exist_ok=True)
    out = DEST / "bg" / f"rows-{'10s' if want_long else '4s'}.jsonl"
    done, bad, todo = {x["label"] for x in rows(out)}, (DEST / "bg" / "failed.txt"), {}
    failed = set(bad.read_text().split()) if bad.exists() else set()
    for r, c, _ in pairs_of(recs):
        d = dense_of(r)
        if long(r) != want_long or not d.exists() or str(d) in failed:
            continue
        for x in (c, r):
            if x["name"] not in done and not (served_only and (x is r or not c["stem"].startswith("fl4-o64-"))):
                todo.setdefault(str(d), []).append(x["name"])
    for d, names in sorted(todo.items()):
        ds, clips = spath(Path(d).stem), [spath(n) for n in names]
        tick()
        t0, pf = time.time(), DATA / "tmp" / f"bg-{os.getpid()}.txt"
        pf.write_text("".join(f"{n} {ds} {q}\n" for n, q in zip(names, clips)))
        p = subprocess.run([sys.executable, "-I", str(HERE.parent / "t990" / "bgstab.py"), "--pairs", str(pf), "--out", str(out)],
                           capture_output=True, text=True)  # fmt: skip
        pf.unlink()
        print("bgstab", Path(d).name, names, "rc", p.returncode, f"{time.time() - t0:.0f} s", p.stderr[-300:], now(), flush=True)
        if p.returncode:
            with bad.open("a") as f:
                f.write(d + "\n")


def label(t):
    t = t.replace(":", " ").replace("'", "").replace(",", " ")
    return f"drawtext=text='{t}':x=10:y=8:fontsize=18:fontcolor=white:box=1:boxcolor=black@0.65:boxborderw=6"


def side(out, a, b, ta, tb, view, snd):
    """One playable pair (amendment 3): the lossless frames of two clips side by side, x264 veryfast crf 17, no sharpen."""
    fc = f"[0:v]{view},{label(ta)}[l];[1:v]{view},{label(tb)}[r];[l][r]hstack=inputs=2[v]"
    part, snd = out.with_suffix(".part.mp4"), (["-i", str(snd)] if snd and Path(snd).exists() else [])
    subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-y", "-threads", "2", "-i", str(EXP / f"{a['name']}.mp4"), "-threads", "2", "-i",
                    str(EXP / f"{b['name']}.mp4"), *snd, "-filter_complex_threads", "1", "-filter_complex", fc, "-map", "[v]",
                    *(["-map", "2:a?", "-c:a", "copy"] if snd else []), "-c:v", "libx264", "-preset", "veryfast", "-threads", "4", "-crf", "17",
                    "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(part)], check=True)  # fmt: skip
    part.rename(out)


def dddd_clips(recs, which):
    """(served ddds clip, all-dense dddd clip) of every seed of the 20-seed cell of that length ('4s' or '10s'; amendment 3)."""
    out = []
    for name in sorted(n for n, r in recs.items() if r["stem"] == f"fl4-o64-{which}"):
        d = recs.get(f"fl4-dense-{which}-{recs[name]['key']}")
        if d is not None:
            out.append((recs[name], d))
    return out


def st_dddd(recs, which):
    """The added cells (message id 2086): shimmer.py on the all-dense clip (dddd) and on the served clip (ddds, default
    decode) of each seed, then one playable pair a prompt (dddd left, ddds right): the seed where ddds is most above dddd."""
    have, ps = measured(), dddd_clips(recs, which)
    for c, d in ps:
        for x in (d, c):
            if (x["name"], "shimmer") in have:
                continue
            path = spath(x["name"])
            tick()
            t0 = time.time()
            m = run_tool("shimmer.py", path)[0]
            put({k: m[k] for k in ("frames", "shimmer", "shimmer_p90", "noise_rms", "detail")}, x["name"], "shimmer", t0, have)
    (DEST / "pairs").mkdir(exist_ok=True)
    for case in PROMPT:
        of = [(have[(c["name"], "shimmer")]["shimmer_p90"] / max(have[(d["name"], "shimmer")]["shimmer_p90"], 1e-9), c, d)
              for c, d in ps if c["case"] == case]  # fmt: skip
        if not of:
            continue
        ratio, c, d = max(of, key=lambda t: t[0])
        out = DEST / "pairs" / f"dddd-vs-ddds-{which}_{PROMPT[case]}_{c['key']}_dddd-left_ddds-right.mp4"
        if out.exists():
            continue
        tick()
        t = f"{PROMPT[case]} {c['key']}"
        side(out, d, c, f"all dense (dddd) {t}", f"served (ddds, 3 dense + 1 Sol) {t}", "scale=640:366", sound_of(c))
        print("pair", out, f"(ddds worst tenth {ratio:.2f} x dddd: the largest of {len(of)} {PROMPT[case]} seeds; sound of the ddds clip)", flush=True)


def st_stream(recs):
    """The stream export of every clip (the VBench list reads them): the clips of the pairs first, then the dense clips."""
    for r, c, _ in pairs_of(recs):
        spath(c["name"]), spath(r["name"])
    for n, r in sorted(recs.items()):
        spath(n)


def st_pairs(recs):
    """One playable pair a cell and prompt (default left, arm right, same frames): the pair with the lowest PSNR of that
    prompt; the whole frame at 640 px a side, and the centre 640x768 of each at 1:1. From the lossless copies, x264 veryfast
    crf 17 (amendment 3), with the clip's sound."""
    have, picks = measured(), []
    for cell, (_, _, need, _, left, right) in CELLS.items():
        ps = pairs_of(recs, cell)
        if len(ps) < int(os.environ.get("T1081_NEED") or need) or any((r["name"], "first") not in have for r, _, _ in ps):  # T1081_NEED: a test
            continue
        for case in PROMPT:
            of = [(have[(r["name"], "first")]["psnr_db"], r, c) for r, c, _ in ps if r["case"] == case]
            if not of:
                continue
            db, r, c = min(of, key=lambda t: t[0])
            for tag, view in (("", "scale=640:366"), ("_1to1-centre", "crop=640:768:352:0")):
                out = DEST / "pairs" / f"{cell}_{PROMPT[case]}_{r['key']}{tag}_default-left_arm-right.mp4"
                picks.append({"cell": cell, "prompt": PROMPT[case], "key": r["key"], "psnr_db": db, "of": len(of), "file": out.name})
                if out.exists():
                    continue
                tick()
                side(out, c, r, f"{left} {PROMPT[case]} {r['key']}", f"{right} {PROMPT[case]} {r['key']}", view, sound_of(r))
                print("pair", out, f"(lowest PSNR of {len(of)} {PROMPT[case]} pairs: {db} dB)", flush=True)
    if picks:
        (DEST / "pairs" / "picks.json").write_text(json.dumps(picks, indent=1))


def st_pages(recs):
    """For the look: pages of the pairs' stills, a cell at a time (which pair is where: pages/index.txt)."""
    from PIL import Image

    have, S, index = measured(), DEST / "pairs" / "stills", []
    P = S / "pages"
    P.mkdir(parents=True, exist_ok=True)

    def page(out, names, kind, across, per):
        for k in range(0, len(names), per):
            ims = [Image.open(q) for q in (S / f"{n}_{kind}.png" for n in names[k : k + per]) if q.exists()]
            if not ims:
                continue
            w, h = max(i.width for i in ims), max(i.height for i in ims)
            sheet = Image.new("RGB", (across * w, -(-len(ims) // across) * h))
            for j, im in enumerate(ims):
                sheet.paste(im.convert("RGB"), ((j % across) * w, (j // across) * h))
            f = P / f"{out}_{k // per + 1}.png"
            sheet.save(f)
            index.append(f"{f.name}: {kind}, {'top to bottom' if across == 1 else 'row by row'}: {' '.join(names[k : k + per])}")

    for cell in CELLS:
        ps = [r for r, _, _ in pairs_of(recs, cell) if (r["name"], "seam") in have]
        if not ps:
            continue
        names = [r["name"] for r in ps]
        by_step = [r["name"] for r in sorted(ps, key=lambda r: -max(have[(r["name"], "seam")]["col_bands"]))]
        by_db = sorted(ps, key=lambda r: have[(r["name"], "first")]["psnr_db"])
        page(f"{cell}_look", names, "look", 1, 4)
        page(f"{cell}_seam-largest-step", by_step[:4], "seam", 1, 4)
        page(f"{cell}_borders-largest-step", by_step[:8], "borders", 2, 8)
        page(f"{cell}_fur-lowest-psnr", [r["name"] for r in by_db if window(r)][:4], "fur", 1, 4)
        page(f"{cell}_face-lowest-psnr", [r["name"] for r in by_db if window(r, "face")][:3], "face", 1, 3)
    (P / "index.txt").write_text("\n".join(index) + "\n")
    print("pages", len(index), flush=True)


def lists():
    """vbench.list of the pairs' stream exports that are on disk (amendment 3); exit 4 while a clip of a pair has none yet."""
    recs, vb, late = records(), [], 0
    (DATA / "vb").mkdir(exist_ok=True)
    for r, c, _ in pairs_of(recs):
        for x in (c, r):
            if (STR / f"{x['name']}.mp4").exists():
                vb.append(f"{STR / (x['name'] + '.mp4')} {x['name']} {','.join(DIMS)} {DATA / 'vb' / (x['name'] + '.log')}")
            else:
                late += 1
    (DATA / "vbench.list.part").write_text("".join(x + "\n" for x in vb))
    (DATA / "vbench.list.part").rename(DATA / "vbench.list")
    print(f"lists: {len(vb)} clips for VBench, {late} more have no stream export yet", flush=True)
    sys.exit(4 if late else 0)


def vbench():
    out = {}
    for p in sorted((DATA / "vb").glob("*.log")):
        for line in p.read_text(errors="replace").splitlines():
            if line.startswith("VB "):
                with contextlib.suppress(ValueError):
                    out[p.stem] = json.loads(line[3:])
    return out


def mean(xs):
    xs = [x for x in xs if x is not None]
    return statistics.mean(xs) if xs else None


def pct(a, b):
    return None if a is None or not b else round(100.0 * (a / b - 1), 1)


def fm(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def span(v, nd=2):
    v = [x for x in v if x is not None]
    return f"{statistics.mean(v):.{nd}f} ({min(v):.{nd}f}-{max(v):.{nd}f})" if v else "-"


def split(r):
    """One served clip's parts in seconds (as task 1066's table1066.py)."""
    n, st = r["forwards"], r.get("step_s") or []
    flags, sec = (r.get("dense_steps") or [])[-n:], r.get("sections_s") or {}
    if len(st) != n or len(flags) != n:
        return None
    dense, sparse = [s for s, d in zip(st[1:], flags[1:]) if d], [s for s, d in zip(st[1:], flags[1:]) if not d]
    d = mean(dense)
    return {"clip": r["render_s"], "text": sec.get("encoder", 0.0), "frame": sec.get("vae_encode", 0.0), "setup": st[0] - d if d is not None else None,
            "dense": d, "dense_n": len(dense) + 1, "sparse": mean(sparse), "sparse_n": len(sparse), "other": sec.get("denoising", 0.0) - sum(st),
            "audio": sec.get("audio", 0.0), "vae": sec.get("vae", 0.0),
            "rest": r["render_s"] - sum(sec.get(k, 0.0) for k in ("encoder", "vae_encode", "denoising", "audio", "vae"))}  # fmt: skip


def speed(cell):
    """Decode seconds of the cell's timed decodes (control, arm, by clip) and the served clip's seconds and parts."""
    a, c, *_ = CELLS[cell]
    dec = {s: {} for s in (a, c)}
    for label in LABELS:
        for r in rows(DATA / "out" / f"{SHA}-{label}" / "decodes.jsonl"):
            if not r.get("warm_up") and "error" not in r and r.get("stem") in dec:
                dec[r["stem"]][key_of(r["name"])] = r
    if "lofi" in cell:
        ren = [r for r in rows(OLDOUT / "results.jsonl") if r["name"].startswith(f"fl4-ctl-{'10s' if '10s' in cell else '4s'}-")]
        src = "task 1066's clips at 8f79ff9811f4"
    else:
        lab, stem = ("o10", "fl4-10s") if "10s" in cell else ("o4", "fl4-4s")
        ren = [r for r in rows(DATA / "out" / f"{SHA}-{lab}" / "renders.jsonl") if r["name"].startswith(stem + "-")]
        src = f"this task's clips at {SHA}"
    ren = list({r["name"]: r for r in ren if not r.get("warm_up") and "error" not in r and "render_s" in r}.values())
    clips = []
    for r in ren:  # message id 2074: a stream sends a new prompt every clip; a job without prompt_reuse "0" ran with reuse on
        s = split(r)
        if s:
            s["reuse_on"] = float(r.get("prompt_reuse", "on") != "0")
            s["kept"] = float(bool(s["reuse_on"]) and s["text"] < KEPT_TEXT_S)
            clips.append(s)
    ran = mean([s["text"] for s in clips if not s["kept"]])  # the encoder where it ran in full, same job
    for s in clips:
        s["text_full"] = ran if s["kept"] and ran is not None else s["text"]
        s["clip_full"] = s["clip"] - s["text"] + s["text_full"]
    return dec[a], dec[c], clips, src


def judge():
    recs, have, vb = records(), measured(), vbench()
    bg = {x["label"]: x for f in ("rows-10s.jsonl", "rows-4s.jsonl") for x in rows(DEST / "bg" / f)}
    look = json.loads((HERE / "look.json").read_text()) if (HERE / "look.json").exists() else {}
    gap = (HERE / "gap.txt").read_text().strip().splitlines() if (HERE / "gap.txt").exists() else []
    whynot = {}

    def outside(r):
        """Rule 4 on one clip: None when the pair does not count, else True when the clip is outside."""
        name = r["name"]
        if not dense_of(r).exists():
            whynot[name] = "no all-dense clip of this prompt, seed and length"
            return None
        x, why = swims(bg.get(name))
        if x is None:
            whynot[name] = why
        return x

    verdict = {}
    lines = [EXPORT + ".",
             f"VAE decode cuts on Mystic stream clips (FastH3 task 1081). Judged {now()} {time.strftime('%Y-%m-%d', time.gmtime(time.time() - 8 * 3600))}.",
             f"Every row: Mystic 0.25 (v1tm025), start + last frame, 1344x768, 4 forwards, attention Sol (3 dense + 1 sparse forward), warm, blx04, ltx-rt {SHA}.",
             "Each arm against the default decode of the same latents: same seeds, frames, size and export. PSNR and the tile-border step are read "
             "on that export, so they hold the encoder's own loss on both sides; the lossless copies are kept and are not measured.",
             "rule: /home/smarton/fasth3/private/streaming/cuts/RULE.txt (written 19:02 PST 11-30 before any clip existed), with the method-only "
             f"amendment {DEST / 'AMENDMENT.txt'} (written 23:39 PST 11-30 before any clip of this task; its amendment 2, written 01:13 PST 12-01 "
             "before any clip was scored or any reference rendered, after message id 2074; its amendment 3, written 02:24 PST 12-01 before any clip "
             "was opened or scored, after message id 2086: the crf 17 export and the two dddd-vs-ddds cells). No limit was changed.",
             "Background reference (rule part 4): the all-dense 4-forward clip of the same prompt, seed, frames and length, not the 8-forward clip the "
             "rule names: no 8-forward clip was rendered in this task (message id 2074). A stream clip (ddds) differs from it in its last forward only.",
             "Whole-clip times: blx04 jobs 834 (10 s) and 843 (4 s) ran with prompt reuse on (the default then), and so did task 1066's clips; each such "
             "time is labelled and has the time with a full text encode on every clip beside it (a stream sends a new prompt every clip). "
             "Decode seconds are not touched by reuse.",
             "The 20 clips of a length share 4 start and last frames (3 prompts), so they vary by start noise only.",
             "The look (parts 8-9) was by AI on stills, not on playback.", ""]  # fmt: skip
    for which in ("4s", "10s"):
        lines += dddd(which, quiet=True) + [""]
    for cell, (astem, cstem, need, switch, left, right) in CELLS.items():
        prs = [(r, c) for r, c, _ in pairs_of(recs, cell)]
        da, dc, clips, src = speed(cell)
        both = sorted(set(da) & set(dc))
        sv = [dc[k]["decode_wall_s"] - da[k]["decode_wall_s"] for k in both]
        saved = round(mean(sv), 2) if sv else None
        prof = lambda d, f: [(d[k].get("decode_profile") or {}).get(f) for k in both]  # noqa: E731
        load1 = lambda d: mean([(d[k].get("host") or {}).get("load1") for k in both])  # noqa: E731
        cm = {k: mean([s[k] for s in clips]) for k in clips[0]} if clips else {}
        secs = "10 s (243 frames)" if "10s" in cell else "4 s (107 frames)"
        miss, notes, pend = [], [], []
        if both:
            notes.append(f"speed: video decode {span([dc[k]['decode_wall_s'] for k in both])} s -> {span([da[k]['decode_wall_s'] for k in both])} s over {len(both)} pairs "
                         f"(mean, min-max; one timed decode a clip after two untimed ones); saved {fm(saved)} s a clip (a pair: {fm(min(sv))} to {fm(max(sv))}); "
                         f"device part {span(prof(dc, 'device'))} -> {span(prof(da, 'device'))} s; joining of the chunks {span(prof(dc, 'readback_join'))} -> "
                         f"{span(prof(da, 'readback_join'))} s; host load1 {fm(load1(dc), 1)} / {fm(load1(da), 1)}; "
                         f"default decode equal to the served decode on {sum(1 for r, c in prs if c.get('same_as_served_decode'))} of "
                         f"{sum(1 for r, c in prs if c.get('same_as_served_decode') is not None)} clips")  # fmt: skip
        else:
            pend.append("decode seconds")
        if cm:
            arm_clip = None if saved is None else cm["clip_full"] - saved
            kept, on = [s for s in clips if s["kept"]], [s for s in clips if s["reuse_on"]]
            ran = [s["text"] for s in clips if not s["kept"]]
            how = (f"prompt reuse on: {len(kept)} of {len(clips)} clips took a kept text encode, {fm(mean([s['text'] for s in kept]))} s, the other "
                   f"{len(ran)} ran the encoder, {span(ran)} s" if kept else
                   "prompt reuse on, but every clip ran the encoder in full" if on else "prompt reuse off: every clip ran the encoder")  # fmt: skip
            notes.append(f"clip as timed ({src}; {how}): {span([s['clip'] for s in clips])} s over {len(clips)} clips; with a full text encode on every "
                         f"clip, as a stream with a new prompt a clip: {span([s['clip_full'] for s in clips])} s"
                         + (" (each kept encode replaced by the mean of the full encodes of the same job)" if kept else "")
                         + f"; with the arm {fm(arm_clip)} s (that time minus the decode seconds saved; the arm was not rendered again)")  # fmt: skip
            notes.append(f"reconcile (clip as timed, means{', prompt reuse on' if on else ''}): text {fm(cm['text'])} + frame encode {fm(cm['frame'])} + "
                         f"set-up {fm(cm['setup'])} + "
                         f"{cm['dense_n']:.0f} dense forwards x {fm(cm['dense'])} + {cm['sparse_n']:.0f} sparse x {fm(cm['sparse'])} + denoise other {fm(cm['other'])} + "
                         f"audio decode {fm(cm['audio'])} + video decode {fm(cm['vae'])} + rest {fm(cm['rest'])} = {fm(cm['clip'])} s "
                         f"(the residue of the sections is 'rest': {fm(cm['rest'])} s); with a full text encode a clip the text part is "
                         f"{fm(cm['text_full'])} s and the clip {fm(cm['clip_full'])} s")  # fmt: skip
            if "10s" in cell:
                notes.append(f"gap: 10 s clip {fm(cm['clip_full'])} s with a full text encode a clip ({fm(cm['clip'])} s as timed"
                             f"{', prompt reuse on' if on else ''}) against the 3.7 s target; this cut {fm(saved)} s; "
                             f"gap left with it {fm(None if arm_clip is None else arm_clip - 3.7)} s" + "".join("; " + g for g in gap))  # fmt: skip
            else:
                notes.append(f"gap: no target was set for the 4 s clip (the 3.7 s target is the 10 s clip's); this cut {fm(saved)} s of "
                             f"{fm(cm['clip_full'])} s (full text encode a clip)")  # fmt: skip

        def col(kind, field, who, only=None):
            return [have.get((x["name"], kind), {}).get(field) for x in ([r for r, _ in prs] if who == "arm" else [c for _, c in prs])
                    if only is None or x["case"] in only]  # fmt: skip

        def gate(num, what, kind, field, up_mean, up_one, only=None):
            a, c = col(kind, field, "arm", only), col(kind, field, "ctl", only)
            got = [(x, y) for x, y in zip(a, c) if x is not None and y is not None]
            if len(got) < len(a) or not got:
                pend.append(f"{num} {what}")
            if not got:
                return None
            pm, worst = pct(mean([x for x, _ in got]), mean([y for _, y in got])), max(pct(x, y) for x, y in got)
            if pm > up_mean or worst > up_one:
                miss.append(f"{num} {what}: mean {pm:+.1f}%, worst clip {worst:+.1f}% (limits +{up_mean}% / +{up_one}%)")
            return (f"{num} {what} mean {fm(mean([x for x, _ in got]), 3)} against {fm(mean([y for _, y in got]), 3)} ({pm:+.1f}%, worst clip {worst:+.1f}%; "
                    f"limits +{up_mean}% / +{up_one}%) on {len(got)} pairs")  # fmt: skip

        fp = [have.get((r["name"], "first")) for r, _ in prs]
        fp = [x for x in fp if x]
        if fp:
            notes.append(f"1 first pass (no gate): PSNR {fm(mean([x['psnr_db'] for x in fp]))} dB (a pair: {fm(min(x['psnr_db'] for x in fp))} to "
                         f"{fm(max(x['psnr_db'] for x in fp))}; lowest frame {fm(min(x['psnr_min_db'] for x in fp))}), PCC {fm(mean([x['pcc'] for x in fp]), 5)}, "
                         f"sound cosine {fm(mean([x['sound_cosine'] for x in fp]), 4)}, same decode input on {sum(bool(x['same_latents']) for x in fp)} of {len(fp)}")  # fmt: skip
            if min(x["psnr_db"] for x in fp) < 30:
                notes.append("  under 30 dB on a VAE arm: not the control's latents or a large change")
        if len(fp) < len(prs) or not fp:
            pend.append("1 first pass")
        notes += [x for x in (gate(2, "band F window (fur, hedgehog and owl)", "win", "F", 10, 25, ("4", "1")), gate(2, "band F whole frame", "whole", "F", 10, 25),
                              gate(3, "shimmer worst tenth", "shimmer", "shimmer_p90", 10, 25)) if x]  # fmt: skip
        da_, dc_ = mean(col("shimmer", "detail", "arm")), mean(col("shimmer", "detail", "ctl"))
        if da_ is not None and dc_:
            notes.append(f"3 detail {fm(da_)} against {fm(dc_)} ({pct(da_, dc_):+.1f}%; softer under -5%)")
            if pct(da_, dc_) < -5:
                miss.append(f"3 softer: detail {pct(da_, dc_):+.1f}%")
        oa, oc = [outside(r) for r, _ in prs], [outside(c) for _, c in prs]
        counted = [(x, y) for x, y in zip(oa, oc) if x is not None and y is not None]
        swim_keys = [r["key"] for (r, _), x, y in zip(prs, oa, oc) if x and y is False]
        nobg = [r for (r, c), x, y in zip(prs, oa, oc) if (x is None or y is None)]
        measured_bg = sum(1 for r, c in prs if r["name"] in bg and c["name"] in bg)
        if measured_bg < len(prs) or not prs:
            pend.append(f"4 background ({measured_bg} of {len(prs)} pairs measured)")
        why = {}
        for r in nobg:
            w = whynot.get(r["name"]) or whynot.get(f"{cstem}-{r['key']}") or "not measured"
            why.setdefault(re.sub(r" \(dense.*", "", w), []).append(r["key"])
        notes.append(f"4 background (each clip against the all-dense 4-forward clip of its prompt, seed, frames and length; amendment 2): {len(counted)} of {len(prs)} pairs count; "
                     f"arm outside on {sum(bool(x) for x, _ in counted)}, default decode outside on {sum(bool(y) for _, y in counted)}; swims on {len(swim_keys)}"
                     + ("; background part thin (under 5 of 20 pairs count)" if need == 20 and len(counted) < 5 else "")
                     + "".join(f"; not counted, {w}: {' '.join(ks)}" for w, ks in why.items()))  # fmt: skip
        rat = [(bg[r["name"]], bg[c["name"]]) for r, c in prs if (bg.get(r["name"]) or {}).get("valid") and (bg.get(c["name"]) or {}).get("valid")]
        if rat:
            ro = lambda x: x.get("ratio_own", x.get("ratio_mean"))  # noqa: E731
            notes.append(f"  bgstab over the {len(rat)} valid pairs, counted or not: swim ratio to dense, arm {span([ro(x) for x, _ in rat])} against default decode "
                         f"{span([ro(y) for _, y in rat])}; static share, arm {span([x['arm']['static_frac'] for x, _ in rat])} against "
                         f"{span([y['arm']['static_frac'] for _, y in rat])}; largest arm/default swim ratio on a pair "
                         f"{fm(max(ro(x) / max(ro(y), 1e-6) for x, y in rat), 3)}")  # fmt: skip
        if swim_keys:
            miss.append(f"4 swims on {', '.join(swim_keys)}")
        part = 0  # coordinator's plan of 03:40 PST 12-01: with 10 or more of the 20 seeds scored the cell is judged on those, labelled interim
        for d in DIMS:
            ok = [(x, y) for x, y in (((vb.get(r["name"]) or {}).get(d), (vb.get(c["name"]) or {}).get(d)) for r, c in prs) if x is not None and y is not None]
            if not ok or (len(ok) < len(prs) and len(ok) < 10):
                pend.append(f"5 VBench {d} ({len(ok)} of {len(prs)} pairs scored)")
                continue
            a, c = [x for x, _ in ok], [y for _, y in ok]
            p = 100.0 * (mean(a) / mean(c) - 1)
            some = f" on {len(ok)} of {len(prs)} seeds, the other {len(prs) - len(ok)} follow" if len(ok) < len(prs) else ""
            part = max(part, len(prs) - len(ok))
            notes.append(f"5 VBench {d}{some}: {fm(mean(a), 4)} against {fm(mean(c), 4)} ({p:+.2f}%; limit -1%)")
            if p < -1:
                miss.append(f"5 VBench {d} {p:+.2f}%{some}")
        sa, sc = [have.get((r["name"], "sound")) for r, _ in prs], [have.get((c["name"], "sound")) for _, c in prs]
        if all(sa) and all(sc) and sa:
            la, lc = mean([x["lufs"] for x in sa]), mean([x["lufs"] for x in sc])
            fa_, fc_ = mean([x["full_scale_pct"] for x in sa]), mean([x["full_scale_pct"] for x in sc])
            over = [r["key"] for (r, _), x, y in zip(prs, sa, sc) if (x["true_peak_dbfs"] or -99) > 0 and not (y["true_peak_dbfs"] or -99) > 0]
            same = sum(1 for x, y in zip(sa, sc) if x["pcm_crc32"] == y["pcm_crc32"] and x["samples"] == y["samples"])
            onefile = all(x["from"] == y["from"] for x, y in zip(sa, sc))
            notes.append(f"6 sound (the decode does not touch it): identical: {'yes' if same == len(sa) else 'no'} ({same} of {len(sa)} pairs, sample for sample"
                         + ("; the decode jobs' files carry no sound, both sides are the sound of task 1066's clip" if onefile else "")
                         + f"); {fm(la, 1)} LUFS against {fm(lc, 1)}; true peak max {fm(max((x['true_peak_dbfs'] or -99) for x in sa), 1)} against "
                         f"{fm(max((x['true_peak_dbfs'] or -99) for x in sc), 1)} dBTP; full-scale share {fm(fa_, 4)}% against {fm(fc_, 4)}%")  # fmt: skip
            if la is not None and lc is not None and abs(la - lc) > 3:
                miss.append(f"6 loudness {la - lc:+.1f} LU from the control")
            if over:
                miss.append(f"6 true peak above 0 dBTP on {', '.join(over)}")
            if fa_ is not None and fc_ is not None and fa_ - fc_ > 0.1:
                miss.append(f"6 full-scale share +{fa_ - fc_:.2f} points")
        else:
            pend.append("6 sound")
        ka, kc = col("kept", "last_db", "arm"), col("kept", "last_db", "ctl")
        if None in ka or None in kc or not ka:
            pend.append("7 frames kept")
        else:
            notes.append(f"7 frames kept: final frame {fm(mean(ka), 2)} dB against {fm(mean(kc), 2)} dB to the given last frame (limit 1 dB under); "
                         f"first frame {fm(mean(col('kept', 'start_db', 'arm')), 2)} against {fm(mean(col('kept', 'start_db', 'ctl')), 2)} dB")  # fmt: skip
            if mean(ka) < mean(kc) - 1:
                miss.append(f"7 final frame {mean(ka) - mean(kc):+.1f} dB under the control")
        sm = [have[(r["name"], "seam")] for r, _ in prs if (r["name"], "seam") in have]
        if sm:
            bands = np.mean([x["col_bands"] for x in sm], 0)
            where = "the arm's column borders" if "overlap" in cell else "the column borders (the same in both decodes)"
            notes.append(f"9 tile borders: step of arm minus default across {where}, mean over rows and clips {fm(float(bands.min()))}-{fm(float(bands.max()))} "
                         f"levels of 255 (elsewhere {fm(mean([x['col_elsewhere'] for x in sm]))}); across the row borders both decodes share "
                         f"{fm(float(np.mean([x['row_bands'] for x in sm], 0).max()))} (elsewhere {fm(mean([x['row_elsewhere'] for x in sm]))}); largest that stays in one "
                         f"64-row piece of one clip {fm(max(x['col_piece_max'] for x in sm))} at a column border, {fm(max(x['row_piece_max'] for x in sm))} in a 64-column piece "
                         f"at a row; mean |difference| {fm(mean([x['mean_abs_diff'] for x in sm]), 3)} levels")  # fmt: skip
        lk = look.get(cell)
        if lk:
            notes.append(f"8-9 look (by AI on stills, not on playback): {lk['note']}")
            if lk.get("miss"):
                miss.append(f"8-9 look: {lk['miss']}")
        else:
            pend.append("8-9 look")
        call = "MISS" if miss else ("PASS" if not pend and len(prs) == need else "OPEN")
        if part and call != "OPEN":
            call += f" (interim: VBench on {len(prs) - part} of {len(prs)} seeds, the other {part} follow)"
        if call == "PASS" and cell.startswith("overlap"):
            notes.append(f"proposal for the user's stream workers ({secs} Mystic stream clips, Sol 3 dense + 1 sparse): set {switch} in the worker environment (read when the "
                         f"model loads; default 64): video decode {fm(mean([dc[k]['decode_wall_s'] for k in both]))} -> {fm(mean([da[k]['decode_wall_s'] for k in both]))} s, "
                         f"{fm(saved)} s saved a clip. Off switch: unset the variable and load the worker again. Pairs: {DEST / 'pairs'} (64 left, 32 right). "
                         "Never a default of ours.")  # fmt: skip
            notes.append("open condition: the user's look at the pairs")
        elif call == "PASS":
            notes.append(f"a first result on {len(prs)} clips: a proposal for a wider check ({switch}; off switch: unset it), never a default")
        verdict[cell] = {"arm": astem, "control": cstem, "switch": switch, "n": len(prs), "need": need, "call": call, "miss": miss, "pending": pend,
                         "decode_saved_s": saved, "decode_s": mean([da[k]["decode_wall_s"] for k in both]), "control_decode_s": mean([dc[k]["decode_wall_s"] for k in both]),
                         "clip_s": cm.get("clip_full"), "clip_timed_s": cm.get("clip"), "clip_reuse_on": bool(cm.get("reuse_on")),
                         "notes": notes}  # fmt: skip
        lines += [f"cell {cell}: {switch} against the default decode, {secs}; {call} on {len(prs)} of {need} pairs"
                  + (f" (misses: {'; '.join(miss)})" if miss else "") + (f" (not yet measured: {', '.join(pend)})" if pend else ""),
                  *[f"  {x}" for x in notes],
                  "  a pair: clip | PSNR dB | decode s default -> arm | band F whole | band F window | shimmer worst tenth | detail | VBench subject, background, imaging | "
                  "background: swim ratio to dense, counted | final frame dB | border step"]  # fmt: skip
        for r, c in prs:
            g = lambda x, k, f: have.get((x["name"], k), {}).get(f)  # noqa: E731
            two = lambda k, f, nd=3: f"{fm(g(c, k, f), nd)} -> {fm(g(r, k, f), nd)}"  # noqa: E731
            vbs = ", ".join(f"{fm((vb.get(c['name']) or {}).get(d), 4)} -> {fm((vb.get(r['name']) or {}).get(d), 4)}" for d in DIMS)
            ro = lambda x: (bg.get(x["name"]) or {}).get("ratio_own", (bg.get(x["name"]) or {}).get("ratio_mean"))  # noqa: E731
            x, y = outside(r), outside(c)
            cnt = "not counted" if x is None or y is None else ("counted" + (", arm outside" if x else "") + (", default outside" if y else ""))
            sm_ = have.get((r["name"], "seam")) or {}
            lines.append(f"    {PROMPT[r['case']]} {r['key']} | {fm(g(r, 'first', 'psnr_db'))} | {fm((dc.get(r['key']) or {}).get('decode_wall_s'))} -> "
                         f"{fm((da.get(r['key']) or {}).get('decode_wall_s'))} | {two('whole', 'F')} | {two('win', 'F')} | {two('shimmer', 'shimmer_p90')} | "
                         f"{two('shimmer', 'detail', 2)} | {vbs} | {fm(ro(c), 3)} -> {fm(ro(r), 3)}, {cnt} | {two('kept', 'last_db', 2)} | "
                         f"{fm(max(sm_['col_bands']) if sm_ else None)}")  # fmt: skip
        lines.append("")
    (DEST / "verdict.json").write_text(json.dumps(verdict, indent=1))
    extra = (HERE / "table-end.txt").read_text().rstrip().splitlines() if (HERE / "table-end.txt").exists() else []
    (DEST / "TABLE.txt").write_text("\n".join(lines + extra) + "\n")
    print("\n".join(lines + extra))


def dddd(which, job="", quiet=False):
    """The added cell dddd-vs-ddds-<len>-20seeds (message id 2086; amendment 3): the served clip (ddds, default decode)
    against the all-dense clip (dddd) of the same seed. Writes dddd-vs-ddds-<len>.txt and .json, prints the note's text."""
    recs, have = records(), measured()
    bg = {x["label"]: x for x in rows(DEST / "bg" / f"rows-{which}.jsonl")}
    cell, rws = f"dddd-vs-ddds-{which}-20seeds", []
    ren = {r["name"]: r for r in rows(DATA / "out" / f"{SHA}-{'o10' if which == '10s' else 'o4'}" / "renders.jsonl")
           if not r.get("warm_up") and not r.get("error")}  # the served clip's own render record (its stage seconds)
    for c, d in dddd_clips(recs, which):
        s, t = have.get((c["name"], "shimmer")), have.get((d["name"], "shimmer"))
        if not s or not t:
            continue
        x = bg.get(c["name"]) or {}
        o, why = swims(x)
        sv = ren.get(f"fl4-{which}-{c['key']}") or {}
        den = lambda r: (r.get("sections_s") or {}).get("denoising")  # noqa: E731
        rws.append({"key": c["key"], "prompt": PROMPT[c["case"]], "dddd_p90": t["shimmer_p90"], "ddds_p90": s["shimmer_p90"],
                    "pct": pct(s["shimmer_p90"], t["shimmer_p90"]), "dddd_detail": t["detail"], "ddds_detail": s["detail"],
                    "bg_counts": o is not None, "bg_outside": o, "bg_why": why, "swim_ratio": x.get("ratio_own", x.get("ratio_mean")),
                    "cam_dddd": (x.get("dense") or {}).get("cam_px"), "cam_ddds": (x.get("arm") or {}).get("cam_px"),
                    "static_dddd": (x.get("dense") or {}).get("static_frac"), "static_ddds": (x.get("arm") or {}).get("static_frac"),
                    "denoise_dddd_s": den(d), "denoise_ddds_s": den(sv), "last_forward_dddd_s": (d.get("step_s") or [None])[-1],
                    "last_forward_ddds_s": (sv.get("step_s") or [None])[-1]})  # fmt: skip
    secs = "10 s (243 frames)" if which == "10s" else "4 s (107 frames)"
    if not rws:
        lines = [f"cell {cell}: served (ddds) against all dense (dddd), {secs}: not yet measured (its all-dense reference clips or their scores are not there yet)"]
        if not quiet:
            print("\n".join(lines))
        return lines
    n = len(rws)
    col = lambda k: [r[k] for r in rws]  # noqa: E731
    md, ms = mean(col("dddd_p90")), mean(col("ddds_p90"))
    above, over = [r for r in rws if r["ddds_p90"] > r["dddd_p90"]], [r for r in rws if r["ddds_p90"] > 1.25 * r["dddd_p90"]]
    below = [r for r in rws if r["ddds_p90"] < r["dddd_p90"]]
    counted, out_ = [r for r in rws if r["bg_counts"]], [r for r in rws if r["bg_outside"]]
    norow = [r for r in rws if r["swim_ratio"] is None]
    lim = pct(ms, md) > 10 or bool(over)
    dd, ds = mean(col("denoise_dddd_s")), mean(col("denoise_ddds_s"))
    cost = "-" if dd is None or ds is None else f"{dd - ds:+.2f}"
    sum_ = {"cell": cell, "n": n, "need": 20, "dddd_p90_mean": round(md, 4), "ddds_p90_mean": round(ms, 4), "ddds_over_dddd_pct": pct(ms, md),
            "ddds_above": len(above), "ddds_below": len(below), "ddds_over_25pct": [r["key"] for r in over], "over_shimmer_limit": lim,
            "bg_counted": len(counted), "bg_outside": [r["key"] for r in out_], "bg_no_row": len(norow),
            "denoise_dddd_s": dd, "denoise_ddds_s": ds, "scored": now(), "job": job, "rows": rws}  # fmt: skip
    lines = [f"cell {cell}: the served stream clip (ddds: 3 dense + 1 Sol sparse forward, default decode) against the all-dense 4-forward clip "
             f"(dddd, H3_SOL_DENSE_JOB=1) of the same prompt, seed, frames and length, {secs}; {n} of 20 seeds"
             + (f"; reference {job}" if job else "") + f"; scored {now()}. Reported numbers, no pass or miss of a cut (amendment 3).",
             f"  shimmer worst tenth (shimmer_p90 of /home/smarton/chat-run/shimmer.py on the x264 veryfast crf 17 export of each clip): dddd "
             f"{span(col('dddd_p90'), 3)}, ddds {span(col('ddds_p90'), 3)} (mean, min-max): the mean of ddds is {pct(ms, md):+.1f}% against dddd; ddds above "
             f"dddd on {len(above)} of {n} seeds, below on {len(below)}, above by more than 25% on {len(over)}"
             + (f" ({', '.join(r['key'] for r in over)})" if over else "")
             + f"; read by rule part 3 with dddd as the control (mean +10%, one clip +25%): ddds is {'over' if lim else 'within'} the shimmer limit against dddd",
             f"  detail: dddd {span(col('dddd_detail'))}, ddds {span(col('ddds_detail'))} ({pct(mean(col('ddds_detail')), mean(col('dddd_detail'))):+.1f}%)",
             f"  background (rule part 4, ddds against dddd): {len(counted)} of {n} pairs count (camera at least 0.5 px a frame in both and within 3x)"
             + (f"; ddds outside (swims) on {len(out_)}" + (f" ({', '.join(r['key'] for r in out_)})" if out_ else "")
                + f"; swim ratio of the counted pairs {span([r['swim_ratio'] for r in counted], 3)} (outside above 1.5)" if counted else "")
             + f"; swim ratio of all {n - len(norow)} measured pairs {span(col('swim_ratio'), 3)}" + (f"; no background row yet: {len(norow)}" if norow else ""),
             f"  denoise seconds a clip, from the jobs' records (4 forwards and set-up; text encode, frame encode and decode are the same work in both): "
             f"dddd {span(col('denoise_dddd_s'))}, ddds {span(col('denoise_ddds_s'))}: all dense costs {cost} s a clip; last forward dense "
             f"{span(col('last_forward_dddd_s'), 3)} s against Sol sparse {span(col('last_forward_ddds_s'), 3)} s",
             "  a seed: prompt key | shimmer worst tenth dddd -> ddds (ddds against dddd) | detail dddd -> ddds | camera px a frame dddd, ddds | "
             "swim ratio of ddds to dddd | static share dddd -> ddds | background"]  # fmt: skip
    for r in rws:
        b = "no row" if r["swim_ratio"] is None else ("not counted" if not r["bg_counts"] else "counted" + (", ddds outside" if r["bg_outside"] else ""))
        lines.append(f"    {r['prompt']} {r['key']} | {fm(r['dddd_p90'], 3)} -> {fm(r['ddds_p90'], 3)} ({r['pct']:+.1f}%) | {fm(r['dddd_detail'])} -> "
                     f"{fm(r['ddds_detail'])} | {fm(r['cam_dddd'])}, {fm(r['cam_ddds'])} | {fm(r['swim_ratio'], 3)} | {fm(r['static_dddd'], 3)} -> "
                     f"{fm(r['static_ddds'], 3)} | {b}")  # fmt: skip
    if quiet:
        return lines
    (DEST / f"dddd-vs-ddds-{which}.txt").write_text(EXPORT + ".\n" + "\n".join(lines) + "\n")
    (DEST / f"dddd-vs-ddds-{which}.json").write_text(json.dumps(sum_, indent=1))
    per = "; ".join(f"{r['prompt']} {r['key']} {fm(r['dddd_p90'], 3)}>{fm(r['ddds_p90'], 3)} bg {fm(r['swim_ratio'], 2)}"
                    + ("" if r["bg_counts"] else " nc") + (" OUT" if r["bg_outside"] else "") for r in rws)  # fmt: skip
    print(f"result: {cell} ({'reference ' + job + ', ' if job else ''}scored {now()}; CPU only, no new job): served ddds (3 dense + 1 Sol sparse forward) against "
          f"all-dense dddd on the same {n} seeds, {secs.split(' (')[0]}, each clip's x264 veryfast crf 17 export. Shimmer worst tenth (shimmer_p90), mean: dddd "
          f"{fm(md, 4)}, ddds {fm(ms, 4)} ({pct(ms, md):+.1f}%); ddds above dddd on {len(above)} of {n} seeds, below on {len(below)}, above by more than 25% "
          f"on {len(over)}; by the rule's shimmer limits with dddd as the control ddds is {'over' if lim else 'within'} the limit. Background measure: "
          f"{len(counted)} of {n} pairs count, ddds swims on {len(out_)}; swim ratio of ddds to dddd, mean {fm(mean(col('swim_ratio')), 3)} over the "
          f"{n - len(norow)} measured pairs (outside above 1.5). Denoise a clip: dddd {fm(dd)} s, ddds {fm(ds)} s (all dense {cost} s; dddd rendered with scoring on the host's other cores at 10 s). "
          f"Per seed (shimmer dddd>ddds, bg swim ratio, nc = pair not counted): {per}. Table: {DEST / f'dddd-vs-ddds-{which}.txt'}; playable pairs "
          f"(dddd left, ddds right, one a prompt): {DEST / 'pairs'}/dddd-vs-ddds-{which}_*.mp4")  # fmt: skip
    return lines


def brief():
    """One line a cell from verdict.json, for a note."""
    v = json.loads((DEST / "verdict.json").read_text())
    for cell, x in v.items():
        if len(sys.argv) > 2 and cell != sys.argv[2]:
            continue
        print(f"- {cell} ({x['switch']}, Sol 3 dense + 1 sparse): {x['call']} on {x['n']} of {x['need']} pairs; decode {fm(x['control_decode_s'])} -> {fm(x['decode_s'])} s, "
              f"saved {fm(x['decode_saved_s'])} s a clip of {fm(x['clip_s'])} s (full text encode a clip"
              + (f"; {fm(x.get('clip_timed_s'))} s as timed with prompt reuse on)" if x.get("clip_reuse_on") else ")")
              + (f"; misses: {'; '.join(x['miss'])}" if x["miss"] else "") + (f"; not yet measured: {', '.join(x['pending'])}" if x["pending"] else "")
              + "; " + "; ".join(n.strip() for n in x["notes"] if n[:1] in "12345678" or n.startswith(("proposal", "open condition", "a first result"))) + ".")  # fmt: skip


def work(stages):
    recs = records()
    todo = {"measure": st_measure, "frames": st_frames, "bg4": lambda r: st_bg(r, False), "bg10": lambda r: st_bg(r, True),
            "pairs": st_pairs, "pages": st_pages, "stream": st_stream, "dddd4": lambda r: st_dddd(r, "4s"), "dddd10": lambda r: st_dddd(r, "10s"),
            "bgd4": lambda r: st_bg(r, False, True), "bgd10": lambda r: st_bg(r, True, True)}  # fmt: skip
    s = None
    try:
        for s in stages:
            todo[s](recs)
    except More:
        print(f"slice over in {s} after {time.time() - T0:.0f} s", now(), flush=True)
        sys.exit(3)
    print(f"work {','.join(stages)}: nothing left", now(), flush=True)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    (DATA / "tmp").mkdir(exist_ok=True)
    DEST.mkdir(parents=True, exist_ok=True)
    os.chdir(DATA / "tmp")
    cmd = sys.argv[1]
    if cmd == "work":
        work((sys.argv[2] if len(sys.argv) > 2 else "measure,frames,bg4,bg10,pairs,pages").split(","))
    elif cmd == "dddd":
        dddd(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "")
    else:
        {"lists": lists, "judge": judge, "brief": brief}[cmd]()
