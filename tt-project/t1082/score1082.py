#!/usr/bin/env python3
"""t1082 scorer: the stacked cuts of drive_t1082.py (blx04 job labels s10, s4), each row beside the control of its
length (the ddds clip with the default decode). From t1081/score1081.py (tools and measures unchanged).
  harness/bin/fasth3-cpu $PY -I t1082/score1082.py work [stages]   the CPU stages; resumable; a slice of about 5 minutes,
        exit 3 = more left; stages: export,measure,frames,bg4,bg10,pairs,pages (default: all, in this order)
  ... lists     vbench.list for `fasth3-score --local --list`: the controls and the stack rows (arm@32);
                T1082_VB_ROWS=arm@32,arm@64 adds the rows of a smaller stack (rule part 5: at most 24 clips)
  ... judge     RULE.txt: verdict.json, TABLE.txt
  ... brief     one line a cell from verdict.json, for a note
Rows of a cell (RULE.txt): arm@64 (the forward cut alone), control@32 (the overlap cut alone), arm@32 (the stack: the call).
export (message 2086, AMENDMENT.txt 3): x264 veryfast crf 17, no sharpen, no scaling, made here (stage export) from the
crc-checked x264 qp 0 copies of the frames the VAE gave (export1082.py). Every playable clip, pair, measure and VBench
score is on that export; the all-dense references are re-exported the same way. Never ultrafast crf 20.
Rule: /home/smarton/fasth3/private/streaming/stack/RULE.txt (written 23:52 PST 11-30, before any clip of this task) and
AMENDMENT.txt beside it (02:12 PST 12-01, before any clip was scored or opened).
Writes only under /home/smarton/fasth3/private/streaming/stack and /home/smarton/fasth3/data/t1082."""
import contextlib
import io
import json
import math
import os
import re
import runpy
import shutil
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
DATA = Path(os.environ.get("T1082_DATA") or "/home/smarton/fasth3/data/t1082")  # T1082_DATA: a test's own folder
EXP = DATA / "exports"
DEST = Path(os.environ.get("T1082_DEST") or "/home/smarton/fasth3/private/streaming/stack")  # T1082_DEST: a test's own folder
PLAY = DEST / "clips"  # message 2086: the one export of every clip, measure and pair (x264 veryfast crf 17 from the lossless frames)
X264 = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-threads", "2"]
OLD = Path("/home/smarton/fasth3/data/t1066")  # task 1066's all-dense 10 s clips: read only
TOOLS = Path("/home/smarton/chat-run")
LABELS = ("s10", "s4")
W, H = 1344, 768
DIMS = ("subject_consistency", "background_consistency", "imaging_quality")
SERVED, TARGET = {"10s": 9.06, "4s": 3.92}, 3.7  # the clip as served on blx04 (seconds), the 10 s clip's target
PAIRS = (("4", 42), ("4", 43), ("1", 42), ("a", 6))
FWD = {"L": "dense at 896x512", "d": "dense", "s": "Sol sparse"}
# cell: clip length, the arm's name in the job, its forwards (L low-res dense, d dense, s Sol sparse). Message 2074 (00:06 PST 12-01): every clip is timed
# without prompt reuse (no repeated request is rendered, so "reuse" is off in every cell), and the arm ddss alone is a cell of its own.
CELLS = {
    "stack10-ldds": {"S": "10s", "arm": "ldds", "pattern": "Ldds", "reuse": False},
    "stack10-ldss": {"S": "10s", "arm": "ldss", "pattern": "Ldss", "reuse": False},
    "stack10-ddss": {"S": "10s", "arm": "ddss", "pattern": "ddss", "reuse": False},
    "stack4-dsss": {"S": "4s", "arm": "dsss", "pattern": "dsss", "reuse": False},
}  # fmt: skip
# from the chat agent's own stream runs (message 2074; data, not ours): one box is real time at 1344x768 only when a 10 s clip holds the device below
# about 9.3 s; answers need about 7 s; 0.35-0.6 s pass between clips
REALTIME, ANSWERS, BETWEEN = 9.3, 7.0, 0.6
ROWIDS = ("arm@64", "control@32", "arm@32")
PROMPT = {"4": "hedgehog", "1": "owl", "a": "alley-face"}
# tile borders of the decode in the frame (task 1066's seamcols.py): columns of overlap 32, of overlap 64, rows of both
COLS32 = ((208, 256), (416, 464), (640, 672), (864, 896), (1088, 1120))
COLS64 = ((176, 256), (352, 432), (528, 608), (704, 784), (896, 960), (1088, 1152))
ROWS = ((160, 256), (336, 416), (512, 592))
SEG, K = 64, 4
EXPORT = ("export: x264 veryfast crf 17, no sharpen, no scaling (the served stream recipe; message 2086), made by this task from the crc-checked "
          "lossless (x264 qp 0) copies of the frames the VAE gave. Every playable clip (clips/), every pair (pairs/, from the lossless frames of both "
          "clips, encoded once) and every measure and VBench score below is on that export; the all-dense references are re-exported the same way; "
          "one export a comparison; nothing here is ultrafast crf 20")  # fmt: skip
T0, SLICE = time.time(), float(os.environ.get("T1082_SLICE_S", "300"))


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


def stem_of(cell, rowid):
    who, o = rowid.split("@")
    return f"{CELLS[cell]['arm'] if who == 'arm' else 'ctl'}-{CELLS[cell]['S']}-o{o}"


def words(cell, rowid):
    """A row in words: its forwards and the decode's tile overlap."""
    who, o = rowid.split("@")
    return f"{CELLS[cell]['pattern'] if who == 'arm' else 'ddds'} overlap {o}"


def records():
    """The last good record of every kept clip whose lossless copy is there."""
    out = {}
    for label in LABELS:
        d = DATA / "out" / f"{SHA}-{label}"
        for r in rows(d / "results.jsonl"):
            if r.get("warm_up") or r.get("error") or "crc32" not in r or not (EXP / f"{r['name']}.mp4").exists():
                continue
            if os.environ.get("T1082_ONLY") and not re.search(os.environ["T1082_ONLY"], r["name"]):
                continue  # a test of the stages on a few clips
            r["key"] = key_of(r["name"])
            r["stem"], r["dir"], r["case"] = r["name"][: -len(r["key"]) - 1], d, r["key"][1:].split("-")[0]
            out[r["name"]] = r
    return out


def pairs_of(recs, only=None, rowids=ROWIDS):
    """(row, control, cell, row id) of every row clip on disk whose control is there: cell by cell, row by row, clip by clip.
    The 10 s control@32 row is in both 10 s cells; the stages measure a clip once."""
    out = []
    for cell in CELLS:
        if only and cell != only:
            continue
        for rowid in rowids:
            for case, seed in PAIRS:
                key = f"c{case}-s{seed}"
                r, c = recs.get(f"{stem_of(cell, rowid)}-{key}"), recs.get(f"{stem_of(cell, 'control@64')}-{key}")
                if r is not None and c is not None:
                    out.append((r, c, cell, rowid))
    return out


def long(r):
    return r["frames"] > 200


def window(r, kind="fur"):
    """RULE.txt parts 2 and 8: the fur window of cases 4 and 1, the face window of case a, as [x, y, w, h]."""
    if kind == "face":
        return [684, 372, 192, 192] if r["case"] == "a" else None
    return {"4": [288, 480, 96, 96], "1": [288, 384, 96, 96] if long(r) else [336, 384, 96, 96]}.get(r["case"])


def dense_of(r):
    """Rule part 4's reference, in the export of the rows: at 10 s task 1066's all-dense 8-forward clip of the prompt, seed
    and frames; at 4 s this task's control clip."""
    if long(r):
        return PLAY / f"ref-fl8-dense-{r['key']}.mp4"
    return PLAY / f"ctl-4s-o64-{r['key']}.mp4"


def dense4():
    """All-dense 4-forward (dddd) clips of the same case, seed and frames where one exists (task 1086's), by length and key:
    t1082/dense4.json {"10s": {"c4-s42": "<file>"}}. None on record: an empty table."""
    f = HERE / "dense4.json"
    return json.loads(f.read_text()) if f.exists() else {}


def refs():
    """The all-dense reference clips in the export of the rows, by the name their measures carry."""
    out = {f"ref-fl8-dense-c{c}-s{s}": OLD / "exports" / f"fl8-dense-c{c}-s{s}.mp4" for c, s in PAIRS}
    for S, m in dense4().items():
        out.update({f"ref-dddd-{S}-{k}": Path(p) for k, p in m.items()})
    return out


def encode(src, out, snd=None):
    """The one export: x264 veryfast crf 17 of src's frames as they are (no sharpen, no scaling), the sound copied in."""
    part = out.with_suffix(".part.mp4")
    subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-y", "-i", str(src), *(["-i", str(snd)] if snd else []), "-map", "0:v:0",
                    *(["-map", "1:a?", "-c:a", "copy"] if snd else ["-an"]), *X264, "-movflags", "+faststart", str(part)], check=True)  # fmt: skip
    part.rename(out)


def is_lossless(path):
    p = subprocess.run(["/usr/bin/ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=profile", "-of", "csv=p=0",
                        str(path)], capture_output=True, text=True)  # fmt: skip
    return "4:4:4 Predictive" in p.stdout


def st_export(recs):
    """AMENDMENT.txt 3: every kept clip's export from its lossless copy (checked by crc against the job's record first), and
    the all-dense references the same way (one that is not lossless is taken as its maker's export, and said so)."""
    PLAY.mkdir(exist_ok=True)
    done = {x["name"] for x in rows(PLAY / "index.jsonl")}

    def note(rec):
        with (PLAY / "index.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print("export", rec, flush=True)

    for r in recs.values():
        out = PLAY / f"{r['name']}.mp4"
        if r["name"] in done and out.exists():
            continue
        tick()
        t0 = time.time()
        lossless(r)
        encode(EXP / f"{r['name']}.mp4", out, sound_of(r))
        note({"name": r["name"], "from": str(EXP / f"{r['name']}.mp4"), "source_crc32": r["crc32"], "recipe": "x264 veryfast crf 17, no sharpen",
              "bytes": out.stat().st_size, "at": now(), "took_s": round(time.time() - t0, 1)})  # fmt: skip
    for name, src in refs().items():
        out = PLAY / f"{name}.mp4"
        if (name in done and out.exists()) or not src.exists():
            continue
        tick()
        t0, ll = time.time(), is_lossless(src)
        if ll:
            encode(src, out)
        else:
            shutil.copyfile(src, out)
        note({"name": name, "from": str(src), "recipe": "x264 veryfast crf 17, no sharpen" if ll else "as given (not a lossless copy: its maker's export)",
              "bytes": out.stat().st_size, "at": now(), "took_s": round(time.time() - t0, 1)})  # fmt: skip


def sound_of(r):
    """The file that holds the clip's sound: the decode's own /v1 export."""
    return r["dir"] / f"{r['name']}.mp4"


def lossless(r):
    """The clip's lossless copy checked against the crc of the frames the VAE gave."""
    raw = subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-threads", "2", "-i", str(EXP / f"{r['name']}.mp4"), "-f", "rawvideo",
                          "-pix_fmt", "yuv420p", "-"], capture_output=True, check=True).stdout  # fmt: skip
    if f"{zlib.crc32(raw):08x}" != r["crc32"]:
        sys.exit(f"{r['name']}: the lossless copy does not give the frames of the record (crc)")


def load(r):
    """The clip's frames from its export (x264 veryfast crf 17 of the crc-checked lossless copy): frames x (H*3/2*W)."""
    raw = subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-threads", "2", "-i", str(PLAY / f"{r['name']}.mp4"), "-f", "rawvideo",
                          "-pix_fmt", "yuv420p", "-"], capture_output=True, check=True).stdout  # fmt: skip
    y = np.frombuffer(raw, np.uint8).reshape(-1, W * H * 3 // 2)
    if len(y) != r["frames"]:
        sys.exit(f"{r['name']}: the export holds {len(y)} frames, the record {r['frames']}")
    return y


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
    """Rule parts 2, 3 and 6 on every clip of every row and control (the tools read the clip's export; the sound its own
    file), and shimmer on the all-dense references (AMENDMENT.txt 4)."""
    have = measured()
    for r, c, _, _ in pairs_of(recs):
        for x in (c, r):
            path, w = PLAY / f"{x['name']}.mp4", window(x)
            for kind in ("whole", "win", "shimmer", "sound"):
                if (x["name"], kind) in have or (kind == "win" and not w):
                    continue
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
    for name in refs():
        if (name, "shimmer") in have or not (PLAY / f"{name}.mp4").exists():
            continue
        tick()
        t0 = time.time()
        m = run_tool("shimmer.py", PLAY / f"{name}.mp4")[0]
        put({k: m[k] for k in ("frames", "shimmer", "shimmer_p90", "noise_rms", "detail")}, name, "shimmer", t0, have)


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
    """A row's frame work beside its control: first pass (rule 1), frames kept (7), the stills (control above row): five
    frames, fur or face crops. For a @32 row also rule 9's step of the row minus its own @64 row (the same latents) across
    the tile borders, the place of the largest border step at 1:1 and at 8x contrast, three border places at 1:1."""
    from PIL import Image, ImageDraw

    have, S = measured(), DEST / "pairs" / "stills"
    S.mkdir(parents=True, exist_ok=True)
    (DEST / "seams").mkdir(exist_ok=True)
    for r, c, cell, rowid in pairs_of(recs):
        name, o32 = r["name"], "-o32" in r["stem"]
        own = None if not o32 else (c if rowid == "control@32" else recs.get(name.replace("-o32-", "-o64-")))
        if (name, "first") in have and (not o32 or own is None or (name, "seam") in have):
            continue
        tick()
        t0, left, right = time.time(), "control ddds overlap 64", words(cell, rowid) + (" (stack)" if rowid == "arm@32" else "")
        ya, yb = load(c), load(r)
        la, lb = luma(ya), luma(yb)
        n = min(len(la), len(lb))
        idx = [0, n // 4, n // 2, 3 * n // 4, n - 1]
        if (name, "first") not in have:
            ps, acc = [], np.zeros(5)
            for i in range(n):
                ps.append(psnr(la[i], lb[i]))
                x, y = lb[i].astype(np.float64), la[i].astype(np.float64)
                acc += (x.sum(), y.sum(), (x * x).sum(), (y * y).sum(), (x * y).sum())
            k = n * H * W
            cov, vx, vy = acc[4] / k - acc[0] * acc[1] / k**2, acc[2] / k - (acc[0] / k) ** 2, acc[3] / k - (acc[1] / k) ** 2
            x, y = pcm(sound_of(r)).astype(np.float64), pcm(sound_of(c)).astype(np.float64)
            m = min(x.size, y.size)
            den = math.sqrt(float((x[:m] ** 2).sum()) * float((y[:m] ** 2).sum())) if m else 0
            for q, yq in ((c, ya), (r, yb)):
                if (q["name"], "kept") not in have:
                    put(kept(q, yq), q["name"], "kept", time.time(), have)
            # stills: five frames, control above row
            fa, fb = rgb(ya, idx), rgb(yb, idx)
            sheet = Image.new("RGB", (5 * 448, 2 * 256))
            dr = ImageDraw.Draw(sheet)
            for row, (who, fr) in enumerate(((left, fa), (right, fb))):
                for col, i in enumerate(idx):
                    sheet.paste(Image.fromarray(fr[col]).resize((448, 256), Image.LANCZOS), (col * 448, row * 256))
                    dr.rectangle([col * 448, row * 256, col * 448 + 290, row * 256 + 13], fill=(0, 0, 0))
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
            put({"psnr_db": round(statistics.mean(ps), 2), "psnr_min_db": min(ps), "identical_frames": sum(p == 99.0 for p in ps), "frames": n,
                 "pcc": round(float(cov / math.sqrt(vx * vy)), 5), "sound_cosine": round(float((x[:m] * y[:m]).sum()) / den, 4) if den else None,
                 "sound_identical": bool(x.size == y.size and np.array_equal(x, y)), "same_latents": r.get("latent_sha256") == c.get("latent_sha256"),
                 "against": c["name"]}, name, "first", t0, have)  # fmt: skip
        if own is None or (name, "seam") in have:
            continue
        # rule 9: the row minus its own @64 row (the same latents, two decodes)
        t0, oleft = time.time(), words(cell, rowid.replace("@32", "@64"))
        yo = ya if own is c else load(own)
        lo = luma(yo)
        if own.get("latent_sha256") != r.get("latent_sha256"):
            print(f"{name}: not the latents of {own['name']}", flush=True)
        ps, dmap, per = [], np.zeros((H, W), np.float64), []
        for i in range(n):
            ps.append(psnr(lo[i], lb[i]))
            dd = np.abs(lb[i].astype(np.float64) - lo[i].astype(np.float64))
            dmap += dd
            per.append(float(dd.mean()))
        # the step of row minus its @64 row across vertical and horizontal edges, every 4th frame
        d = lb[:n:4].astype(np.float32) - lo[:n:4].astype(np.float32)
        sc, sr = steps(d), steps(np.ascontiguousarray(d.transpose(0, 2, 1)))
        mc, mr = np.abs(sc.mean(0)), np.abs(sr.mean(0))  # the step that stays in place over time: pieces x edges
        qc, qr = mc.mean(0), mr.mean(0)
        np.savez_compressed(DEST / "seams" / f"{name}.npz", qc=qc, qr=qr, mc=mc, mr=mr)
        cb, cfloor, c95 = at_bands(qc, COLS32, COLS64)
        rb, rfloor, r95 = at_bands(qr, ROWS)
        mm = np.where(inside(mc.shape[1], COLS32)[None, :], mc, -1.0)
        p, e = (int(v) for v in np.unravel_index(mm.argmax(), mm.shape))
        fi = int(np.abs(sc[:, p, e]).argmax())
        pr, er = (int(v) for v in np.unravel_index(mr.argmax(), mr.shape))
        dmap /= n
        cols, rws = dmap.mean(0), dmap.mean(1)
        seam = {"against": own["name"], "own_psnr_db": round(statistics.mean(ps), 2), "own_psnr_min_db": min(ps),
                "same_latents": own.get("latent_sha256") == r.get("latent_sha256"), "mean_abs_diff": round(float(dmap.mean()), 3),
                "column_peak_over_median": round(float(cols.max() / max(np.median(cols), 1e-6)), 2), "column_peak_x": int(cols.argmax()),
                "row_peak_over_median": round(float(rws.max() / max(np.median(rws), 1e-6)), 2), "row_peak_y": int(rws.argmax()),
                "frame_peak_over_median": round(max(per) / max(statistics.median(per), 1e-6), 2), "frame_peak": int(np.argmax(per)),
                "col_bands": cb, "col_elsewhere": cfloor, "col_elsewhere_p95": c95, "row_bands": rb, "row_elsewhere": rfloor,
                "row_elsewhere_p95": r95, "col_piece_max": round(float(mm[p, e]), 2), "col_piece_at": [e + K, p * SEG, 4 * fi],
                "col_any_frame_max": round(float(np.abs(sc).max()), 2), "row_piece_max": round(float(mr[pr, er]), 2),
                "row_piece_at": [pr * SEG, er + K], "row_any_frame_max": round(float(np.abs(sr).max()), 2)}  # fmt: skip
        del d, sc, sr
        # the place of the largest step at a border of the row, in the frame where it is largest: 1:1 and 8x contrast
        fr4 = 4 * fi
        cx, cy = e + K, p * SEG + SEG // 2
        x0, y0 = min(max(cx - 64, 0), W - 128), min(max(cy - 64, 0), H - 128)
        ca, cb_ = lo[fr4, y0 : y0 + 128, x0 : x0 + 128].astype(np.float32), lb[fr4, y0 : y0 + 128, x0 : x0 + 128].astype(np.float32)
        mid = float(ca.mean())
        tiles = [ca, cb_, np.clip((ca - mid) * 8 + 128, 0, 255), np.clip((cb_ - mid) * 8 + 128, 0, 255)]
        sheet = Image.new("RGB", (4 * 512, 512))
        dr = ImageDraw.Draw(sheet)
        for j, (t, who) in enumerate(zip(tiles, (oleft, right, oleft + " x8 contrast", right + " x8 contrast"))):
            sheet.paste(Image.fromarray(t.astype(np.uint8)).resize((512, 512), Image.NEAREST).convert("RGB"), (j * 512, 0))
            dr.rectangle([j * 512, 0, j * 512 + 400, 13], fill=(0, 0, 0))
            dr.text((j * 512 + 3, 1), f"{who} {r['key']} f{fr4} x{x0}+128 y{y0}+128, edge x={cx}", fill=(255, 255, 255))
        sheet.save(S / f"{name}_seam.png")
        ra, rb_ = rgb(yo, [fr4])[0], rgb(yb, [fr4])[0]
        by = min(max(cy - 128, 0), H - 256)
        centres = [(lo_ + hi) // 2 for lo_, hi in (COLS32[0], COLS32[1], COLS32[3])]
        sheet = Image.new("RGB", (3 * 256, 2 * 256))
        dr = ImageDraw.Draw(sheet)
        for j, bx in enumerate(centres):
            for row, (fr, who) in enumerate(((ra, oleft), (rb_, right))):
                sheet.paste(Image.fromarray(fr[by : by + 256, bx - 128 : bx + 128]), (j * 256, row * 256))
                dr.rectangle([j * 256, row * 256, j * 256 + 250, row * 256 + 13], fill=(0, 0, 0))
                dr.text((j * 256 + 3, row * 256 + 1), f"{who} {r['key']} f{fr4} border x={bx}", fill=(255, 255, 255))
        sheet.save(S / f"{name}_borders.png")
        del ya, yb, yo, la, lb, lo
        put(seam, name, "seam", t0, have)  # written last: the row is done


def st_bg(recs, want_long):
    """Rule part 4: t990/bgstab.py. At 10 s each control and each row against task 1066's all-dense clip; at 4 s each row
    against this task's control clip. One reference clip a run."""
    (DEST / "bg").mkdir(exist_ok=True)
    out = DEST / "bg" / f"rows-{'10s' if want_long else '4s'}.jsonl"
    done, bad, todo = {x["label"] for x in rows(out)}, (DEST / "bg" / "failed.txt"), {}
    failed = set(bad.read_text().split()) if bad.exists() else set()
    for r, c, _, _ in pairs_of(recs):
        d = dense_of(r)
        if long(r) != want_long or not d.exists() or str(d) in failed:
            continue
        for x in (c, r) if want_long else (r,):
            if x["name"] not in done and x["name"] not in todo.get(str(d), []):
                todo.setdefault(str(d), []).append(x["name"])
    for d, names in sorted(todo.items()):
        tick()
        t0, pf = time.time(), DATA / "tmp" / f"bg-{os.getpid()}.txt"
        pf.write_text("".join(f"{n} {d} {PLAY / (n + '.mp4')}\n" for n in names))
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


def st_pairs(recs):
    """One playable pair a cell and clip (control left, the row right, same frames, labelled in the picture): the whole
    frame at 640 px a side (1280 px wide). From the lossless frames of both clips, encoded once as every export here
    (x264 veryfast crf 17, no sharpen), with the row's sound. Rows: the stack (arm@32);
    T1082_PAIR_ROWS=arm@32,arm@64,control@32 adds the smaller stacks of a cell that missed."""
    want, picks = (os.environ.get("T1082_PAIR_ROWS") or "arm@32").split(","), []
    (DEST / "pairs").mkdir(exist_ok=True)
    for r, c, cell, rowid in pairs_of(recs):
        if rowid not in want:
            continue
        what = "stack" if rowid == "arm@32" else rowid.replace("@", "")
        out = DEST / "pairs" / f"{cell}_{PROMPT[r['case']]}_{r['key']}_control-left_{what}-right.mp4"
        picks.append({"cell": cell, "row": rowid, "prompt": PROMPT[r["case"]], "key": r["key"], "file": out.name,
                      "left": c["name"], "right": r["name"]})  # fmt: skip
        if out.exists():
            continue
        tick()
        left, right = "control ddds overlap 64", ("stack " if rowid == "arm@32" else "") + words(cell, rowid)
        fc = (f"[0:v]scale=640:366,{label(left + ' ' + PROMPT[r['case']] + ' ' + r['key'])}[l];"
              f"[1:v]scale=640:366,{label(right + ' ' + PROMPT[r['case']] + ' ' + r['key'])}[r];[l][r]hstack=inputs=2[v]")  # fmt: skip
        part = out.with_suffix(".part.mp4")
        subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-y", "-i", str(EXP / f"{c['name']}.mp4"), "-i", str(EXP / f"{r['name']}.mp4"),
                        "-i", str(sound_of(r)), "-filter_complex_threads", "1", "-filter_complex", fc, "-map", "[v]", "-map", "2:a?",
                        *X264, "-c:a", "copy",
                        "-movflags", "+faststart", str(part)], check=True)  # fmt: skip
        part.rename(out)
        print("pair", out, flush=True)
    if picks:
        (DEST / "pairs" / "picks.json").write_text(json.dumps(picks, indent=1))


def st_pages(recs):
    """For the look: pages of the rows' stills, a cell and row at a time (which clip is where: pages/index.txt)."""
    from PIL import Image

    S, index = DEST / "pairs" / "stills", []
    P = S / "pages"
    P.mkdir(parents=True, exist_ok=True)

    def page(out, names, kind, across):
        ims = [Image.open(q) for q in (S / f"{n}_{kind}.png" for n in names) if q.exists()]
        if not ims:
            return
        w, h = max(i.width for i in ims), max(i.height for i in ims)
        sheet = Image.new("RGB", (across * w, -(-len(ims) // across) * h))
        for j, im in enumerate(ims):
            sheet.paste(im.convert("RGB"), ((j % across) * w, (j // across) * h))
        f = P / f"{out}.png"
        sheet.save(f)
        index.append(f"{f.name}: {kind}, {'top to bottom' if across == 1 else 'row by row'}: {' '.join(names)}")

    for cell in CELLS:
        for rowid in ROWIDS:
            ps = [r for r, _, _, rid in pairs_of(recs, cell) if rid == rowid]
            if not ps:
                continue
            tag = f"{cell}_{rowid.replace('@', '')}"
            page(f"{tag}_look", [r["name"] for r in ps], "look", 1)
            page(f"{tag}_fur", [r["name"] for r in ps if window(r)], "fur", 1)
            page(f"{tag}_face", [r["name"] for r in ps if window(r, "face")], "face", 1)
            page(f"{tag}_seam", [r["name"] for r in ps], "seam", 1)
            page(f"{tag}_borders", [r["name"] for r in ps], "borders", 2)
    (P / "index.txt").write_text("\n".join(index) + "\n")
    print("pages", len(index), flush=True)


def lists():
    """The VBench list: each cell's controls and stack rows (rule part 5), a clip once."""
    recs, vb, seen = records(), [], set()
    want = (os.environ.get("T1082_VB_ROWS") or "arm@32").split(",")
    (DATA / "vb").mkdir(exist_ok=True)
    for r, c, _, rowid in pairs_of(recs):
        for x in (c, r) if rowid in want else ():
            if x["name"] not in seen and (PLAY / f"{x['name']}.mp4").exists():
                seen.add(x["name"])
                vb.append(f"{PLAY / (x['name'] + '.mp4')} {x['name']} {','.join(DIMS)} {DATA / 'vb' / (x['name'] + '.log')}")
    if len(vb) > 24:
        sys.exit(f"lists: {len(vb)} clips, over the rule's 24")
    (DATA / "vbench.list.part").write_text("\n".join(vb) + "\n")
    (DATA / "vbench.list.part").rename(DATA / "vbench.list")
    print(f"lists: {len(vb)} clips for VBench", flush=True)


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


def renders():
    """The last good render record of every counted clip, by name (job folders s10 and s4)."""
    out = {}
    for lab in LABELS:
        for r in rows(DATA / "out" / f"{SHA}-{lab}" / "renders.jsonl"):
            if not (r.get("warm_up") or r.get("error") or "render_s" not in r or r["name"].startswith("warm_")):
                out[r["name"]] = r
    return out


def decodes():
    """The timed decode of every decode row, by name."""
    out = {}
    for lab in LABELS:
        for r in rows(DATA / "out" / f"{SHA}-{lab}" / "decodes.jsonl"):
            if not r.get("warm_up") and "error" not in r:
                out[r["name"]] = r
    return out


def split(r):
    """One rendered clip's parts in seconds: they add up to the clip, the residue of the sections is 'rest'."""
    st, sec = r.get("step_s") or [], r.get("sections_s") or {}
    if len(st) != r["forwards"]:
        return None
    return {"clip": r["render_s"], "text": sec.get("encoder", 0.0), "frame": sec.get("vae_encode", 0.0), **{f"f{i}": s for i, s in enumerate(st)},
            "other": sec.get("denoising", 0.0) - sum(st), "audio": sec.get("audio", 0.0), "vae": sec.get("vae", 0.0),
            "rest": r["render_s"] - sum(sec.get(k, 0.0) for k in ("encoder", "vae_encode", "denoising", "audio", "vae"))}  # fmt: skip


def judge():
    recs, have, vb, ren, dec = records(), measured(), vbench(), renders(), decodes()
    bg = {x["label"]: x for f in ("rows-10s.jsonl", "rows-4s.jsonl") for x in rows(DEST / "bg" / f)}
    look = json.loads((HERE / "look.json").read_text()) if (HERE / "look.json").exists() else {}
    gap = (HERE / "gap.txt").read_text().strip().splitlines() if (HERE / "gap.txt").exists() else []
    whynot, keys = {}, [f"c{c}-s{s}" for c, s in PAIRS]

    def outside(name):
        """Rule 4 on one clip against its reference: None when the pair does not count, else True when the clip is outside."""
        x = bg.get(name)
        if not x or not x.get("valid"):
            whynot[name] = "no valid background row"
            return None
        cd, ca = x["dense"].get("cam_px", 0), x["arm"].get("cam_px", 0)
        if min(cd, ca) < 0.5 or max(cd, ca) > 3 * min(cd, ca):
            whynot[name] = f"camera under 0.5 px a frame or over 3x apart (reference {cd:.2f}, clip {ca:.2f} px)"
            return None
        return bool(x.get("ratio_own", x.get("ratio_mean", 1)) - 1 > 0.5 or x["arm"]["static_frac"] < 0.7 * x["dense"]["static_frac"])

    def clip_s(cell, rowid):
        """The row's clip seconds by clip (the rule's speed part): a @64 row as rendered; a @32 row = that minus the decode
        seconds saved on the same latent."""
        who, o = rowid.split("@")
        a, S, out = (CELLS[cell]["arm"] if who == "arm" else "ctl"), CELLS[cell]["S"], {}
        for k in keys:
            r, d64, d32 = ren.get(f"{a}-{S}-{k}"), dec.get(f"{a}-{S}-o64-{k}"), dec.get(f"{a}-{S}-o32-{k}")
            if r and (o == "64" or (d64 and d32)):
                out[k] = r["render_s"] - ((d64["decode_wall_s"] - d32["decode_wall_s"]) if o == "32" else 0.0)
        return out

    def reuse_of(a):
        """A 10 s arm's repeated request: (seconds saved on the whole clip, on the prompt encode, a sentence)."""
        f = DATA / "out" / f"{SHA}-s10" / f"{a}-10s-reuse-c4-s42.json"
        if not f.exists():
            return None, None, "prompt reuse: the repeated request was not rendered"
        j = json.loads(f.read_text())
        base = ren.get(j["no_reuse_clip"])
        if not base:
            return None, None, "prompt reuse: the clip without reuse has no record"
        same, hit = j.get("same_as_no_reuse") or {}, j.get("prompt_reuse_hit")
        d, e = base["render_s"] - j["render_s"], base["sections_s"].get("encoder", 0) - j["sections_s"].get("encoder", 0)
        txt = (f"prompt reuse (hedgehog c4-s42 as a repeated request, forwards as run {j.get('pattern_ran')}): clip {fm(base['render_s'], 3)} -> "
               f"{fm(j['render_s'], 3)} s ({d:+.2f} s saved; prompt encode {fm(base['sections_s'].get('encoder'), 3)} -> "
               f"{fm(j['sections_s'].get('encoder'), 3)} s); reuse line in the log: {'yes' if hit else 'no'}; latents, frames and sound equal to the "
               f"clip without reuse: {'yes' if same and all(same.values()) else 'no ' + json.dumps(same)}")  # fmt: skip
        ok = bool(hit and same and all(same.values()))
        return (d if ok else None), (e if ok else None), txt + ("" if ok else "; left out of the stack's time")

    def judge_row(cell, rowid):
        prs = [(r, c) for r, c, _, rid in pairs_of(recs, cell) if rid == rowid]
        miss, pend, notes = [], [], []
        if len(prs) < len(PAIRS):
            pend.append(f"clips ({len(prs)} of {len(PAIRS)} on disk)")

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
                    f"limits +{up_mean}% / +{up_one}%) on {len(got)} clips")  # fmt: skip

        fp = [x for x in (have.get((r["name"], "first")) for r, _ in prs) if x]
        if fp:
            notes.append(f"1 first pass (no gate): PSNR {fm(mean([x['psnr_db'] for x in fp]))} dB (a clip: {fm(min(x['psnr_db'] for x in fp))} to "
                         f"{fm(max(x['psnr_db'] for x in fp))}; lowest frame {fm(min(x['psnr_min_db'] for x in fp))}), PCC {fm(mean([x['pcc'] for x in fp]), 5)}, "
                         f"sound cosine {fm(mean([x['sound_cosine'] for x in fp]), 4)}, same latents as the control on {sum(bool(x['same_latents']) for x in fp)} of {len(fp)}")  # fmt: skip
        if len(fp) < len(prs) or not fp:
            pend.append("1 first pass")
        sm = [have[(r["name"], "seam")] for r, _ in prs if (r["name"], "seam") in have]
        if "@32" in rowid:
            if sm:
                low = min(x["own_psnr_db"] for x in sm)
                notes.append(f"1 the decode against its own @64 row (same latents on {sum(bool(x['same_latents']) for x in sm)} of {len(sm)}): PSNR "
                             f"{fm(mean([x['own_psnr_db'] for x in sm]))} dB (a clip: {fm(low)} to {fm(max(x['own_psnr_db'] for x in sm))})"
                             + ("; under 30 dB: not the control's latents or a large change" if low < 30 else ""))  # fmt: skip
            if len(sm) < len(prs) or not sm:
                pend.append("9 border step")
        notes += [x for x in (gate(2, "band F window (fur, hedgehog and owl)", "win", "F", 10, 25, ("4", "1")), gate(2, "band F whole frame", "whole", "F", 10, 25),
                              gate(3, "shimmer worst tenth", "shimmer", "shimmer_p90", 10, 25)) if x]  # fmt: skip
        da_, dc_ = mean(col("shimmer", "detail", "arm")), mean(col("shimmer", "detail", "ctl"))
        if da_ is not None and dc_:
            notes.append(f"3 detail {fm(da_)} against {fm(dc_)} ({pct(da_, dc_):+.1f}%; softer under -5%)")
            if pct(da_, dc_) < -5:
                miss.append(f"3 softer: detail {pct(da_, dc_):+.1f}%")
        ten = CELLS[cell]["S"] == "10s"
        oa = [outside(r["name"]) for r, _ in prs]
        oc = [outside(c["name"]) for _, c in prs] if ten else [False] * len(prs)
        counted = [(x, y) for x, y in zip(oa, oc) if x is not None and y is not None]
        swims = [r["key"] for (r, _), x, y in zip(prs, oa, oc) if x and y is False]
        measured_bg = sum(1 for r, c in prs if r["name"] in bg and (not ten or c["name"] in bg))
        if measured_bg < len(prs) or not prs:
            pend.append(f"4 background ({measured_bg} of {len(prs)} clips measured)")
        why = {}
        for (r, c), x, y in zip(prs, oa, oc):
            if x is None or y is None:
                w = whynot.get(r["name"] if x is None else c["name"]) or "not measured"
                why.setdefault(re.sub(r" \(reference.*", "", w), []).append(r["key"])
        ref = "task 1066's all-dense 8-forward clip of its prompt, seed, frames and length" if ten else "this task's control clip of the same seed"
        notes.append(f"4 background (each clip against {ref}): {len(counted)} of {len(prs)} pairs count; row outside on {sum(bool(x) for x, _ in counted)}"
                     + (f", control outside on {sum(bool(y) for _, y in counted)}" if ten else "") + f"; swims on {len(swims)}"
                     + "".join(f"; not counted, {w}: {' '.join(ks)}" for w, ks in why.items()))  # fmt: skip
        ro = lambda n: (bg.get(n) or {}).get("ratio_own", (bg.get(n) or {}).get("ratio_mean"))  # noqa: E731
        val = [(bg[r["name"]], bg.get(c["name"])) for r, c in prs if (bg.get(r["name"]) or {}).get("valid")]
        if val:
            notes.append(f"  bgstab over the {len(val)} valid clips, counted or not: swim ratio to the reference {span([x.get('ratio_own', x.get('ratio_mean')) for x, _ in val])}"
                         + (f" (control {span([ro(c['name']) for _, c in prs])})" if ten else "")
                         + f"; static share {span([x['arm']['static_frac'] for x, _ in val])} against the reference's {span([x['dense']['static_frac'] for x, _ in val])}")  # fmt: skip
        if swims:
            miss.append(f"4 swims on {', '.join(swims)}")
        scored = sum(1 for r, c in prs if r["name"] in vb and c["name"] in vb)
        if scored < len(prs) or not prs:
            pend.append(f"5 VBench ({scored} of {len(prs)} clips scored" + ("" if rowid == "arm@32" else "; by the rule only the control and the stack row are, a smaller stack only if its cell misses") + ")")
        else:
            for d in DIMS:
                a, c = [(vb.get(r["name"]) or {}).get(d) for r, _ in prs], [(vb.get(c["name"]) or {}).get(d) for _, c in prs]
                if None in a or None in c:
                    pend.append(f"5 VBench {d}")
                    continue
                p = 100.0 * (mean(a) / mean(c) - 1)
                notes.append(f"5 VBench {d} {fm(mean(a), 4)} against {fm(mean(c), 4)} ({p:+.2f}%; limit -1%)")
                if p < -1:
                    miss.append(f"5 VBench {d} {p:+.2f}%")
        sa, sc = [have.get((r["name"], "sound")) for r, _ in prs], [have.get((c["name"], "sound")) for _, c in prs]
        if all(sa) and all(sc) and sa:
            la, lc = mean([x["lufs"] for x in sa]), mean([x["lufs"] for x in sc])
            fa_, fc_ = mean([x["full_scale_pct"] for x in sa]), mean([x["full_scale_pct"] for x in sc])
            over = [r["key"] for (r, _), x, y in zip(prs, sa, sc) if (x["true_peak_dbfs"] or -99) > 0 and not (y["true_peak_dbfs"] or -99) > 0]
            same = sum(1 for x, y in zip(sa, sc) if x["pcm_crc32"] == y["pcm_crc32"] and x["samples"] == y["samples"])
            notes.append(f"6 sound: the control's waveform on {same} of {len(sa)} clips; {fm(la, 1)} LUFS against {fm(lc, 1)}; true peak max "
                         f"{fm(max((x['true_peak_dbfs'] or -99) for x in sa), 1)} against {fm(max((x['true_peak_dbfs'] or -99) for x in sc), 1)} dBTP; "
                         f"full-scale share {fm(fa_, 4)}% against {fm(fc_, 4)}%")  # fmt: skip
            if la is not None and lc is not None and abs(la - lc) > 3:
                miss.append(f"6 loudness {la - lc:+.1f} LU from the control")
            if over:
                miss.append(f"6 true peak above 0 dBTP on {', '.join(over)}")
            if fa_ is not None and fc_ is not None and fa_ - fc_ > 0.1:
                miss.append(f"6 full-scale share +{fa_ - fc_:.2f} points")
        else:
            pend.append("6 sound")
        for f, what in (("last_db", "final"), ("start_db", "first")):
            ka, kc = col("kept", f, "arm"), col("kept", f, "ctl")
            if None in ka or None in kc or not ka:
                pend.append(f"7 frames kept ({what} frame)")
            else:
                notes.append(f"7 frames kept: {what} frame {fm(mean(ka), 2)} dB against {fm(mean(kc), 2)} dB to the given {'last' if what == 'final' else 'start'} frame (limit 1 dB under)")
                if mean(ka) < mean(kc) - 1:
                    miss.append(f"7 {what} frame {mean(ka) - mean(kc):+.1f} dB under the control")
        if sm:
            bands = np.mean([x["col_bands"] for x in sm], 0)
            notes.append(f"9 tile borders: step of the row minus its own @64 row across the overlap-32 column borders, mean over rows and clips "
                         f"{fm(float(bands.min()))}-{fm(float(bands.max()))} levels of 255 (away from the borders {fm(mean([x['col_elsewhere'] for x in sm]))}, 95th centile "
                         f"{fm(mean([x['col_elsewhere_p95'] for x in sm]))}); across the row borders both decodes share {fm(float(np.mean([x['row_bands'] for x in sm], 0).max()))} "
                         f"(elsewhere {fm(mean([x['row_elsewhere'] for x in sm]))}); largest that stays in one 64-row piece of one clip {fm(max(x['col_piece_max'] for x in sm))}; "
                         f"mean |difference| {fm(mean([x['mean_abs_diff'] for x in sm]), 3)} levels")  # fmt: skip
        lk = look.get(f"{cell}/{rowid}")
        if lk:
            notes.append(f"8-9 look (by AI on stills, not on playback): {lk['note']}")
            if lk.get("miss"):
                miss.append(f"8-9 look: {lk['miss']}")
        else:
            pend.append("8-9 look")
        call = "MISS" if miss else ("UNCLEAR" if pend else "PASS")
        return {"row": rowid, "stem": stem_of(cell, rowid), "n": len(prs), "call": call, "miss": miss, "pending": pend, "notes": notes}, prs

    verdict, stack_s = {}, {}
    lines = [EXPORT + ".",
             "All times in this table are WITHOUT prompt reuse: every counted clip was rendered with MINIMAX_H3_PROMPT_REUSE=0 in its request env (a real stream "
             "sends a new prompt every clip), and no repeated request with reuse on was rendered.",
             f"Stacked cuts on Mystic stream clips (FastH3 task 1082). Judged {now()} {time.strftime('%Y-%m-%d', time.gmtime(time.time() - 8 * 3600))}.",
             f"Every row: Mystic 0.25 (v1tm025), start + last frame (fl2v), 1344x768, 4 forwards, warm, blx04, ltx-rt {SHA}; 4 clips a row (3 prompts: hedgehog "
             "c4 seeds 42 and 43, owl c1 seed 42, alley face ca seed 6).",
             "Forwards, in order: L = dense at 896x512 (low-res first forward), d = dense at full size, s = Sol sparse. The control is ddds with the default decode "
             "(tile overlap 64), rendered in the same job and model load as the rows (a cell says so where a clip was not, and leaves it out of its times).",
             "Rows of a cell: arm@64 = the forward cut alone; control@32 = the overlap cut alone (the control's latents, decoded with overlap 32); arm@32 = the stack "
             "(the cell's call). Like for like: same job, seeds, frames, size and export; a @32 row is a second decode of its @64 row's latents.",
             "rule: /home/smarton/fasth3/private/streaming/stack/RULE.txt (written 23:52 PST 11-30, before any clip of this task; not changed since) with "
             "AMENDMENT.txt beside it (02:12 PST 12-01, after the 10 s clips were rendered and timed and before any clip was scored or opened: the export of "
             "message 2086, shimmer against all dense, and message 2074's cells and times without prompt reuse). No limit changed.",
             "Seconds are device seconds of the pipeline call in this task's driver (export not included); its control is beside the served clip "
             f"({SERVED['10s']} s at 10 s, {SERVED['4s']} s at 4 s on blx04) in each cell.",
             "The look (parts 8-9) was by AI on stills, not on playback. A PASS is a proposal for the user's own stream worker on 4 clips, never a default.", ""]  # fmt: skip
    for cell, C in CELLS.items():
        S, a = C["S"], C["arm"]
        unreach = DATA / "out" / f"{SHA}-{'s10' if S == '10s' else 's4'}" / f"{a}-{S}.unreachable"
        res = {rid: judge_row(cell, rid) for rid in ROWIDS}
        main = res["arm@32"][0]
        ctl, t64, t32, c32 = ({k: ren[f"ctl-{S}-{k}"]["render_s"] for k in keys if f"ctl-{S}-{k}" in ren}, clip_s(cell, "arm@64"),
                              clip_s(cell, "arm@32"), clip_s(cell, "control@32"))  # fmt: skip
        both = [k for k in keys if k in ctl and k in t32]
        notes, sp = [], {}
        # like for like: a clip whose control was rendered in another job (another model load) is left out of the cell's times
        apart = sorted(k for k in both if ren[f"ctl-{S}-{k}"].get("job") != ren.get(f"{a}-{S}-{k}", {}).get("job"))
        if apart:
            notes.append(f"NOT like for like in time: {len(apart)} of {len(both)} clips ({' '.join(apart)}) were rendered in another job and model load than their control "
                         f"(a job that ran out of time resumes in the next); they are left out of the times below. Their pictures are judged as the others'.")  # fmt: skip
            both = [k for k in both if k not in apart]
        ran = sorted({ren[f"{a}-{S}-{k}"].get("pattern_ran") for k in keys if f"{a}-{S}-{k}" in ren})
        ranc = sorted({ren[f"ctl-{S}-{k}"].get("pattern_ran") for k in keys if f"ctl-{S}-{k}" in ren})
        env = next((ren[f"{a}-{S}-{k}"].get("per_request_env") for k in keys if f"{a}-{S}-{k}" in ren), None)
        if ran:
            notes.append(f"forwards as run, from each clip's record: control {' '.join(ranc)} ({', '.join(FWD[x] for x in ranc[0])}); arm {' '.join(ran)} "
                         f"({', '.join(FWD[x] for x in ran[0])}); request env of the arm: {json.dumps(env)}")  # fmt: skip
        if unreach.exists():
            notes.append(f"the arm could not be reached by request env: {unreach.read_text().strip()}")
        if both:
            m = lambda d: mean([d[k] for k in both])  # noqa: E731
            sp = {"control": m(ctl), "arm@64": mean([t64[k] for k in both if k in t64]), "control@32": mean([c32[k] for k in both if k in c32]), "arm@32": m(t32)}
            notes.append(f"speed, device seconds a clip over {len(both)} clips (mean, min-max): control {span([ctl[k] for k in both])}; arm@64 "
                         f"{span([t64[k] for k in both if k in t64])}; control@32 {span([c32[k] for k in both if k in c32])}; arm@32 (the stack) {span([t32[k] for k in both])} "
                         f"= its @64 clip minus the decode seconds saved on the same latent; saved by the stack {fm(sp['control'] - sp['arm@32'])} s a clip "
                         f"(a clip: {fm(min(ctl[k] - t32[k] for k in both))} to {fm(max(ctl[k] - t32[k] for k in both))})")  # fmt: skip
            dv = lambda o, f: [(dec.get(f"{a}-{S}-o{o}-{k}", {}).get("decode_profile") or {}).get(f) for k in both]  # noqa: E731
            dw = lambda o: [dec[f"{a}-{S}-o{o}-{k}"]["decode_wall_s"] for k in both if f"{a}-{S}-o{o}-{k}" in dec]  # noqa: E731
            notes.append(f"  video decode of the arm's latents (one timed decode a clip after two untimed ones): overlap 64 {span(dw(64))} s -> overlap 32 {span(dw(32))} s; "
                         f"device part {span(dv(64, 'device'))} -> {span(dv(32, 'device'))} s; joining of the chunks {span(dv(64, 'readback_join'))} -> "
                         f"{span(dv(32, 'readback_join'))} s; host load1 {fm(mean([(dec.get(f'{a}-{S}-o32-{k}', {}).get('host') or {}).get('load1') for k in both]), 1)}")  # fmt: skip
            for who, nm in (("control", "ctl"), ("arm", a)):
                sl = [s for s in (split(ren[f"{nm}-{S}-{k}"]) for k in both if f"{nm}-{S}-{k}" in ren) if s]
                if sl:
                    cm, pat = {k: mean([s[k] for s in sl]) for k in sl[0]}, (ranc if who == "control" else ran)[0]
                    fw = " + ".join(f"forward {i + 1} ({pat[i]}) {fm(cm[f'f{i}'])}" for i in range(len(pat)))
                    notes.append(f"  reconcile ({who} as rendered, means): prompt encode {fm(cm['text'])} + frame encode {fm(cm['frame'])} + {fw} + denoise other "
                                 f"{fm(cm['other'])} + audio decode {fm(cm['audio'])} + video decode {fm(cm['vae'])} + rest {fm(cm['rest'])} = {fm(cm['clip'])} s "
                                 f"(residue of the sections: 'rest' {fm(cm['rest'])} s; the first forward holds the stage's set-up)")  # fmt: skip
            dirty = [n for n in (f"{x}-{S}-{k}" for x in ("ctl", a) for k in both) if n in ren and (ren[n].get("trace_captures") or ren[n].get("cache_misses"))]
            if dirty:
                notes.append(f"  not steady (a trace capture or a program cache miss in the kept clip): {' '.join(dirty)}")
            stack = sp["arm@32"]
            if C["reuse"]:
                d, e, txt = reuse_of(a)
                notes.append("  " + txt)
                if d is not None:
                    stack -= d
                    notes.append(f"  the stack with prompt reuse (a chain clip repeats its prompt): {fm(sp['arm@32'])} - {fm(d)} = {fm(stack)} s")
                sp["reuse_saved"], sp["reuse_encode_saved"] = d, e
            sp["stack"], sp["stack_as_served"] = stack, SERVED[S] - (sp["control"] - stack)
            notes.append(f"  against the control: {fm(sp['control'])} -> {fm(stack)} s ({fm(sp['control'] - stack)} s saved). Against the clip as served ({SERVED[S]} s; this "
                         f"driver's control is {sp['control'] - SERVED[S]:+.2f} s from it): the stack as served is about {fm(sp['stack_as_served'])} s "
                         "(served minus the seconds saved here)")  # fmt: skip
            if S == "10s":
                notes.append(f"  gap: 10 s clip {fm(SERVED[S])} s as served against the {TARGET} s target; this stack {fm(sp['control'] - stack)} s; gap left with it "
                             f"{fm(sp['stack_as_served'] - TARGET)} s" + "".join("; " + g for g in gap))  # fmt: skip
            else:
                notes.append(f"  gap: no target was set for the 4 s clip (the {TARGET} s target is the 10 s clip's); this stack {fm(sp['control'] - stack)} s of {fm(sp['control'])} s")
            stack_s[cell] = sp
        nxt = None
        if main["call"] == "MISS":
            nxt = next((rid for rid in ("arm@64", "control@32") if res[rid][0]["call"] == "PASS"), None)
        verdict[cell] = {"arm": a, "pattern": C["pattern"], "length": S, "call": main["call"], "miss": main["miss"], "pending": main["pending"], "n": main["n"],
                         "request_env": env, "load_env": {"H3_VAE_TILE_OVERLAP": "32"}, "speed": sp, "timed_clips": len(both), "control_in_another_job": apart, "next_smaller_pass": nxt,
                         "unreachable": unreach.read_text().strip() if unreach.exists() else None, "rows": {rid: res[rid][0] for rid in ROWIDS}, "notes": notes}  # fmt: skip
        lines += [f"cell {cell}: {C['pattern']} + VAE tile overlap 32" + (" + prompt reuse" if C["reuse"] else "") + f", {'10 s (243 frames)' if S == '10s' else '4 s (107 frames)'}: "
                  f"{main['call']} on {main['n']} of {len(PAIRS)} clips" + (f" (misses: {'; '.join(main['miss'])})" if main["miss"] else "")
                  + (f" (not measured: {', '.join(main['pending'])})" if main["pending"] else "")
                  + (f"; next smaller stack that passes: {nxt}" if nxt else ("; no smaller stack of its rows passes on the measures taken" if main["call"] == "MISS" else "")),
                  *[f"  {x}" for x in notes]]  # fmt: skip
        for rid in ("arm@32", "arm@64", "control@32"):
            v, prs = res[rid]
            lines += [f"  row {rid} ({words(cell, rid)}; clips {v['stem']}-*) against the control: {v['call']}" + (f" (misses: {'; '.join(v['miss'])})" if v["miss"] else "")
                      + (f" (not measured: {', '.join(v['pending'])})" if v["pending"] else ""), *[f"    {x}" for x in v["notes"]],
                      "    a clip: clip | forwards | PSNR dB | clip s control -> row | band F whole | band F window | shimmer worst tenth | detail | VBench subject, "
                      "background, imaging | background: swim ratio, counted | final frame dB | border step"]  # fmt: skip
            ts = clip_s(cell, rid)
            for r, c in prs:
                g = lambda x, k, f: have.get((x["name"], k), {}).get(f)  # noqa: E731
                two = lambda k, f, nd=3: f"{fm(g(c, k, f), nd)} -> {fm(g(r, k, f), nd)}"  # noqa: E731
                vbs = ", ".join(f"{fm((vb.get(c['name']) or {}).get(d), 4)} -> {fm((vb.get(r['name']) or {}).get(d), 4)}" for d in DIMS)
                ro = lambda x: (bg.get(x["name"]) or {}).get("ratio_own", (bg.get(x["name"]) or {}).get("ratio_mean"))  # noqa: E731
                x, y = outside(r["name"]), (outside(c["name"]) if S == "10s" else False)
                cnt = "not counted" if x is None or y is None else ("counted" + (", row outside" if x else "") + (", control outside" if y else ""))
                sm_ = have.get((r["name"], "seam")) or {}
                lines.append(f"      {PROMPT[r['case']]} {r['key']} | {r.get('pattern')} | {fm(g(r, 'first', 'psnr_db'))} | {fm(ctl.get(r['key']))} -> {fm(ts.get(r['key']))} | "
                             f"{two('whole', 'F')} | {two('win', 'F')} | {two('shimmer', 'shimmer_p90')} | {two('shimmer', 'detail', 2)} | {vbs} | "
                             f"{(fm(ro(c), 3) + ' -> ') if S == '10s' else ''}{fm(ro(r), 3)}, {cnt} | {two('kept', 'last_db', 2)} | "
                             f"{fm(max(sm_['col_bands']) if sm_ else None)}")  # fmt: skip
        lines.append("")
    # message 2086: shimmer_p90 of every arm beside all dense, per clip and per arm
    sh, shim = (lambda n: (have.get((n, "shimmer")) or {}).get("shimmer_p90")), {}  # noqa: E731
    who = lambda k: f"{PROMPT[k[1:].split('-')[0]]} {k}"  # noqa: E731
    if any(kd == "shimmer" for _, kd in have):
        lines += ["Shimmer against all dense (message 2086: 'it's hard to judge quality with all that shimmer'). shimmer_p90 = shimmer.py's worst tenth over "
                  "frame pairs, on each clip's crf 17 export; lower is steadier; + means more shimmer than the reference. Every arm here has fewer dense forwards "
                  "than all dense. '8 dense' = task 1066's all-dense 8-forward clip of the same prompt, seed, frames and length (10 s only); 'dddd' = the "
                  "all-dense 4-forward clip of the same case, seed and frames where one exists (task 1086's). The cell's call is the rule's (the row against its "
                  "ddds control); the distance from all dense is the reading asked for, beside it.",
                  "  from the chat agent (data, not ours; hedgehog c4-s42 at 10 s, its own readings): 8 forwards all dense 0.044; our 8-forward dense start + "
                  "last-frame clip 0.043; 8 forwards Sol dddsssss 0.058; 4 forwards ddds 0.064."]  # fmt: skip
        for S in ("10s", "4s"):
            base = {k: sh(f"ctl-{S}-o64-{k}") for k in keys}
            if all(v is None for v in base.values()):
                continue
            rf = [("8 dense", {k: sh(f"ref-fl8-dense-{k}") for k in keys} if S == "10s" else {}), ("dddd", {k: sh(f"ref-dddd-{S}-{k}") for k in keys})]
            rf = [(nm, {k: v for k, v in d.items() if v is not None}) for nm, d in rf]
            lines.append(f"  {'10 s' if S == '10s' else '4 s'} clips, the references: " + "; ".join(
                f"{nm}: " + (", ".join(f"{who(k)} {fm(v, 3)}" for k, v in d.items()) + f" (mean {fm(mean(list(d.values())), 3)})" if d
                             else "no such clip exists for these cases at this length") for nm, d in rf))  # fmt: skip
            for a, pat in [("ctl", "ddds")] + [(C["arm"], C["pattern"]) for C in CELLS.values() if C["S"] == S]:
                for o in ("64", "32"):
                    got = {k: v for k, v in ((k, sh(f"{a}-{S}-o{o}-{k}")) for k in keys) if v is not None}
                    if not got:
                        continue
                    ent = {"mean": round(mean(list(got.values())), 4), "clips": got}
                    txt = f"    {pat} overlap {o}: mean {fm(ent['mean'], 3)} on {len(got)} clips"
                    for nm, d in (("ddds overlap 64", base), *rf):
                        ks = [k for k in got if d.get(k) is not None]
                        if (nm, a, o) == ("ddds overlap 64", "ctl", "64"):
                            continue
                        if not ks:
                            txt += f"; no {nm} clip to set it beside"
                            continue
                        p = pct(mean([got[k] for k in ks]), mean([d[k] for k in ks]))
                        ent[nm] = {"pct": p, "ref_mean": round(mean([d[k] for k in ks]), 4), "clips": len(ks)}
                        own = f"{fm(mean([got[k] for k in ks]), 3)} against " if len(ks) < len(got) else ""  # a subset: the row's own mean on it
                        txt += f"; {p:+.1f}% from {nm} ({own}{fm(mean([d[k] for k in ks]), 3)} on the same {len(ks)} clip{'s' if len(ks) > 1 else ''})"
                    txt += " | a clip: " + ", ".join(
                        f"{who(k)} {fm(v, 3)}" + "".join(f" ({pct(v, d[k]):+.1f}% from {nm})" for nm, d in rf if d.get(k) is not None) for k, v in got.items())
                    lines.append(txt)
                    shim[f"{S} {pat} overlap {o}"] = ent
        lines.append("")
        for cell, C in CELLS.items():
            if cell in verdict:
                verdict[cell]["shimmer_from_all_dense"] = shim.get(f"{C['S']} {C['pattern']} overlap 32")
        verdict["shimmer_vs_all_dense"] = shim
    # one box (message 2074): each 10 s row's margin to the real-time line and to 7 s, and the 4 s answers that fit in its spare time
    tens = [c for c in CELLS if CELLS[c]["S"] == "10s" and c in stack_s]
    if tens:
        a4 = (stack_s.get("stack4-dsss") or {}).get("arm@32")
        lines += [f"One box: real time and answers. From the chat agent's own stream runs (data, not ours; nothing of this task ran on or read f302 or f102): one box is "
                  f"real time at 1344x768 only when a 10 s clip holds the device below about {REALTIME} s; answers need about {ANSWERS:.0f} s; inside a stream the "
                  "clip holds the device 9.2-9.4 s on f302 and 9.8-10.4 s on f102, plus 0.35-0.6 s between clips.",
                  "Ours, measured: device seconds of the pipeline call on blx04 in this task's driver, without prompt reuse, outside a stream (no export, queue or "
                  f"hand-over time). Margin = line minus clip seconds: + is room under the line, - is over it. 4 s answers a chain clip = the room under {REALTIME} s "
                  "/ the measured seconds of the 4 s dsss + overlap 32 row"
                  + (f" ({fm(a4)} s here, {verdict['stack4-dsss']['call']})" if a4 else " (not measured: job s4 has no clips yet)")
                  + f"; in brackets with {BETWEEN} s between clips counted on each answer. 'as served' = the served clip ({SERVED['10s']} s) minus the seconds saved here."]  # fmt: skip
        first = stack_s[tens[0]]
        boxrows = [("control ddds, overlap 64 (as served today)", first["control"], first["control"], None),
                ("control ddds, overlap 32", first.get("control@32"), first["control"], None)]  # fmt: skip
        for cell in tens:
            p, sp = CELLS[cell]["pattern"], stack_s[cell]
            boxrows += [(f"{p}, overlap 64", sp.get("arm@64"), sp["control"], None), (f"{p}, overlap 32 = cell {cell}", sp["arm@32"], sp["control"], verdict[cell]["call"])]
        box = {}
        for nm, t, ctl, call in boxrows:
            if t is None:
                continue
            srv = SERVED["10s"] - (ctl - t)
            f = {"here_s": round(t, 3), "as_served_s": round(srv, 3), "call": call}
            for k, x in (("here", t), ("as_served", srv)):
                room = max(0.0, REALTIME - x)
                f[k] = {"to_realtime_s": round(REALTIME - x, 2), "to_answers_s": round(ANSWERS - x, 2),
                        "answers_a_chain_clip": round(room / a4, 2) if a4 else None, "answers_with_between": round(room / (a4 + BETWEEN), 2) if a4 else None}  # fmt: skip
            box[nm] = f
            h, v = f["here"], f["as_served"]
            ans = lambda d: f"{d['answers_a_chain_clip']:.2f} ({d['answers_with_between']:.2f})" if a4 else "not measured"  # noqa: E731
            lines.append(f"  {nm}{' (' + call + ')' if call else ''}: {fm(t)} s here, {h['to_realtime_s']:+.2f} s to the {REALTIME} s line, {h['to_answers_s']:+.2f} s to "
                         f"{ANSWERS:.0f} s, 4 s answers a chain clip {ans(h)} | about {fm(srv)} s as served, {v['to_realtime_s']:+.2f} s to {REALTIME} s, "
                         f"{v['to_answers_s']:+.2f} s to {ANSWERS:.0f} s, answers {ans(v)}")  # fmt: skip
        verdict["one_box"] = box
        lines.append("")
    (DEST / "verdict.json").write_text(json.dumps(verdict, indent=1))
    extra = (HERE / "table-end.txt").read_text().rstrip().splitlines() if (HERE / "table-end.txt").exists() else []
    (DEST / "TABLE.txt").write_text("\n".join(lines + extra) + "\n")
    print("\n".join(lines + extra))


def brief():
    """One line a cell from verdict.json, for a note."""
    v = json.loads((DEST / "verdict.json").read_text())
    for cell in CELLS:
        x = v[cell]
        sp = x.get("speed") or {}
        print(f"- {cell} ({x['pattern']} + overlap 32" + (" + prompt reuse" if CELLS[cell]["reuse"] else ", no prompt reuse") + f"): {x['call']} on {x['n']} of {len(PAIRS)} clips; "
              f"control {fm(sp.get('control'))} s -> stack {fm(sp.get('stack'))} s here, about {fm(sp.get('stack_as_served'))} s as served (served {SERVED[x['length']]} s)"
              + (f"; misses: {'; '.join(x['miss'])}" if x["miss"] else "") + (f"; not measured: {', '.join(x['pending'])}" if x["pending"] else "")
              + (f"; next smaller stack that passes: {x['next_smaller_pass']}" if x.get("next_smaller_pass") else "")
              + (f"; unreachable: {x['unreachable']}" if x.get("unreachable") else "") + ".")  # fmt: skip
        sd = x.get("shimmer_from_all_dense")
        if sd:
            print(f"  shimmer worst tenth of the stack {sd['mean']}: " + "; ".join(
                f"{sd[nm]['pct']:+.1f}% from {nm} ({sd[nm]['ref_mean']} on {sd[nm]['clips']} clips)" if nm in sd else f"no {nm} clip" for nm in ("ddds overlap 64", "8 dense", "dddd")))  # fmt: skip
    for k, f in (v.get("one_box") or {}).items():
        h = f["here"]
        print(f"  one box (no prompt reuse): {k}: {f['here_s']} s here, {h['to_realtime_s']:+.2f} s to the {REALTIME} s line, {h['to_answers_s']:+.2f} s to "
              f"{ANSWERS:.0f} s, 4 s answers a chain clip {h['answers_a_chain_clip']}; about {f['as_served_s']} s as served")


def work(stages):
    recs = records()
    todo = {"export": st_export, "measure": st_measure, "frames": st_frames, "bg4": lambda r: st_bg(r, False), "bg10": lambda r: st_bg(r, True),
            "pairs": st_pairs, "pages": st_pages}  # fmt: skip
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
        work((sys.argv[2] if len(sys.argv) > 2 else "export,measure,frames,bg4,bg10,pairs,pages").split(","))
    else:
        {"lists": lists, "judge": judge, "brief": brief}[cmd]()
