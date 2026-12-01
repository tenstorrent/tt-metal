#!/usr/bin/env python3
"""t1098 scorer: all dense with a low-res first forward and VAE tile overlap 32, at 1344x768 and 1024x768, each row
beside the control of its size (dddd, overlap 64). From t1082/score1082.py and t1086/score1086.py (tools unchanged).
  harness/bin/fasth3-cpu $PY -I t1098/score1098.py work [stages]   the CPU stages; resumable; T1098_SLICE_S (default 270,
        0 = no limit) ends a slice, exit 3 = more left; stages: export,measure,frames,bg,pairs,lists (default: all)
  ... judge     RULE.txt: verdict.json, TABLE.txt, index.html (reads look.json and gap.txt beside this file, if there)
  ... brief     one line a cell from verdict.json, for a note
Rows of a size (RULE.txt): dddd@64 (control), dddd@32 (cell dddd32-<size>), Lddd@64 (no cell), Lddd@32 (cell lddd32-<size>).
A @32 row whose frames equal its @64 row's by crc (the overlap switch changed no tile) is not measured twice: it reads
its @64 row's export and measures, and the table says so.
export: x264 veryfast crf 17, no sharpen, no scaling, made here (stage export) from the crc-checked x264 qp 0 copies of
the frames the VAE gave (export1098.py), the decode's own sound copied in. Every measure, pair and VBench score is on
that export; the 8-forward anchor (task 1066's fl8-dense clips) is re-exported the same way.
Rule: /home/smarton/fasth3/private/streaming/dense-lowres/RULE.txt (05:10 PST 12-01, before any clip).
Writes only under /home/smarton/fasth3/private/streaming/dense-lowres and /home/smarton/fasth3/data/t1098."""
import html
import json
import math
import os
import re
import shutil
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
sys.path.insert(0, str(HERE))  # note1098.py, this task's own
if (HERE / "shim" / "ffmpeg").exists():  # every ffmpeg the tools start runs with one thread
    os.environ["PATH"] = f"{HERE / 'shim'}:{os.environ['PATH']}"
SHA = "ad0eadcc6592"
DATA = Path(os.environ.get("T1098_DATA") or "/home/smarton/fasth3/data/t1098")  # T1098_DATA, T1098_DEST: a test's own folders
OUT, EXP, MEAS = DATA / "out" / f"{SHA}-all", DATA / "exports", DATA / "meas"
CROPS = MEAS / "crops"
DEST = Path(os.environ.get("T1098_DEST") or "/home/smarton/fasth3/private/streaming/dense-lowres")
PLAY, PAIRD = DEST / "clips", DEST / "pairs"
STILLS = PAIRD / "stills"
OLD = Path("/home/smarton/fasth3/data/t1066")  # task 1066's 8-forward all-dense clips: read only
OLDSND = OLD / "out" / "8f79ff9811f4-b"
TOOLS = Path("/home/smarton/chat-run")
BGSTAB = HERE.parent / "t990" / "bgstab.py"
X264 = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-threads", "2"]
QP0 = ["-c:v", "libx264", "-preset", "veryfast", "-qp", "0", "-pix_fmt", "yuv420p", "-threads", "2"]
H = 768
KEYS = ("ca-s6", "c4-s42", "c4-s43", "c1-s42")  # the watched scenes first: the alley, then the hedgehog (coordinator update 05:52 PST)
SCENE = {"ca-s6": "alley seed 6", "c4-s42": "hedgehog seed 42", "c4-s43": "hedgehog seed 43", "c1-s42": "owl seed 42"}
WORD = {"c4": "hedgehog", "c1": "owl", "ca": "alley-face"}
DIMS = ("subject_consistency", "background_consistency", "imaging_quality")
VB_SHORT = dict(zip(DIMS, ("subject", "background", "imaging")))
LOW = {1344: "896x512 (scale 2/3)", 1024: "640x480 (scale 5/8)"}
SCALE = {1344: "2/3", 1024: "5/8"}
CELLS = {"lddd32-1344": ("lddd", 32, 1344), "lddd32-1024": ("lddd", 32, 1024), "dddd32-1344": ("dddd", 32, 1344), "dddd32-1024": ("dddd", 32, 1024)}
ROWS = (("dddd", 64), ("dddd", 32), ("lddd", 64), ("lddd", 32))
# windows (x, y, w, h): shimmer (task 1086's), the 96x96 fur window of the band measure, the face, the 640x384 1:1 view of a pair
WIN = {1344: {"c4": (160, 0, 512, 256), "ca": (864, 64, 320, 384)}, 1024: {"c4": (0, 0, 512, 256), "ca": (704, 64, 320, 384)}}
FUR = {1344: {"c4": (288, 480, 96, 96), "c1": (288, 384, 96, 96)}, 1024: {"c4": (128, 480, 96, 96), "c1": (128, 384, 96, 96)}}
FACE = {1344: (684, 372, 192, 192), 1024: (524, 372, 192, 192)}
VIEW = {1344: {"c4": (96, 0), "ca": (704, 64), "c1": (16, 240)}, 1024: {"c4": (0, 0), "ca": (384, 64), "c1": (0, 240)}}
CROP1024 = (160, 0, 1024, 768)
# the decode's tile border bands along x (columns that two tiles blend over), from split_tiles of vae_minimax_h3.py at
# ad0eadcc6592 (tile 256, steps of 16). At 1024 px both overlaps give the same five columns; the rows are the same at
# both overlaps and both sizes.
COLS = {(1344, 32): ((208, 256), (416, 464), (640, 672), (864, 896), (1088, 1120)),
        (1344, 64): ((176, 256), (352, 432), (528, 608), (704, 784), (896, 960), (1088, 1152)),
        (1024, 32): ((192, 256), (384, 448), (576, 640), (768, 832)), (1024, 64): ((192, 256), (384, 448), (576, 640), (768, 832))}  # fmt: skip
SEG, K = 64, 4
PARTS = {"encoder": "prompt encode", "vae_encode": "frame encode", "denoising": "denoising", "audio": "sound decode", "vae": "video decode"}  # the driver's sections
TOL, ONE, BG_OUT, BG_STATIC = 1.10, 1.25, 0.5, 0.7
SERVED, TARGET, REAL, ANSWER = 9.06, 3.7, 9.3, 7.0
OLD_LOWRES_S, OLD_OVERLAP_S = 1.02, 0.17  # task 1082: low-res first forward on ddds, overlap 32, at 1344x768
EXPORT = ("export: x264 veryfast crf 17, no sharpen, no scaling (the served stream recipe), made by this task from the crc-checked "
          "lossless copies of the job's frames, the job's own sound copied in; every measure, pair and VBench score is on that export")  # fmt: skip
SLICE, T0 = float(os.environ.get("T1098_SLICE_S", "270")), time.time()


class More(Exception):
    pass


def tick():
    if SLICE and time.time() - T0 > SLICE:
        raise More


def now():
    return time.strftime("%H:%M PST", time.gmtime(time.time() - 8 * 3600))


def rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()] if Path(path).exists() else []


def ff(*args):
    subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-y", *map(str, args)], check=True)


def nm(pat, w, o, key):
    return f"{pat}-{w}-o{o}-{key}"


NAME = re.compile(r"^(dddd|lddd)-(1344|1024)-o(64|32)-(c[0-9a-z]+-s\d+)$")


def records():
    """The decode rows of the job (results.jsonl) whose lossless copy exists; the last record of a name counts."""
    out = {}
    for r in rows(OUT / "results.jsonl"):
        m = NAME.match(str(r.get("name", "")))
        if m and r.get("crc32"):
            r.update(pat=m[1], W=int(m[2]), o=int(m[3]), key=m[4], case=m[4][:2])
            out[r["name"]] = r
    out = {n: r for n, r in out.items() if (EXP / f"{n}.mp4").exists()}
    for r in out.values():  # a @32 row with the frames of its @64 row reads that row's export and measures
        t = out.get(nm(r["pat"], r["W"], 64, r["key"]))
        r["canon"] = t["name"] if r["o"] == 32 and t and t["crc32"] == r["crc32"] else r["name"]
        r["ctl"] = nm("dddd", r["W"], 64, r["key"])
    return out


def distinct(recs):
    return [r for r in recs.values() if r["canon"] == r["name"]]


def measures():
    return {x["id"]: x for x in rows(MEAS / "measures.jsonl")}


def put(mid, rec, t0=None):
    rec = {"id": mid, **rec, "at": now()}
    if t0:
        rec["took_s"] = round(time.time() - t0, 1)
    with (MEAS / "measures.jsonl").open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print("measured", mid, {k: v for k, v in rec.items() if k not in ("id", "at", "src")}, flush=True)


def tool(name, arg):
    """The chat agent's script as it is, with its own command line, isolated (-I), from another directory."""
    p = subprocess.run([sys.executable, "-I", str(TOOLS / name), str(arg)], capture_output=True, text=True, cwd=MEAS / "tmp")
    got = [json.loads(x) for x in p.stdout.splitlines() if x.startswith("{")]
    if p.returncode or not got:
        sys.exit(f"{name} failed on {arg}: rc {p.returncode} {p.stderr[-300:]}")
    return got[0]


def encode(src, out, snd=None):
    """The one export: x264 veryfast crf 17 of src's frames as they are (no sharpen, no scaling), the sound copied in."""
    part = out.with_suffix(".part.mp4")
    snd = snd if snd and Path(snd).exists() else None
    ff("-i", src, *(["-i", snd] if snd else []), "-map", "0:v:0", *(["-map", "1:a?", "-c:a", "copy"] if snd else ["-an"]), *X264,
       "-movflags", "+faststart", part)  # fmt: skip
    part.rename(out)
    return bool(snd)


def crop(src, out, box):
    """A window of the decoded export, kept lossless (x264 qp 0): the export's own pixels, compressed once."""
    if not out.exists():
        tick()
        x, y, w, h = box
        part = out.with_suffix(".part.mp4")
        ff("-i", src, "-an", "-vf", f"crop={w}:{h}:{x}:{y}", *QP0, part)
        part.rename(out)
    return out


def raw_of(path):
    return subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-threads", "2", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
                          capture_output=True, check=True).stdout  # fmt: skip


def anchor(key):
    return f"anchor8-dense-{key}"


def st_export(recs):
    """Every clip's export from its lossless copy (checked by crc against the job's record first), the anchors the same
    way, and the anchors' centre crop and window (lossless cuts of the export)."""
    for d in (PLAY, CROPS, MEAS / "tmp"):
        d.mkdir(parents=True, exist_ok=True)
    done = {x["name"] for x in rows(PLAY / "index.jsonl")}

    def note(rec):
        with (PLAY / "index.jsonl").open("a") as f:
            f.write(json.dumps(rec) + "\n")
        print("export", rec, flush=True)

    for r in sorted(recs.values(), key=lambda r: r["canon"] != r["name"]):
        out, n = PLAY / f"{r['name']}.mp4", r["name"]
        if n in done and out.exists():
            continue
        tick()
        t0 = time.time()
        if f"{zlib.crc32(raw_of(EXP / f'{n}.mp4')):08x}" != r["crc32"]:
            sys.exit(f"{n}: the lossless copy does not give the frames of the record (crc)")
        if r["canon"] != n:
            shutil.copyfile(PLAY / f"{r['canon']}.mp4", out)
            note({"name": n, "same_frames_as": r["canon"], "source_crc32": r["crc32"], "recipe": "the export of the same frames, copied", "at": now()})
            continue
        snd = encode(EXP / f"{n}.mp4", out, OUT / f"{n}.mp4")
        note({"name": n, "from": str(EXP / f"{n}.mp4"), "source_crc32": r["crc32"], "recipe": "x264 veryfast crf 17, no sharpen", "sound": snd,
              "bytes": out.stat().st_size, "at": now(), "took_s": round(time.time() - t0, 1)})  # fmt: skip
    for k in KEYS:
        src, out = OLD / "exports" / f"fl8-dense-{k}.mp4", PLAY / f"{anchor(k)}.mp4"
        if not src.exists():
            continue
        if not (anchor(k) in done and out.exists()):
            tick()
            t0 = time.time()
            snd = encode(src, out, OLDSND / f"fl8-dense-{k}.mp4")
            note({"name": anchor(k), "from": str(src), "recipe": "x264 veryfast crf 17, no sharpen", "sound": snd, "bytes": out.stat().st_size,
                  "at": now(), "took_s": round(time.time() - t0, 1)})  # fmt: skip
        crop(out, CROPS / f"{anchor(k)}-c1024.mp4", CROP1024)
        if k[:2] in WIN[1344]:
            crop(out, CROPS / f"{anchor(k)}-win.mp4", WIN[1344][k[:2]])


def pcm(path):
    raw = subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-threads", "1", "-i", str(path), "-vn", "-f", "s16le", "-acodec", "pcm_s16le", "-"],
                         capture_output=True).stdout  # fmt: skip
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
            "samples": int(x.size), "pcm_crc32": f"{zlib.crc32(x.tobytes()):08x}", "src": str(path)}  # fmt: skip


SHIM_KEYS = ("frames", "shimmer", "shimmer_p90", "noise_rms", "detail")


def shim(mid, path, have):
    if mid not in have and Path(path).exists():
        tick()
        t0, m = time.time(), tool("shimmer.py", path)
        put(mid, {"src": str(path), **{k: m.get(k) for k in SHIM_KEYS}}, t0)


def band(mid, path, box, have):
    if mid not in have and Path(path).exists():
        tick()
        t0, m = time.time(), tool("bandnoise.py", f"{path}@{box[0]}:{box[1]}:{box[2]}:{box[3]}" if box else path)
        f, a = [float(v) for v in re.split("[/=]", m["b1"])[:2]]  # flicker F, amount A of the 1-3 px band
        put(mid, {"src": str(path), "F": f, "A": a, "win": box}, t0)


def st_measure(recs):
    """Rule parts 2, 3 and 6 on every distinct clip (the tools read the clip's export; the sound its own file), and
    shimmer on the anchors: whole frame, the window, the centre crop."""
    have = measures()
    for k in KEYS:
        shim(f"{anchor(k)}:shim", PLAY / f"{anchor(k)}.mp4", have)
        shim(f"{anchor(k)}:shimc1024", CROPS / f"{anchor(k)}-c1024.mp4", have)
        shim(f"{anchor(k)}:shimwin", CROPS / f"{anchor(k)}-win.mp4", have)
    for r in distinct(recs):
        n, path = r["name"], PLAY / f"{r['name']}.mp4"
        if not path.exists():
            continue
        shim(f"{n}:shim", path, have)
        w = WIN[r["W"]].get(r["case"])
        if w:
            shim(f"{n}:shimwin", crop(path, CROPS / f"{n}-win.mp4", w), have)
        band(f"{n}:band", path, None, have)
        if r["case"] in FUR[r["W"]]:
            band(f"{n}:bandwin", path, FUR[r["W"]][r["case"]], have)
        if f"{n}:sound" not in have:
            tick()
            put(f"{n}:sound", sound(OUT / f"{n}.mp4"), time.time())


def load(name, w):
    """The clip's frames from its export: frames x (H*3/2*W) of yuv420p."""
    return np.frombuffer(raw_of(PLAY / f"{name}.mp4"), np.uint8).reshape(-1, w * H * 3 // 2)


def luma(y, w):
    return y[:, : w * H].reshape(-1, H, w)


def rgb(y, idx, w):
    """Frames idx (yuv420p, BT.601 limited range, as the pipeline writes them) as uint8 RGB."""
    out = []
    for i in idx:
        f = y[i].astype(np.float32)
        l = (f[: w * H].reshape(H, w) - 16) * (255 / 219)
        u, v = ((f[a : a + w * H // 4].reshape(H // 2, w // 2).repeat(2, 0).repeat(2, 1) - 128) * (255 / 224) for a in (w * H, w * H * 5 // 4))
        x = np.stack([l + 1.402 * v, l - 0.344136 * u - 0.714136 * v, l + 1.772 * u], -1)
        out.append(np.clip(x + 0.5, 0, 255).astype(np.uint8))
    return np.stack(out)


def psnr(x, y):
    mse = float(np.mean((x.astype(np.float32) - y.astype(np.float32)) ** 2))
    return 99.0 if mse == 0 else round(10 * math.log10(255.0**2 / mse), 2)


def gray(a):
    return a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114


def kept(r, y):
    """Luma PSNR of the clip's first frame against the given start frame, of its final frame against the given last frame."""
    from PIL import Image

    out, fr = {}, rgb(y, [0, len(y) - 1], r["W"])
    for k, i, tag in (("image", 0, "start_db"), ("last_image", 1, "last_db")):
        f = (r.get("frame_files") or {}).get(k)
        if f and (DATA / "frames" / str(r["W"]) / f).exists():
            given = np.asarray(Image.open(DATA / "frames" / str(r["W"]) / f).convert("RGB").resize((r["W"], H)), np.float32)
            out[tag] = psnr(gray(fr[i].astype(np.float32)), gray(given))
    return out


def first_pass(la, lb, sa, sb):
    """Luma PSNR (mean and lowest frame), PCC and sound cosine of a row (b) against a clip (a)."""
    n, ps, acc = min(len(la), len(lb)), [], np.zeros(5)
    for i in range(n):
        ps.append(psnr(la[i], lb[i]))
        x, y = lb[i].astype(np.float64), la[i].astype(np.float64)
        acc += (x.sum(), y.sum(), (x * x).sum(), (y * y).sum(), (x * y).sum())
    k = n * la[0].size
    cov, vx, vy = acc[4] / k - acc[0] * acc[1] / k**2, acc[2] / k - (acc[0] / k) ** 2, acc[3] / k - (acc[1] / k) ** 2
    out = {"psnr_db": round(float(np.mean(ps)), 2), "psnr_min_db": round(float(min(ps)), 2), "pcc": round(float(cov / math.sqrt(vx * vy)), 5) if vx * vy > 0 else None}
    if sa is not None:
        x, y = pcm(sa).astype(np.float64), pcm(sb).astype(np.float64)
        m = min(x.size, y.size)
        den = math.sqrt(float((x[:m] ** 2).sum()) * float((y[:m] ** 2).sum())) if m else 0
        out["sound_cos"] = round(float((x[:m] * y[:m]).sum() / den), 4) if den else None
    return out


def seam(l32, l64, w):
    """Rule part 9's aid: the step of (row@32 - its own @64 row) across each vertical edge (mean |step| over frames, in
    64-row pieces; from task 1066's seamlook.py): the largest in each overlap-32 border band, the median and 95th centile
    away from the borders of both overlaps, and the place (piece, column) of the largest border step."""
    n, acc = min(len(l32), len(l64)), np.zeros((H // SEG, w - 2 * K), np.float64)
    for i in range(0, n, 27):
        d = l32[i : i + 27].astype(np.float32) - l64[i : i + 27].astype(np.float32)
        c = np.cumsum(d, axis=2, dtype=np.float32)
        st = (c[:, :, 2 * K :] - c[:, :, K:-K]) / K - (c[:, :, K:-K] - c[:, :, : -2 * K]) / K
        acc += np.abs(st[:, : H // SEG * SEG].reshape(len(st), H // SEG, SEG, -1).mean(2)).sum(0)
    acc /= n
    q, x = acc.mean(0), np.arange(w - 2 * K) + K
    b32, b64 = COLS[(w, 32)], COLS[(w, 64)]
    away = ~np.any([(x >= lo) & (x <= hi) for lo, hi in (*b32, *b64)], 0)
    in32 = np.any([(x >= lo) & (x <= hi) for lo, hi in b32], 0)
    piece, col = np.unravel_index(int(np.argmax(np.where(in32[None], acc, -1))), acc.shape)
    return {"band_max": [round(float(q[(x >= lo) & (x <= hi)].max()), 3) for lo, hi in b32], "away_median": round(float(np.median(q[away])), 3),
            "away_p95": round(float(np.percentile(q[away], 95)), 3), "worst": {"y": int(piece) * SEG, "x": int(col) + K, "step": round(float(acc[piece, col]), 3)}}  # fmt: skip


def sheet(path, tiles, cols, text):
    """tiles: uint8 RGB arrays of one size, laid out in rows of `cols`, a text line above."""
    from PIL import Image, ImageDraw

    h, w = tiles[0].shape[:2]
    img = Image.new("RGB", (cols * w, 18 + math.ceil(len(tiles) / cols) * h), (0, 0, 0))
    ImageDraw.Draw(img).text((4, 3), text, fill=(255, 255, 255))
    for i, t in enumerate(tiles):
        img.paste(Image.fromarray(t), (i % cols * w, 18 + i // cols * h))
    img.save(path, quality=93)


def cut(a, box, zoom=1):
    x, y, w, h = box
    return a[y : y + h, x : x + w].repeat(zoom, 0).repeat(zoom, 1)


def small(a, w):
    from PIL import Image

    return np.asarray(Image.fromarray(a).resize((w, round(a.shape[0] * w / a.shape[1])), Image.LANCZOS))


def st_frames(recs):
    """Per distinct clip: frames kept (rule 7). Per distinct row beside its control: first pass (1), the stills (control
    above row): three frames, the window at 1:1, the face at 2x on five frames. For a @32 row with frames of its own also
    the first pass against its own @64 row, the seam step (9) and the place of the largest border step at 1:1 and x8."""
    have = measures()
    STILLS.mkdir(parents=True, exist_ok=True)
    for r in distinct(recs):
        n, w, c = r["name"], r["W"], recs.get(r["ctl"])
        own = recs.get(nm(r["pat"], w, 64, r["key"])) if r["o"] == 32 else None
        todo = [x for x in ("kept", "first" if c and c is not r else None, "own64" if own else None) if x and f"{n}:{x}" not in have]
        if not todo or not (PLAY / f"{n}.mp4").exists():
            continue
        tick()
        t0, yb = time.time(), load(n, w)
        lb, cnt = luma(yb, w), len(yb)
        if "kept" in todo:
            put(f"{n}:kept", {"frames": cnt, **kept(r, yb)}, t0)
        if "first" in todo:
            ya = load(c["name"], w)
            put(f"{n}:first", {"against": c["name"], **first_pass(luma(ya, w), lb, OUT / f"{c['name']}.mp4", OUT / f"{n}.mp4")}, t0)
            idx, mid = [0, cnt // 2, cnt - 1], [cnt // 4, cnt // 2, 3 * cnt // 4]
            text = f"{r['key']} {w}x{H}: above the control dddd overlap 64, below {r['pat'].replace('l', 'L', 1)} overlap {r['o']}; frames "
            fa, fb = rgb(ya, idx, w), rgb(yb, idx, w)
            sheet(STILLS / f"look_{n}.jpg", [small(x, 512) for x in (*fa, *fb)], 3, text + str(idx))
            box = WIN[w].get(r["case"]) or (max(0, FUR[w][r["case"]][0] - 144), FUR[w][r["case"]][1] - 80, 384, 256)
            ga, gb = rgb(ya, mid, w), rgb(yb, mid, w)
            sheet(STILLS / f"win_{n}.jpg", [cut(x, box) for x in (*ga, *gb)], 3, text + f"{mid}, window {box} at 1:1")
            if r["case"] == "ca":
                five = [0, 60, 121, 182, cnt - 1]
                sheet(STILLS / f"face_{n}.jpg", [cut(x, FACE[w], 2) for x in (*rgb(ya, five, w), *rgb(yb, five, w))], 5, text + f"{five}, face at 2x")
            del ya
        if "own64" in todo:
            yo = load(own["name"], w)
            lo = luma(yo, w)
            s = seam(lb, lo, w)
            put(f"{n}:own64", {"against": own["name"], **first_pass(lo, lb, None, None), "seam": s}, t0)
            i, x0, y0 = cnt // 2, min(max(0, s["worst"]["x"] - 128), w - 256), min(max(0, s["worst"]["y"] - 96), H - 256)
            a, b = (cut(rgb(q, [i], w)[0], (x0, y0, 256, 256)) for q in (yo, yb))
            d = np.clip(128 + 8 * (b.astype(np.int16) - a.astype(np.int16)), 0, 255).astype(np.uint8)
            sheet(STILLS / f"seam_{n}.jpg", [a, b, d], 3, f"{r['key']} frame {i} at x {x0} y {y0}: overlap 64 | overlap 32 | difference x8 (grey = none)")
            del yo
        del yb


def bg_jobs(recs):
    """(label, reference clip, row clip): every distinct clip against the anchor of its key (1344x768) or the anchor's
    centre crop (1024x768, cross-size), and every distinct row against its control."""
    out = []
    for r in distinct(recs):
        a = PLAY / f"{anchor(r['key'])}.mp4" if r["W"] == 1344 else CROPS / f"{anchor(r['key'])}-c1024.mp4"
        out.append((f"{r['name']}~anchor", a, PLAY / f"{r['name']}.mp4"))
        if r["name"] != r["ctl"] and r["ctl"] in recs:
            out.append((f"{r['name']}~dddd64", PLAY / f"{r['ctl']}.mp4", PLAY / f"{r['name']}.mp4"))
    return out


def st_bg(recs):
    """Rule part 4 with the background-stability sheet's tool, one pair a call."""
    have = {x["label"] for x in rows(MEAS / "bg.jsonl")}
    for lab, ref, arm in bg_jobs(recs):
        if lab in have or not ref.exists() or not arm.exists():
            continue
        tick()
        t0, pf, of = time.time(), MEAS / "tmp" / "bg-pair.txt", MEAS / "tmp" / "bg-row.jsonl"
        pf.write_text(f"{lab} {ref} {arm}\n")
        of.unlink(missing_ok=True)
        p = subprocess.run([sys.executable, "-I", str(BGSTAB), "--pairs", str(pf), "--out", str(of)], capture_output=True, text=True, cwd=MEAS / "tmp")
        got = [x for x in rows(of) if x.get("label") == lab]
        row = got[0] if got else {"label": lab, "valid": False, "why": f"bgstab rc {p.returncode}: {p.stderr[-200:]}"}
        with (MEAS / "bg.jsonl").open("a") as f:
            f.write(json.dumps({**row, "took_s": round(time.time() - t0, 1)}) + "\n")
        print("bg", lab, bg_word(row), f"{time.time() - t0:.0f} s", now(), flush=True)


def bg_word(x):
    """The sheet's rule on one pair: (word, ratio)."""
    if not x or not x.get("valid"):
        return ("not readable" + (f" ({x.get('why')})" if x and x.get("why") else "")), None
    cd, ca = x["dense"].get("cam_px", 0), x["arm"].get("cam_px", 0)
    r = x.get("ratio_own", x.get("ratio_mean"))
    if min(cd, ca) < 0.5 or max(cd, ca) > 3 * min(cd, ca):
        return f"not counted (cameras {cd:.2f} and {ca:.2f} px a frame)", r
    out = r - 1 > BG_OUT or x["arm"]["static_frac"] < BG_STATIC * x["dense"]["static_frac"]
    return ("outside" if out else "inside"), r


def label(t):
    t = t.replace(":", " ").replace("'", "").replace(",", " ").replace("%", " ")
    return f"drawtext=text='{t}':x=10:y=8:fontsize=18:fontcolor=white:box=1:boxcolor=black@0.65:boxborderw=6"


def row_word(pat, o, w):
    return f"{'Lddd first forward ' + LOW[w].split(' ')[0] if pat == 'lddd' else 'dddd'} overlap {o}"


def st_pairs(recs):
    """One playable pair a clip and cell: the control dddd overlap 64 left, the cell's row right, labelled; above the whole
    frame at 640 px a side, below the window's surroundings pixel for pixel (640x384 a side), since scaling down hides
    fine shimmer. From the lossless frames of both clips, encoded once with the one export, the right clip's sound.
    A cell whose frames are the control's own (crc) gets no pair."""
    PAIRD.mkdir(parents=True, exist_ok=True)
    picks = []
    for cell, (pat, o, w) in CELLS.items():
        for k in KEYS:
            r, c = recs.get(nm(pat, w, o, k)), recs.get(nm("dddd", w, 64, k))
            if not r or not c or r["canon"] == c["name"]:
                continue
            out = PAIRD / f"{cell}_{k}.mp4"
            picks.append({"file": out.name, "cell": cell, "key": k, "left": c["name"], "right": r["name"], "right_frames_of": r["canon"]})
            if out.exists():
                continue
            tick()
            vx, vy = VIEW[w][r["case"]]
            tl, tr = f"dddd overlap 64 (control) {WORD[r['case']]} {k} {w}x{H}", f"{row_word(pat, o, w)} {WORD[r['case']]} {k} {w}x{H}"
            fc = (f"[0:v]split[a0][a1];[1:v]split[b0][b1];[a0]scale=640:{366 if w == 1344 else 480},{label(tl)}[wl];"
                  f"[b0]scale=640:{366 if w == 1344 else 480},{label(tr)}[wr];[a1]crop=640:384:{vx}:{vy},{label('1 to 1')}[cl];"
                  f"[b1]crop=640:384:{vx}:{vy},{label('1 to 1')}[cr];[wl][wr]hstack=inputs=2[t];[cl][cr]hstack=inputs=2[b];[t][b]vstack=inputs=2[v]")  # fmt: skip
            part, snd = out.with_suffix(".part.mp4"), OUT / f"{r['name']}.mp4"
            ff("-i", EXP / f"{c['name']}.mp4", "-i", EXP / f"{r['canon']}.mp4", *(["-i", snd] if snd.exists() else []), "-filter_complex_threads", "1",
               "-filter_complex", fc, "-map", "[v]", *(["-map", "2:a?", "-c:a", "copy"] if snd.exists() else []), *X264, "-movflags", "+faststart", part)  # fmt: skip
            part.rename(out)
            print("pair", out, now(), flush=True)
    (PAIRD / "picks.json").write_text(json.dumps(picks, indent=1))


def st_lists(recs):
    """vbench.list for `fasth3-score --list`: every distinct clip, the three dimensions of rule part 5."""
    (DATA / "vb").mkdir(exist_ok=True)
    vb = [f"{PLAY / (r['name'] + '.mp4')} {r['name']} {','.join(DIMS)} {DATA / 'vb' / (r['name'] + '.log')}" for r in distinct(recs)
          if (PLAY / f"{r['name']}.mp4").exists()]  # fmt: skip
    (DATA / "vbench.list.part").write_text("\n".join(vb) + "\n")
    (DATA / "vbench.list.part").rename(DATA / "vbench.list")
    print(f"lists: {len(vb)} clips for VBench in {DATA / 'vbench.list'}", flush=True)


def vbench():
    out = {}
    for p in sorted((DATA / "vb").glob("*.log")) if (DATA / "vb").exists() else []:
        for line in p.read_text(errors="replace").splitlines():
            if line.startswith("VB "):
                try:
                    out[p.stem] = json.loads(line[3:])
                except ValueError:
                    pass
    return out


def mean(xs):
    xs = [x for x in xs if isinstance(x, (int, float))]
    return sum(xs) / len(xs) if xs else None


def fm(x, nd=2):
    return "-" if x is None else f"{x:.{nd}f}"


def rel(a, b):
    return None if a is None or not b else a / b


def times(a, b):
    r = rel(a, b)
    return "-" if r is None else f"{r:.2f}x"


def judge():
    import note1098

    recs, m, vb = records(), measures(), vbench()
    bg = {x["label"]: x for x in rows(MEAS / "bg.jsonl")}
    look = json.loads((HERE / "look.json").read_text()) if (HERE / "look.json").exists() else {}
    arms, dec = note1098.read(OUT)
    speed = note1098.cells(arms, dec)
    L, verdict = [], {}
    add = L.append

    def g(name, kind, field):
        r = recs.get(name)
        x = m.get(f"{r['canon'] if r and kind not in ('first', 'own64') else name}:{kind}") if r else m.get(f"{name}:{kind}")
        return (x or {}).get(field)

    def anc(k, w, kind):  # the anchor's reading for a clip of width w
        return (m.get(f"{anchor(k)}:{'shimwin' if kind == 'win' else 'shim' if w == 1344 else 'shimc1024'}") or {}).get("shimmer_p90")

    def bgw(name, ref):
        r = recs.get(name)
        if r and ref == "dddd64" and r["canon"] == r["ctl"]:
            return "the control's own frames", 1.0
        return bg_word(bg.get(f"{r['canon'] if r else name}~{ref}"))

    add("t1098: all dense (dddd) with a low-res first forward (Lddd) and VAE tile overlap 32, at 1344x768 and 1024x768")
    add(f"Written {now()} 2026-12-01 by tt-project/t1098/score1098.py from the records; the rule: RULE.txt beside this file (05:10 PST, before any clip).")
    add("Every clip: Mystic 0.25 as served (v1tm025; worker H3_SOL_ATTN=1 H3_SOL_TAU=1.13 H3_SOL_DENSE_STEPS=3 MINIMAX_H3_ADALN_PRECOMPUTE_ROWS=160),")
    add("ltx-rt ad0eadcc6592, blx04, start + last frame, 4 forwards, 10 s (243 frames), with sound.")
    add("PROMPT REUSE IS OFF ON EVERY CLIP (MINIMAX_H3_PROMPT_REUSE=0): each request encodes its prompt, as a stream's clip does.")
    add("Attention mode of every row: dense on all four forwards (request env H3_SOL_DENSE_JOB=1). d = dense forward at full size,")
    add("L = dense forward at the low-res size: 896x512 (scale 2/3) at 1344x768; 640x480 (scale 5/8) at 1024x768, because the pipeline's")
    add("size rule refuses 2/3 there (latent 48x64 -> 32x42.67). The 1024x768 Lddd rows are 5/8 rows.")
    add("Only the first forward's size and the decode overlap differ from the served recipe. The model card's two-pass learned-upscaler")
    add("recipe is task 1094's, not in this table.")
    add("Start and last frames at 1024x768 are OUR centre crop (columns 160-1183) of the 1344x768 frames.")
    add(EXPORT + ".")
    add("Overlap-32 rows (as task 1082): the SAME latents decoded again in a second process with H3_VAE_TILE_OVERLAP=32; the row's clip time")
    add("= its overlap-64 clip's rendered time minus the decode seconds saved on the same latents (decode@64 - decode@32, both timed from")
    add("the kept latents). No clip was rendered with overlap 32 end to end.")
    add("Tile layout (split_tiles, tile 256): at 1344x768 overlap 64 decodes 7x4 tiles, overlap 32 decodes 6x4 and packs the spare mesh")
    add("columns; at 1024x768 BOTH overlaps give the same 5x4 tiles, so there the switch changes no tile border and only packs chunks into")
    add("the 3 spare mesh columns (pack_spare_columns).")
    same = sorted(r["name"] for r in recs.values() if r["canon"] != r["name"])
    diff32 = sorted(r["name"] for r in recs.values() if r["o"] == 32 and r["canon"] == r["name"])
    if same:
        add(f"Frames identical by crc to the overlap-64 decode of the same latents ({len(same)} overlap-32 rows; they read that row's export and measures): " + ", ".join(same) + ".")
    if diff32:
        add(f"Overlap-32 rows with frames of their own ({len(diff32)}): " + ", ".join(diff32) + ".")
    add("Times are device seconds of the pipeline call in our driver (drive_t1098.py), export not in it. The driver's control and")
    add("the served clip: dense on every forward (dddd, overlap 64) is what the stream boxes serve on Mystic stream clips since 04:41 PST 12-01")
    add("(message id 2138: the stream owner's chat agent reads 10.1 s a clip at 1344x768 on two boxes and 7.4 s at 1024x768 on one; its figures, not")
    add("measured here), so the control dddd@64 is the served baseline; before that the served clip was ddds (9.06 s on blx04). A real 1344x768")
    add("stream clip packs into the 79872 rung and ours into 77824: 0.035 s a full-size forward is added below ('as a stream clip'). No rung")
    add("of a real 1024x768 stream clip is on record: those times are as measured.")
    add("")
    add("1. SPEED (not part of PASS/MISS)")
    warm = [r for r in rows(OUT / "renders.jsonl") if r.get("warm_up") and "render_s" in r]
    if warm:
        add("  not timed (warm-up clips: compile, trace capture): " + ", ".join(f"{re.sub(r'^warm_j[0-9]+_', '', r['name'])} {r['render_s']:.1f} s" for r in warm))
    for a, rs in arms.items():
        pat, w = a.split("-")
        n = len(rs[0]["step_s"])
        st = [mean([r["step_s"][i] for r in rs if len(r["step_s"]) == n]) for i in range(n)]
        sec = {k: mean([r["sections_s"].get(k, 0.0) for r in rs]) for k in PARTS}
        clip, den = mean([r["render_s"] for r in rs]), sec.get("denoising")
        low = sorted({x for r in rs for x in re.findall(r"low-res first stage: [^|\n]*?latent (\d+x\d+)", "\n".join(r.get("log", [])))})
        rung = sorted({f"{s}->{b}" for r in rs for s, b in re.findall(r"packed sequence (\d+) -> bucket (\d+)", "\n".join(r.get("log", [])))})
        add(f"  {pat.replace('l', 'L', 1)} {w}x{H} overlap 64, {len(rs)} clips ({', '.join(sorted(r['name'].split('-', 2)[2] for r in rs))}): {fm(clip)} s a clip"
            f" ({fm(min(r['render_s'] for r in rs))}-{fm(max(r['render_s'] for r in rs))})")
        add(f"      forwards {' + '.join(fm(x) for x in st)} = {fm(sum(st))} s; denoise set-up {fm(den - sum(st) if den is not None else None)} s; "
            + ", ".join(f"{PARTS[k]} {fm(v)}" for k, v in sec.items() if k != "denoising")
            + f"; rest {fm(clip - sum(v for v in sec.values() if v is not None))} s (pipeline code between the stages)")
        add(f"      ran {'/'.join(sorted({r['pattern_ran'] for r in rs}))}, dense flags {'ok' if all(r.get('flags_ok') for r in rs) else 'NOT OK'} on every clip"
            + (f"; low-res line of the pipeline: latent {', '.join(low)}" if low else "; no low-res line (every forward at full size)")
            + (f"; packed sequence -> rung: {', '.join(rung)}" if rung else ""))
        for o in (64, 32):
            d = dec.get((a, o))
            if d:
                add(f"      decode from the kept latents, overlap {o}: {fm(mean([x['decode_wall_s'] for x in d.values()]))} s ({len(d)} clips)")
    add("  How the forwards were checked: the driver records H3's dense flag of each forward and the pipeline's 'low-res first stage' line per")
    add("  clip (pattern ran, flags ok above); _is_sol_dense_step returns dense for every forward under H3_SOL_DENSE_JOB=1, and the low-res")
    add("  stage covers forward 1 only (MINIMAX_H3_LOWRES_STEPS=1), so forwards 2-4 run dense at full size.")
    for cell, (pat, o, w) in CELLS.items():
        c = speed.get(cell)
        if not c:
            add(f"  cell {cell}: no timed clip")
            continue
        s = c.get("as_stream_clip_s", c["clip_s"])
        c["line_s"] = s
        add(f"  cell {cell}: {c['clip_s']:.2f} s a clip (overlap 64 {c['at64_s']:.2f} s - {c['overlap_saved_s']:.2f} s of decode; {c['clips']} clips)"
            + (f"; as a stream clip {s:.2f} s" if "as_stream_clip_s" in c else "; as measured (no stream rung on record)") + f": {note1098.lines_of(s)}")
    for w in (1344, 1024):
        a, b = speed.get(f"lddd32-{w}"), speed.get(f"dddd32-{w}")
        if a and b:
            lo, ov = b["at64_s"] - a["at64_s"], mean([a["overlap_saved_s"], b["overlap_saved_s"]])
            add(f"  {w}x{H}: the low-res first forward saves {lo:.2f} s a clip (dddd@64 {b['at64_s']:.2f} - Lddd@64 {a['at64_s']:.2f}); task 1082 measured {OLD_LOWRES_S:.2f} s"
                f" on ddds at 1344x768 (scale 2/3): {'within 0.1 s' if abs(lo - OLD_LOWRES_S) <= 0.1 else f'gap {lo - OLD_LOWRES_S:+.2f} s'}"
                + ("" if w == 1344 else " (another size and scale 5/8: not like for like)"))
            add(f"  {w}x{H}: overlap 32 saves {ov:.2f} s of decode (dddd {b['overlap_saved_s']:.2f}, Lddd {a['overlap_saved_s']:.2f}); task 1082 measured {OLD_OVERLAP_S:.2f} s"
                f" at 1344x768: {'within 0.1 s' if abs(ov - OLD_OVERLAP_S) <= 0.1 else f'gap {ov - OLD_OVERLAP_S:+.2f} s'}"
                + ("" if w == 1344 else " (another size, same tile grid at both overlaps: not like for like)"))
    if (HERE / "gap.txt").exists():
        L.extend("  " + x for x in (HERE / "gap.txt").read_text().splitlines())
    add("")
    for w in (1344, 1024):
        cross = "" if w == 1344 else " (the anchor's centre crop: a cross-size reading)"
        add(f"2. {w}x{H}, PER ROW AND CLIP (every row: attention dense x4; export as above; prompt reuse off)")
        add(f"  shimmer = shimmer_p90 (worst tenth), whole frame / window; 'x dddd' against the control of this size, 'x anchor' against the 8-forward all-dense clip{cross}")
        for pat, o in ROWS:
            names = [nm(pat, w, o, k) for k in KEYS if nm(pat, w, o, k) in recs]
            if not names:
                add(f"  {row_word(pat, o, w)}: no clip")
                continue
            tw = " [frames = its overlap-64 row's]" if all(recs[n]["canon"] != n for n in names) else ""
            add(f"  {row_word(pat, o, w)}{' (control)' if (pat, o) == ('dddd', 64) else ''}{tw}")
            for n in names:
                k, c = recs[n]["key"], recs[n]["ctl"]
                sw, sx = g(n, "shim", "shimmer_p90"), g(n, "shimwin", "shimmer_p90")
                f1, kp, o6 = m.get(f"{recs[n]['canon']}:first") or {}, m.get(f"{recs[n]['canon']}:kept") or {}, m.get(f"{n}:own64") or {}
                add(f"    {k:7} shimmer {fm(sw, 3)} / {fm(sx, 3)}; x dddd {times(sw, g(c, 'shim', 'shimmer_p90'))} / {times(sx, g(c, 'shimwin', 'shimmer_p90'))};"
                    f" x anchor {times(sw, anc(k, w, 'full'))} / {times(sx, anc(k, w, 'win'))}; detail {fm(g(n, 'shim', 'detail'))};"
                    f" band F {fm(g(n, 'band', 'F'), 3)} / fur {fm(g(n, 'bandwin', 'F'), 3)}; kept {fm(kp.get('start_db'), 1)} / {fm(kp.get('last_db'), 1)} dB;"
                    f" sound {fm(g(n, 'sound', 'lufs'), 1)} LUFS, peak {fm(g(n, 'sound', 'true_peak_dbfs'), 1)} dBTP, full scale {fm(g(n, 'sound', 'full_scale_pct'), 3)}%"
                    + (f"; first pass against control: PSNR {fm(f1.get('psnr_db'), 1)} dB, PCC {fm(f1.get('pcc'), 4)}, sound cosine {fm(f1.get('sound_cos'), 3)}" if f1 else "")
                    + (f"; against its own overlap-64 decode: PSNR {fm(o6.get('psnr_db'), 1)} dB (lowest frame {fm(o6.get('psnr_min_db'), 1)}){' UNDER 30 dB' if o6.get('psnr_db', 99) < 30 else ''},"
                       f" border step at most {max(o6['seam']['band_max']):.3f} against {o6['seam']['away_p95']:.3f} (95th centile away from borders)" if o6 else ""))
                bw = [f"against {'the anchor' if ref == 'anchor' else 'dddd@64'}{cross if ref == 'anchor' else ''}: {x[0]}" + (f" (ratio {x[1]:.2f})" if x[1] is not None else "")
                      for ref in ("anchor", "dddd64") if not (ref == "dddd64" and n == c) for x in [bgw(n, ref)]]  # fmt: skip
                add(f"            background {'; '.join(bw)}")
            v = {d: mean([vb.get(recs[n]["canon"], {}).get(d) for n in names]) for d in DIMS}
            add("    VBench means: " + (", ".join(f"{VB_SHORT[d]} {fm(v[d], 4)}" for d in DIMS) if all(x is not None for x in v.values()) else "not scored yet"))
        add("")
    add("3. THE CALL, per cell (rule parts 2-9 on the cell's row against the control dddd@64 of its size)")
    for cell, (pat, o, w) in CELLS.items():
        ks = [k for k in KEYS if nm(pat, w, o, k) in recs and nm("dddd", w, 64, k) in recs]
        R, C = [nm(pat, w, o, k) for k in ks], [nm("dddd", w, 64, k) for k in ks]
        miss, untaken, parts = [], [], {}
        ident = bool(R) and all(recs[r]["canon"] == c for r, c in zip(R, C))

        def cmp(kind, field, word, tol=TOL, one=ONE):
            a, b = [g(r, kind, field) for r in R], [g(c, kind, field) for c in C]
            prs = [(x, y) for x, y in zip(a, b) if x is not None and y is not None]
            if not prs:
                return None, f"{word} not taken"
            ma, mb = mean([x for x, _ in prs]), mean([y for _, y in prs])
            worst = max((x / y if y else 1.0) for x, y in prs)
            bad = (mb > 0 and ma / mb > tol) or worst > one
            near = f" [narrow: {ma / mb:.3f}x against the limit {tol:.2f}x]" if mb > 0 and not bad and ma / mb > tol - 0.03 else ""
            return bad, f"{word} mean {times(ma, mb)} dddd (worst clip {worst:.2f}x){near}"

        # 2 band
        b_w, b_f = cmp("band", "F", "whole frame"), cmp("bandwin", "F", "fur window")
        parts["2"] = (None if b_w[0] is None else bool(b_w[0] or b_f[0]), f"band flicker F: {b_w[1]}; {b_f[1]}")
        # 3 shimmer
        s_w, s_x = cmp("shim", "shimmer_p90", "whole frame"), cmp("shimwin", "shimmer_p90", "window")
        da, db = mean([g(r, "shim", "detail") for r in R]), mean([g(c, "shim", "detail") for c in C])
        soft = da is not None and db and da / db < 0.95
        rem = []
        for k, r in zip(ks, R):
            a, b = rel(g(r, "shim", "shimmer_p90"), anc(k, w, "full")), rel(g(r, "shimwin", "shimmer_p90"), anc(k, w, "win"))
            ok = [x <= TOL for x in (a, b) if x is not None]
            rem.append((k, "not read" if not ok else "removed" if all(ok) else "partly" if any(ok) else "not removed", a, b))
        crem = []
        for k, c in zip(ks, C):
            a, b = rel(g(c, "shim", "shimmer_p90"), anc(k, w, "full")), rel(g(c, "shimwin", "shimmer_p90"), anc(k, w, "win"))
            ok = [x <= TOL for x in (a, b) if x is not None]
            crem.append("not read" if not ok else "removed" if all(ok) else "partly" if any(ok) else "not removed")
        vs = [(k, rel(g(r, "shim", "shimmer_p90"), g(c, "shim", "shimmer_p90")), rel(g(r, "shimwin", "shimmer_p90"), g(c, "shimwin", "shimmer_p90")))
              for k, r, c in zip(ks, R, C)]  # fmt: skip
        parts["3"] = (None if s_w[0] is None else bool(s_w[0] or s_x[0]),
                      f"shimmer_p90: {s_w[1]}; {s_x[1]}; detail {times(da, db)} dddd{' (softer)' if soft else ''}")
        # 4 background
        words, bad4 = [], False
        for k, r, c in zip(ks, R, C):
            if w == 1344:
                x, y = bgw(r, "anchor"), bgw(c, "anchor")
                bad4 |= x[0] == "outside" and y[0] != "outside"
                words.append(f"{k} {x[0]}" + (f" {x[1]:.2f}" if x[1] is not None else "") + f" (control {y[0]}" + (f" {y[1]:.2f}" if y[1] is not None else "") + ")")
            else:
                x = bgw(r, "dddd64")
                bad4 |= x[0] == "outside"
                words.append(f"{k} {x[0]}" + (f" {x[1]:.2f}" if x[1] is not None and x[0] != "the control's own frames" else ""))
        took4 = all((f"{recs[r]['canon']}~{'anchor' if w == 1344 else 'dddd64'}" in bg) or (w == 1024 and recs[r]["canon"] == c) for r, c in zip(R, C)) and bool(R)
        parts["4"] = (bad4 if took4 else None, f"background against {'the 8-forward anchor' if w == 1344 else 'dddd@64'}: " + ("; ".join(words) if took4 else "not taken"))
        # 5 VBench
        va, vc = ({d: mean([vb.get(recs[n]["canon"], {}).get(d) for n in X]) for d in DIMS} for X in (R, C))
        full5 = bool(R) and all(isinstance(vb.get(recs[n]["canon"], {}).get(d), (int, float)) for n in R + C for d in DIMS)
        if full5:
            rl = {d: (va[d] / vc[d] - 1) * 100 for d in DIMS}
            parts["5"] = (any(x < -1 for x in rl.values()), "VBench against dddd: " + ", ".join(f"{VB_SHORT[d]} {rl[d]:+.2f}%" for d in DIMS))
        else:
            parts["5"] = (None, "VBench not taken")
        # 6 sound
        la, lc = mean([g(r, "sound", "lufs") for r in R]), mean([g(c, "sound", "lufs") for c in C])
        pk = [(g(r, "sound", "true_peak_dbfs"), g(c, "sound", "true_peak_dbfs")) for r, c in zip(R, C)]
        fa, fc_ = mean([g(r, "sound", "full_scale_pct") for r in R]), mean([g(c, "sound", "full_scale_pct") for c in C])
        if la is None or lc is None:
            parts["6"] = (None, "sound not taken")
        else:
            bad6 = abs(la - lc) > 3 or any(a is not None and a > 0 and not (b is not None and b > 0) for a, b in pk) or (fa or 0) - (fc_ or 0) > 0.1
            parts["6"] = (bad6, f"sound: {la:.1f} LUFS (dddd {lc:.1f}), highest true peak {fm(max([a for a, _ in pk if a is not None], default=None), 1)} dBTP"
                                f" (dddd {fm(max([b for _, b in pk if b is not None], default=None), 1)}), full-scale share {fm(fa, 3)}% (dddd {fm(fc_, 3)}%)")
        # 7 frames kept
        ka = mean([x for r in R for x in ((m.get(f"{recs[r]['canon']}:kept") or {}).get("start_db"), (m.get(f"{recs[r]['canon']}:kept") or {}).get("last_db"))])
        kc = mean([x for c in C for x in ((m.get(f"{c}:kept") or {}).get("start_db"), (m.get(f"{c}:kept") or {}).get("last_db"))])
        parts["7"] = (None, "frames kept not taken") if ka is None or kc is None else (kc - ka > 1, f"frames kept: {ka:.1f} dB (dddd {kc:.1f} dB)")
        # 8 face, 9 the look: an AI look on stills, recorded in look.json
        for p, word in (("8", "face"), ("9", "the look")):
            x = (look.get(cell) or {}).get(p)
            parts[p] = (False, f"{word}: the control's own frames") if ident and not x else (None, f"{word} not taken") if not x else (bool(x.get("miss")), f"{word}: {x.get('note', '')}")
        for p, (bad, _) in parts.items():
            if bad:
                miss.append(p)
            elif bad is None:
                untaken.append(p)
        call = "UNCLEAR" if len(ks) < 3 else "MISS" if miss else "UNCLEAR" if untaken else "PASS"
        c = speed.get(cell) or {}
        verdict[cell] = {"call": call, "miss": miss, "not_taken": untaken, "clips": len(ks), "identical_to_control": ident, "clip_s": c.get("clip_s"),
                         "as_stream_clip_s": c.get("as_stream_clip_s"), "line_s": c.get("line_s"), "parts": {p: {"miss": b, "text": t} for p, (b, t) in parts.items()},
                         "removed": [x[1] for x in rem], "control_removed": crem, "swims": bool(parts["4"][0]),
                         "shimmer_vs_dddd": vs, "anchor": [list(x) for x in rem]}  # fmt: skip
        add(f"  {cell}: {call}" + (f" (missed part {', '.join(miss)})" if miss else "") + (f" (not taken: part {', '.join(untaken)})" if untaken else "")
            + f"; {len(ks)} clips" + ("; FRAMES ARE THE CONTROL'S OWN (the overlap switch changes no tile at this size)" if ident else ""))
        if c.get("line_s") is not None:
            add(f"      time: {c['line_s']:.2f} s a clip{' as a stream clip' if 'as_stream_clip_s' in c else ''}: {note1098.lines_of(c['line_s'])}")
        for p in sorted(parts):
            add(f"      {p} {'MISS' if parts[p][0] else 'not taken' if parts[p][0] is None else 'ok'}: {parts[p][1]}")
        add("      against the 8-forward anchor" + ("" if w == 1344 else " (centre crop, cross-size)") + ": "
            + "; ".join(f"{k} {word} ({'-' if a is None else f'{a:.2f}x'} whole, {'-' if b is None else f'{b:.2f}x'} window)" for k, word, a, b in rem)
            + f"; the control dddd@64: {', '.join(crem)}")
        if parts["4"][0]:
            add("      the background swims by the sheet's rule: this cell does not land, whatever its time")
        env = "H3_SOL_DENSE_JOB=1" + (f" MINIMAX_H3_LOWRES_STEPS=1 MINIMAX_H3_LOWRES_SCALE={SCALE[w]}" if pat == "lddd" else "")
        add(f"      proposal for the stream worker ({'a pass' if call == 'PASS' else 'a miss, sent with its pairs' if call == 'MISS' else 'not settled yet, sent with its pairs'}; never a default): request env {env};"
            f" worker env H3_VAE_TILE_OVERLAP=32 (read at model load: a worker restart)" + ("" if w == 1344 else " [changes no pixel at 1024x768, only the decode's packing]")
            + "; off: " + ("leave MINIMAX_H3_LOWRES_STEPS and MINIMAX_H3_LOWRES_SCALE out of the request (the clip is dddd again), " if pat == "lddd" else "")
            + "unset H3_VAE_TILE_OVERLAP and restart the worker (overlap 64 again); without H3_SOL_DENSE_JOB=1 the clip is ddds.")
        add("      open condition: the user's look at the pairs")
    add("")
    add("4. WHAT THE LOOK WAS")
    add("  " + (look.get("how") or "No look was taken yet: parts 8 and 9 are open."))
    add("  Not done: no speech or lip-sync reading of the sound (the hedgehog and owl prompts hold spoken lines); no look by a person;")
    add("  no clip rendered end to end with overlap 32; no 8-forward clip rendered (the anchor is task 1066's).")
    add("")
    if (HERE / "prompts.txt").exists():  # the prompt check of message id 2142
        add("5. THE PROMPT EACH CLIP WAS SENT (message id 2142)")
        L.extend("  " + x for x in (HERE / "prompts.txt").read_text().splitlines())
        add("")
    add("Files: clips/ (every row's export and the anchors), pairs/ (one mp4 a clip and cell: control left, the cell right, whole frame above,")
    add("the window 1:1 below), pairs/stills/ (the sheets of the look), RULE.txt, index.html.")
    x = lambda v: "-" if v is None else f"{v:.2f}x"  # noqa: E731
    lead = ["", "THE LEAD: Lddd + overlap 32 against dddd at overlap 64, the served baseline (dense on every forward is live on Mystic stream clips",
            "since 04:41 PST 12-01). Times: this task's driver on blx04, prompt reuse off. The alley first, then the hedgehog."]
    short = []
    for w in (1344, 1024):
        a, b, v = speed.get(f"lddd32-{w}"), speed.get(f"dddd32-{w}"), verdict.get(f"lddd32-{w}")
        if not (a and b and v and a.get("line_s") is not None):
            lead.append(f"  {w}x{H}: Lddd + overlap 32 not measured")
            continue
        sa, sb = a["line_s"], b["at64_s"] + (4 * note1098.RUNG_S if w == 1344 else 0.0)
        head = (f"{w}x{H}: Lddd + overlap 32 {sa:.2f} s a clip against dddd {sb:.2f} s{' (both as a stream clip)' if w == 1344 else ''}: {sb - sa:.2f} s saved"
                f" ({b['at64_s'] - a['at64_s']:.2f} s the low-res first forward, {a['overlap_saved_s']:.2f} s the decode"
                + (f", {note1098.RUNG_S:.3f} s one full-size forward less in the stream rung" if w == 1344 else "") + f"); {note1098.lines_of(sa)}")
        call = v["call"] + (f" (missed part {', '.join(v['miss'])})" if v["miss"] else "") + (f" (not taken: part {', '.join(v['not_taken'])})" if v["not_taken"] else "")
        shim_line = "; ".join(f"{SCENE[k]} {x(p)} / {x(q)}" for k, p, q in v["shimmer_vs_dddd"])
        anc_line = "; ".join(f"{SCENE[k]} {word} ({x(p)} / {x(q)})" for k, word, p, q in v["anchor"])
        lead += [f"  {head}", f"      call by the rule: {call}; {v['clips']} clips" + ("; the background swims: does not land" if v["swims"] else ""),
                 f"      shimmer_p90 against dddd, whole frame / window: {shim_line}",
                 f"      against the 8-forward anchor{'' if w == 1344 else ' (centre crop, cross-size)'}: {anc_line}",
                 f"      {v['parts']['4']['text']}"]
        short.append(f"{head}; call {call}; shimmer_p90 against dddd (whole / window): {shim_line}; against the 8-forward anchor: {', '.join(v['removed'])}"
                     f" (dddd: {', '.join(v['control_removed'])})")
    L[2:2] = lead
    (DEST / "TABLE.txt").write_text("\n".join(L) + "\n")
    (DEST / "verdict.json").write_text(json.dumps({"at": now(), "cells": verdict, "speed": speed, "lead": short}, indent=1))
    page(L)
    print("\n".join(L))


def page(lines):
    picks = json.loads((PAIRD / "picks.json").read_text()) if (PAIRD / "picks.json").exists() else []
    out = ["<!doctype html><meta charset=utf-8><title>All dense with a low-res first forward and overlap 32</title>",
           "<style>body{font:14px sans-serif;max-width:1320px;margin:20px auto}video,img{max-width:100%}pre{white-space:pre-wrap;font-size:12px}</style>",
           "<h1>All dense with a low-res first forward and VAE tile overlap 32 (task 1098)</h1>",
           "<p>Left: dddd, overlap 64 (the control). Right: the cell. Above the whole frame, below the window pixel for pixel.</p>"]  # fmt: skip
    for cell in CELLS:
        mine = [p for p in picks if p["cell"] == cell and (PAIRD / p["file"]).exists()]
        out.append(f"<h2>{cell}</h2>" + ("" if mine else "<p>No pair: the cell's frames are the control's own, or no clip.</p>"))
        for p in mine:
            out.append(f"<h3>{html.escape(p['key'])}</h3><video controls loop preload=none src='pairs/{p['file']}'></video>")
            for s in ("look", "win", "face", "seam"):
                for n in {p["right"], p["right_frames_of"]}:
                    if (STILLS / f"{s}_{n}.jpg").exists():
                        out.append(f"<p><img loading=lazy src='pairs/stills/{s}_{n}.jpg'></p>")
    out.append("<h2>Table</h2><pre>" + html.escape("\n".join(lines)) + "</pre><p><a href='RULE.txt'>RULE.txt</a> <a href='TABLE.txt'>TABLE.txt</a></p>")
    (DEST / "index.html").write_text("\n".join(out) + "\n")


def brief():
    """One line a cell for a note: the call so far, its time, its shimmer against dddd and the anchor, its background."""
    v = json.loads((DEST / "verdict.json").read_text())
    out = ["LEAD " + x for x in v.get("lead", [])]
    for cell, c in v["cells"].items():
        p, t = c["parts"], f"{c['line_s']:.2f} s a clip" if c.get("line_s") is not None else "no time"
        out.append(f"{cell}: {c['call']}" + (f" (missed part {', '.join(c['miss'])})" if c["miss"] else "") + (f" (not taken yet: part {', '.join(c['not_taken'])})" if c["not_taken"] else "")
                   + f", {t}, {c['clips']} clips" + ("; frames are the control's own" if c["identical_to_control"] else "") + f"; {p['3']['text']}; against the 8-forward anchor: "
                   + f"{', '.join(c['removed'])} (dddd@64: {', '.join(c['control_removed'])}); {p['4']['text']}")  # fmt: skip
    print(" | ".join(out))


def work(stages):
    todo = {"export": st_export, "measure": st_measure, "frames": st_frames, "bg": st_bg, "pairs": st_pairs, "lists": st_lists}
    recs, s = records(), None
    try:
        for s in stages:
            todo[s](recs)
    except More:
        print(f"slice over in {s} after {time.time() - T0:.0f} s", now(), flush=True)
        sys.exit(3)
    print(f"work done: {','.join(stages)}; {len(recs)} records, {len(distinct(recs))} distinct", now(), flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "work":
        work(sys.argv[2].split(",") if len(sys.argv) > 2 else ["export", "measure", "frames", "bg", "pairs", "lists"])
    elif cmd == "judge":
        judge()
    elif cmd == "brief":
        brief()
    else:
        sys.exit(__doc__)
