"""post1873.py (task 1873; task 1857's post1857.py with the changes named here): the CPU post step on the box that holds the raw frames (yyz2-d30u08). No device, no model.
Run: nice -n 19 $T/venv/bin/python post1873.py <out root> <console dir> <post dir> [<pan clip of task 1857 for the start-only pair>]   (4 threads at most)
Per clip (<out root>/<cell>/<arm>/s<seed>/frames.yuv, 243 frames of planar yuv420 1344x768, BT.601 tv range):
  - <post>/v-<cell>-<arm>-s<seed>.mp4: the colour video at half size with its frame-difference video
    (|Y(n) - Y(n-1)| x 8, taken at full size, then halved) directly under it and a label band (cell, arm, seed, render
    time, box, tree). One encode line for every clip: ENC.
  - still-area flicker on the raw frames (h3_clip_measures.still_flicker: mean |Y(n+1) - Y(n)| of every 4th n from 24 on
    the pixels that stay put between frames 8 and 24) and the share of such pixels.
  - every cell (task 1857: cell A-fl only): the clip at the equal encode EQ (the x264 line of tt-project/t1762/consoleread1762.sh) and the same
    flicker read on that encode, decoded again.
Console clips (<console dir>/<name>.mp4): the same equal encode and the same flicker read.
Crop pairs: <post>/crop-<cell>-s<seed>.mp4, a 480x384 window of the twin beside the same window of arm s7 at 2x
(nearest pixel), 24 frames a second.
Side-by-side pairs (new in 1873): <post>/pair-B-fl-s<seed>.mp4, the whole frame of the twin (left) beside arm s7 (right),
each 640x368, 1280 wide with a label band; and <post>/pair-B-start-s42.mp4, task 1857's pan-prompt clip of arm s7
(left, the 4th argument) beside this task's still-prompt clip (right), same noise.
Resumes: a finished file or row is not made again. Writes <post>/post.json."""
import datetime
import json
import os
import sys
from pathlib import Path

for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[k] = "4"
import av  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h3_clip_measures as hm  # noqa: E402

cv2.setNumThreads(4)
ROOT, CONSOLE, POST = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
W, H, N = 1344, 768, 243
TAGS = "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv"
ENC = {"preset": "medium", "crf": "18", "x264-params": TAGS}
EQ = {"preset": "veryfast", "crf": "23", "x264-params": TAGS + ":bframes=0:mbtree=0"}
BOX, TREE = "yyz2-d30u08", "b5fe2096ada7"
CROPS = {"B-fl": (43, 864, 200)}  # cell: seed, x, y of the 480x384 window (task 1857's window of scene B)
PAN = Path(sys.argv[4]) if len(sys.argv) > 4 else None
PST = datetime.timezone(datetime.timedelta(hours=-8))
POST.mkdir(parents=True, exist_ok=True)
STATE = POST / "post.json"
rows = json.loads(STATE.read_text()) if STATE.exists() else {}


def save():
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(rows, indent=1, sort_keys=True))
    tmp.rename(STATE)


def frames_of(p):
    return np.memmap(p, np.uint8, "r").reshape(N, H * 3 // 2, W)


def writer(path, w, h, opts):
    c = av.open(str(path), "w")
    s = c.add_stream("libx264", rate=24)
    s.width, s.height, s.pix_fmt, s.options = w, h, "yuv420p", dict(opts)
    s.codec_context.thread_count = 4
    return c, s


def put(c, s, planar):
    for pkt in s.encode(av.VideoFrame.from_ndarray(planar, format="yuv420p")):
        c.mux(pkt)


def close(c, s, tmp, path):
    for pkt in s.encode():
        c.mux(pkt)
    c.close()
    os.rename(tmp, path)


def luma_of(path):
    """Y plane of every frame of an mp4 as float32 (n, h, w), as stored."""
    c = av.open(str(path))
    out = [f.to_ndarray(format="yuv420p")[: f.height].astype(np.float32) for f in c.decode(video=0)]
    c.close()
    return np.stack(out)


def flicker(y):
    share = float(hm.still_mask(hm.trim(y, 16)[0]).mean())
    return {"flicker": round(hm.still_flicker(y), 4) if share > 0 else None, "still_share": round(share, 4)}


def band(text, w, h=24):
    b = np.full((h, w), 16, np.uint8)
    cv2.putText(b, text, (6, h - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, 235, 1, cv2.LINE_AA)
    return b


def planar(y, u, v):
    """Y (h, w) and U, V (h/2, w/2) as one yuv420p array (h * 3 / 2, w)."""
    h, w = y.shape
    return np.concatenate([y, u.reshape(h // 4, w), v.reshape(h // 4, w)])


def half(a):
    return cv2.resize(a, (a.shape[1] // 2, a.shape[0] // 2), interpolation=cv2.INTER_AREA)


def stacked(fr, path, label):
    w, h, bh = W // 2, H // 2, 24
    tmp = str(path) + ".tmp.mp4"
    c, s = writer(tmp, w, h * 2 + bh, ENC)
    lab = band(label, w, bh)
    grey = np.full(((h * 2 + bh) // 2, w // 2), 128, np.uint8)
    prev = None
    for n in range(N):
        f = np.asarray(fr[n])
        y = f[:H]
        u, v = f[H : H + H // 4].reshape(H // 2, W // 2), f[H + H // 4 :].reshape(H // 2, W // 2)
        d = np.zeros((H, W), np.uint8) if prev is None else cv2.convertScaleAbs(cv2.absdiff(y, prev), alpha=8.0)
        prev = y.copy()
        yy = np.concatenate([half(y), lab, 16 + (half(d).astype(np.uint16) * 219 // 255).astype(np.uint8)])
        uu, vv = grey.copy(), grey.copy()
        uu[: h // 2], vv[: h // 2] = half(u), half(v)
        put(c, s, planar(yy, uu, vv))
    close(c, s, tmp, path)


def equal(src_frames, path):
    """The clip at the equal encode; src_frames yields yuv420p arrays (h * 3 / 2, w)."""
    tmp = str(path) + ".tmp.mp4"
    c, s = writer(tmp, W, H, EQ)
    for f in src_frames:
        put(c, s, np.ascontiguousarray(f))
    close(c, s, tmp, path)


def crop_pair(cell, seed, x, y0):
    path = POST / f"crop-{cell}-s{seed}.mp4"
    a, b = (ROOT / cell / arm / f"s{seed}" / "frames.yuv" for arm in ("tw", "s7"))
    if path.exists() or not (a.exists() and b.exists()):
        return
    fa, fb = frames_of(a), frames_of(b)
    cw, ch, gap, bh = 480, 384, 8, 24
    w, h = cw * 4 + gap, ch * 2 + bh
    tmp = str(path) + ".tmp.mp4"
    c, s = writer(tmp, w, h, ENC)
    lab = band(f"{cell} seed {seed}, window x {x}..{x + cw} y {y0}..{y0 + ch} at 2x, 24 frames a second: "
               f"left the 4-step twin (tw), right arm s7 | {BOX} tree {TREE}", w, bh)

    def win(f):
        yy = f[:H][y0 : y0 + ch, x : x + cw]
        u = f[H : H + H // 4].reshape(H // 2, W // 2)[y0 // 2 : (y0 + ch) // 2, x // 2 : (x + cw) // 2]
        v = f[H + H // 4 :].reshape(H // 2, W // 2)[y0 // 2 : (y0 + ch) // 2, x // 2 : (x + cw) // 2]
        return [cv2.resize(p, (p.shape[1] * 2, p.shape[0] * 2), interpolation=cv2.INTER_NEAREST) for p in (yy, u, v)]

    for n in range(N):
        pa, pb = win(np.asarray(fa[n])), win(np.asarray(fb[n]))
        yy = np.concatenate([lab, np.concatenate([pa[0], np.full((ch * 2, gap), 16, np.uint8), pb[0]], 1)])
        uv = []
        for k in (1, 2):
            p = np.concatenate([pa[k], np.full((ch, gap // 2), 128, np.uint8), pb[k]], 1)
            uv.append(np.concatenate([np.full((bh // 2, w // 2), 128, np.uint8), p]))
        put(c, s, planar(yy, uv[0], uv[1]))
    close(c, s, tmp, path)
    rows.setdefault("crops", {})[path.name] = {"cell": cell, "seed": seed, "x": x, "y": y0, "w": cw, "h": ch}
    save()


for yuv in sorted(ROOT.glob("*/*/s*/frames.yuv")):
    cell, arm, seed = yuv.parts[-4], yuv.parts[-3], yuv.parts[-2]
    key = f"{cell}-{arm}-{seed}"
    if yuv.stat().st_size != N * H * W * 3 // 2:
        rows[key] = {"error": "size %d" % yuv.stat().st_size}
        save()
        continue
    row = rows.get(key, {})
    fr = frames_of(yuv)
    when = datetime.datetime.fromtimestamp(yuv.stat().st_mtime, PST).strftime("%Y-%m-%d %H:%M PST")
    out = POST / f"v-{key}.mp4"
    if not out.exists():
        stacked(fr, out, f"{cell} {arm} seed {seed[1:]} | rendered {when} | {BOX} | tree {TREE}")
    if "raw" not in row:
        row.update({"cell": cell, "arm": arm, "seed": int(seed[1:]), "rendered": when, "video": out.name})
        row["raw"] = flicker(np.asarray(fr[:, :H]).astype(np.float32))
    if "eq" not in row:
        e = POST / f"eq-{key}-crf23.mp4"
        if not e.exists():
            equal((np.asarray(fr[n]) for n in range(N)), e)
        row["eq"] = flicker(luma_of(e))
        row["eq"]["bytes"] = e.stat().st_size
    rows[key] = row
    save()
    print("clip", key, json.dumps(row), flush=True)

for mp4 in sorted(CONSOLE.glob("*.mp4")):
    key = "console-" + mp4.stem
    if key in rows:
        continue
    e = POST / f"eq-{mp4.stem}-crf23.mp4"
    c = av.open(str(mp4))
    src = [f.to_ndarray(format="yuv420p") for f in c.decode(video=0)]
    c.close()
    if not src or src[0].shape != (H * 3 // 2, W):
        rows[key] = {"error": "shape %s" % (src[0].shape if src else None,)}
    else:
        if not e.exists():
            equal(src, e)
        rows[key] = {"frames": len(src), "as_delivered": flicker(np.stack([f[:H] for f in src]).astype(np.float32)),
                     "eq": flicker(luma_of(e))}
    save()
    print("console", key, json.dumps(rows[key]), flush=True)



def pair(path, a, b, label):
    """Two raw clips side by side, whole frame, each 640x368: a left, b right."""
    if path.exists() or not (a.exists() and b.exists()):
        return False
    fa, fb = frames_of(a), frames_of(b)
    pw, ph, bh = 640, 368, 24  # 392 high: planar() needs a multiple of 4
    tmp = str(path) + ".tmp.mp4"
    c, s = writer(tmp, pw * 2, ph + bh, ENC)
    lab = band(label, pw * 2, bh)

    def small(f):
        u, v = f[H : H + H // 4].reshape(H // 2, W // 2), f[H + H // 4 :].reshape(H // 2, W // 2)
        return [cv2.resize(f[:H], (pw, ph), interpolation=cv2.INTER_AREA)] + [
            cv2.resize(p, (pw // 2, ph // 2), interpolation=cv2.INTER_AREA) for p in (u, v)]

    for n in range(N):
        pa, pb = small(np.asarray(fa[n])), small(np.asarray(fb[n]))
        yy = np.concatenate([lab, np.concatenate([pa[0], pb[0]], 1)])
        uv = [np.concatenate([np.full((bh // 2, pw), 128, np.uint8), np.concatenate([pa[k], pb[k]], 1)]) for k in (1, 2)]
        put(c, s, planar(yy, uv[0], uv[1]))
    close(c, s, tmp, path)
    rows.setdefault("pairs", {})[path.name] = {"left": str(a), "right": str(b), "label": label}
    save()
    return True


for seed in (42, 43, 44):
    a, b = (ROOT / "B-fl" / arm / f"s{seed}" / "frames.yuv" for arm in ("tw", "s7"))
    made = pair(POST / f"pair-B-fl-s{seed}.mp4", a, b,
                f"scene B, still-camera prompt, first + last, seed {seed}: LEFT the 4-step twin as served | RIGHT arm s7 "
                f"(8 steps) | raw clips | {BOX} tree {TREE}")
    print("pair B-fl", seed, made, flush=True)
if PAN is not None:
    made = pair(POST / "pair-B-start-s42.mp4", PAN, ROOT / "B-start" / "s7" / "s42" / "frames.yuv",
                f"scene B, start picture only, arm s7, seed 42, same noise: LEFT pan prompt (task 1857) | RIGHT "
                f"still-camera prompt (task 1873) | raw clips | {BOX} tree {TREE}")
    print("pair B-start 42", made, flush=True)

for cell, (seed, x, y0) in CROPS.items():
    crop_pair(cell, seed, x, y0)
    print("crop", cell, seed, flush=True)
print("POST DONE", flush=True)
