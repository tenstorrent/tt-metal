#!/usr/bin/env python3
"""read1519.py STEP: the measures of task 1519's device pan clips (ErosMax v1t, two passes, case ex2, label v1tp;
arm 2p = picture gain on, arm po = MINIMAX_H3_CHROMA_PICTURE_REF=0, same noise). CPU only, inputs read only.
Run it through read1519.sh, which puts every step under harness/bin/fasth3-cpu (one process, 4 threads).

  export  X/clips/<name>.mp4 per clip (task 1487's raw export: x264 veryfast crf 17, mbtree off), X/records.txt
          (the record's chroma_log lines, one PARSED line a clip, one PAIR byte line a pair), X/records.json,
          X/score.list (for `fasth3-score --list`; this script never scores)
  bgstab  X/bgstab-one.jsonl (--one a clip), X/bgstab-pairs.jsonl (key off in the dense place), X/bgstab-viz/
  chroma  X/rows/<name>.json: chroma magnitude over the start picture's at frames 0 8 24 120 (ramp1487.py's mag:
          the chroma planes minus an 8 px border) on the device frames and on the export, and task 1487's flicker
          (p0c1494.py's: luma of the export, frames 24 on, the frame step minus its mean, mean of the absolute)
  pairs   X/pairs/pan-s<seed>.mp4, floor-s44.mp4 (key off left, key on right, under each its frame step x AMP),
          X/pairs/diff-*.mp4 (|right - left| x AMP), X/crops/pan-s<seed>-f<frame>.png; from the lossless frames
  table   X/ROWS.md and X/rows.json
R = $T1519_ROOT (clips under R/out/v1tp, picture R/frames/ex2-first.png), X = $T1519_OUT. A clip that is not there
is named and skipped. An output that exists is kept (delete it to have it made again); records.txt, records.json,
score.list, ROWS.md and rows.json are written again at every call of their step."""
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_k, "4")
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

sys.dont_write_bytecode = True
cv2.setNumThreads(4)
F = "/home/smarton/fasth3"
R = Path(os.environ.get("T1519_ROOT") or f"{F}/data/t1519")
X = Path(os.environ.get("T1519_OUT") or f"{F}/private/erosmax-colour/t1519")
PIC = Path(os.environ.get("T1519_PIC") or R / "frames" / "ex2-first.png")
PY, BGSTAB = f"{F}/tt-metal/python_env/bin/python", f"{F}/tt-metal/tt-project/t990/bgstab.py"
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
W, H, M, LABEL, CASE = 1344, 768, 8, "v1tp", "ex2s-10-f8-"
CLIPS = ("po-s44-w", "2p-s44", "po-s44", "po-s44-w2", "2p-s42-w", "2p-s42", "po-s42", "2p-s43", "po-s43")
# pair, kind, left (key off: the dense place), right (key on, or the second key-off render), videos and crops
PAIRS = (
    ("pan-s44", "pan", "po-s44", "2p-s44", True),
    ("floor-s44", "floor", "po-s44", "po-s44-w2", True),
    ("floor-s44-w", "floor", "po-s44", "po-s44-w", False),
    ("pan-s42", "pan", "po-s42", "2p-s42", True),
    ("pan-s43", "pan", "po-s43", "2p-s43", True),
)
CF, CROPF, AMP = (0, 8, 24, 120), (0, 8, 24, 120, 240), 8
PW, PH = 640, 366  # one panel of the 2 x 2 pair video (1280 x 732)
REGIONS = {"top left": (176, 102, 320, 180), "top right": (848, 102, 320, 180)}  # x0, y0, w, h: quarter centres
WINS = {"left": (64, 64, 192, 192), "centre": (576, 288, 192, 192), "right": (1088, 480, 192, 192),
        "frame": (0, 0, W, H)}  # p0c1494.py's windows of a clip whose colour really changes  # fmt: skip
PIC_GAINS = (0.90, 0.990)  # policy.CHROMA_PICTURE_REF_GAINS of e1004b93bcb6
KEY = "MINIMAX_H3_CHROMA_PICTURE_REF"
DIMS = ("background_consistency", "subject_consistency", "imaging_quality")
BG = ("swim_mean", "swim_p95", "static_frac", "cam_px")
RE_PIC = re.compile(r"chroma ramp trim: picture gain ([\d.]+) is outside ([\d.]+) to ([\d.]+); left out")
RE_RAMP = re.compile(r"chroma ramp trim: gain ([\d.]+) at frame (\d+) is outside ([\d.]+) to ([\d.]+); ramp kept")


def name(s):
    return f"{LABEL}-{CASE}{s}"


def yuv(s):
    return R / "out" / LABEL / f"{name(s)}.yuv"


def mp4(s):
    return X / "clips" / f"{name(s)}.mp4"


def record(s):
    return json.loads((R / "out" / LABEL / f"{name(s)}.json").read_text())


def problem(s):
    """Why a clip cannot be read, None when it can. The driver writes the record after the frames."""
    if not yuv(s).exists():
        return "no .yuv"
    try:
        size = record(s).get("size", [W, H])
    except (OSError, ValueError) as e:
        return f"no readable record .json ({type(e).__name__}; the clip may still be written)"
    n = yuv(s).stat().st_size
    if list(size) != [W, H] or n == 0 or n % (W * H * 3 // 2):
        return f"size {size}, {n} bytes: not whole {W}x{H} yuv420p frames"
    return None


def present():
    ok = []
    for s in CLIPS:
        why = problem(s)
        if why:
            print(f"MISSING {name(s)}: {why}; skipped", flush=True)
        else:
            ok.append(s)
    return ok


def frames(s):
    return np.memmap(yuv(s), np.uint8, "r").reshape(-1, H * 3 // 2, W)


def mag(f):
    """ramp1487.py's mag, which is chroma_ramp._magnitude of the tree."""
    q = H // 4
    u, v = (np.asarray(f[a : a + q]).reshape(H // 2, W // 2).astype(np.float32)[M:-M, M:-M] for a in (H, H + q))
    return float(np.hypot(u - 128, v - 128).mean())


def picture_frame():
    """confirm1487.py's: the start picture as one yuv420p frame at clip size."""
    vf = f"scale={W}:{H}:flags=lanczos,format=yuv420p"
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-threads", "4", "-i", str(PIC), "-vf", vf,
                          "-frames:v", "1", "-f", "rawvideo", "-"], capture_output=True, check=True).stdout  # fmt: skip
    return np.frombuffer(raw, np.uint8).reshape(H * 3 // 2, W)


def tree_picture_mag():
    """chroma_ramp._picture_magnitude of e1004b93bcb6 on the start picture (RGB at clip size, as the pipeline has it)."""
    im = Image.open(PIC).convert("RGB")
    if im.size != (W, H):
        im = im.resize((W, H), Image.LANCZOS)
    b = np.asarray(im).reshape(H // 2, 2, W // 2, 2, 3).mean(axis=(1, 3), dtype=np.float32)[M:-M, M:-M]
    u, v = (np.rint(b @ np.float32(r) / 255) for r in ((-37.797, -74.203, 112.0), (112.0, -93.786, -18.214)))
    return float(np.hypot(u, v).mean())


def encode(s):
    """p0c1494.py's raw export (x264 veryfast crf 17, mbtree off), the encoder held to 4 threads."""
    tmp = mp4(s).with_suffix(".tmp.mp4")
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-threads", "4", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s",
           f"{W}x{H}", "-r", "24", "-i", str(yuv(s)), "-c:v", "libx264", "-preset", "veryfast", "-crf", "17",
           "-x264-params", "mbtree=0", "-pix_fmt", "yuv420p", "-threads", "4", str(tmp)]  # fmt: skip
    subprocess.run(cmd, check=True)
    os.replace(tmp, mp4(s))


def decode(path):
    raw = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-threads", "4", "-i", str(path), "-vsync", "0", "-f",
                          "rawvideo", "-pix_fmt", "yuv420p", "-"], capture_output=True, check=True).stdout  # fmt: skip
    return np.frombuffer(raw, np.uint8).reshape(-1, H * 3 // 2, W)


def flicker(vid, win):
    """p0c1494.py's flicker, a frame at a time (the same mean)."""
    x0, y0, w, h = win
    out, prev = [], None
    for k in range(24, len(vid)):
        c = vid[k, y0 : y0 + h, x0 : x0 + w].astype(np.float32)
        if prev is not None:
            d = c - prev
            out.append(float(np.abs(d - d.mean()).mean()))
        prev = c
    return float(np.mean(out)) if out else None


def parse(lines, rec, s):
    """What the tree's ChromaRampTrim did, by its log: it logs only what it leaves out, nothing when a gain applies."""
    d = {"ramp": "applied", "picture": "used", "lines": lines}
    env = rec.get("request_env")
    if (env.get(KEY) if isinstance(env, dict) else ("0" if s.startswith("po") else None)) == "0":
        d["picture"] = "off"
    for x in lines:
        if "no ramp to measure" in x:
            d["ramp"] = "none"
        if m := RE_RAMP.search(x):
            d.update(ramp="kept", ramp_gain=float(m.group(1)), ramp_bounds=[float(m.group(3)), float(m.group(4))])
        if m := RE_PIC.search(x):
            d.update(picture="left out", picture_gain=float(m.group(1)), picture_gain_from="log",
                     picture_bounds=[float(m.group(2)), float(m.group(3))])  # fmt: skip
    return d


def bytes_line(a, b):
    if a.shape != b.shape:
        return f"frame counts differ ({len(a)} {len(b)})"
    luma = chroma = 0
    for k in range(len(a)):
        d = a[k] != b[k]
        luma, chroma = luma + int(d[:H].sum()), chroma + int(d[H:].sum())
    if not luma + chroma:
        return f"equal ({a.size} bytes)"
    return f"DIFFER: {luma} luma bytes{' (luma planes identical)' if not luma else ''}, {chroma} chroma bytes of {a.size}"


def records(ok):
    out, js, tm = [f"records of {R / 'out' / LABEL}, written {time.strftime('%Y-%m-%d %H:%M:%S %Z')}"], {}, None
    if ok:
        tm = tree_picture_mag()
    twin = {on: off for _, kind, off, on, _ in PAIRS if kind == "pan"}
    for s in ok:
        rec = record(s)
        lines = [str(x) for x in rec.get("chroma_log") or []]
        d = parse(lines, rec, s)
        f0 = mag(frames(s)[0])
        ramp = {"applied": "applied (no line says it was kept)", "none": "none: no ramp to measure, clip as decoded",
                "kept": f"kept, gain {d.get('ramp_gain')} at frame 8 outside {d.get('ramp_bounds')} (logged)"}[d["ramp"]]  # fmt: skip
        if d["ramp"] == "none":
            pic = "NOT USED (the trim measured nothing)"
            d["picture"] = "none"
        elif d["picture"] == "off":
            g = d["would_be"] = tm / f0
            inside = PIC_GAINS[0] <= g < PIC_GAINS[1]
            pic = (f"OFF by {KEY}=0, would be {g:.4f} (tree formula on this clip's frame 0; "
                   f"{'inside' if inside else 'OUTSIDE'} {PIC_GAINS[0]} to {PIC_GAINS[1]})")  # fmt: skip
        elif d["picture"] == "left out":
            pic = f"LEFT OUT, value {d['picture_gain']:.4f} outside {d['picture_bounds']} (logged)"
        else:
            # The gain puts frame 0 at the picture's magnitude, so frame 0 over the picture is 1 when it is in the frames.
            t, seen = twin.get(s) or s.replace("2p", "po").removesuffix("-w"), abs(f0 / tm - 1) <= 0.004
            if not seen:
                d["picture"] = "not seen"
            pic = "USED" if seen else "NOT SEEN IN THE FRAMES (the log, silent, says used)"
            if t in ok:
                t0 = mag(frames(t)[0])
                d.update(picture_gain=tm / t0, picture_gain_from=f"tree formula, frame 0 of {name(t)}", frame0_on_over_off=f0 / t0)
                pic += (f", value {tm / t0:.4f} (tree formula: picture over frame 0 of key-off twin {t}; the log is silent "
                        f"when the gain applies), frame-0 chroma on / off measured {f0 / t0:.4f}")  # fmt: skip
            else:
                pic += f", value not known (key-off twin {t} is not there; the log is silent when the gain applies)"
            pic += f", this clip's frame 0 over the picture {f0 / tm:.4f} (1 with the gain in the frames)"
        d.update(arm=rec.get("arm"), env_key=(rec.get("request_env") or {}).get(KEY), frame0_over_picture=f0 / tm)
        js[name(s)] = d
        out.append(f"\n{name(s)}: arm {rec.get('arm')}, {KEY}={d['env_key'] if d['env_key'] is not None else 'unset'}, "
                   f"{len(frames(s))} frames, chroma_log {len(lines)} line(s)")  # fmt: skip
        out += [f"  LOG {x}" for x in lines]
        out.append(f"  PARSED {name(s)}: picture gain {pic}; ramp trim {ramp}")
    out.append("")
    for lab, kind, off, on, _ in PAIRS:
        if off in ok and on in ok:
            out.append(f"PAIR {lab} ({off} against {on}): {bytes_line(frames(off), frames(on))}")
        else:
            out.append(f"PAIR {lab}: skipped, missing " + " ".join(x for x in (off, on) if x not in ok))
    (X / "records.txt").write_text("\n".join(out) + "\n")
    (X / "records.json").write_text(json.dumps(js, indent=1))
    print("\n".join(out), flush=True)


def step_export():
    (X / "clips").mkdir(parents=True, exist_ok=True)
    (X / "vb").mkdir(exist_ok=True)
    ok = present()
    for s in ok:
        if mp4(s).exists():
            print(f"export {name(s)}: kept", flush=True)
            continue
        t0 = time.time()
        encode(s)
        print(f"export {name(s)}: {mp4(s)} ({time.time() - t0:.0f} s)", flush=True)
    records(ok)
    dims = ",".join(DIMS)
    rows = [f"{mp4(s)} t1519-{CASE}{s} {dims} {X / 'vb' / f'{CASE}{s}.log'}" for s in CLIPS if mp4(s).exists()]
    (X / "score.list").write_text("".join(x + "\n" for x in rows))
    print(f"score.list: {len(rows)} line(s), {X / 'score.list'}")


def jl(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def bgstab(args, what):
    t0 = time.time()
    p = subprocess.run([PY, BGSTAB, *args], capture_output=True, text=True)
    for x in p.stdout.splitlines():
        try:
            r = json.loads(x)
        except ValueError:
            continue
        side = r.get("arm") or r
        print(f"bgstab {r.get('label')}: valid {r.get('valid')}, swim_mean {side.get('swim_mean')}, static_frac "
              f"{side.get('static_frac')}, cam_px {side.get('cam_px')}, ratio_own {r.get('ratio_own', '-')}", flush=True)  # fmt: skip
    if p.returncode:
        print(f"bgstab {what}: FAILED rc {p.returncode}: {p.stderr.strip()[-400:]}", flush=True)
    print(f"bgstab {what}: {time.time() - t0:.0f} s", flush=True)


def step_bgstab():
    one, prs, viz = X / "bgstab-one.jsonl", X / "bgstab-pairs.jsonl", X / "bgstab-viz"
    done = {r["label"] for r in jl(one)}
    for s in CLIPS:
        if not mp4(s).exists():
            print(f"MISSING {mp4(s).name} (no export of it); skipped", flush=True)
        elif name(s) in done:
            print(f"bgstab {name(s)}: kept", flush=True)
        else:
            bgstab(["--one", str(mp4(s)), "--out", str(one), "--viz", str(viz)], name(s))
    todo = [(lab, mp4(off), mp4(on)) for lab, _, off, on, _ in PAIRS if mp4(off).exists() and mp4(on).exists()]
    for lab in sorted({p[0] for p in PAIRS} - {t[0] for t in todo}):
        print(f"bgstab pair {lab}: a clip is missing; skipped", flush=True)
    done = {r["label"] for r in jl(prs)}
    if any(lab not in done for lab, _, _ in todo):
        (X / "bgstab-pairs.txt").write_text("".join(f"{lab} {a} {b}\n" for lab, a, b in todo))
        bgstab(["--pairs", str(X / "bgstab-pairs.txt"), "--out", str(prs), "--viz", str(viz)], "pairs")
    else:
        print(f"bgstab pairs: kept ({len(todo)})", flush=True)


def step_chroma():
    (X / "rows").mkdir(parents=True, exist_ok=True)
    pm = None
    for s in present():
        out = X / "rows" / f"{name(s)}.json"
        if out.exists():
            print(f"chroma {name(s)}: kept", flush=True)
            continue
        if not mp4(s).exists():
            print(f"MISSING {mp4(s).name} (no export of it); skipped", flush=True)
            continue
        pm = pm or mag(picture_frame())
        dev, exp = frames(s), decode(mp4(s))
        d = {"name": name(s), "frames": len(dev), "export_frames": len(exp), "picture": str(PIC), "picture_mag": pm,
             "chroma_device": {str(k): mag(dev[k]) / pm for k in CF if k < len(dev)},
             "chroma_export": {str(k): mag(exp[k]) / pm for k in CF if k < len(exp)},
             "flicker": {n: flicker(exp, w) for n, w in WINS.items()}}  # fmt: skip
        out.write_text(json.dumps(d, indent=1))
        print(f"chroma {name(s)}: over the picture at {CF}, device " + " ".join(f"{v:.4f}" for v in d["chroma_device"].values())
              + " | export " + " ".join(f"{v:.4f}" for v in d["chroma_export"].values()) + " | flicker "
              + ", ".join(f"{n} {v:.4f}" for n, v in d["flicker"].items()), flush=True)  # fmt: skip
        del exp


_font = {}


def tag(text, size=17):
    """A burned-in label: yellow on black."""
    if size not in _font:
        try:
            _font[size] = ImageFont.truetype(FONT, size)
        except OSError:
            _font[size] = ImageFont.load_default()
    box = ImageDraw.Draw(Image.new("RGB", (8, 8))).textbbox((0, 0), text, font=_font[size])
    im = Image.new("RGB", (box[2] + 12, box[3] + 8), (0, 0, 0))
    ImageDraw.Draw(im).text((6, 3), text, fill=(255, 255, 0), font=_font[size])
    return np.asarray(im)


def put(img, patch, x=6, y=6):
    h, w = min(patch.shape[0], img.shape[0] - y), min(patch.shape[1], img.shape[1] - x)
    img[y : y + h, x : x + w] = patch[:h, :w]


def rgb(vid, k):
    return cv2.cvtColor(np.ascontiguousarray(vid[k]), cv2.COLOR_YUV2RGB_I420)  # BT.601 limited, as the driver's dump


def grey(a, b, size):
    """AMP x |a - b| (mean of R, G and B), grey, at `size`."""
    d = cv2.resize(cv2.absdiff(a, b).mean(2, dtype=np.float32), size, interpolation=cv2.INTER_AREA)
    return np.repeat(np.clip(AMP * d, 0, 255).astype(np.uint8)[:, :, None], 3, 2)


class Video:
    def __init__(self, dst, w, h):
        self.dst, self.tmp = dst, dst.with_suffix(".tmp.mp4")
        self.p = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                                   f"{w}x{h}", "-r", "24", "-i", "-", "-c:v", "libx264", "-preset", "veryfast", "-crf",
                                   "14", "-pix_fmt", "yuv420p", "-threads", "4", str(self.tmp)], stdin=subprocess.PIPE)  # fmt: skip

    def write(self, img):
        self.p.stdin.write(np.ascontiguousarray(img).tobytes())

    def close(self):
        self.p.stdin.close()
        if self.p.wait():
            raise RuntimeError(f"ffmpeg failed on {self.tmp}")
        os.replace(self.tmp, self.dst)


def pair_video(lab, kind, off, on):
    seed = re.search(r"s(\d+)", off).group(1)
    who = ("key off", "key on") if kind == "pan" else ("key off", "key off again")
    dst = X / "pairs" / f"{lab}.mp4"
    dif = X / "pairs" / f"diff-{lab.removeprefix('pan-')}.mp4"
    if dst.exists() and dif.exists():
        print(f"pairs {lab}: kept", flush=True)
        return
    a, b = frames(off), frames(on)
    n = min(len(a), len(b))
    top = [tag(f"{w}, seed {seed} ({name(s)})") for w, s in zip(who, (off, on))]
    bot = [tag(f"{w}: |frame t - frame t-1| x{AMP}") for w in who]
    dtag = tag(f"|{who[1]} - {who[0]}| x{AMP}, seed {seed}")
    v, vd, pa, pb = Video(dst, 2 * PW, 2 * PH), Video(dif, 2 * PW, 2 * PH), None, None
    for k in range(n):
        ra, rb = rgb(a, k), rgb(b, k)
        cells = [cv2.resize(r, (PW, PH), interpolation=cv2.INTER_AREA) for r in (ra, rb)]
        cells += [grey(r, p if p is not None else r, (PW, PH)) for r, p in ((ra, pa), (rb, pb))]
        for c, t in zip(cells, top + bot):
            put(c, t)
        put(cells[2], tag(f"frame {k}"), y=PH - 32)
        v.write(np.vstack([np.hstack(cells[:2]), np.hstack(cells[2:])]))
        d = grey(rb, ra, (2 * PW, 2 * PH))
        put(d, dtag)
        put(d, tag(f"frame {k}"), y=2 * PH - 32)
        vd.write(d)
        pa, pb = ra, rb
    v.close()
    vd.close()
    print(f"pairs {lab}: {dst} {dif} ({n} frames)", flush=True)


def crops(lab, off, on):
    seed = re.search(r"s(\d+)", off).group(1)
    a, b = frames(off), frames(on)
    for k in CROPF:
        dst = X / "crops" / f"{lab}-f{k}.png"
        if dst.exists() or k >= min(len(a), len(b)):
            print(f"crops {dst.name}: {'kept' if dst.exists() else 'no such frame'}", flush=True)
            continue
        rows = []
        for rn, (x0, y0, w, h) in REGIONS.items():
            cells = []
            for who, vid in (("key off", a), ("key on", b)):
                strip = np.zeros((30, 2 * w, 3), np.uint8)
                put(strip, tag(f"{who}, {rn} x{x0} y{y0} {w}x{h} at 2x, frame {k}, seed {seed}", 15), 4, 3)
                cells.append(np.vstack([strip, rgb(vid, k)[y0 : y0 + h, x0 : x0 + w].repeat(2, 0).repeat(2, 1)]))
            rows.append(np.hstack(cells))
        Image.fromarray(np.vstack(rows)).save(dst)
        print(f"crops {dst}", flush=True)


def step_pairs():
    (X / "pairs").mkdir(parents=True, exist_ok=True)
    (X / "crops").mkdir(parents=True, exist_ok=True)
    ok = present()
    for lab, kind, off, on, video in PAIRS:
        if not video:
            continue
        if off not in ok or on not in ok:
            print(f"pairs {lab}: skipped, missing " + " ".join(name(x) for x in (off, on) if x not in ok), flush=True)
            continue
        t0 = time.time()
        pair_video(lab, kind, off, on)
        if kind == "pan":
            crops(lab, off, on)
        print(f"pairs {lab}: {time.time() - t0:.0f} s", flush=True)


def vbench(s):
    log = X / "vb" / f"{CASE}{s}.log"
    vb = [x for x in log.read_text(errors="replace").splitlines() if x.startswith("VB ")] if log.exists() else []
    try:
        row = json.loads(vb[-1][3:]) if vb else {}
    except ValueError:
        return {}
    # 0 to 1, as vb1487.py reads them: a score written out of 100 is divided
    return {k: v / 100 if isinstance(v, (int, float)) and v > 1.5 else v for k, v in row.items()}


def step_table():
    one = {r["label"]: r for r in jl(X / "bgstab-one.jsonl")}
    prs = {r["label"]: r for r in jl(X / "bgstab-pairs.jsonl")}
    rec = json.loads((X / "records.json").read_text()) if (X / "records.json").exists() else {}
    clips, missing = {}, []
    for s in CLIPS:
        f = X / "rows" / f"{name(s)}.json"
        c = json.loads(f.read_text()) if f.exists() else {}
        o, v = one.get(name(s), {}), vbench(s)
        m = {k: o.get(k) for k in BG}
        m.update({f"chroma_f{k}": c.get("chroma_export", {}).get(str(k)) for k in CF})
        m["flicker"] = c.get("flicker", {}).get("frame")
        m.update({d: v.get(d) for d in DIMS})
        if not (f.exists() or o):
            missing.append(name(s))
        clips[s] = {"name": name(s), "measures": m, "bgstab": {k: x for k, x in o.items() if k != "series"},
                    "chroma_device": c.get("chroma_device", {}), "chroma_export": c.get("chroma_export", {}),
                    "flicker": c.get("flicker", {}), "vbench": v, "record": rec.get(name(s), {})}  # fmt: skip
    keys = [*BG, *(f"chroma_f{k}" for k in CF), "flicker", *DIMS]
    dig = {"static_frac": 3, "cam_px": 3}

    def num(k, x):
        return "-" if not isinstance(x, (int, float)) else f"{x:.{dig.get(k, 4)}f}"

    rows, md = [], []
    for lab, kind, off, on, _ in PAIRS:
        p, ms, cells = prs.get(lab, {}), {}, []
        for k in keys:
            a, b = clips[off]["measures"][k], clips[on]["measures"][k]
            both = isinstance(a, (int, float)) and isinstance(b, (int, float))
            d = (abs(b - a) if kind == "floor" else b - a) if both else None
            ms[k] = {"off": a, "on": b, "diff": d}
            tail = "" if d is None else f" (diff {num(k, d)})" if kind == "floor" else f" ({d:+.{dig.get(k, 4)}f})"
            cells.append(f"{num(k, a)} / {num(k, b)}{tail}")
        g = clips[on]["record"]
        gain = "-" if kind == "floor" or not g else f"{g.get('picture')} {num('g', g.get('picture_gain'))}"
        rows.append({"label": lab, "kind": kind, "off": name(off), "on": name(on), "measures": ms,
                     "ratio_own": p.get("ratio_own"), "ratio_mean": p.get("ratio_mean"), "pair_valid": p.get("valid"),
                     "mask_iou": (p.get("arm") or {}).get("mask_iou"), "picture_gain": gain})  # fmt: skip
        md.append(f"| {lab} | {off} / {on} | {gain} | " + " | ".join(cells[:4]) + f" | {num('r', p.get('ratio_own'))} | "
                  + " | ".join(cells[4:]) + " |")  # fmt: skip
    head = ["pair", "key off / key on", "picture gain", *BG, "ratio_own", *(f"chroma f{k}" for k in CF), "flicker",
            *(f"VB {d.split('_')[0]}" for d in DIMS)]  # fmt: skip
    text = [
        "# Task 1519 rows",
        "",
        f"Written {time.strftime('%Y-%m-%d %H:%M:%S %Z')} by read1519.py table. Clips: {R / 'out' / LABEL}. Outputs: {X}.",
        "",
        "Cells: key off / key on (on - off). Floor rows: key off / key off again (diff = the absolute difference).",
        "`-`: not there. swim_mean, swim_p95 (px a frame), static_frac, cam_px: each clip's own `bgstab.py --one` row.",
        "ratio_own: the pair row, key off in the dense place. chroma: chroma magnitude over the start picture's, on the",
        "export (device frames: rows.json). flicker: whole frame, luma of the export, frames 24 on. picture gain: records.txt.",
        "",
        "| " + " | ".join(head) + " |",
        "|" + " --- |" * len(head),
        *md,
        "",
        "## Each clip",
        "",
        "| clip | picture gain | swim_mean | swim_p95 | static_frac | cam_px | chroma device f0 f8 f24 f120 | chroma export f0 f8 f24 f120 | flicker left centre right frame | VB background subject imaging |",
        "|" + " --- |" * 10,
    ]
    for s in CLIPS:
        c = clips[s]
        g = c["record"]
        gain = "-" if not g else f"{g.get('picture')} {num('g', g.get('picture_gain', g.get('would_be')))}"
        text.append(f"| {s} | {gain} | " + " | ".join(num(k, c["measures"][k]) for k in BG) + " | "
                    + " ".join(num("c", c["chroma_device"].get(str(k))) for k in CF) + " | "
                    + " ".join(num("c", c["chroma_export"].get(str(k))) for k in CF) + " | "
                    + " ".join(num("f", c["flicker"].get(n)) for n in WINS) + " | "
                    + " ".join(num(d, c["vbench"].get(d)) for d in DIMS) + " |")  # fmt: skip
    text += ["", "No rows of: " + (" ".join(missing) or "none (every clip has rows)")]
    (X / "ROWS.md").write_text("\n".join(text) + "\n")
    (X / "rows.json").write_text(json.dumps({"root": str(R), "out": str(X), "missing": missing, "pairs": rows,
                                             "clips": {c["name"]: c for c in clips.values()}}, indent=1))  # fmt: skip
    print("\n".join(text), flush=True)
    print(f"table: {X / 'ROWS.md'} {X / 'rows.json'}")


STEPS = {"export": step_export, "bgstab": step_bgstab, "chroma": step_chroma, "pairs": step_pairs, "table": step_table}
if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in STEPS:
        sys.exit("read1519.py " + " | ".join(STEPS))
    X.mkdir(parents=True, exist_ok=True)
    STEPS[sys.argv[1]]()
