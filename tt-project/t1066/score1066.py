#!/usr/bin/env python3
"""t1066 scorer: the streaming-cut arms of drive_t1066.py (blx04 job labels a, b, v32, lofi) beside their controls.
  harness/bin/fasth3-cpu $PY -I t1066/score1066.py export    lossless export of every kept clip; the playable clips copied
  ... grids                                                  the controls' frame-100 stills under a 96 px grid (for windows.json)
  ... measure [whole,shimmer,sound,kept,first,win]           the per-clip measures (measures.jsonl); a rerun resumes
  ... lists                                                  bg-pairs.txt and vbench.list
  ... bg                                                     tt-project/t990/bgstab.py on bg-pairs.txt
  ... pairs | sheets                                         labelled pairs (control left, arm right); stills for the look
  ... judge                                                  RULE.txt applied: verdict.json, TABLE.txt, index.html
export: x264 qp 0 (lossless) of the driver's raw yuv420p frames, no sharpen, no scaling: the one export every measure
reads. The playable clips and pairs are the driver's own mp4 (the /v1 export: x264 ultrafast crf 20, no sharpen).
Rule: /home/smarton/fasth3/private/streaming/cuts/RULE.txt (written before any clip existed; applied as written).
Windows: windows.json beside this file, placed on the controls' frame-100 stills before any number was read.
Writes only under /home/smarton/fasth3/private/streaming/cuts and /home/smarton/fasth3/data/t1066."""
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

if not sys.flags.isolated:  # other people's tools are run below: never with the caller's PYTHON* settings on the path
    os.execv(sys.executable, [sys.executable, "-I", *sys.argv])
sys.dont_write_bytecode = True
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
if (HERE / "shim" / "ffmpeg").exists():  # every ffmpeg started below (the tools' too) runs with one thread
    os.environ["PATH"] = f"{HERE / 'shim'}:{os.environ['PATH']}"
SHA = "8f79ff9811f4"
DATA = Path("/home/smarton/fasth3/data/t1066")
EXP = DATA / "exports"
DEST = Path(os.environ.get("T1066_DEST") or "/home/smarton/fasth3/private/streaming/cuts")  # T1066_DEST: a test's own folder
VBLIST = (DEST if os.environ.get("T1066_DEST") else Path("/home/smarton/fasth3/data/t1066")) / "vbench.list"
TOOLS = Path("/home/smarton/chat-run")
LABELS = ("a", "b", "c", "v32", "lofi")
W, H = 1344, 768
DIMS = ("subject_consistency", "background_consistency", "imaging_quality")
CONTROL = {"s8-sol3": "s8-dense", "s8-sol2": "s8-dense", "fl8-sol3": "fl8-dense", "fl8-sol2": "fl8-dense",
           "fl4-v32-10s": "fl4-ctl-10s", "fl4-v32-4s": "fl4-ctl-4s", "fl8-sol3-v32": "fl8-sol3",
           "fl4-lofi-10s": "fl4-ctl-10s", "fl4-lofi-4s": "fl4-ctl-4s", "fl8-sol3-lofi": "fl8-sol3"}  # fmt: skip
DENSE = {"s": "s8-dense", "fl": "fl8-dense"}  # the background reference of a job kind (243 frames only)
TEXT = {"s8-dense": "start frame, 8 forwards, all dense", "s8-sol3": "start frame, 8 forwards, Sol dddsssss",
        "s8-sol2": "start frame, 8 forwards, Sol ddssssss", "fl8-dense": "start+last frame, 8 forwards, all dense",
        "fl8-sol3": "start+last frame, 8 forwards, Sol dddsssss", "fl8-sol2": "start+last frame, 8 forwards, Sol ddssssss",
        "fl4-ctl-10s": "start+last frame, 4 forwards, Sol ddds, 10 s", "fl4-ctl-4s": "start+last frame, 4 forwards, Sol ddds, 4 s",
        "fl4-v32-10s": "start+last frame, 4 forwards, Sol ddds, 10 s, VAE overlap 32",
        "fl4-v32-4s": "start+last frame, 4 forwards, Sol ddds, 4 s, VAE overlap 32",
        "fl8-sol3-v32": "start+last frame, 8 forwards, Sol dddsssss, VAE overlap 32",
        "fl4-lofi-10s": "start+last frame, 4 forwards, Sol ddds, 10 s, VAE decoder LoFi",
        "fl4-lofi-4s": "start+last frame, 4 forwards, Sol ddds, 4 s, VAE decoder LoFi",
        "fl8-sol3-lofi": "start+last frame, 8 forwards, Sol dddsssss, VAE decoder LoFi"}  # fmt: skip
EXPORT = "export: measures on x264 qp 0 (lossless) of the raw frames, no sharpen; playable clips and pairs are the /v1 export (x264 ultrafast crf 20, no sharpen)"
FF = ["nice", "-n", "19", "ffmpeg", "-v", "error"]


def now():
    return time.strftime("%H:%M PST", time.gmtime(time.time() - 8 * 3600))


def rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines() if x.strip()] if Path(path).exists() else []


def records():
    out = {}
    for label in LABELS:
        d = DATA / "out" / f"{SHA}-{label}"
        for r in rows(d / "results.jsonl"):
            if r.get("warm_up") or r.get("error") or not (d / f"{r['name']}.yuv").exists():
                continue
            if os.environ.get("T1066_ONLY") and not re.search(os.environ["T1066_ONLY"], r["name"]):
                continue  # a test of the stages on a few clips
            if label == "a" and r.get("kind") == "fl":
                continue  # padded to rung 120320, not serving's 77824: label b repeats these arms and owns the names
            r["stem"], r["dir"], r["key"] = re.sub(r"-c[0-9a-z]+-s\d+$", "", r["name"]), d, f"c{r['case']}-s{r['seed']}"
            out[r["name"]] = r
    return out


def ctl_of(r, recs):
    c = CONTROL.get(r["stem"])
    return recs.get(f"{c}-{r['key']}") if c else None


def windows():
    f = HERE / "windows.json"
    return json.loads(f.read_text()) if f.exists() else {}


def window(r, kind="fur"):
    """The window of a clip: that of the control at the root of its chain (a dense or 4-forward control clip),
    as [x, y, w, h], so an arm and its control are measured in one window."""
    root = r["stem"]
    while root in CONTROL:
        root = CONTROL[root]
    return windows().get(kind, {}).get(f"{root}-{r['key']}")


def export():
    EXP.mkdir(parents=True, exist_ok=True)
    (DEST / "clips").mkdir(parents=True, exist_ok=True)
    for name, r in records().items():
        out, play = EXP / f"{name}.mp4", DEST / "clips" / f"{name}.mp4"
        if not play.exists():
            shutil.copyfile(r["dir"] / f"{name}.mp4", play.with_suffix(".part"))
            play.with_suffix(".part").rename(play)
        if out.exists():
            continue
        hold()
        tmp = out.with_suffix(".tmp.mp4")
        subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", "24",
                        "-i", str(r["dir"] / f"{name}.yuv"), "-c:v", "libx264", "-preset", "veryfast", "-qp", "0",
                        "-pix_fmt", "yuv420p", "-threads", "4", "-an", str(tmp)], check=True)  # fmt: skip
        tmp.rename(out)
        print("exported", out, now(), flush=True)


def luma(r):
    return np.memmap(r["dir"] / f"{r['name']}.yuv", np.uint8, "r").reshape(-1, W * H * 3 // 2)[:, : W * H].reshape(-1, H, W)


def rgb(r, idx):
    """Frames idx of the clip's raw frames (yuv420p, BT.601 limited range, as the pipeline writes them) as uint8 RGB."""
    raw = np.memmap(r["dir"] / f"{r['name']}.yuv", np.uint8, "r").reshape(-1, W * H * 3 // 2)
    out = []
    for i in idx:
        f = raw[i].astype(np.float32)
        y = (f[: W * H].reshape(H, W) - 16) * (255 / 219)
        u, v = ((f[a : a + W * H // 4].reshape(H // 2, W // 2).repeat(2, 0).repeat(2, 1) - 128) * (255 / 224)
                for a in (W * H, W * H * 5 // 4))  # fmt: skip
        x = np.stack([y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u], -1)
        out.append(np.clip(x + 0.5, 0, 255).astype(np.uint8))
    return np.stack(out)


def hold():
    """Wait while a timing job of ours (this task's or #1065's) holds the device: no CPU batch beside a timed clip."""
    while True:
        p = subprocess.run(["tt-device-mcp", "status"], capture_output=True, text=True, timeout=60)
        if not any(" running " in x and re.search(r"/t106[56]/run106[56]\.sh", x) for x in p.stdout.splitlines()):
            return
        time.sleep(20)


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
    raw = subprocess.run([*FF, "-i", str(path), "-vn", "-f", "s16le", "-acodec", "pcm_s16le", "-"], capture_output=True).stdout
    return np.frombuffer(raw[: len(raw) // 2 * 2], dtype=np.int16)


def sound(path):
    """Integrated loudness and true peak (ffmpeg ebur128), the share of 16-bit samples at full scale."""
    p = subprocess.run(["nice", "-n", "19", "ffmpeg", "-v", "info", "-nostats", "-i", str(path), "-vn", "-af", "ebur128=peak=true",
                        "-f", "null", "-"], capture_output=True, text=True)  # fmt: skip
    tail = p.stderr[p.stderr.rfind("Summary:") :]
    i, pk = re.search(r"I:\s+(-?[\d.]+) LUFS", tail), re.search(r"Peak:\s+(-?[\d.]+|-?inf) dBFS", tail)
    x = pcm(path)
    return {"lufs": float(i.group(1)) if i else None, "true_peak_dbfs": float(pk.group(1)) if pk and "inf" not in pk.group(1) else None,
            "full_scale_pct": round(100 * float((np.abs(x.astype(np.int32)) >= 32767).mean()), 4) if x.size else None}  # fmt: skip


def psnr(x, y):
    mse = float(np.mean((x.astype(np.float32) - y.astype(np.float32)) ** 2))
    return 99.0 if mse == 0 else round(10 * math.log10(255.0**2 / mse), 2)


def first_pass(r, c):
    a, b = luma(r), luma(c)
    n = min(len(a), len(b))
    ps, acc = [], np.zeros(5)
    for i in range(n):
        ps.append(psnr(a[i], b[i]))
        x, y = a[i].astype(np.float64), b[i].astype(np.float64)
        acc += (x.sum(), y.sum(), (x * x).sum(), (y * y).sum(), (x * y).sum())
    k = n * H * W
    cov, vx, vy = acc[4] / k - acc[0] * acc[1] / k**2, acc[2] / k - (acc[0] / k) ** 2, acc[3] / k - (acc[1] / k) ** 2
    x, y = pcm(r["dir"] / f"{r['name']}.mp4").astype(np.float64), pcm(c["dir"] / f"{c['name']}.mp4").astype(np.float64)
    m = min(x.size, y.size)
    d = math.sqrt(float((x[:m] ** 2).sum()) * float((y[:m] ** 2).sum())) if m else 0
    return {"psnr_db": round(statistics.mean(ps), 2), "psnr_min_db": min(ps), "identical_frames": sum(p == 99.0 for p in ps),
            "pcc": round(float(cov / math.sqrt(vx * vy)), 5), "sound_cosine": round(float((x[:m] * y[:m]).sum()) / d, 4) if d else None,
            "same_latents": r.get("latent_sha256") == c.get("latent_sha256"), "against": c["name"]}  # fmt: skip


def gray(a):
    return a[..., 0] * 0.299 + a[..., 1] * 0.587 + a[..., 2] * 0.114


def kept(r):
    """Luma PSNR of the clip's first frame against the given start frame, of its final frame against the given last frame."""
    from PIL import Image

    n, out = r["frames"], {}
    fr = rgb(r, [0, n - 1])
    for k, i in (("image", 0), ("last_image", 1)):
        f = (r.get("frame_files") or {}).get(k)
        if f:
            given = np.asarray(Image.open(DATA / "frames" / f).convert("RGB").resize((W, H)), np.float32)
            out[{"image": "start_db", "last_image": "last_db"}[k]] = psnr(gray(fr[i].astype(np.float32)), gray(given))
    return out


def measured():
    return {(r["name"], r["kind"]): r for r in rows(DEST / "measures.jsonl")}


def measure(kinds):
    recs = records()
    for name, r in sorted(recs.items()):
        path, c = EXP / f"{name}.mp4", ctl_of(r, recs)
        for kind in kinds:
            if (name, kind) in measured() or not path.exists():
                continue
            hold()
            t0, w = time.time(), window(r)
            if kind == "whole":
                f, a = b1(run_tool("bandnoise.py", path)[0])
                rec = {"F": f, "A": a}
            elif kind == "win":
                if not w or r["case"] not in ("4", "1"):
                    continue
                f, a = b1(run_tool("bandnoise.py", f"{path}@{w[0]}:{w[1]}:{w[2]}:{w[3]}")[0])
                rec = {"F": f, "A": a, "win": w}
            elif kind == "shimmer":
                m = run_tool("shimmer.py", path)[0]
                rec = {k: m[k] for k in ("frames", "shimmer", "shimmer_p90", "noise_rms", "detail")}
            elif kind == "sound":
                rec = sound(r["dir"] / f"{name}.mp4")
            elif kind == "kept":
                rec = kept(r)
            elif kind == "first":
                if c is None:
                    continue
                rec = first_pass(r, c)
            else:
                sys.exit(f"unknown measure {kind}")
            rec.update(name=name, kind=kind, at=now(), took_s=round(time.time() - t0, 1))
            with (DEST / "measures.jsonl").open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print("measured", name, kind, {k: v for k, v in rec.items() if k not in ("name", "kind", "at")}, now(), flush=True)


def grids():
    """The controls' frame-100 stills, four clips a sheet at half size under a 96 px grid (48 px here): column, row labels."""
    from PIL import Image, ImageDraw

    recs = records()
    (DEST / "grids").mkdir(parents=True, exist_ok=True)
    for stem in sorted({*CONTROL.values(), *DENSE.values()}):
        clips = [r for r in recs.values() if r["stem"] == stem]
        out = DEST / "grids" / f"grid-{stem}.png"
        if len(clips) < 4 or out.exists():
            continue
        sheet = Image.new("RGB", (W, H))
        for n, r in enumerate(sorted(clips, key=lambda r: r["name"])[:4]):
            im = Image.fromarray(rgb(r, [100])[0]).resize((W // 2, H // 2))
            d = ImageDraw.Draw(im)
            for i in range(1, 14):
                d.line([i * 48, 0, i * 48, H // 2], fill=(255, 255, 0), width=1)
            for j in range(1, 8):
                d.line([0, j * 48, W // 2, j * 48], fill=(255, 255, 0), width=1)
            for i in range(14):
                for j in range(8):
                    d.text((i * 48 + 2, j * 48 + 1), f"{i},{j}", fill=(255, 255, 255), stroke_width=1, stroke_fill=(0, 0, 0))
            d.rectangle([0, H // 2 - 14, 330, H // 2], fill=(0, 0, 0))
            d.text((4, H // 2 - 13), f"{r['name']} frame 100", fill=(255, 255, 255))
            sheet.paste(im, ((n % 2) * W // 2, (n // 2) * H // 2))
        sheet.save(out)
        print("grid", out, flush=True)


def lists():
    recs, bg, vb = records(), [], []
    (DATA / "vb").mkdir(exist_ok=True)
    for name, r in sorted(recs.items()):
        p = EXP / f"{name}.mp4"
        if not p.exists():
            continue
        vb.append(f"{p} {name} {','.join(DIMS)} {DATA / 'vb' / (name + '.log')}")
        d = recs.get(f"{DENSE[r['kind']]}-{r['key']}")
        if d is not None and d["name"] != name and r["frames"] == d["frames"] and (EXP / f"{d['name']}.mp4").exists():
            bg.append((str(EXP / f"{d['name']}.mp4"), f"{name} {EXP / (d['name'] + '.mp4')} {p}"))
    (DEST / "bg-pairs.txt").write_text("\n".join(x for _, x in sorted(bg)) + "\n")
    VBLIST.write_text("\n".join(vb) + "\n")
    print(f"lists: {len(bg)} background pairs, {len(vb)} clips for VBench", flush=True)


def bgrun():
    (DEST / "bg").mkdir(exist_ok=True)
    hold()
    r = subprocess.run(["nice", "-n", "19", sys.executable, str(HERE.parent / "t990" / "bgstab.py"), "--pairs", str(DEST / "bg-pairs.txt"),
                        "--out", str(DEST / "bg" / "rows.jsonl")], capture_output=True, text=True)  # fmt: skip
    print("bgstab rc", r.returncode, r.stdout[-600:], r.stderr[-1500:], flush=True)


def label(t):
    t = t.replace(":", " ").replace("'", "").replace(",", " ")
    return f"drawtext=text='{t}':x=10:y=8:fontsize=18:fontcolor=white:box=1:boxcolor=black@0.65:boxborderw=6"


def pairs():
    """Control left, arm right: the whole frame of each at 640 px wide; for a VAE arm also the centre 640x768 at 1:1."""
    recs = records()
    (DEST / "pairs").mkdir(parents=True, exist_ok=True)
    for name, r in sorted(recs.items()):
        c = ctl_of(r, recs)
        if c is None:
            continue
        a, b = c["dir"] / f"{c['name']}.mp4", r["dir"] / f"{name}.mp4"
        views = [("", "scale=640:366")] + ([("_1to1-centre", "crop=640:768:352:0")] if "v32" in name or "lofi" in name else [])
        for tag, view in views:
            out = DEST / "pairs" / f"{name}{tag}_control-left_arm-right.mp4"
            if out.exists():
                continue
            hold()
            fc = (f"[0:v]{view},{label('control ' + TEXT.get(c['stem'], c['stem']) + ' ' + r['key'])}[l];"
                  f"[1:v]{view},{label('arm ' + TEXT.get(r['stem'], r['stem']) + ' ' + r['key'])}[r];[l][r]hstack=inputs=2[v]")  # fmt: skip
            subprocess.run([*FF, "-y", "-i", str(a), "-i", str(b), "-filter_complex_threads", "1", "-filter_complex", fc, "-map", "[v]",
                            "-map", "1:a?", "-c:v", "libx264", "-preset", "veryfast", "-threads", "2", "-crf", "16", "-pix_fmt", "yuv420p",
                            "-c:a", "copy", str(out.with_suffix(".part.mp4"))], check=True)  # fmt: skip
            out.with_suffix(".part.mp4").rename(out)
            print("pair", out, flush=True)


def sheets():
    """For the look: five frames of control (top) and arm (bottom); the face crops; for a VAE arm the difference maps."""
    from PIL import Image, ImageDraw

    recs = records()
    (DEST / "sheets").mkdir(parents=True, exist_ok=True)
    seams = {x["name"]: x for x in rows(DEST / "seams.jsonl")}
    for name, r in sorted(recs.items()):
        c = ctl_of(r, recs)
        if c is None or not (EXP / f"{name}.mp4").exists() or not (EXP / f"{c['name']}.mp4").exists():
            continue
        n = min(r["frames"], c["frames"])
        idx = [0, n // 4, n // 2, 3 * n // 4, n - 1]
        hold()
        out = DEST / "sheets" / f"{name}_look.png"
        fa = fb = None
        if not out.exists():
            fa, fb = rgb(c, idx), rgb(r, idx)
            sheet = Image.new("RGB", (5 * 448, 2 * 256))
            d = ImageDraw.Draw(sheet)
            for row, (who, fr) in enumerate((("control " + c["stem"], fa), ("arm " + r["stem"], fb))):
                for col, i in enumerate(idx):
                    sheet.paste(Image.fromarray(fr[col]).resize((448, 256)), (col * 448, row * 256))
                    d.rectangle([col * 448, row * 256, col * 448 + 250, row * 256 + 13], fill=(0, 0, 0))
                    d.text((col * 448 + 3, row * 256 + 1), f"{who} {r['key']} frame {i}", fill=(255, 255, 255))
            sheet.save(out)
            print("sheet", out, flush=True)
        for kind, size in (("face", 2), ("fur", 3)):
            w, out = window(r, kind), DEST / "sheets" / f"{name}_{kind}.png"
            if not w or out.exists():
                continue
            if fa is None:
                fa, fb = rgb(c, idx), rgb(r, idx)
            x, y, ww, hh = w
            sheet = Image.new("RGB", (5 * ww * size, 2 * hh * size))
            for row, fr in enumerate((fa, fb)):
                for col in range(5):
                    crop = Image.fromarray(fr[col][y : y + hh, x : x + ww]).resize((ww * size, hh * size), Image.LANCZOS)
                    sheet.paste(crop, (col * ww * size, row * hh * size))
            sheet.save(out)
            print("sheet", out, f"(control top, arm bottom, frames {idx}, window {w}, x{size})", flush=True)
        if ("v32" in name or "lofi" in name) and name not in seams:
            # the arm against the default decode: where the difference sits in the frame and in time (tile borders show as lines)
            a, b = luma(c), luma(r)
            m = min(len(a), len(b))
            acc, per = np.zeros((H, W), np.float64), []
            for i in range(m):
                dd = np.abs(a[i].astype(np.int16) - b[i].astype(np.int16))
                acc += dd
                per.append(float(dd.mean()))
            acc /= m
            cols, rws = acc.mean(0), acc.mean(1)
            rec = {"name": name, "against": c["name"], "mean_abs_diff": round(float(acc.mean()), 3),
                   "column_peak_over_median": round(float(cols.max() / max(np.median(cols), 1e-6)), 2), "column_peak_x": int(cols.argmax()),
                   "row_peak_over_median": round(float(rws.max() / max(np.median(rws), 1e-6)), 2), "row_peak_y": int(rws.argmax()),
                   "frame_peak_over_median": round(max(per) / max(statistics.median(per), 1e-6), 2), "frame_peak": int(np.argmax(per)),
                   "per_frame": [round(x, 3) for x in per]}  # fmt: skip
            gain = 255.0 / max(float(np.percentile(acc, 99.5)), 1e-6)
            Image.fromarray(np.clip(acc * gain, 0, 255).astype(np.uint8)).save(DEST / "sheets" / f"{name}_diffmap.png")
            rec["diffmap_gain"] = round(gain, 1)
            with (DEST / "seams.jsonl").open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print("seams", {k: v for k, v in rec.items() if k != "per_frame"}, flush=True)


def looks():
    """For the look: one image an arm of its clips' look sheets, one of its fur sheets, one of its difference maps."""
    from PIL import Image

    recs = records()
    for stem in sorted({r["stem"] for r in recs.values() if r["stem"] in CONTROL}):
        names = sorted(n for n, r in recs.items() if r["stem"] == stem)
        for kind, across in (("look", 1), ("fur", 1), ("diffmap", 2)):
            ims = [Image.open(q) for q in (DEST / "sheets" / f"{n}_{kind}.png" for n in names) if q.exists()]
            if not ims:
                continue
            w, h = max(i.width for i in ims), max(i.height for i in ims)
            down = -(-len(ims) // across)
            sheet = Image.new("RGB", (across * w, down * h))
            for k, im in enumerate(ims):
                sheet.paste(im.convert("RGB"), ((k % across) * w, (k // across) * h))
            out = DEST / "sheets" / f"arm_{stem}_{kind}.png"
            sheet.save(out)
            print("looks", out, sheet.size, "clips top to bottom" if across == 1 else "clips row by row", names, flush=True)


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


def judge():
    recs, have, vb = records(), measured(), vbench()
    bg = {x["label"]: x for x in rows(DEST / "bg" / "rows.jsonl")}
    look = json.loads((HERE / "look.json").read_text()) if (HERE / "look.json").exists() else {}
    seams = {x["name"]: x for x in rows(DEST / "seams.jsonl")}
    times = json.loads(subprocess.run([sys.executable, "-I", str(HERE / "table1066.py"), "json", str(DATA / "out" / SHA)],
                                      capture_output=True, text=True).stdout or "{}")  # fmt: skip

    def outside(name, r):
        """Rule 4 on one clip: None when the pair does not count, else True when the clip is outside."""
        d = recs.get(f"{DENSE[r['kind']]}-{r['key']}")
        if d is None or r["frames"] != d["frames"]:
            whynot[name] = "no dense 8-forward clip of this length in the task"
            return None
        if d["name"] == name:
            return False
        x = bg.get(name)
        if not x or not x.get("valid"):
            whynot[name] = "no valid background row"
            return None
        cd, ca = x["dense"].get("cam_px", 0), x["arm"].get("cam_px", 0)
        if min(cd, ca) < 0.5 or max(cd, ca) > 3 * min(cd, ca):
            whynot[name] = f"camera under 0.5 px a frame or over 3x apart (dense {cd:.2f}, clip {ca:.2f} px)"
            return None
        return bool(x.get("ratio_own", x.get("ratio_mean", 1)) - 1 > 0.5 or x["arm"]["static_frac"] < 0.7 * x["dense"]["static_frac"])

    whynot = {}
    verdict, lines = {}, [EXPORT, f"rule: {DEST / 'RULE.txt'} (written 19:02 PST 11-30 before any clip existed). Judged {now()}.", ""]
    for stem in [s for s in TEXT if any(r["stem"] == s for r in recs.values())]:
        arm = sorted((r for r in recs.values() if r["stem"] == stem), key=lambda r: r["name"])
        cs = CONTROL.get(stem)
        t = (times.get(stem) or {}).get("mean") or {}
        head = f"{stem}: {TEXT[stem]}; n={len(arm)}; clip {fm(t.get('clip'))} s"
        if not cs:
            rowsx = []
            for r in arm:
                g = lambda k: have.get((r["name"], k), {})  # noqa: E731
                rowsx.append(f"  {r['key']}: F/A whole {fm(g('whole').get('F'))}/{fm(g('whole').get('A'))}, window {fm(g('win').get('F'))}/{fm(g('win').get('A'))}; "
                             f"shimmer worst tenth {fm(g('shimmer').get('shimmer_p90'), 3)}, detail {fm(g('shimmer').get('detail'))}; "
                             f"VBench {' '.join(fm((vb.get(r['name']) or {}).get(d), 4) for d in DIMS)}; {fm(g('sound').get('lufs'), 1)} LUFS, peak {fm(g('sound').get('true_peak_dbfs'), 1)}; "
                             f"kept start {fm(g('kept').get('start_db'), 1)} dB, last {fm(g('kept').get('last_db'), 1)} dB; outside {outside(r['name'], r)}")  # fmt: skip
            lines += [head + " (a control)", *rowsx, ""]
            continue
        tc = (times.get(cs) or {}).get("mean") or {}
        saved = None if not t or not tc else round(tc["clip"] - t["clip"], 2)
        vae_arm = "v32" in stem or "lofi" in stem
        dsaved = round(tc["vae"] - t["vae"], 2) if vae_arm and t and tc else None
        miss, notes, per, pend = [], [], [], []
        pairs_ = [(r, recs.get(f"{cs}-{r['key']}")) for r in arm]
        pairs_ = [(r, c) for r, c in pairs_ if c is not None]

        def col(kind, field, who):
            return [have.get((x["name"], kind), {}).get(field) for x in ([r for r, _ in pairs_] if who == "arm" else [c for _, c in pairs_])]

        def gate(num, what, kind, field, up_mean, up_one):
            a, c = col(kind, field, "arm"), col(kind, field, "ctl")
            both = [(x, y) for x, y in zip(a, c) if x is not None and y is not None]
            if not both:
                pend.append(f"{num} {what}")
                return None
            pm = pct(mean([x for x, _ in both]), mean([y for _, y in both]))
            worst = max(pct(x, y) for x, y in both)
            if pm > up_mean or worst > up_one:
                miss.append(f"{num} {what}: mean {pm:+.1f}%, worst clip {worst:+.1f}% (limits +{up_mean}% / +{up_one}%)")
            return f"{num} {what} mean {fm(mean([x for x, _ in both]), 3)} against {fm(mean([y for _, y in both]), 3)} ({pm:+.1f}%, worst clip {worst:+.1f}%)"

        fp = [have.get((r["name"], "first")) for r, _ in pairs_]
        fp = [x for x in fp if x]
        if fp:
            notes.append(f"1 first pass (no gate): PSNR {fm(mean([x['psnr_db'] for x in fp]))} dB (lowest clip {fm(min(x['psnr_db'] for x in fp))}), "
                         f"PCC {fm(mean([x['pcc'] for x in fp]), 4)}, sound cosine {fm(mean([x['sound_cosine'] for x in fp]), 3)}, "
                         f"same decode input on {sum(bool(x['same_latents']) for x in fp)} of {len(fp)}")  # fmt: skip
            if ("v32" in stem or "lofi" in stem) and min(x["psnr_db"] for x in fp) < 30:
                notes.append("  under 30 dB on a VAE arm: not the control's latents or a large change")
        notes += [x for x in (gate(2, "band F window", "win", "F", 10, 25), gate(2, "band F whole frame", "whole", "F", 10, 25),
                              gate(3, "shimmer worst tenth", "shimmer", "shimmer_p90", 10, 25)) if x]  # fmt: skip
        da, dc = mean(col("shimmer", "detail", "arm")), mean(col("shimmer", "detail", "ctl"))
        if da is not None and dc:
            notes.append(f"3 detail {fm(da)} against {fm(dc)} ({pct(da, dc):+.1f}%)")
            if pct(da, dc) < -5:
                notes.append("  softer (detail lower by more than 5%)")
                if "v32" in stem or "lofi" in stem:
                    miss.append(f"3 softer: detail {pct(da, dc):+.1f}%")
        oa, oc = [outside(r["name"], r) for r, _ in pairs_], [outside(c["name"], c) for _, c in pairs_]
        counted = [(x, y) for x, y in zip(oa, oc) if x is not None and y is not None]
        swims = [r["key"] for (r, _), x, y in zip(pairs_, oa, oc) if x and y is False]
        notes.append(f"4 background: {len(counted)} of {len(pairs_)} pairs count; arm outside on {sum(bool(x) for x, _ in counted)}, control outside on {sum(bool(y) for _, y in counted)}"
                     + "".join(f"; {r['key']} not counted: {whynot.get(r['name']) or whynot.get(c['name']) or 'not measured'}"
                               for (r, c), x, y in zip(pairs_, oa, oc) if x is None or y is None))  # fmt: skip
        if ratios := [bg[r["name"]] for r, _ in pairs_ if (bg.get(r["name"]) or {}).get("valid")]:
            notes.append("  bgstab rows (reported, counted or not): ratio_own " + ", ".join(fm(x.get("ratio_own", x.get("ratio_mean"))) for x in ratios)
                         + "; static_frac clip/dense " + ", ".join(f"{fm(x['arm']['static_frac'])}/{fm(x['dense']['static_frac'])}" for x in ratios))  # fmt: skip
        if swims:
            miss.append(f"4 swims on {', '.join(swims)}")
        for d in DIMS:
            a, c = [(vb.get(r["name"]) or {}).get(d) for r, _ in pairs_], [(vb.get(c["name"]) or {}).get(d) for _, c in pairs_]
            if None in a or None in c or not a:
                pend.append(f"5 VBench {d}")
                continue
            p = pct(mean(a), mean(c))
            notes.append(f"5 VBench {d} {fm(mean(a), 4)} against {fm(mean(c), 4)} ({p:+.2f}%)")
            if p < -1:
                miss.append(f"5 VBench {d} {p:+.2f}%")
        sa, sc = [have.get((r["name"], "sound")) for r, _ in pairs_], [have.get((c["name"], "sound")) for _, c in pairs_]
        if all(sa) and all(sc) and sa:
            la, lc = mean([x["lufs"] for x in sa]), mean([x["lufs"] for x in sc])
            fa_, fc_ = mean([x["full_scale_pct"] for x in sa]), mean([x["full_scale_pct"] for x in sc])
            over = [r["key"] for (r, _), x, y in zip(pairs_, sa, sc) if (x["true_peak_dbfs"] or -99) > 0 and not (y["true_peak_dbfs"] or -99) > 0]
            notes.append(f"6 sound: {fm(la, 1)} LUFS against {fm(lc, 1)}; true peak max {fm(max((x['true_peak_dbfs'] or -99) for x in sa), 1)} against "
                         f"{fm(max((x['true_peak_dbfs'] or -99) for x in sc), 1)} dBTP; full-scale share {fm(fa_, 4)}% against {fm(fc_, 4)}%")  # fmt: skip
            if la is not None and lc is not None and abs(la - lc) > 3:
                miss.append(f"6 loudness {la - lc:+.1f} LU from the control")
            if over:
                miss.append(f"6 true peak above 0 dBTP on {', '.join(over)}")
            if fa_ is not None and fc_ is not None and fa_ - fc_ > 0.1:
                miss.append(f"6 full-scale share +{fa_ - fc_:.2f} points")
        else:
            pend.append("6 sound")
        if arm and arm[0]["kind"] == "fl":
            ka, kc = col("kept", "last_db", "arm"), col("kept", "last_db", "ctl")
            if None in ka or None in kc or not ka:
                pend.append("7 frames kept")
            else:
                notes.append(f"7 frames kept: final frame {fm(mean(ka), 1)} dB against {fm(mean(kc), 1)} dB to the given last frame; "
                             f"first frame {fm(mean(col('kept', 'start_db', 'arm')), 1)} against {fm(mean(col('kept', 'start_db', 'ctl')), 1)} dB")  # fmt: skip
                if mean(ka) < mean(kc) - 1:
                    miss.append(f"7 final frame {mean(ka) - mean(kc):+.1f} dB under the control")
        sm = [seams[r["name"]] for r, _ in pairs_ if r["name"] in seams]
        if sm:
            notes.append("decode difference to the default decode: mean |diff| " + ", ".join(fm(x["mean_abs_diff"], 3) for x in sm) + " levels; column peak/median "
                         + ", ".join(fm(x["column_peak_over_median"]) for x in sm) + "; row " + ", ".join(fm(x["row_peak_over_median"]) for x in sm)
                         + "; frame " + ", ".join(fm(x["frame_peak_over_median"]) for x in sm))  # fmt: skip
        lk = look.get(stem)
        if lk:
            notes.append(f"8-9 look (by AI on stills and sheets, not on playback): {lk['note']}")
            if lk.get("miss"):
                miss.append(f"8-9 look: {lk['miss']}")
        else:
            pend.append("8-9 look")
        call = "MISS" if miss else ("PASS" if not pend and len(pairs_) == 4 else "OPEN")
        verdict[stem] = {"control": cs, "n": len(pairs_), "saved_s": saved, "clip_s": t.get("clip"), "control_clip_s": tc.get("clip"),
                         "decode_saved_s": dsaved, "decode_s": t.get("vae") if vae_arm else None, "control_decode_s": tc.get("vae") if vae_arm else None,
                         "call": call, "miss": miss, "pending": pend, "notes": notes}  # fmt: skip
        dtext = "" if dsaved is None else (f"; video decode {fm(tc.get('vae'))} -> {fm(t.get('vae'))} s, {fm(dsaved)} s saved a clip in the decode "
                                           "(the clip means also carry forwards that ran slow once in some clips and are not part of the decode)")  # fmt: skip
        lines += [f"{head}; control {cs} {fm(tc.get('clip'))} s; saved {fm(saved)} s a clip on the clip means{dtext}; {call} on {len(pairs_)} clips"
                  + (f" (misses: {'; '.join(miss)})" if miss else "") + (f" (not yet measured: {', '.join(pend)})" if pend else ""),
                  *[f"  {x}" for x in notes], ""]  # fmt: skip
    (DEST / "verdict.json").write_text(json.dumps(verdict, indent=1))
    (DEST / "TABLE.txt").write_text("\n".join(lines) + "\n")
    page(lines, verdict)
    print("\n".join(lines))


def page(lines, verdict):
    import html

    def links(folder, pattern="*"):
        return "".join(f'<li><a href="{folder}/{p.name}">{p.name}</a></li>' for p in sorted((DEST / folder).glob(pattern)))

    body = [f"<h1>Streaming cuts on Mystic stream clips (FastH3 task 1066), {now()} {time.strftime('%Y-%m-%d', time.gmtime(time.time() - 8 * 3600))}</h1>",
            "<p>Mystic 0.25 as served, 1344x768, blx04, ltx-rt 8f79ff9811f4. Control left, arm right in every pair. "
            "A pass is a proposal on 4 clips (3 prompts), never a default. The look was by AI on stills and sheets, not on playback.</p>",
            f"<p>{html.escape(EXPORT)}</p>", '<p><a href="RULE.txt">RULE.txt</a> (the pass rule, written first) | <a href="TABLE.txt">TABLE.txt</a></p>',
            "<pre>" + html.escape("\n".join(lines)) + "</pre>"]  # fmt: skip
    for stem in verdict:
        body += [f"<h2>{stem}: {html.escape(TEXT[stem])}</h2>", "<h3>Pairs (control left, arm right)</h3><ul>" + links("pairs", f"{stem}-c*") + "</ul>",
                 "<h3>Stills</h3><ul>" + links("sheets", f"{stem}-c*") + "</ul>"]  # fmt: skip
    body += ["<h2>Every clip (the /v1 export)</h2><ul>" + links("clips", "*.mp4") + "</ul>"]
    (DEST / "index.html").write_text("<!doctype html><meta charset=utf-8><title>t1066 streaming cuts</title>" + "\n".join(body) + "\n")


def brief():
    """One line an arm from verdict.json, for a note."""
    v = json.loads((DEST / "verdict.json").read_text())
    print(EXPORT + ".")
    for stem, x in v.items():
        print(f"- {stem} ({TEXT.get(stem, stem)}; attention {'dense' if 'dense' in stem else 'sol'}): clip {fm(x['clip_s'])} s against {x['control']} "
              f"{fm(x['control_clip_s'])} s, saved {fm(x['saved_s'])} s a clip on the clip means"
              + (f" (video decode {fm(x['control_decode_s'])} -> {fm(x['decode_s'])} s, {fm(x['decode_saved_s'])} s saved in the decode)" if x.get("decode_saved_s") is not None else "")
              + f"; {x['call']} on {x['n']} clips"
              + (f"; misses: {'; '.join(x['miss'])}" if x["miss"] else "") + (f"; not yet measured: {', '.join(x['pending'])}" if x["pending"] else "")
              + "; " + "; ".join(n.strip() for n in x["notes"] if n[:1] in "234567") + ".")  # fmt: skip


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    cmd = sys.argv[1]
    (DATA / "tmp").mkdir(exist_ok=True)
    os.chdir(DATA / "tmp")
    KINDS = "whole,shimmer,sound,kept,first,win"
    {"export": export, "grids": grids, "looks": looks, "measure": lambda: measure((sys.argv[2] if len(sys.argv) > 2 else KINDS).split(",")),
     "lists": lists, "bg": bgrun, "pairs": pairs, "sheets": sheets, "judge": judge, "brief": brief}[cmd]()  # fmt: skip
