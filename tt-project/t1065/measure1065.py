#!/usr/bin/env python3
"""measure1065.py: the quality side of t1065 (RULE.txt): each dense-forwards arm (ddss, dsss) against the control (ddds)
of the same length, prompt, seed and frames. Run from tt-project; every stage skips what is already there.

  harness/bin/fasth3-cpu $PY -I t1065/measure1065.py export     lossless clips (x264 qp 0) from the saved frames; /v1 exports copied to the page
  harness/bin/fasth3-cpu $PY -I t1065/measure1065.py stills     place/<len>-<clip>.png: frame 100 of each control with a grid, to place the window
  harness/bin/fasth3-cpu $PY -I t1065/measure1065.py measure    bandnoise.py (whole frame, window) and shimmer.py (lossless, /v1), first pass, end frames, sound
  harness/bin/fasth3-cpu $PY -I t1065/measure1065.py bgpairs    bg-pairs.txt for t990/bgstab.py --pairs
  harness/bin/fasth3-cpu $PY -I t1065/measure1065.py vblist     vb-list.txt for harness/bin/fasth3-score --list
  harness/bin/fasth3-cpu $PY -I t1065/measure1065.py pairs      pairs/<len>-<mode>-vs-ddds-<clip>.mp4: control left, arm right, labelled
  harness/bin/fasth3-cpu $PY -I t1065/measure1065.py sheets     sheets/: stills of control over arm at the same frames, and the window at 3x
  harness/bin/fasth3-cpu $PY -I t1065/measure1065.py page       RESULT.txt, cells.json and index.html (the verdicts by RULE.txt)
"""
import contextlib
import html
import io
import json
import os
import re
import runpy
import shutil
import subprocess
import sys

if not sys.flags.isolated:
    os.execv(sys.executable, [sys.executable, "-I", *sys.argv])
sys.dont_write_bytecode = True
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
os.environ["PATH"] = f"{HERE / 'shim'}:{os.environ['PATH']}"  # the tools' ffmpeg decodes with one thread
SHA = "9cf21b09f31b"
DATA = Path(os.environ.get("T1065_DATA", "/home/smarton/fasth3/data/t1065"))  # the three overrides: a dry run on made-up clips
DEST = Path(os.environ.get("T1065_DEST", "/home/smarton/fasth3/private/streaming/dense-steps"))
WORK = Path(os.environ.get("T1065_WORK", HERE))  # windows.json, look.json, place/
TOOLS = Path("/home/smarton/chat-run")
LABELS = {"s10": "10s", "s4": "4s"}
MODE = {"d3": "ddds", "d2": "ddss", "d1": "dsss"}
CELL = {"d2": "dense2", "d1": "dense1"}
CLIPS = ["c4-s42", "c4-s43", "c1-s42", "ca-s6"]
WHAT = {"c4-s42": "hedgehog seed 42", "c4-s43": "hedgehog seed 43", "c1-s42": "owl seed 42", "ca-s6": "alley (a face) seed 6"}
W, H = 1344, 768
FRAME = W * H * 3 // 2
WIN = 96
VB = ("subject_consistency", "background_consistency", "imaging_quality")
V1 = "the /v1 export (x264 ultrafast crf 20, no sharpen)"
LOSSLESS = "lossless (x264 qp 0 from the decoded frames)"
TARGET_S = 3.7


def now():
    return subprocess.run(["date", "+%H:%M PST %m-%d"], env={**os.environ, "TZ": "America/Los_Angeles"}, capture_output=True, text=True).stdout.strip()


def hold():
    """While this task's own timing job is on the device (its driver copy is in the tree only then), wait: this load
    must not be in its decode times. At most 15 min (a job is 10): a copy a killed job left behind does not stop the measures."""
    import time
    t0, d = time.time(), DATA / f"tree-{SHA}" / "models/tt_dit/tests/models/minimax_h3"
    while any(d.glob("drive_t1065_s*.py")) and time.time() - t0 < 900:
        time.sleep(10)


def rows(path):
    return [json.loads(x) for x in open(path) if x.strip()] if Path(path).exists() else []


def out_dir(label):
    return DATA / "out" / f"{SHA}-{label}"


def records(label):
    """{tag: last record} of the label's saved clips (timed and chain)."""
    return {r["tag"]: r for r in rows(out_dir(label) / "results.jsonl") if r.get("kind") in ("timed", "chain") and r.get("tag")}


def name(label, arm, clip):
    return f"{LABELS[label]}-{MODE[arm]}-{clip}"


def clips():
    """Every clip on disk: {name: {label, arm, clip, tag, yuv, v1, npy, lossless, frames, fps}}."""
    out = {}
    for label in LABELS:
        if not ((out_dir(label) / "done").exists() or os.environ.get("T1065_PARTIAL")):
            continue  # a label whose job has not ended is left alone
        if label not in os.environ.get("T1065_LABELS", "s10 s4").split():
            continue  # step4.sh names the labels whose windows are placed
        recs = records(label)
        for arm in MODE:
            for clip in CLIPS + ["chain2-c4-s42"]:
                tag, o = f"{arm}-{clip}", out_dir(label)
                if tag in recs and (o / "frames" / f"{tag}.yuv").exists() and (o / f"{tag}.mp4").exists():
                    n = name(label, arm, clip)
                    out[n] = {"label": label, "arm": arm, "clip": clip, "tag": tag, "yuv": o / "frames" / f"{tag}.yuv", "v1": o / f"{tag}.mp4",
                              "npy": o / "audio" / f"{tag}.npy", "lossless": DATA / "lossless" / f"{n}.mp4", "page": DEST / "clips" / f"{n}.mp4",
                              "frames": int(recs[tag]["frames"]), "fps": int(recs[tag].get("fps", 24)), "rec": recs[tag]}
    return out


def pairs_of(cs):
    """[(cell, label, arm, clip, control name, arm name)] for the arm clips whose control is there too."""
    out = []
    for n, c in cs.items():
        ctl = name(c["label"], "d3", c["clip"])
        if c["arm"] != "d3" and c["clip"] in CLIPS and ctl in cs:
            out.append((f"{CELL[c['arm']]}-{LABELS[c['label']]}", c["label"], c["arm"], c["clip"], ctl, n))
    return out


def export():
    (DATA / "lossless").mkdir(exist_ok=True)
    (DEST / "clips").mkdir(parents=True, exist_ok=True)
    done = 0
    for n, c in clips().items():
        if c["yuv"].stat().st_size != c["frames"] * FRAME:
            sys.exit(f"{c['yuv']}: {c['yuv'].stat().st_size} bytes, not {c['frames']} frames of {W}x{H} yuv420p")
        if not c["lossless"].exists():
            hold()
            tmp = c["lossless"].with_suffix(".tmp.mp4")
            subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", str(c["fps"]),
                            "-i", str(c["yuv"]), "-c:v", "libx264", "-preset", "veryfast", "-qp", "0", "-pix_fmt", "yuv420p", "-threads", "4",
                            "-movflags", "+faststart", str(tmp)], check=True)
            tmp.rename(c["lossless"])
            done += 1
            print("lossless", n, round(c["lossless"].stat().st_size / 2**20), "MB", now(), flush=True)
        if not c["page"].exists():
            shutil.copyfile(c["v1"], c["page"])
    print(f"export: {done} new lossless files, {len(clips())} clips", flush=True)


def grab(path, idx):
    """RGB frames idx of a clip."""
    sel = "+".join(f"eq(n\\,{i})" for i in idx)
    raw = subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-threads", "2", "-i", str(path), "-vf", f"select={sel}", "-vsync", "0", "-f", "rawvideo",
                          "-pix_fmt", "rgb24", "pipe:1"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def label_im(im, text, xy=(4, 2)):
    from PIL import ImageDraw
    d = ImageDraw.Draw(im)
    d.rectangle([xy[0] - 3, xy[1] - 1, xy[0] + 7 * len(text) + 3, xy[1] + 12], fill=(0, 0, 0))
    d.text(xy, text, fill=(255, 255, 0))


def windows():
    p = WORK / "windows.json"
    return json.loads(p.read_text()) if p.exists() else {}


def stills():
    """Frame 100 of each control clip, half size, with a grid in full-size pixels: the window is placed on these."""
    from PIL import Image, ImageDraw
    (WORK / "place").mkdir(exist_ok=True)
    for n, c in clips().items():
        out = WORK / "place" / f"{LABELS[c['label']]}-{c['clip']}.png"
        if c["arm"] != "d3" or c["clip"] not in CLIPS or out.exists():
            continue
        im = Image.fromarray(grab(c["lossless"], [100])[0]).resize((W // 2, H // 2), Image.LANCZOS)
        d = ImageDraw.Draw(im)
        for x in range(0, W, 96):
            d.line([x // 2, 0, x // 2, H // 2], fill=(255, 255, 0) if x % 192 == 0 else (120, 120, 0))
            if x % 192 == 0:
                label_im(im, str(x), (x // 2 + 2, 2))
        for y in range(0, H, 96):
            d.line([0, y // 2, W // 2, y // 2], fill=(255, 255, 0) if y % 192 == 0 else (120, 120, 0))
            if y % 192 == 0 and y:
                label_im(im, str(y), (2, y // 2 + 2))
        im.save(out)
        print("still", out, flush=True)


def run_tool(tool, *args):
    """The chat agent's script, run as it is with its own command line, in this process; the JSON lines it prints."""
    argv, out = sys.argv, io.StringIO()
    sys.argv = [str(TOOLS / tool), *map(str, args)]
    try:
        with contextlib.redirect_stdout(out):
            runpy.run_path(str(TOOLS / tool), run_name="__main__")
    finally:
        sys.argv = argv
    return [json.loads(x) for x in out.getvalue().splitlines() if x.startswith("{")]


def bands(rec):
    return {b: [float(v) for v in re.split("[/=]", rec[b])[:2]] for b in ("b1", "b2", "b3", "b4")}


def yuv(c):
    return np.memmap(c["yuv"], np.uint8, "r").reshape(c["frames"], FRAME)


def psnr(mse):
    return 99.0 if mse <= 0 else round(float(10 * np.log10(255.0**2 / mse)), 2)


def luma_of_png(path):
    """The PNG's luma as the driver's frames carry it (BT.601, limited range)."""
    from PIL import Image
    rgb = np.asarray(Image.open(path).convert("RGB"), np.float64)
    return 16 + (65.481 * rgb[..., 0] + 128.553 * rgb[..., 1] + 24.966 * rgb[..., 2]) / 255.0


def sound(c):
    a = np.load(c["npy"]).astype(np.float64)
    a = a.reshape(1, -1) if a.ndim == 1 else (a if a.shape[0] <= 8 else a.T)
    rms = float(np.sqrt((a**2).mean()))
    return a, {"channels": int(a.shape[0]), "samples": int(a.shape[1]), "clipped": int((np.abs(a) >= 0.999).sum()),
               "rms_dbfs": round(20 * np.log10(max(rms, 1e-9)), 2), "peak": round(float(np.abs(a).max()), 4)}


def measure():
    cs, have, win = clips(), {(r["key"], r["kind"]) for r in rows(DEST / "measures.jsonl")}, windows()
    cases = {c["name"]: c for c in json.loads((HERE / "cases.json").read_text())["clips"]}

    def put(rec):
        with (DEST / "measures.jsonl").open("a") as f:
            f.write(json.dumps({**rec, "at": now()}) + "\n")
        print("measured", rec["key"], rec["kind"], flush=True)

    for n, c in cs.items():
        hold()
        if (n, "whole") not in have:
            put({"key": n, "kind": "whole", "export": LOSSLESS, "band": bands(run_tool("bandnoise.py", c["lossless"])[0]),
                 "shimmer": run_tool("shimmer.py", c["lossless"])[0]})
        if (n, "v1") not in have:
            put({"key": n, "kind": "v1", "export": V1, "shimmer": run_tool("shimmer.py", c["v1"])[0]})
        w = win.get(f"{LABELS[c['label']]}-{c['clip']}")
        if w and (n, "win") not in have:
            put({"key": n, "kind": "win", "export": LOSSLESS, "win": w,
                 "band": bands(run_tool("bandnoise.py", f"{c['lossless']}@{w[0]}:{w[1]}:{WIN}:{WIN}")[0])})
        if (n, "sound") not in have and c["npy"].exists():
            put({"key": n, "kind": "sound", **sound(c)[1]})
        if (n, "ends") not in have and c["clip"] in cases:
            v = yuv(c)
            first = float(((v[0, : W * H].reshape(H, W) - luma_of_png(cases[c["clip"]]["first"])) ** 2).mean())
            last = float(((v[-1, : W * H].reshape(H, W) - luma_of_png(cases[c["clip"]]["last"])) ** 2).mean())
            put({"key": n, "kind": "ends", "first_psnr": psnr(first), "last_psnr": psnr(last)})
    for cell, label, arm, clip, ctl, n in pairs_of(cs):
        if (n, "pass1") in have:
            continue
        hold()
        a, b = yuv(cs[ctl]), yuv(cs[n])
        mse = [float(((a[i].astype(np.float32) - b[i]) ** 2).mean()) for i in range(len(a))]
        ya, yb = a[::8, : W * H].astype(np.float32).ravel(), b[::8, : W * H].astype(np.float32).ravel()
        rec = {"key": n, "kind": "pass1", "against": ctl, "psnr": psnr(float(np.mean(mse))), "psnr_worst_frame": psnr(max(mse)),
               "pcc": round(float(np.corrcoef(ya, yb)[0, 1]), 5)}
        if cs[ctl]["npy"].exists() and cs[n]["npy"].exists():
            sa, sb = sound(cs[ctl])[0].ravel(), sound(cs[n])[0].ravel()
            k = min(len(sa), len(sb))
            rec["sound_cos"] = round(float(sa[:k] @ sb[:k] / max(np.linalg.norm(sa[:k]) * np.linalg.norm(sb[:k]), 1e-12)), 4)
        put(rec)
    # the chained pairs: clip 2's first frame against clip 1's final frame
    for n, c in cs.items():
        one = name(c["label"], c["arm"], "c4-s42")
        if c["clip"] == "chain2-c4-s42" and one in cs and (n, "seam") not in have:
            a, b = yuv(cs[one])[-1].astype(np.float32), yuv(c)[0].astype(np.float32)
            put({"key": n, "kind": "seam", "after": one, "psnr": psnr(float(((a - b) ** 2).mean()))})


def bgpairs():
    cs = clips()
    lines = [f"{n} {cs[ctl]['lossless']} {cs[n]['lossless']}" for _, _, _, _, ctl, n in pairs_of(cs)]
    (DEST / "bg-pairs.txt").write_text("\n".join(lines) + "\n")
    print(f"bgpairs: {len(lines)} pairs", flush=True)


def vblist():
    cs = clips()
    (DEST / "vb").mkdir(exist_ok=True)
    lines = [f"{c['page']} t1065-{n} {','.join(VB)} {DEST / 'vb' / (n + '.log')}" for n, c in cs.items() if c["clip"] in CLIPS]
    (DEST / "vb-list.txt").write_text("\n".join(lines) + "\n")
    print(f"vblist: {len(lines)} clips", flush=True)


def vb(n):
    p = DEST / "vb" / f"{n}.log"
    if p.exists():
        for line in reversed(p.read_text(errors="replace").splitlines()):
            if line.startswith("VB "):
                return json.loads(line[3:])
    return None


def pairs():
    cs = clips()
    (DEST / "pairs").mkdir(exist_ok=True)
    font = "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf"
    for cell, label, arm, clip, ctl, n in pairs_of(cs):
        out = DEST / "pairs" / f"{LABELS[label]}-{MODE[arm]}-vs-ddds-{clip}.mp4"
        if out.exists():
            continue
        hold()

        def text(t):
            return f"drawtext=fontfile={font}:text='{t}':x=8:y=8:fontsize=16:fontcolor=yellow:box=1:boxcolor=black@0.7:boxborderw=4"
        left = f"left control ddds (3 dense)  {LABELS[label]} {WHAT[clip]}".replace(":", " ").replace("(a face)", "")
        right = f"right {MODE[arm]} ({arm[1]} dense), its sound"
        flt = f"[0:v]scale=640:366,{text(left)}[a];[1:v]scale=640:366,{text(right)}[b];[a][b]hstack=inputs=2[v]"
        tmp = out.with_suffix(".tmp.mp4")
        subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-y", "-i", str(cs[ctl]["lossless"]), "-i", str(cs[n]["lossless"]), "-i", str(cs[n]["v1"]),
                        "-filter_complex", flt, "-map", "[v]", "-map", "2:a?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                        "-threads", "4", "-c:a", "copy", "-movflags", "+faststart", str(tmp)], check=True)
        tmp.rename(out)
        print("pair", out.name, now(), flush=True)


def sheets():
    """Per pair: control over arm at 5 frame numbers (448x256 each), and the window at 3x on 8 frames in a row."""
    from PIL import Image
    cs, win = clips(), windows()
    (DEST / "sheets").mkdir(exist_ok=True)
    for cell, label, arm, clip, ctl, n in pairs_of(cs):
        nf = cs[n]["frames"]
        idx = [0, nf // 4, nf // 2, 3 * nf // 4, nf - 1]
        out = DEST / "sheets" / f"{n}-frames.png"
        if not out.exists():
            im = Image.new("RGB", (448 * 5, 256 * 2))
            for row, k in enumerate((ctl, n)):
                for col, fr in enumerate(grab(cs[k]["lossless"], idx)):
                    im.paste(Image.fromarray(fr).resize((448, 256), Image.LANCZOS), (448 * col, 256 * row))
                    label_im(im, f"{'control ddds' if row == 0 else MODE[arm]} frame {idx[col]}", (448 * col + 4, 256 * row + 2))
            im.save(out)
            print("sheet", out.name, flush=True)
        w = win.get(f"{LABELS[label]}-{clip}")
        out = DEST / "sheets" / f"{n}-window.png"
        if w and not out.exists():
            fr = list(range(100, 106))
            im = Image.new("RGB", (288 * 6, 288 * 2))
            for row, k in enumerate((ctl, n)):
                for col, f in enumerate(grab(cs[k]["lossless"], fr)):
                    crop = Image.fromarray(f[w[1] : w[1] + WIN, w[0] : w[0] + WIN]).resize((288, 288), Image.NEAREST)
                    im.paste(crop, (288 * col, 288 * row))
                label_im(im, f"{'control ddds' if row == 0 else MODE[arm]} window {w[0]},{w[1]} frames 100-105 at 3x", (4, 288 * row + 2))
            im.save(out)
            print("sheet", out.name, flush=True)
        # the last frame, full size, control beside arm beside the frame that was asked for
        out = DEST / "sheets" / f"{n}-last.png"
        if not out.exists():
            case = {c["name"]: c for c in json.loads((HERE / "cases.json").read_text())["clips"]}[clip]
            im = Image.new("RGB", (672 * 3, 384))
            tiles = [Image.open(case["last"]).convert("RGB"), Image.fromarray(grab(cs[ctl]["lossless"], [nf - 1])[0]),
                     Image.fromarray(grab(cs[n]["lossless"], [nf - 1])[0])]
            for col, (t, lab) in enumerate(zip(tiles, ("the last frame asked for", "control ddds final frame", f"{MODE[arm]} final frame"))):
                im.paste(t.resize((672, 384), Image.LANCZOS), (672 * col, 0))
                label_im(im, lab, (672 * col + 4, 2))
            im.save(out)


# ---- the rule ----
def mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def total(r):
    return r["wall_s"] + r.get("video_result_s", 0.0)


def figures(cs):
    """{name: the figures of one clip}."""
    m = {}
    for r in rows(DEST / "measures.jsonl"):
        m[(r["key"], r["kind"])] = r
    bg = {r["label"]: r for r in rows(DEST / "bg-rows.jsonl")}
    out = {}
    for n, c in cs.items():
        f = {"render_s": round(total(c["rec"]), 3), "compiled": c["rec"].get("programs_after", 0) - c["rec"].get("programs_before", 0)}
        w, v1, wn, s, e, p = (m.get((n, k)) for k in ("whole", "v1", "win", "sound", "ends", "pass1"))
        if w:
            f.update(shimmer_p90=w["shimmer"]["shimmer_p90"], shimmer=w["shimmer"]["shimmer"], detail=w["shimmer"]["detail"],
                     whole_f=w["band"]["b1"][0], whole_a=w["band"]["b1"][1])
        if v1:
            f.update(v1_shimmer_p90=v1["shimmer"]["shimmer_p90"])
        if wn:
            f.update(win_f=wn["band"]["b1"][0], win_a=wn["band"]["b1"][1])
        if s:
            f.update(clipped=s["clipped"], rms_dbfs=s["rms_dbfs"])
        if e:
            f.update(first_psnr=e["first_psnr"], last_psnr=e["last_psnr"])
        if p:
            f.update(psnr=p["psnr"], psnr_worst_frame=p["psnr_worst_frame"], pcc=p["pcc"], sound_cos=p.get("sound_cos"))
        b = bg.get(n)
        if b:
            f.update(bg_ratio_mean=b.get("ratio_mean"), bg_ratio_own=b.get("ratio_own"), bg_static_ctl=b["dense"].get("static_frac"),
                     bg_static_arm=b["arm"].get("static_frac"), bg_swim_ctl=b["dense"].get("swim_mean"), bg_swim_arm=b["arm"].get("swim_mean"),
                     bg_stride=b.get("stride"))
        v = vb(n)
        if v:
            f.update({k: v.get(k) for k in VB})
        out[n] = f
    return out


HIGH_WORSE = ("shimmer_p90", "whole_f", "whole_a", "win_f", "win_a")


def judge(cs, figs, look):
    """Per cell: the rule's checks. Each check: (holds or None when not measured, text)."""
    cells = {}
    ps = pairs_of(cs)
    for cell in sorted({p[0] for p in ps}):
        mine = [p for p in ps if p[0] == cell]
        label, arm = mine[0][1], mine[0][2]
        a42, a43 = figs.get(name(label, "d3", "c4-s42"), {}), figs.get(name(label, "d3", "c4-s43"), {})

        def spread(k):
            return abs(a42[k] - a43[k]) if a42.get(k) is not None and a43.get(k) is not None else None

        def col(k, which):
            return [figs[p[4 if which == "ctl" else 5]].get(k) for p in mine]

        def worse(k, higher_is_worse=True):
            c, a, n = col(k, "ctl"), col(k, "arm"), spread(k)
            if n is None or any(x is None for x in c + a):
                return None, f"{k}: not measured"
            sgn = 1 if higher_is_worse else -1
            d = sgn * (mean(a) - mean(c))
            cnt = sum(sgn * (y - x) > 0 for x, y in zip(c, a))
            bad = d > n and cnt >= 3 and len(mine) >= 4
            return (not bad), f"{k}: control {mean(c):.4g}, arm {mean(a):.4g}, seed spread N {n:.4g}, arm {'higher' if higher_is_worse else 'lower'} in {cnt} of {len(mine)}: {'worse' if bad else 'not worse'}"

        checks = {}
        checks["1 shimmer worst tenth"] = worse("shimmer_p90")
        parts = [worse(k) for k in ("win_f", "win_a", "whole_f", "whole_a")]
        checks["2 pixel band (1-3 px), window and whole frame"] = (None if any(p[0] is None for p in parts) else all(p[0] for p in parts), "; ".join(p[1] for p in parts))
        dc, da = mean(col("detail", "ctl")), mean(col("detail", "arm"))
        checks["3 not softer"] = (None, "detail: not measured") if dc is None or da is None or None in col("detail", "arm") else (
            da >= 0.95 * dc, f"detail: control {dc:.3f}, arm {da:.3f} ({100 * (da / dc - 1):+.1f}%)")
        outside, seen = [], 0
        for p in mine:
            f = figs[p[5]]
            if f.get("bg_ratio_own") is None and f.get("bg_ratio_mean") is None:
                continue
            seen += 1
            ratio = f.get("bg_ratio_own") if f.get("bg_ratio_own") is not None else f.get("bg_ratio_mean")
            keep = f["bg_static_arm"] / f["bg_static_ctl"] if f.get("bg_static_ctl") else None
            if ratio - 1 > 0.5 or (keep is not None and keep < 0.7):
                outside.append(f"{p[3]} (ratio {ratio:.2f}, keeps {keep if keep is None else round(keep, 2)} of the static share)")
        ratios = [figs[p[5]].get("bg_ratio_own") if figs[p[5]].get("bg_ratio_own") is not None else figs[p[5]].get("bg_ratio_mean") for p in mine]
        checks["4 background"] = (None, "background: not measured") if seen < len(mine) else (
            not outside, "arm swim / control swim per pair " + ", ".join(f"{r:.2f}" for r in ratios) + (": outside " + "; ".join(outside) if outside else ": no pair outside"))
        parts = [worse(k, higher_is_worse=False) for k in VB]
        checks["5 VBench"] = (None if any(p[0] is None for p in parts) else all(p[0] for p in parts), "; ".join(p[1] for p in parts))
        cc, ca, lc, la = col("clipped", "ctl"), col("clipped", "arm"), col("rms_dbfs", "ctl"), col("rms_dbfs", "arm")
        if None in cc + ca + lc + la:
            checks["6 sound"] = (None, "sound: not measured")
        else:
            ok = all(y <= x for x, y in zip(cc, ca)) and all(abs(x - y) <= 3.0 for x, y in zip(lc, la)) and not any(y < -60 <= x for x, y in zip(lc, la))
            checks["6 sound"] = (ok, f"clipped samples a pair: control {cc}, arm {ca}; level (RMS dBFS) control " + ", ".join(f"{x:.1f}" for x in lc)
                                 + "; arm " + ", ".join(f"{x:.1f}" for x in la) + "; nobody listened")
        parts = []
        for k in ("last_psnr", "first_psnr"):
            c, a = col(k, "ctl"), col(k, "arm")
            parts.append((None, f"{k}: not measured") if None in c + a else (mean(a) >= mean(c) - 1.0, f"{k}: control {mean(c):.2f} dB, arm {mean(a):.2f} dB"))
        checks["7 start and final frame hit"] = (None if any(p[0] is None for p in parts) else all(p[0] for p in parts), "; ".join(p[1] for p in parts))
        lk = look.get(cell)
        checks["8 look (by AI on stills, not by a person on the playing clips)"] = (None, "not looked at yet") if not lk else (bool(lk["holds"]), lk["text"])
        held = [c[0] for c in checks.values()]
        verdict = "first look (fewer than 4 pairs)" if len(mine) < 4 else "not complete" if None in held else "pass" if all(held) else "miss"
        # seconds: a pair with a clip that compiled programs is no steady pair (job 787's control owl clip: the first prompt of
        # its token length in the process, +4.8 s once); it is left out of the seconds and named, and stays in every quality check
        timed = [p for p in mine if figs[p[4]]["compiled"] <= 0 and figs[p[5]]["compiled"] <= 0]
        save = [figs[p[4]]["render_s"] - figs[p[5]]["render_s"] for p in timed] or [float("nan")]
        cells[cell] = {"length": LABELS[label], "mode": MODE[arm], "dense": int(arm[1]), "pairs": len(mine), "verdict": verdict,
                       "failed": [k for k, c in checks.items() if c[0] is False], "open": [k for k, c in checks.items() if c[0] is None],
                       "checks": {k: {"holds": c[0], "text": c[1]} for k, c in checks.items()},
                       "saved_s": round(mean(save), 3), "saved_s_min": round(min(save), 3), "saved_s_max": round(max(save), 3),
                       "control_s": round(mean([figs[p[4]]["render_s"] for p in timed] or [float("nan")]), 3),
                       "arm_s": round(mean([figs[p[5]]["render_s"] for p in timed] or [float("nan")]), 3),
                       "seconds_pairs": len(timed), "seconds_left_out": [p[3] for p in mine if p not in timed],
                       "psnr": [figs[p[5]].get("psnr") for p in mine], "pcc": [figs[p[5]].get("pcc") for p in mine],
                       "sound_cos": [figs[p[5]].get("sound_cos") for p in mine], "clips": [p[3] for p in mine]}
    return cells


COLS = [("render_s", "render s"), ("psnr", "PSNR dB vs control"), ("pcc", "PCC"), ("sound_cos", "sound cosine"), ("shimmer_p90", "shimmer worst tenth"),
        ("v1_shimmer_p90", "same, /v1 export"), ("detail", "detail"), ("win_f", "window F"), ("win_a", "window A"), ("whole_f", "whole F"), ("whole_a", "whole A"),
        ("bg_ratio_own", "background: swim / control's"), ("bg_static_arm", "static share"), ("subject_consistency", "VBench subject"),
        ("background_consistency", "VBench background"), ("imaging_quality", "VBench imaging"), ("clipped", "clipped samples"), ("rms_dbfs", "level dBFS"),
        ("first_psnr", "first frame hit dB"), ("last_psnr", "final frame hit dB")]


def fmt(x):
    return "-" if x is None else f"{x:.4g}" if isinstance(x, float) else str(x)


def page():
    cs = clips()
    figs = figures(cs)
    look = json.loads((WORK / "look.json").read_text()) if (WORK / "look.json").exists() else {}
    cells = judge(cs, figs, look)
    (DEST / "cells.json").write_text(json.dumps({"at": now(), "cells": cells, "clips": figs}, indent=1))
    txt = [f"t1065 dense-forwards arms of the Mystic stream clip, by RULE.txt (written before any clip was rendered). {now()}",
           "Mystic 0.25 (v1tm025), 4 forwards, Sol, start + last frame, 1344x768, ltx-rt 9cf21b09f31b, blx04. Control ddds = served today.",
           f"Pixel measures on {LOSSLESS}; VBench, the look and the pairs on {V1}.", ""]
    for cell, c in cells.items():
        gap = f"; the 10 s clip then renders in {c['arm_s']:.2f} s, {c['arm_s'] - TARGET_S:.2f} s over the {TARGET_S} s target" if c["length"] == "10s" else ""
        txt.append(f"{cell} ({c['mode']}, {c['length']}): {c['verdict'].upper()} on {c['pairs']} pairs; saves {c['saved_s']:.2f} s a clip "
                   f"({c['saved_s_min']:.2f}-{c['saved_s_max']:.2f}; control {c['control_s']:.2f} s, arm {c['arm_s']:.2f} s; {c['seconds_pairs']} pairs"
                   + (f", {', '.join(c['seconds_left_out'])} left out of the seconds: a clip of the pair compiled programs, a one-off" if c["seconds_left_out"] else "") + f"){gap}")
        for k, ch in c["checks"].items():
            txt.append(f"  {'holds' if ch['holds'] else 'not measured' if ch['holds'] is None else 'FAILS'}: {k}: {ch['text']}")
        txt.append(f"  first pass (reported, decides nothing): PSNR {', '.join(fmt(x) for x in c['psnr'])} dB; PCC {', '.join(fmt(x) for x in c['pcc'])}; "
                   f"sound cosine {', '.join(fmt(x) for x in c['sound_cos'])} (clips {', '.join(c['clips'])})")
        txt.append("")
    txt.append("Per clip (mode, export of each column as named above):")
    txt.append("| clip | " + " | ".join(t for _, t in COLS) + " |")
    txt.append("|" + "---|" * (len(COLS) + 1))
    for n in sorted(figs, key=lambda n: (cs[n]["label"] != "s10", cs[n]["clip"], cs[n]["arm"] != "d3", cs[n]["arm"] != "d2")):
        txt.append(f"| {n} | " + " | ".join(fmt(figs[n].get(k)) for k, _ in COLS) + " |")
    seams = [r for r in rows(DEST / "measures.jsonl") if r["kind"] == "seam"]
    if seams:
        txt += ["", "Chained pairs at 10 s (clip 2 starts on clip 1's own final frame; shown, not judged): " +
                "; ".join(f"{r['key']} seam PSNR {r['psnr']} dB" for r in seams)]
    (DEST / "RESULT.txt").write_text("\n".join(txt) + "\n")
    h = ["<!doctype html><meta charset=utf-8><title>t1065 dense forwards of the stream clip</title>",
         "<style>body{font:14px sans-serif;max-width:1400px;margin:1em auto}video{max-width:100%}pre{white-space:pre-wrap;background:#f4f4f4;padding:8px}"
         "td,th{border:1px solid #ccc;padding:2px 6px;font-size:12px}table{border-collapse:collapse}</style>",
         "<h1>Mystic stream clip: 2 and 1 dense forwards against 3 (served)</h1>",
         f"<p>{html.escape(txt[1])} Pairs: control left, arm right, same prompt, seed, start and last frame; the sound is the arm's. "
         "The rule was written before any clip was rendered: <a href=RULE.txt>RULE.txt</a>. Numbers: <a href=RESULT.txt>RESULT.txt</a>, "
         "<a href=cells.json>cells.json</a>. Time split: <a href=split-s10.txt>10 s</a>, <a href=split-s4.txt>4 s</a>.</p>"]
    for cell, c in cells.items():
        h.append(f"<h2>{cell}: {c['mode']} at {c['length']}: {c['verdict']}, saves {c['saved_s']:.2f} s a clip</h2><pre>"
                 + html.escape("\n".join(f"{'holds' if ch['holds'] else 'not measured' if ch['holds'] is None else 'FAILS'}: {k}: {ch['text']}" for k, ch in c["checks"].items())) + "</pre>")
        for clip in c["clips"]:
            p = f"pairs/{c['length']}-{c['mode']}-vs-ddds-{clip}.mp4"
            a, b = f"clips/{c['length']}-ddds-{clip}.mp4", f"clips/{c['length']}-{c['mode']}-{clip}.mp4"
            h.append(f"<h3>{WHAT[clip]}</h3><video controls loop src='{p}'></video><p>alone: <a href='{a}'>control ddds</a>, <a href='{b}'>{c['mode']}</a>; "
                     f"stills: <a href='sheets/{c['length']}-{c['mode']}-{clip}-frames.png'>frames</a>, <a href='sheets/{c['length']}-{c['mode']}-{clip}-window.png'>window at 3x</a>, "
                     f"<a href='sheets/{c['length']}-{c['mode']}-{clip}-last.png'>final frame</a></p>")
    chain = sorted(n for n, c in cs.items() if c["clip"] == "chain2-c4-s42")
    if chain:
        h.append("<h2>Chained pairs at 10 s (clip 2 starts on clip 1's own final frame; not judged)</h2>")
        for n in chain:
            one = name(cs[n]["label"], cs[n]["arm"], "c4-s42")
            h.append(f"<p>{MODE[cs[n]['arm']]}: <a href='clips/{one}.mp4'>clip 1</a>, <a href='clips/{n}.mp4'>clip 2</a></p>")
    (DEST / "index.html").write_text("\n".join(h) + "\n")
    for cell, c in cells.items():
        print(cell, c["verdict"], "saved", c["saved_s"], "failed", c["failed"], "open", c["open"])


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else ""
    if stage not in ("export", "stills", "measure", "bgpairs", "vblist", "pairs", "sheets", "page"):
        sys.exit(__doc__.strip())
    globals()[stage]()
