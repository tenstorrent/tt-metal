#!/usr/bin/env python3
"""Task 1612: the measures of task 1605 (measure1605.py, psnr1605.py) on the clips of tree a29b7b89691c.

  measure1612.py measure   encodes, first.py, colour-over-difference clips, pairs, bgstab, vb.list (measure1605.main)
  measure1612.py psnr      per-frame luma PSNR and clip PCC of each same-noise arm against its base arm
  measure1612.py cut       Flash start picture at 75776: the largest frame-to-frame luma jump and where (seed 43's
                           cut to a close-up after frame 144 on tree 14036f3c9c2f), stills around it for a look

Run each as one process: `tt-project/harness/bin/fasth3-cpu <python> tt-project/t1612/measure1612.py <mode>`
(measure starts its own fasth3-cpu children, so it runs as plain python). Frames come from the two chains' folders;
HF1612_DIR / FL1612_DIR name other folders (a lane host's own out/<label>)."""
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
HF = Path(os.environ.get("HF1612_DIR", "/home/smarton/fasth3/data/t1612-d30/out/t1612-hf"))  # 8-step, quiet lane
FL = Path(os.environ.get("FL1612_DIR", "/home/smarton/fasth3/data/t1612/out/t1612-flash"))  # Flash, yyz2-c21u08
ROOT = Path(os.environ.get("ROOT1612", "/home/smarton/fasth3/data/t1612/measure"))
PRIV = Path("/home/smarton/fasth3/private/sol-vs-flash/head-a29b7b89691c")  # task 1605's clips and pairs stay beside it
W, H = 1344, 768
FR = W * H * 3 // 2
PIC, TXT = "ex4s-n243-f%d-a-s{s}", "mos-n243-f%d-t-s{s}"
# arm -> (start-picture folder, stem, text folder, stem). Flash on this tree: text default 73728 (the author's length),
# arm r = 76800 (as served), start picture at 75776 (T1488_LADDER); no start picture as served in this batch.
ARMS = {
    "hf8-served": (HF, "t1612-hf-h" + PIC % 8, HF, "t1612-hf-h" + TXT % 8),
    "hf8-lowres": (HF, "t1612-hf-h" + PIC % 8 + "-l", HF, "t1612-hf-h" + TXT % 8 + "-l"),
    "hf8-sol": (HF, "t1612-hf-h" + PIC % 8 + "-a", HF, "t1612-hf-h" + TXT % 8 + "-a"),
    "flash-served": (FL, "t1612-flash-none-s{s}", FL, "t1612-flash-" + TXT % 6 + "-r"),
    "flash-authorlen": (FL, "t1612-flash-" + PIC % 6, FL, "t1612-flash-" + TXT % 6),
    "flash-lowres": (FL, "t1612-flash-" + PIC % 6 + "-l", FL, "t1612-flash-" + TXT % 6 + "-l"),
    "flash-decoder-off": (FL, "t1612-flash-none-s{s}", FL, "t1612-flash-" + TXT % 6 + "-d"),
}
SEEDS = {"pic": [42, 43, 44], "text": [42, 44]}
# same start noise in both clips of a pair (same model, same length): arm, its base
PAIRS = [("hf8-lowres", "hf8-served"), ("hf8-sol", "hf8-served"), ("flash-lowres", "flash-authorlen"),
         ("flash-decoder-off", "flash-authorlen")]


def yuv(arm, kind, seed):
    folder, stem = ARMS[arm][0 if kind == "pic" else 2], ARMS[arm][1 if kind == "pic" else 3].format(s=seed)
    return folder / "frames" / (stem + ".yuv")


def luma(f):
    return np.frombuffer(f.read(FR), np.uint8)[: W * H].astype(np.float64)


def measure():
    spec = importlib.util.spec_from_file_location("measure1605", HERE.parent / "t1605" / "measure1605.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    m.ROOT, m.PRIV, m.ARMS, m.SEEDS = ROOT, PRIV, ARMS, SEEDS
    ROOT.mkdir(parents=True, exist_ok=True)
    m.main()
    # Flash low-res exists on seed 44 only: its same-noise pair is against Flash at the author's length (left)
    rows = json.loads((ROOT / "rows.json").read_text())
    for kind in ("pic", "text"):
        a, b = (rows.get("%s/%s/s44" % (arm, kind), {}).get("clip") for arm in ("flash-authorlen", "flash-lowres"))
        if a and b:
            out = PRIV / "pairs" / ("flash-authorlen-left-flash-lowres-right-%s-s44.mp4" % kind)
            pair = m.video([a, b], m.stack(0) + "[l];" + m.stack(1) + "[r];[l][r]hstack=inputs=2", out)
            print("PAIR", out.name, bool(pair), flush=True)
    print("MEASURE1612_DONE", flush=True)


def psnr():
    out = {}
    for arm, base in PAIRS:
        for kind in ("pic", "text"):
            for seed in SEEDS[kind]:
                a, b = yuv(base, kind, seed), yuv(arm, kind, seed)
                if not (a.exists() and b.exists()):
                    continue
                n = min(a.stat().st_size, b.stat().st_size) // FR
                ps, sx, sy, sxx, syy, sxy, cnt = [], 0.0, 0.0, 0.0, 0.0, 0.0, 0
                with open(a, "rb") as fa, open(b, "rb") as fb:
                    for _ in range(n):
                        x, y = luma(fa), luma(fb)
                        mse = float(np.mean((x - y) ** 2))
                        ps.append(99.0 if mse == 0 else 10 * np.log10(255.0**2 / mse))
                        sx, sy, sxx, syy, sxy, cnt = (sx + x.sum(), sy + y.sum(), sxx + (x * x).sum(),
                                                      syy + (y * y).sum(), sxy + (x * y).sum(), cnt + x.size)
                pcc = (sxy - sx * sy / cnt) / np.sqrt((sxx - sx * sx / cnt) * (syy - sy * sy / cnt))
                key = "%s/%s/s%d" % (arm, kind, seed)
                out[key] = dict(base=base, frames=n, psnr_mean=round(float(np.mean(ps)), 2), psnr_min=round(float(np.min(ps)), 2),
                                psnr_first8=round(float(np.mean(ps[:8])), 2), pcc=round(float(pcc), 4))
                print("PSNR", key, json.dumps(out[key]), flush=True)
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "psnr.json").write_text(json.dumps(out, indent=1))
    print("PSNR_DONE", len(out), flush=True)


def cut():
    """A cut shows as one frame-to-frame luma difference far above the clip's median."""
    out, stills = {}, ROOT / "cut"
    stills.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS["pic"]:
        f = yuv("flash-authorlen", "pic", seed)
        if not f.exists():
            print("CUT_MISSING", seed, flush=True)
            continue
        n, d, prev = f.stat().st_size // FR, [], None
        with open(f, "rb") as fh:
            for _ in range(n):
                x = luma(fh)
                if prev is not None:
                    d.append(float(np.mean(np.abs(x - prev))))
                prev = x
        d = np.array(d)
        at = int(np.argmax(d)) + 1  # the frame that differs most from the one before it
        late = int(np.argmax(d[143:])) + 144 if n > 145 else None
        out[seed] = dict(frames=n, median=round(float(np.median(d)), 2), max=round(float(d.max()), 2), max_at=at,
                         max_after_144=round(float(d[143:].max()), 2) if late else None, max_after_144_at=late,
                         over_5x_median=[int(i) + 1 for i in np.nonzero(d > 5 * np.median(d))[0]][:20])
        print("CUT", seed, json.dumps(out[seed]), flush=True)
        for fr in sorted({0, 120, 140, 144, 148, 160, 200, n - 1, max(at - 1, 0), at}):
            png = stills / ("flash-75776-s%d-f%03d.png" % (seed, fr))
            if fr < n and not png.exists():
                subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s",
                                "%dx%d" % (W, H), "-i", str(f), "-vf", "select=eq(n\\,%d)" % fr, "-frames:v", "1", str(png)],
                               timeout=300)
    (ROOT / "cut.json").write_text(json.dumps(out, indent=1))
    print("CUT_DONE", len(out), flush=True)


if __name__ == "__main__":
    {"measure": measure, "psnr": psnr, "cut": cut}[sys.argv[1] if len(sys.argv) > 1 else "measure"]()
