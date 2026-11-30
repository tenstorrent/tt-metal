#!/usr/bin/env python3
"""t1029 row 3 (user msg 1948): the torch reference clip and the device clip from the same noise, made ready for the
chat agent's fine-noise tools (finenoise.py, bandnoise.py; they read video files). CPU only (ffmpeg, libx264).

  row3_1029.py stills --out DIR [--frame 52]
      torch-f<N>.png and device-f<N>.png: one full frame of each clip, to choose the textured window from (no numbers).
  row3_1029.py clips --out DIR
      torch-4s-lossless.mp4, device-4s-lossless.mp4: the frames before export, x264 qp 0, yuv420p (the device's planar
      yuv420 goes in as it is; the torch RGB frames are turned to yuv420p BT.601 limited by swscale).
      torch-4s-crf17.mp4, device-4s-crf17.mp4: the same frames at x264 veryfast crf 17, no sharpen (an extra row,
      never the deciding one).
      torchf4-4s-lossless.mp4: torch forward 4 from the device's state, torch VAE (an extra row).
"""
import argparse
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

D = Path("/home/smarton/fasth3/data/t1029")
TORCH = D / "ref4/ref.rgb.npy"                       # free-running fp32 torch reference, torch VAE, RGB uint8
DEVICE = D / "out/4dd5215c522c-dump/dev4a.yuv.npy"   # blx04 job 548, dense, frames before export, planar yuv420
TORCHF4 = D / "tf4/ref.rgb.npy"                      # torch forward 4 from the device's state, torch VAE


def x264(raw, pix, w, h, path, args):
    cmd = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", pix, "-s", f"{w}x{h}", "-r", "24", "-i", "-",
           "-c:v", "libx264", *args, "-pix_fmt", "yuv420p", "-threads", "4", str(path)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    p.stdin.write(np.ascontiguousarray(raw).tobytes())
    p.stdin.close()
    assert p.wait() == 0, cmd


def cmd_stills(a):
    import av

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    n = a.frame
    Image.fromarray(np.load(TORCH, mmap_mode="r")[n]).save(out / f"torch-f{n}.png")
    fr = np.load(DEVICE, mmap_mode="r")[n]
    Image.fromarray(av.VideoFrame.from_ndarray(np.ascontiguousarray(fr), format="yuv420p").to_ndarray(format="rgb24")).save(
        out / f"device-f{n}.png")
    print("stills", n, out)


def cmd_clips(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    lossless = ["-preset", "veryfast", "-qp", "0"]
    crf17 = ["-preset", "veryfast", "-crf", "17"]
    t = np.load(TORCH, mmap_mode="r")
    f, h, w, _ = t.shape
    d = np.load(DEVICE, mmap_mode="r")
    assert d.shape == (f, h * 3 // 2, w), (d.shape, t.shape)
    x264(t, "rgb24", w, h, out / "torch-4s-lossless.mp4", lossless)
    x264(d, "yuv420p", w, h, out / "device-4s-lossless.mp4", lossless)
    x264(t, "rgb24", w, h, out / "torch-4s-crf17.mp4", crf17)
    x264(d, "yuv420p", w, h, out / "device-4s-crf17.mp4", crf17)
    if TORCHF4.exists():
        t4 = np.load(TORCHF4, mmap_mode="r")
        assert t4.shape == t.shape, t4.shape
        x264(t4, "rgb24", w, h, out / "torchf4-4s-lossless.mp4", lossless)
    print("clips", f, w, h, out)


def cmd_table(a):
    """The table of ROW3.txt from the tools' output files in --out, and the class by RULE.txt's line."""
    import json

    out = Path(a.out)
    fin = {r["clip"]: r for r in map(json.loads, (out / "finenoise.jsonl").read_text().splitlines())}
    whole = {r["clip"]: r for r in map(json.loads, (out / "bandnoise-whole.jsonl").read_text().splitlines())}
    win = {r["clip"].split("@")[0]: r for r in map(json.loads, (out / "bandnoise-window.jsonl").read_text().splitlines())}

    def fa(r):
        f, rest = r["b1"].split("/")
        return float(f), float(rest.split("=")[0])

    def row(clip):
        (fw, aw), (fr, ar) = fa(whole[clip]), fa(win[clip])
        return {"T": fin[clip]["tex_ratio"], "T_window": fin[clip]["region_ratio"], "F": fw, "A": aw, "F_window": fr, "A_window": ar}

    names = [("torch, fp32, exact attention, torch VAE", "torch-4s-%s.mp4"), ("device, dense attention, device VAE", "device-4s-%s.mp4"),
             ("extra: torch forward 4 from the device's state", "torchf4-4s-%s.mp4")]
    res = {}
    for exp in ("lossless", "crf17"):
        print(f"export: {'lossless (x264 qp 0, yuv420p) from the frames before export' if exp == 'lossless' else 'x264 veryfast crf 17, no sharpen, from the same frames (extra, never deciding)'}")
        print(f"  {'clip':<48} {'T':>6} {'T win':>6} {'F / A whole':>14} {'F / A window':>14}")
        for label, pat in names:
            c = pat % exp
            if c not in fin:
                continue
            r = res[(exp, label.split(",")[0])] = row(c)
            print(f"  {label:<48} {r['T']:>6.3f} {r['T_window']:>6.3f} {r['F']:>6.2f} / {r['A']:<5.2f} {r['F_window']:>6.2f} / {r['A_window']:<5.2f}")
        t, d = res[(exp, "torch")], res[(exp, "device")]
        gap = {k: (d[k] - t[k]) / t[k] * 100 for k in t}
        print("  gap, device against torch: " + ", ".join(f"{k} {v:+.1f}%" for k, v in gap.items()))
        if exp == "lossless":
            three = [gap["T"], gap["F"], gap["F_window"]]
            five = three + [gap["A"], gap["A_window"]]
            if all(abs(g) <= 10 for g in five):
                cls = "reads like the device"
            elif any(g > 10 for g in three):
                cls = "device has more"
            elif any(g < -10 for g in three):
                cls = "device has less"
            else:
                cls = "reads like the device, amount differs"
            x = res.get((exp, "extra: torch forward 4 from the device's state"))
            if x:
                print("  gap, device against torch forward 4 from the device's state: "
                      + ", ".join(f"{k} {(d[k] - x[k]) / x[k] * 100:+.1f}%" for k in x))
            print(f"  by the line of RULE.txt: {cls}")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("table")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_table)
    s = sub.add_parser("stills")
    s.add_argument("--out", required=True)
    s.add_argument("--frame", type=int, default=52)
    s.set_defaults(fn=cmd_stills)
    s = sub.add_parser("clips")
    s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_clips)
    a = ap.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
