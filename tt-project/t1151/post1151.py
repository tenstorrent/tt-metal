#!/usr/bin/env python3
"""post1151.py [pairs] [table] [main] [request]: what task #1151 builds from all labels' kept clips (CPU; numpy, PIL, ffmpeg).

  pairs    pairs/<model>-<arm>-vs-<arm>.mp4: the clip without the lift left, the lifted one right, labelled, same start
           noise, served recipe (x264 veryfast crf 17 from the lossless frames, no sound); PAIRS.txt lists them
  table    TABLE.txt from after1151.py's device-<label>.json: per clip the frame-0 M2 line against the picture before
           any lift, its distance from 0.859 x + 16 at 30 and 220, mean, PSNR, the drift at frames 8, 24, 120 and
           RULE.txt's two bands; under it the rows of blx04 jobs 132, 133, 153 typed from task #1136's REPORT.txt
  main     tt-metal main's two clips (labels mlx, mhf): export with the same recipe, fits against the start picture,
           then the chat agent's tcrop.py (window 1150,300,192 at frames 0-7 and 121-128) and first.py on main | the
           landed head | the served-vs-dense clip of the same seed
  request  the reference request (label gr): a frame sheet, its export, the record's packing and device memory lines
No part fails the others; a part whose clips are missing says so. Prints to stdout (after1151.sh keeps post.txt).
"""
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("fit1151", os.path.join(HERE, "fit1151.py"))
F = importlib.util.module_from_spec(spec)
spec.loader.exec_module(F)
R = os.environ.get("T1151_R", "/home/smarton/fasth3/data/t1151")
O = os.environ.get("T1151_O", "/home/smarton/fasth3/private/darkening-proof")
PICTURE = "/home/smarton/fasth3/data/t1151/frames/ex4-first.png"
SERVED = "/home/smarton/fasth3/private/served-vs-dense/clips"
TOOLS = "/home/smarton/chat-run"
W, H = 1344, 768
RECIPE = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-x264-params",
          "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv", "-threads", "4"]
MODELS = (("lx", 4, "LightX2V, 4 forwards"), ("hf", 8, "HyperFlow, 8 forwards"))
PAIRS = (("a", "g", "+1 lift"), ("a", "c", "+2 lift"), ("a", "s", "shadow-weighted lift"),
         ("b", "h", "+1 lift, chained second clip"), ("b", "d", "+2 lift, chained second clip"),
         ("b", "t", "shadow-weighted lift, chained second clip"))
EARLIER = """rows of task #1136, typed from /home/smarton/fasth3/private/darkening/REPORT.txt section 6 (same picture, seed, start noise):
  job 132  LightX2V  bfloat16 encoder         a  0.860 x +14.0  (-1.9 at 30, -1.6 at 220)  mean -1.8  PSNR 36.9   drift a 1.020/1.021/1.023, +2.9/+2.8/+3.3 at 220
  job 132  LightX2V  bfloat16 encoder         b  0.860 x +14.0  (-2.0 at 30, -1.8 at 220)  mean -1.9  PSNR 36.0   (chained second clip)
  job 153  LightX2V  float32, proof commit    a  0.869 x +13.3  (-2.4 at 30, -0.4 at 220)  mean -1.4  PSNR 37.2   drift a 1.014/1.013/1.016, +2.1/+1.9/+2.2 at 220
  job 153  LightX2V  float32, proof commit    b  0.867 x +13.4  (-2.4 at 30, -0.8 at 220)  mean -1.6  PSNR 36.3   drift a 1.016/1.022/1.028, +2.5/+2.8/+3.2 at 220
  job 133  HyperFlow bfloat16 encoder         a  0.859 x +13.9  mean -2.1
  job 133  HyperFlow bfloat16 encoder         b  0.860 x +13.9  mean -2.0   (chained second clip)"""


def clip_name(model, forwards, arm):
    return "%s-ex4s-10-f%d-%s-s44" % (model, forwards, arm)


def frames_of(path):
    return np.memmap(path, np.uint8, "r").reshape(-1, H * 3 // 2, W)


def encode(path, width, write):
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", "%dx%d" % (width, H), "-r", "24",
                          "-i", "-", *RECIPE, path + ".tmp.mp4"], stdin=subprocess.PIPE)
    write(p.stdin)
    p.stdin.close()
    if p.wait():
        raise RuntimeError("ffmpeg failed on " + path)
    os.replace(path + ".tmp.mp4", path)


def tag(text):  # white on black in stored levels, twice the default font's size
    im = Image.new("L", (8 + 6 * len(text), 14), 0)
    ImageDraw.Draw(im).text((4, 2), text, fill=255)
    a = np.asarray(im.resize((im.width * 2, im.height * 2), Image.NEAREST), np.float32)
    return (16.0 + a * (219.0 / 255.0)).astype(np.uint8)


def pair(left, right, text, path):
    a, b = frames_of(left), frames_of(right)
    tags, q = (tag("without lift"), tag("with " + text)), H // 4

    def write(out):
        for i in range(min(len(a), len(b))):
            y = np.hstack([a[i, :H], b[i, :H]])
            c = [np.hstack([f[i, H + k * q : H + (k + 1) * q].reshape(H // 2, W // 2) for f in (a, b)]) for k in (0, 1)]
            for side, t in enumerate(tags):
                y[: t.shape[0], side * W : side * W + t.shape[1]] = t
                for p in c:
                    p[: t.shape[0] // 2, side * W // 2 : side * W // 2 + t.shape[1] // 2] = 128
            out.write(y.tobytes() + c[0].tobytes() + c[1].tobytes())

    encode(path, 2 * W, write)


def pairs():
    os.makedirs(os.path.join(O, "pairs"), exist_ok=True)
    lines = []
    for model, fw, title in MODELS:
        for la, ra, text in PAIRS:
            l, r = (os.path.join(R, "out", model, clip_name(model, fw, x)) for x in (la, ra))
            path = os.path.join(O, "pairs", "%s-%s-vs-%s.mp4" % (model, la, ra))
            if not all(os.path.exists(x + e) for x in (l, r) for e in (".json", ".yuv")):
                lines.append("%s: not made, a clip of arms %s, %s was not rendered" % (os.path.basename(path), la, ra))
                continue
            if not os.path.exists(path):
                pair(l + ".yuv", r + ".yuv", text, path)
            lines.append("%s: %s; left %s (no lift), right %s (%s)" % (path, title, os.path.basename(l), os.path.basename(r), text))
    open(os.path.join(O, "pairs", "PAIRS.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def bands(f, d):
    m = f["m2"]
    faithful = abs(m["a"] - 0.859) <= 0.010 and abs(m["d30"]) <= 2.0 and abs(m["d220"]) <= 2.0
    drift = [abs(x["a"] - 1.0) <= 0.020 and abs(x["d30"]) <= 2.0 and abs(x["d220"]) <= 2.0 for x in d.values()]
    return ("FAITHFUL" if faithful else "not faithful") + (", drift %s" % ("in band" if all(drift) else "out of band") if drift else "")


def table():
    out = ["frame 0 as stored against the picture before any lift (a chained clip: against the last frame of the clip before it).",
           "RULE.txt: FAITHFUL = M2 slope within 0.010 of 0.859 and within 2.0 levels of 0.859 x + 16 at 30 and 220;",
           "drift band = frames 8, 24, 120 against frame 0 on still pixels, slope within 0.020 of 1 and within 2.0 levels at 30 and 220.", ""]
    for model, fw, title in MODELS:
        path = os.path.join(O, "device-%s.json" % model)
        if not os.path.exists(path):
            out.append("%s: no device-%s.json (no clip read)" % (title, model))
            continue
        out.append("%s, landed head, float32 encoder" % title)
        for name, r in sorted(json.load(open(path)).items()):
            f = (r["fits_before_lift"] if r["lift"] else r["fits"]).get("0")
            if not f:
                out.append("  %-24s no frame-0 fit" % name)
                continue
            m, d = f["m2"], r.get("drift", {})
            out.append("  job %-5s %-22s arm %s lift %-6s %s%.3f x %+5.1f  (%+.1f at 30, %+.1f at 220)  mean %+.1f  PSNR %.1f   drift a %s, at 220 %s   %s" % (
                r.get("job"), name, r.get("mode"), r["lift"], "chained " if r.get("chained_from") else "", m["a"], m["b"], m["d30"], m["d220"],
                f["mean_d"], f["psnr"], "/".join("%.3f" % x["a"] for x in d.values()) or "-",
                "/".join("%+.1f" % x["d220"] for x in d.values()) or "-", bands(f, d)))
            if r["lift"]:
                g = r["fits"]["0"]
                out.append("  %-33s against its own lifted picture: %.3f x %+5.1f, mean %+.1f" % ("", g["m2"]["a"], g["m2"]["b"], g["mean_d"]))
            if "end_fit" in r:
                g = r["end_fit"]
                out.append("  %-33s last frame against the end picture: %.3f x %+5.1f, mean %+.1f, PSNR %.1f" % ("", g["m2"]["a"], g["m2"]["b"], g["mean_d"], g["psnr"]))
        out.append("")
    for label in ("mlx", "mhf"):
        path = os.path.join(O, "main-%s.json" % label)
        if os.path.exists(path):
            r = json.load(open(path))
            f = r["fits"]["0"]
            out.append("tt-metal main %s, job %s: %s  %s" % (r["commit"][:12], r.get("job"), F.row(r["name"], f).strip(), bands(f, {})))
    out += ["", EARLIER]
    open(os.path.join(O, "TABLE.txt"), "w").write("\n".join(out) + "\n")
    print("\n".join(out))


def main_clips():
    os.makedirs(os.path.join(O, "clips"), exist_ok=True)
    os.makedirs(os.path.join(O, "sheets"), exist_ok=True)
    pic = F.luma601(np.asarray(Image.open(PICTURE).convert("RGB")))
    for (model, fw, title), label in zip(MODELS, ("mlx", "mhf")):
        name = "main-%s-ex4s-10-f%d-a-s44" % (model, fw)
        root = os.path.join(R, "out", label)
        if not os.path.exists(os.path.join(root, name + ".json")):
            print("%s on tt-metal main: no %s.json under %s (not rendered)" % (title, name, root))
            continue
        rec = json.load(open(os.path.join(root, name + ".json")))
        raw = frames_of(os.path.join(root, "frames", name + ".yuv"))
        clip = os.path.join(O, "clips", name + ".mp4")
        if not os.path.exists(clip):
            encode(clip, W, lambda out: out.write(np.ascontiguousarray(raw).tobytes()))
        res = {"name": name, "job": rec.get("job"), "commit": rec.get("commit") or rec.get("sha") or "", "frames": len(raw), "fits": {},
               "noise_same_as_ltx_rt": rec.get("noise_same_as_ltx_rt"), "noise_sha256": rec.get("noise_sha256")}
        print("\n== %s on tt-metal main: %s, %d frames, same start noise as ltx-rt: %s" % (title, name, len(raw), res["noise_same_as_ltx_rt"]))
        for i in (0, 8, 24, 120):
            res["fits"][i] = F.fits(pic, raw[i, :H].astype(np.float64))
            print(F.row("f%d" % i, res["fits"][i]))
        json.dump(res, open(os.path.join(O, "main-%s.json" % label), "w"), indent=1)
        ours = os.path.join(O, "clips", clip_name(model, fw, "a") + ".mp4")
        dense = os.path.join(SERVED, clip_name(model, fw, "d") + ".mp4")
        clips = [c for c in (clip, ours, dense) if os.path.exists(c)]
        print("clips compared (main | landed head, default path | served-vs-dense dense arm, rendered before the merge on the bfloat16 encoder):")
        print("\n".join("  " + c for c in clips))
        for start in (0, 121):
            sheet = os.path.join(O, "sheets", "tcrop-%s-f%d.jpg" % (model, start))
            r = subprocess.run([sys.executable, "-I", os.path.join(TOOLS, "tcrop.py"), sheet, "1150,300,192", str(start), *clips], capture_output=True, text=True)
            print("tcrop.py window 1150,300,192 from frame %d (%s):\n%s%s" % (start, sheet, r.stdout, r.stderr[-600:]))
        r = subprocess.run([sys.executable, "-I", os.path.join(TOOLS, "first.py"), *clips], capture_output=True, text=True)
        print("first.py:\n%s%s" % (r.stdout, r.stderr[-600:]))
        sys.stdout.flush()


def request():
    name, root = "gr-ex4r-6-f4-pv-s44", os.path.join(R, "out", "gr")
    for f in ("guard.done", "guard.kept"):
        if os.path.exists(os.path.join(root, f)):
            print("%s:\n%s" % (f, open(os.path.join(root, f)).read()[-3000:]))
    if not os.path.exists(os.path.join(root, name + ".json")):
        print("reference request: no %s.json under %s (not rendered)" % (name, root))
        return
    rec = json.load(open(os.path.join(root, name + ".json")))
    for k in ("job", "commit", "task", "frames", "size", "adapter", "video_shift", "audio_shift", "encoders", "load_s", "references", "packed",
              "noise_sha256", "forwards_ran", "error", "host"):
        if k in rec:
            print("  %s: %s" % (k, json.dumps(rec[k])[:600]))
    print("device memory lines of the record (MINIMAX_H3_DRAM_PROBE=1):\n" + "\n".join("  " + x[:400] for x in rec.get("dram", [])))
    if "raw" not in rec:
        return
    raw = frames_of(os.path.join(root, name + ".yuv"))
    os.makedirs(os.path.join(O, "clips"), exist_ok=True)
    os.makedirs(os.path.join(O, "sheets"), exist_ok=True)
    clip = os.path.join(O, "clips", name + ".mp4")
    if not os.path.exists(clip):
        encode(clip, W, lambda out: out.write(np.ascontiguousarray(raw).tobytes()))
    idx = [0, len(raw) // 4, len(raw) // 2, len(raw) - 1]
    pw, ph = 672, 384
    out = Image.new("RGB", (pw * (len(idx) + 1), ph), (0, 0, 0))
    out.paste(F.cover(Image.open(rec["references"]["picture"]).convert("RGB"), pw, ph), (0, 0))
    q = H // 4
    for k, i in enumerate(idx):
        im = Image.merge("YCbCr", [Image.fromarray(np.ascontiguousarray(raw[i, :H])).resize((pw, ph), Image.LANCZOS)]
                         + [Image.fromarray(np.ascontiguousarray(raw[i, H + j * q : H + (j + 1) * q]).reshape(H // 2, W // 2)).resize((pw, ph), Image.BILINEAR) for j in (0, 1)])
        out.paste(im.convert("RGB"), (pw * (k + 1), 0))  # PIL's YCbCr is full range: slightly flat, fine for a look
        ImageDraw.Draw(out).text((pw * (k + 1) + 4, 2), "frame %d" % i, fill=(255, 255, 255))
    ImageDraw.Draw(out).text((4, 2), "reference picture", fill=(255, 255, 255))
    path = os.path.join(O, "sheets", name + ".png")
    out.save(path)
    print("clip %s\nsheet %s (reference picture | frames %s)" % (clip, path, idx))


if __name__ == "__main__":
    parts = sys.argv[1:] or ["pairs", "main", "table", "request"]
    for name, fn in (("pairs", pairs), ("main", main_clips), ("table", table), ("request", request)):
        if name in parts:
            print("\n==== " + name)
            try:
                fn()
            except Exception as e:
                print("%s failed: %s: %s" % (name, type(e).__name__, str(e)[:400]))
            sys.stdout.flush()
