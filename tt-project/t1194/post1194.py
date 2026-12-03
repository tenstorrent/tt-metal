#!/usr/bin/env python3
"""post1185.py --out DIR --hf DIR --lx DIR --picture PNG --scratch DIR: the reads of task 1185's CPU pair.

Written before any frame of the pair exists (RULE-SIZE-LENGTH.txt, the lines task 1185 added). CPU only: started
through fasth3-cpu with the reference venv's python (nothing is installed into it), -I, from a scratch folder.
--hf and --lx are ref1185.py's out folders (HyperFlow 8 forwards, LightX2V 4 forwards): frames/0000.png ... are the
lossless RGB frames, record.json the run's record.

The measures are task 1160's (post1160.py) and task 1124's (method1124.py), copied here:
  sharpness   variance of the 4-neighbour Laplacian of the gray frame, ffmpeg's gray read of the clip.
              "lossless" row: the PNG frames as a lossless x264 yuv420p clip (crf 0), the same form and the same read
              as task 1160's device rows. This is the row the rule's R24 is read from.
              "served" row: the same frames through the served stream recipe (x264 veryfast crf 17, no sharpen).
              "png" row: BT.601 luma straight from the PNG frames, no codec and no range conversion: a check row.
              Every value also as a share of the start picture's own: the picture through the same codec (one frame)
              and the same read, so a faithful copy reads 1.00.
  windows     the rule's three 192-pixel windows on 1344x768: sign text, leaves, centre.
  ratio       LightX2V / HyperFlow at frames 0, 8, 24, whole frame and each window. R24 = the whole-frame ratio at
              frame 24 on the lossless row: >= 1.25 "the number says gap", < 1.10 "level", between "no verdict from
              the number".
  luma fits   method1124.py's form of dark.py's read: Y as stored (the lossless clip's Y plane, 5x5 means) = gain *
              the picture's BT.601 luma + offset on still pixels (|f24 - f8| < 3 and |last - f24| < 6), frames 0, 8, 24
              and the last (38); a faithful TV-range copy is 0.859 x + 16. A reported row, not part of the rule.
  dark.py     /home/smarton/chat-run/dark.py unchanged (read only, run with -I). It reads frame 120, which a 39-frame
              clip does not have, so it is given a scratch copy of the lossless clip with the last frame repeated up
              to 124 frames: its "frame 120" line is frame 38 again.
Pictures, from the lossless PNG frames (task 1160's crops came from the decoded served export):
  stills/cpu.f<NNN>.<hf|lx>.png          full frames 0, 8, 24
  crops/cpu.<window>.f<NNN>.png          start picture | HyperFlow | LightX2V, the 192-pixel window 4x nearest neighbour
Kept beside them: clips/<name>.lossless.mkv, clips/<name>.mp4 (crf 17, the playable clip), clips/<name>.authors-export.mp4
(the authors' own export, with sound), clips/pair.hyperflow-left.lightx2v-right.mp4, frames/<name>/ (all lossless
frames), latents/<name>/ (start noise, final latents), records/<name>/ (record.json, run.log, progress.jsonl),
numbers.json and rows.txt. The start noise check: the two records' noise sha256 must be equal or the pair is void.
"""
import argparse
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

FFMPEG, FFPROBE = "/usr/bin/ffmpeg", "/usr/bin/ffprobe"
X264 = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p"]  # the served stream recipe
EXACT = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "0", "-pix_fmt", "yuv420p"]  # task 1160's lossless form
WINDOWS = {"sign text": (1150, 300, 192), "leaves": (0, 270, 192), "centre": (576, 288, 192)}  # the rule's, on 1344x768
FRAMES = (0, 8, 24)
GAP, LEVEL = 1.25, 1.10
FAITHFUL = (219 / 255, 16.0)
BT601 = np.array([0.299, 0.587, 0.114], np.float32)
NAMES = {"hf": "cpu-hyperflow-8fwd", "lx": "cpu-lightx2v-4fwd"}
LABEL = {"hf": "HyperFlow 8 forwards", "lx": "LightX2V 4 forwards"}

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--hf", required=True)
ap.add_argument("--lx", required=True)
ap.add_argument("--picture", required=True)
ap.add_argument("--scratch", required=True)
a = ap.parse_args()
out, scratch = Path(a.out), Path(a.scratch)
src = {"hf": Path(a.hf), "lx": Path(a.lx)}
for sub in ("clips", "stills", "crops", "frames", "latents", "records", "look"):
    (out / sub).mkdir(parents=True, exist_ok=True)
scratch.mkdir(parents=True, exist_ok=True)


def ff(*args):
    subprocess.run([FFMPEG, "-y", "-v", "error", *map(str, args)], check=True)


def read(clip, w, h, fmt):  # method1124.py's
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", str(clip), "-f", "rawvideo", "-pix_fmt", fmt, "-"],
                         capture_output=True, check=True).stdout
    per = w * h if fmt == "gray" else w * h * 3 // 2
    return np.frombuffer(raw, np.uint8).reshape(-1, per)[:, : w * h].reshape(-1, h, w).astype(np.float32)


def lap(f):  # first.py's
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())


def blur(x):  # dark.py's 5x5 mean
    k = 5
    c = np.cumsum(np.cumsum(np.pad(x, ((k, 0), (k, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def cover(img, w, h):  # dark.py's
    s = max(w / img.width, h / img.height)
    nw, nh = max(w, math.ceil(img.width * s)), max(h, math.ceil(img.height * s))
    x, y = (nw - w) // 2, (nh - h) // 2
    return img.resize((nw, nh), Image.LANCZOS).crop((x, y, x + w, y + h))


def picture_gray(pic, codec):  # method1124.py's
    with tempfile.TemporaryDirectory(dir=scratch) as tmp:
        pic.save(f"{tmp}/p.png")
        ff("-i", f"{tmp}/p.png", "-frames:v", "1", *codec, f"{tmp}/p.mkv")
        return read(f"{tmp}/p.mkv", *pic.size, "gray")[0]


def window(x, w, name):  # post1160.py's
    x0, y0, side = WINDOWS[name]
    s = w / 1344
    c, r, q = int(x0 * s), int(y0 * s), int(side * s)
    return x[r : r + q, c : c + q]


def band(text, width, high=28):
    b = Image.new("RGB", (width, high), (0, 0, 0))
    ImageDraw.Draw(b).text((6, 8), text, fill=(255, 255, 255))
    return np.asarray(b)


def tile(x, text, scale=1):
    if scale != 1:
        x = np.asarray(Image.fromarray(x).resize((x.shape[1] * scale, x.shape[0] * scale), Image.NEAREST))
    return np.concatenate([band(text, x.shape[1]), x], axis=0)


def sharpness(gray, own_gray, w):
    whole, own = [lap(f) for f in gray], lap(own_gray)
    k = {"frames": len(gray), "picture_own": round(own, 1), "lap": {f"f{i}": round(whole[i], 1) for i in FRAMES},
         "share_of_picture": {f"f{i}": round(whole[i] / own, 3) for i in FRAMES},
         "share_of_picture_all_frames": [round(v / own, 3) for v in whole], "windows": {}}
    for wn in WINDOWS:
        wo = lap(window(own_gray, w, wn))
        k["windows"][wn] = {"picture_own": round(wo, 1),
                            **{f"f{i}": round(lap(window(gray[i], w, wn)), 1) for i in FRAMES},
                            **{f"share_f{i}": round(lap(window(gray[i], w, wn)) / wo, 3) for i in FRAMES}}
    return k


def luma_fits(y, pic):  # method1124.py's, the last frame in place of frame 120
    x = blur(np.asarray(pic, dtype=np.float32) @ BT601)
    last = min(120, len(y) - 1)
    b = {i: blur(y[i]) for i in (0, 8, 24, last)}
    still = (np.abs(b[24] - b[8]) < 3) & (np.abs(b[last] - b[24]) < 6)
    fits = {}
    for i in (0, 8, 24, last):
        gain, offset = np.polyfit(x[still], b[i][still], 1)
        off = b[i] - (FAITHFUL[0] * x + FAITHFUL[1])
        ends = {name: (round(float(off[m].mean()), 2) if m.sum() >= 100 else None)
                for name, m in (("shadows", still & (x < 64)), ("highlights", still & (x > 160)))}
        fits[f"f{i}"] = {"gain": round(float(gain), 3), "offset": round(float(offset), 1), **ends}
    return {"still_pixels_share": round(float(still.mean()), 3), "fits": fits,
            "mean_luma": [round(float(v), 2) for v in y.mean((1, 2))]}


def clip_numbers(tag):
    name, d = NAMES[tag], src[tag]
    rec = json.loads((d / "record.json").read_text())
    files = sorted((d / "frames").glob("[0-9][0-9][0-9][0-9].png"))
    rgb = np.stack([np.asarray(Image.open(f).convert("RGB")) for f in files])
    h, w = rgb.shape[1:3]
    lossless, served = out / "clips" / f"{name}.lossless.mkv", out / "clips" / f"{name}.mp4"
    feed = ["-framerate", "24", "-i", d / "frames" / "%04d.png"]
    ff(*feed, *EXACT, lossless)
    ff(*feed, *X264, served)
    (out / "frames" / name).mkdir(exist_ok=True)
    for f in files:
        shutil.copy2(f, out / "frames" / name / f.name)
    for sub, wanted in (("latents", ("noise-condition.pt", "noise-video.pt", "noise-audio.pt", "final-latents.pt",
                                     "final-audio-latents.pt")),
                        ("records", ("record.json", "run.log", "progress.jsonl"))):
        (out / sub / name).mkdir(exist_ok=True)
        for f in wanted:
            if (d / f).exists():
                shutil.copy2(d / f, out / sub / name / f)
    if (d / "authors-export.mp4").exists():
        shutil.copy2(d / "authors-export.mp4", out / "clips" / f"{name}.authors-export.mp4")
    pic = cover(Image.open(a.picture).convert("RGB"), w, h)
    res = {"name": name, "label": LABEL[tag], "size": f"{w}x{h}", "frames": len(files), "source": str(d),
           "facts": {k: rec.get(k) for k in (
               "which", "diffusers", "torch", "threads", "seed", "height", "width", "num_frames", "frames", "recipe",
               "workflow", "image", "min_duration_official", "min_duration_lifted", "memory_gb", "final_latents_sha256",
               "prompt_sha256", "noise_sha256", "noise_shapes", "video_sigmas", "audio_sigmas", "forwards", "weights",
               "minutes")}}
    for kind, clip, codec in (("lossless", lossless, EXACT), ("served", served, X264)):
        res[kind] = sharpness(read(clip, w, h, "gray"), picture_gray(pic, codec), w)
    res["png"] = sharpness(rgb.astype(np.float32) @ BT601, np.asarray(pic, dtype=np.float32) @ BT601, w)
    res["luma"] = luma_fits(read(lossless, w, h, "yuv420p"), pic)
    pad = scratch / f"{name}.pad124.mkv"
    ff("-i", lossless, "-vf", f"tpad=stop_mode=clone:stop={124 - len(files)}", *EXACT, pad)
    r = subprocess.run([sys.executable, "-I", "/home/smarton/chat-run/dark.py", a.picture, str(pad)],
                       capture_output=True, text=True, cwd=str(scratch))
    text = (f"dark.py unchanged on {name}: the lossless clip with frame {len(files) - 1} repeated up to 124 frames "
            f"(dark.py reads frame 120; this clip has {len(files)}), so its frame 120 line is frame {len(files) - 1}.\n"
            + r.stdout + (("\n[stderr] " + r.stderr[-600:]) if r.returncode else ""))
    (out / "look" / f"{name}.dark.txt").write_text(text)
    res["dark_py"] = text.splitlines()
    pad.unlink(missing_ok=True)
    return res, rgb, np.asarray(pic)


def verdict(r):
    return "the number says gap" if r >= GAP else ("level" if r < LEVEL else "no verdict from the number")


def pair_numbers(hf, lx):
    p = {"same": {k: hf["facts"].get(k) == lx["facts"].get(k) and hf["facts"].get(k) is not None
                  for k in ("noise_sha256", "seed", "frames", "prompt_sha256", "image", "height", "width")}}
    p["void"] = not all(p["same"].values())
    for kind in ("lossless", "served", "png"):
        h, l = hf[kind], lx[kind]
        p[kind] = {**{f"R{i}": round(l["lap"][f"f{i}"] / h["lap"][f"f{i}"], 3) for i in FRAMES},
                   **{f"windows_f{i}": {wn: round(l["windows"][wn][f"f{i}"] / h["windows"][wn][f"f{i}"], 3) for wn in WINDOWS}
                      for i in FRAMES},
                   "R_all_frames": [round(y / x, 3) for x, y in zip(
                       h["share_of_picture_all_frames"], l["share_of_picture_all_frames"])]}
    p["R24"] = p["lossless"]["R24"]
    p["number_verdict"] = verdict(p["R24"])
    return p


def pictures(frames, pic, w):
    for i in FRAMES:
        for tag in ("hf", "lx"):
            Image.fromarray(frames[tag][i]).save(out / "stills" / f"cpu.f{i:03d}.{tag}.png")
        for wn in WINDOWS:
            trio = [tile(window(pic, w, wn), f"start picture, {wn} 4x", 4)]
            trio += [tile(window(frames[tag][i], w, wn), f"CPU {LABEL[tag]}, frame {i}, {wn} 4x", 4) for tag in ("hf", "lx")]
            Image.fromarray(np.concatenate(trio, axis=1)).save(out / "crops" / f"cpu.{wn.replace(' ', '-')}.f{i:03d}.png")
    ff("-i", out / "clips" / f"{NAMES['hf']}.mp4", "-i", out / "clips" / f"{NAMES['lx']}.mp4",
       "-filter_complex", "hstack=inputs=2", *X264, out / "clips" / "pair.hyperflow-left.lightx2v-right.mp4")


def rows_text(hf, lx, p):
    t = [f"CPU pair of task 1185, the authors' code, fp32: {hf['size']}, {hf['frames']} frames, seed {hf['facts']['seed']}; "
         f"start noise equal: {p['same']['noise_sha256']}; pair void: {p['void']}"]
    for kind, what in (("lossless", "lossless x264 yuv420p clip, ffmpeg gray read (task 1160's form; the rule's row)"),
                       ("served", "served recipe (x264 veryfast crf 17), ffmpeg gray read"),
                       ("png", "BT.601 luma straight from the PNG frames, no codec (check row)")):
        t.append(f"\n{what}; the start picture's own {hf[kind]['picture_own']}")
        t.append(f"  {'':22}" + "".join(f"{'frame ' + str(i):>30}" for i in FRAMES))
        t.append(f"  {'':22}" + "".join(f"{'HyperFlow  LightX2V   ratio':>30}" for _ in FRAMES))
        for label, get in [("whole frame", lambda c, i: c[kind]["share_of_picture"][f"f{i}"])] + [
                (wn, (lambda wn: lambda c, i: c[kind]["windows"][wn][f"share_f{i}"])(wn)) for wn in WINDOWS]:
            cells = ""
            for i in FRAMES:
                r = p[kind][f"R{i}"] if label == "whole frame" else p[kind][f"windows_f{i}"][label]
                cells += f"{get(hf, i):>13.2f}{get(lx, i):>10.2f}{r:>7.2f}"
            t.append(f"  {label:22}" + cells)
        t.append("  (HyperFlow and LightX2V as a share of the start picture's own; ratio = LightX2V / HyperFlow of the plain values)")
    t.append(f"\nR24 (lossless row, whole frame, frame 24) = {p['R24']:.3f}: {p['number_verdict']}")
    t.append("LightX2V / HyperFlow, whole frame, every frame (lossless row): " + " ".join(f"{v:.2f}" for v in p["lossless"]["R_all_frames"]))
    for c in (hf, lx):
        t.append(f"\n{c['label']}: share of the start picture's own, every frame (lossless row): "
                 + " ".join(f"{v:.2f}" for v in c["lossless"]["share_of_picture_all_frames"]))
        t.append(f"  luma fit against the start picture on still pixels ({c['luma']['still_pixels_share']:.0%} of the frame; "
                 "faithful 0.859 x + 16): " + "; ".join(
                     f"{k} {v['gain']:.3f} x {v['offset']:+.1f} (shadows {v['shadows']}, highlights {v['highlights']})"
                     for k, v in c["luma"]["fits"].items()))
        m = c["luma"]["mean_luma"]
        t.append(f"  mean luma (Y as stored): f0 {m[0]:.1f}, then against f0: "
                 + " ".join(f"{i}:{m[i] - m[0]:+.1f}" for i in (1, 2, 4, 8, 12, 24, len(m) - 1)))
    return "\n".join(t) + "\n"


def main():
    got = {tag: clip_numbers(tag) for tag in ("hf", "lx")}
    hf, lx = got["hf"][0], got["lx"][0]
    p = pair_numbers(hf, lx)
    w = int(hf["size"].split("x")[0])
    pictures({tag: got[tag][1] for tag in got}, got["hf"][2], w)
    (out / "numbers.json").write_text(json.dumps({"hf": hf, "lx": lx, "pair": p}, indent=1) + "\n")
    text = rows_text(hf, lx, p)
    (out / "rows.txt").write_text(text)
    print(text)


main()
