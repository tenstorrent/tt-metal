#!/usr/bin/env python3
"""post1194.py --out DIR --lx DIR [--hf DIR] --picture PNG --scratch DIR [--only lx] [--twins DIR]: the reads of task
1194's CPU pair (the authors' code, 1344x768, 39 frames) and of its 39-frame device twins.

Task 1185's post1185.py (written before any frame of the pair existed; RULE-SIZE-LENGTH.txt, the lines tasks 1185 and
1194 added), changed for this run before any frame of task 1194 exists:
  --only lx   LightX2V's CPU clip read alone against the start picture, the moment it exists (between1194.sh, inside
              the chain, before HyperFlow starts): lx-alone.txt, numbers-lx-alone.json, crops lx-alone.*.png.
  twins       <twins>/<lx|hf>/<name>.yuv + .json, drive_t1194.py's device clips on the ltx-rt tip from the CPU run's
              start noise (planar yuv420p as the device export wrote it). Read exactly as the CPU clips are: the same
              functions, a lossless x264 clip of the frames, frame 24. The CPU frames become yuv by ffmpeg's default
              conversion of the PNG frames, the twins' yuv is the device export's own: task 1160's device rows were
              read the same way.
  per clip    clips/<name>.with-difference.mp4: the clip with its frame-difference video (x8, method1124.py's) under
              it, one export by the served recipe; /home/smarton/chat-run/first.py (read only, -I) on the served
              export of each clip: its line is in look/first.txt (static-region change, frames 24 to the last).
  the rule    Sc, St (LightX2V at frame 24 as a share of the start picture's own, CPU and twin), Rc, Rt (LightX2V /
              HyperFlow at frame 24, CPU pair and twins), on the lossless row and again on the served row; the rule's
              outcome by the numbers. The crops condition is given here by the windows' numbers only (a window counts
              when LightX2V / HyperFlow >= 1.10 at frame 24): the crops themselves are read at the task's wake.
CPU only: started through fasth3-cpu with the reference venv's python (nothing is installed into it), -I, from a
scratch folder. --hf and --lx are ref1194.py's out folders (HyperFlow 8 forwards, LightX2V 4 forwards):
frames/0000.png ... are the lossless RGB frames, record.json the run's record.

The measures are task 1160's (post1160.py) and task 1124's (method1124.py), copied here:
  sharpness   variance of the 4-neighbour Laplacian of the gray frame, ffmpeg's gray read of the clip.
              "lossless" row: the frames as a lossless x264 yuv420p clip (crf 0), the same form and the same read
              as task 1160's device rows. This is the row the rule is read from.
              "served" row: the same frames through the served stream recipe (x264 veryfast crf 17, no sharpen).
              "png" row (CPU clips only): BT.601 luma straight from the PNG frames, no codec: a check row.
              Every value also as a share of the start picture's own: the picture through the same codec (one frame)
              and the same read, so a faithful copy reads 1.00.
  windows     the rule's three 192-pixel windows on 1344x768: sign text, leaves, centre.
  ratio       LightX2V / HyperFlow at frames 0, 8, 24, whole frame and each window.
  luma fits   method1124.py's form of dark.py's read: Y as stored (the lossless clip's Y plane, 5x5 means) = gain *
              the picture's BT.601 luma + offset on still pixels (|f24 - f8| < 3 and |last - f24| < 6), frames 0, 8, 24
              and the last (38); a faithful TV-range copy is 0.859 x + 16. A reported row, not part of the rule.
  dark.py     /home/smarton/chat-run/dark.py unchanged (read only, run with -I). It reads frame 120, which a 39-frame
              clip does not have, so it is given a scratch copy of the lossless clip with the last frame repeated up
              to 124 frames: its "frame 120" line is frame 38 again.
Pictures, all from the decoded served export (as task 1160's were), windows nearest neighbour:
  stills/<name>.f<NNN>.png               full frames 0, 8, 24; stills/start-picture.png
  crops/cpu.<window>.f<NNN>.png          start picture | CPU HyperFlow | CPU LightX2V, 4x
  crops/twin.<window>.f<NNN>.png         start picture | twin HyperFlow | twin LightX2V, 4x
  crops/all.<window>.f<NNN>.png          start picture and the four clips, 2x
  crops/lx-alone.<window>.f<NNN>.png     start picture | CPU LightX2V (| twin LightX2V if it exists), 4x
Kept beside them: clips/<name>.lossless.mkv, clips/<name>.mp4 (crf 17, the playable clip), clips/<name>.authors-export.mp4
(the authors' own export, with sound), frames/<name>/ (all lossless frames of the CPU clips), latents/<name>/ (start
noise, final latents), records/<name>/, numbers.json and rows.txt. Start noise: the two CPU records' noise sha256 must
be equal and each twin's record must say its noise is the CPU run's ("equal" or "replaced by the reference's"), or
the result is void.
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
TWIN = {"hf": "hf-ex4s-n39-f8-a-s44", "lx": "lx-ex4s-n39-f4-a-s44"}  # drive_t1194.py's clip names
TNAMES = {"hf": "twin-hyperflow-8fwd", "lx": "twin-lightx2v-4fwd"}
NOISE_OK = ("equal", "replaced by the reference's")
DEPARTURE = ("The one departure from the authors' code: its minimum-length guard is lifted for 39 frames (the device "
             "driver lifts the tree's guard the same way).")
DEVICE_ROWS = (
    "Device rows of task 1160 beside (ltx-rt, the same picture, prompt and seed 44, 1344x768; frame 24 of a 124-frame\n"
    "and of a 10 s clip, not of 39-frame clips), lossless row:\n"
    "  LightX2V 4 forwards, whole frame as a share of the start picture's own: 1.23 at frame 0 and 1.61 at frame 24 of\n"
    "  the 124-frame clip (lx124-ex4s-n124-f4-a-s44, blx04 device job 254), 1.69 at frame 24 of the 10 s clip;\n"
    "  its luma fit f0 0.873 x +12.7, f8 0.875 x +12.7, f24 0.876 x +12.6 (faithful 0.859 x + 16).\n"
    "  LightX2V / HyperFlow, whole frame: 124 frames f0 1.120, f24 1.364; 10 s f0 1.064, f24 1.441; tt-metal main 10 s\n"
    "  f0 1.039, f24 1.553.")

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--hf")
ap.add_argument("--lx", required=True)
ap.add_argument("--picture", required=True)
ap.add_argument("--scratch", required=True)
ap.add_argument("--only", choices=("lx",))
ap.add_argument("--twins", default="/home/smarton/fasth3/data/t1194/out")
a = ap.parse_args()
if not a.only and not a.hf:
    ap.error("--hf is needed unless --only lx")
out, scratch = Path(a.out), Path(a.scratch)
src = {"hf": Path(a.hf) if a.hf else None, "lx": Path(a.lx)}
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


def read_rgb(clip, w, h):
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", str(clip), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def with_difference(name, rgb):  # the clip with method1124.py's difference video (x8) under it, one served-recipe export
    d = np.abs(np.diff(rgb.astype(np.int16), axis=0)) * 8
    d = np.concatenate([np.zeros_like(d[:1]), d]).clip(0, 255).astype(np.uint8)
    both = np.concatenate([rgb, d], axis=1)
    target = out / "clips" / f"{name}.with-difference.mp4"
    subprocess.run([FFMPEG, "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                    f"{both.shape[2]}x{both.shape[1]}", "-framerate", "24", "-i", "-", *X264, str(target)],
                   input=both.tobytes(), check=True)
    return str(target)


def first_py(clip):  # /home/smarton/chat-run/first.py unchanged, read only
    r = subprocess.run([sys.executable, "-I", "/home/smarton/chat-run/first.py", str(clip)],
                       capture_output=True, text=True, cwd=str(scratch))
    return (r.stdout.strip() + (("\n[stderr] " + r.stderr[-600:]) if r.returncode else "")).splitlines()


def measure(name, lossless, served, pic, w, h, n):  # the same reads for a CPU clip and a device twin
    res = {}
    for kind, clip, codec in (("lossless", lossless, EXACT), ("served", served, X264)):
        res[kind] = sharpness(read(clip, w, h, "gray"), picture_gray(pic, codec), w)
    res["luma"] = luma_fits(read(lossless, w, h, "yuv420p"), pic)
    pad = scratch / f"{name}.pad124.mkv"
    ff("-i", lossless, "-vf", f"tpad=stop_mode=clone:stop={124 - n}", *EXACT, pad)
    r = subprocess.run([sys.executable, "-I", "/home/smarton/chat-run/dark.py", a.picture, str(pad)],
                       capture_output=True, text=True, cwd=str(scratch))
    text = (f"dark.py unchanged on {name}: the lossless clip with frame {n - 1} repeated up to 124 frames "
            f"(dark.py reads frame 120; this clip has {n}), so its frame 120 line is frame {n - 1}.\n"
            + r.stdout + (("\n[stderr] " + r.stderr[-600:]) if r.returncode else ""))
    (out / "look" / f"{name}.dark.txt").write_text(text)
    res["dark_py"] = text.splitlines()
    pad.unlink(missing_ok=True)
    res["first_py"] = first_py(served)
    return res


def twin_numbers(tag, pic):  # a device twin of drive_t1194.py, or None while its clip or record is missing
    name, d = TNAMES[tag], Path(a.twins) / tag
    yuv, recf = d / f"{TWIN[tag]}.yuv", d / f"{TWIN[tag]}.json"
    if not (yuv.exists() and recf.exists()):
        return None
    rec = json.loads(recf.read_text())
    w, h = pic.size
    n = yuv.stat().st_size // (w * h * 3 // 2)
    lossless, served = out / "clips" / f"{name}.lossless.mkv", out / "clips" / f"{name}.mp4"
    feed = ["-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-framerate", "24", "-i", yuv]
    ff(*feed, *EXACT, lossless)
    ff(*feed, *X264, served)
    (out / "records" / name).mkdir(exist_ok=True)
    shutil.copy2(recf, out / "records" / name / recf.name)
    res = {"name": name, "label": "device twin (ltx-rt), " + LABEL[tag], "size": f"{w}x{h}", "frames": n,
           "source": str(yuv), "whole_frames": yuv.stat().st_size == n * (w * h * 3 // 2),
           "facts": {k: rec.get(k) for k in (
               "name", "seed", "forwards", "frames", "size", "length_guard", "noise", "tree_noise_sha256",
               "noise_sha256", "switches", "requested_sol", "sol_schedule", "pattern_ran", "lowres_forwards",
               "step_cache_default", "applied", "warnings", "error", "weights", "adapter", "latent_sha256", "crc32")}}
    res.update(measure(name, lossless, served, pic, w, h, n))
    res["with_difference"] = with_difference(name, read_rgb(lossless, w, h))
    return res, read_rgb(served, w, h)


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
    res.update(measure(name, lossless, served, pic, w, h, len(files)))
    res["png"] = sharpness(rgb.astype(np.float32) @ BT601, np.asarray(pic, dtype=np.float32) @ BT601, w)
    res["with_difference"] = with_difference(name, rgb)
    return res, read_rgb(served, w, h), np.asarray(pic)


def ratios(hf, lx):  # LightX2V / HyperFlow of the plain values, each row kind both clips have
    p = {}
    for kind in ("lossless", "served", "png"):
        if kind in hf and kind in lx:
            h, l = hf[kind], lx[kind]
            p[kind] = {**{f"R{i}": round(l["lap"][f"f{i}"] / h["lap"][f"f{i}"], 3) for i in FRAMES},
                       **{f"windows_f{i}": {wn: round(l["windows"][wn][f"f{i}"] / h["windows"][wn][f"f{i}"], 3)
                                            for wn in WINDOWS} for i in FRAMES},
                       "R_all_frames": [round(y / x, 3) for x, y in zip(
                           h["share_of_picture_all_frames"], l["share_of_picture_all_frames"])]}
    return p


def alone_line(sc):  # the rule's LightX2V-alone line
    if sc >= LEVEL:
        return "the authors' code sharpens LightX2V beyond the start picture at frame 24"
    return ("LightX2V holds the start picture's sharpness on the authors' code" if sc > 0.90
            else "LightX2V is softer than the start picture on the authors' code")


def rule(sc, st, rc, rt, cpu_windows, void):  # the outcome by the numbers; the windows' numbers stand in for the crops
    if void:
        return "undecided: void, " + void
    if st is None or rt is None:
        return "undecided: the device twins are not both read"
    if st < LEVEL or rt < LEVEL:
        return f"undecided: the twins do not show it at 39 frames (St {st:.2f}, Rt {rt:.2f})"
    shows = sum(v >= LEVEL for v in cpu_windows.values()) >= 2
    if sc >= LEVEL and rc >= LEVEL:
        if rc / rt < 0.85:
            return f"undecided: Rc >= 1.10 with Rc / Rt < 0.85 (Rc {rc:.2f}, Rt {rt:.2f})"
        if not shows:
            return "undecided: the number and the crops disagree (the CPU pair's windows do not show the gap)"
        return "the adapters' own" + (" (the device shows less)" if rc / rt > 1.15 else "")
    if sc < LEVEL and rc < LEVEL:
        if rt < GAP:
            return f"undecided: 1.10 <= Rt < 1.25 with level CPU clips (Rt {rt:.2f})"
        if shows:
            return "undecided: the number and the crops disagree (the CPU pair's windows show a gap)"
        return "the device adds it"
    return f"undecided: Sc {sc:.2f} and Rc {rc:.2f} fall on different sides of 1.10"


def crops(clips, pic, w, prefix, scale):  # clips: (label, rgb frames of the decoded served export), in order
    for i in FRAMES:
        for wn in WINDOWS:
            row = [tile(window(pic, w, wn), f"start picture, {wn} {scale}x", scale)]
            row += [tile(window(rgb[i], w, wn), f"{label}, f{i}", scale) for label, rgb in clips]
            Image.fromarray(np.concatenate(row, axis=1)).save(
                out / "crops" / f"{prefix}.{wn.replace(' ', '-')}.f{i:03d}.png")


def stills(name, rgb):
    for i in FRAMES:
        Image.fromarray(rgb[i]).save(out / "stills" / f"{name}.f{i:03d}.png")


def clip_lines(c):  # one clip against the start picture
    t = [f"{c['label']} ({c['name']}, {c['frames']} frames), as a share of the start picture's own (1.00 = a faithful copy):",
         f"  {'':34}" + "".join(f"{'frame ' + str(i):>10}" for i in FRAMES)]
    for kind, what in (("lossless", "lossless row"), ("served", "served row (crf 17)"), ("png", "png row (no codec)")):
        if kind not in c:
            continue
        t.append(f"  {what + ', whole frame':34}" + "".join(f"{c[kind]['share_of_picture'][f'f{i}']:>10.2f}" for i in FRAMES))
        for wn in WINDOWS:
            t.append(f"  {what + ', ' + wn:34}" + "".join(f"{c[kind]['windows'][wn][f'share_f{i}']:>10.2f}" for i in FRAMES))
    t.append("  every frame (lossless row, whole frame): " + " ".join(f"{v:.2f}" for v in c["lossless"]["share_of_picture_all_frames"]))
    t.append(f"  luma fit against the start picture on still pixels ({c['luma']['still_pixels_share']:.0%} of the frame; "
             "faithful 0.859 x + 16): " + "; ".join(
                 f"{k} {v['gain']:.3f} x {v['offset']:+.1f} (shadows {v['shadows']}, highlights {v['highlights']})"
                 for k, v in c["luma"]["fits"].items()))
    m = c["luma"]["mean_luma"]
    t.append(f"  mean luma (Y as stored): f0 {m[0]:.1f}, then against f0: "
             + " ".join(f"{i}:{m[i] - m[0]:+.1f}" for i in (1, 2, 4, 8, 12, 24, len(m) - 1)))
    t.append("  first.py on the served export: " + " | ".join(c["first_py"]))
    t.append(f"  playable: {out / 'clips' / (c['name'] + '.mp4')}; with its frame-difference video under it: {c['with_difference']}")
    return t


def twin_facts(c):
    f = c["facts"]
    return [f"{c['label']}: record {c['source'][:-4]}.json; start noise: {(f.get('noise') or {}).get('result')}; "
            f"length guard: {f.get('length_guard')}; whole frames in the yuv: {c['whole_frames']}",
            f"  switches: {json.dumps(f.get('switches'))}; step cache default: {f.get('step_cache_default')}; "
            f"sol schedule: {f.get('sol_schedule')}; pattern ran: {f.get('pattern_ran')}; low-res forwards: {f.get('lowres_forwards')}; "
            f"applied: {json.dumps(f.get('applied'))}; warnings: {f.get('warnings')}; error: {f.get('error')}"]


def pair_table(title, hf, lx, p):
    t = [title]
    for kind, what in (("lossless", "lossless x264 yuv420p clip, ffmpeg gray read (task 1160's form; the rule's row)"),
                       ("served", "served recipe (x264 veryfast crf 17), ffmpeg gray read"),
                       ("png", "BT.601 luma straight from the PNG frames, no codec (check row)")):
        if kind not in p:
            continue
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
    t.append("LightX2V / HyperFlow, whole frame, every frame (lossless row): " + " ".join(f"{v:.2f}" for v in p["lossless"]["R_all_frames"]))
    return t


def alone():
    lx, rgb, pic = clip_numbers("lx")
    w = rgb.shape[2]
    Image.fromarray(pic).save(out / "stills" / "start-picture.png")
    stills(lx["name"], rgb)
    clips = [("CPU LightX2V 4 forwards", rgb)]
    tw = twin_numbers("lx", Image.fromarray(pic))
    if tw:
        clips.append(("device twin LightX2V 4 forwards", tw[1]))
        stills(tw[0]["name"], tw[1])
    crops(clips, pic, w, "lx-alone", 4)
    sc = lx["lossless"]["share_of_picture"]["f24"]
    t = [f"LightX2V (4 forwards) alone on the authors' code, CPU, fp32: {lx['size']}, {lx['frames']} frames, seed "
         f"{lx['facts']['seed']}, the hedgehog start picture (ex4). {DEPARTURE}",
         f"The clip: {src['lx'] / 'r3.mp4'} (served recipe, from the lossless frames in {src['lx'] / 'frames'}).", ""]
    t += clip_lines(lx)
    t += ["", f"Sc (lossless row, whole frame, frame 24) = {sc:.3f}: {alone_line(sc)}.",
          f"On the served row the same share is {lx['served']['share_of_picture']['f24']:.3f}: {alone_line(lx['served']['share_of_picture']['f24'])}.",
          "Alone this does not name the result: Sc < 1.10 rules out \"the adapters' own\"; Sc >= 1.10 leaves all three "
          "outcomes open until HyperFlow's CPU clip exists.", "", DEVICE_ROWS, ""]
    if tw:
        st = tw[0]["lossless"]["share_of_picture"]["f24"]
        t += [f"The 39-frame device twin of this clip exists: St (the same share, lossless row) = {st:.3f}."] + clip_lines(tw[0]) + twin_facts(tw[0])
    else:
        t += [f"The 39-frame device twin of this clip is not rendered yet ({Path(a.twins) / 'lx'})."]
    t += ["", f"Crops (start picture | CPU LightX2V{' | device twin' if tw else ''}, 4x): {out / 'crops'}/lx-alone.<window>.f<NNN>.png; "
          f"stills {out / 'stills'}/{lx['name']}.f<NNN>.png. They are for the read at the task's wake, by an AI, as stills; nobody watched motion."]
    (out / "numbers-lx-alone.json").write_text(json.dumps({"lx": lx, "twin_lx": tw[0] if tw else None, "Sc": sc}, indent=1) + "\n")
    text = "\n".join(t) + "\n"
    (out / "lx-alone.txt").write_text(text)
    print(text)


def main():
    got = {tag: clip_numbers(tag) for tag in ("hf", "lx")}
    hf, lx = got["hf"][0], got["lx"][0]
    pic = got["hf"][2]
    w = got["hf"][1].shape[2]
    Image.fromarray(pic).save(out / "stills" / "start-picture.png")
    pc = ratios(hf, lx)
    same = {k: hf["facts"].get(k) == lx["facts"].get(k) and hf["facts"].get(k) is not None
            for k in ("noise_sha256", "seed", "frames", "prompt_sha256", "image", "height", "width")}
    void = [] if all(same.values()) else ["the two CPU records differ in " + ", ".join(k for k, v in same.items() if not v)]
    tw = {tag: twin_numbers(tag, Image.fromarray(pic)) for tag in ("hf", "lx")}
    for tag, t in tw.items():
        if t and ((t[0]["facts"].get("noise") or {}).get("result") not in NOISE_OK or t[0]["frames"] != hf["frames"]
                  or t[0]["facts"].get("error")):
            void.append(f"the {tag} twin's start noise is not the CPU run's, its length differs or its record has an error")
    pt = ratios(tw["hf"][0], tw["lx"][0]) if tw["hf"] and tw["lx"] else None
    clips = [(f"CPU {LABEL[tag]}", got[tag][1]) for tag in ("hf", "lx")]
    for tag in ("hf", "lx"):
        stills(got[tag][0]["name"], got[tag][1])
    crops(clips, pic, w, "cpu", 4)
    ff("-i", out / "clips" / f"{NAMES['hf']}.mp4", "-i", out / "clips" / f"{NAMES['lx']}.mp4",
       "-filter_complex", "hstack=inputs=2", *X264, out / "clips" / "pair.hyperflow-left.lightx2v-right.mp4")
    if pt:
        twins = [(f"twin {LABEL[tag]}", tw[tag][1]) for tag in ("hf", "lx")]
        for tag in ("hf", "lx"):
            stills(tw[tag][0]["name"], tw[tag][1])
        crops(twins, pic, w, "twin", 4)
        crops(clips + twins, pic, w, "all", 2)
        ff("-i", out / "clips" / f"{TNAMES['hf']}.mp4", "-i", out / "clips" / f"{TNAMES['lx']}.mp4",
           "-filter_complex", "hstack=inputs=2", *X264, out / "clips" / "twins.hyperflow-left.lightx2v-right.mp4")
    outcome = {}
    for kind in ("lossless", "served"):
        v = {"Sc": lx[kind]["share_of_picture"]["f24"], "Rc": pc[kind]["R24"],
             "St": tw["lx"][0][kind]["share_of_picture"]["f24"] if tw["lx"] else None,
             "Rt": pt[kind]["R24"] if pt else None, "cpu_windows_f24": pc[kind]["windows_f24"]}
        v["by_the_numbers"] = rule(v["Sc"], v["St"], v["Rc"], v["Rt"], v["cpu_windows_f24"], "; ".join(void))
        outcome[kind] = v
    head = lambda s: s.split(":")[0].split(" (")[0]
    final = outcome["lossless"]["by_the_numbers"]
    if head(final) != head(outcome["served"]["by_the_numbers"]):
        final = ("undecided: the lossless frames and the served-recipe export give different outcomes (lossless: "
                 f"{outcome['lossless']['by_the_numbers']}; served: {outcome['served']['by_the_numbers']})")
    t = [f"Task 1194: the authors' code on CPU (fp32) and the 39-frame device twins on the ltx-rt tip: {hf['size']}, "
         f"{hf['frames']} frames, seed {hf['facts']['seed']}, the hedgehog start picture (ex4), base H3 with HyperFlow "
         f"(8 forwards) and with LightX2V (4 forwards). {DEPARTURE}",
         f"Start noise of the two CPU records equal: {same['noise_sha256']}; void: {'; '.join(void) or 'no'}", ""]
    t += pair_table("CPU pair, the authors' code", hf, lx, pc)
    if pt:
        t += [""] + pair_table("Device twins, ltx-rt tip, tree defaults, from the CPU run's start noise", tw["hf"][0], tw["lx"][0], pt)
    else:
        t += ["", "Device twins: not both rendered (" + ", ".join(f"{tag}: {'read' if tw[tag] else 'missing'}" for tag in tw)
              + f"; looked for in {a.twins})."]
    t += ["", "The rule (RULE-SIZE-LENGTH.txt, task 1194's lines), frame 24, whole frame:"]
    for kind in ("lossless", "served"):
        v = outcome[kind]
        f2 = lambda x: "none" if x is None else f"{x:.3f}"
        t.append(f"  {kind:8} row: Sc {f2(v['Sc'])}, St {f2(v['St'])}, Rc {f2(v['Rc'])}, Rt {f2(v['Rt'])}, Rc / Rt "
                 f"{f2(v['Rc'] / v['Rt'] if v['Rt'] else None)}; the CPU pair's windows LightX2V / HyperFlow: "
                 + ", ".join(f"{k} {x:.2f}" for k, x in v["cpu_windows_f24"].items()) + f" -> {v['by_the_numbers']}")
    t += [f"Outcome by the numbers: {final}",
          "  (the crops condition is taken from the windows' numbers here; the crops themselves are read at the task's "
          "wake, by an AI, as stills. Nobody watched motion.)",
          f"LightX2V alone: Sc {outcome['lossless']['Sc']:.3f}: {alone_line(outcome['lossless']['Sc'])}.", ""]
    for c in [hf, lx] + [tw[tag][0] for tag in ("hf", "lx") if tw[tag]]:
        t += clip_lines(c) + [""]
    for tag in ("hf", "lx"):
        if tw[tag]:
            t += twin_facts(tw[tag][0])
    t += ["", DEVICE_ROWS]
    (out / "look" / "first.txt").write_text("\n".join(
        l for c in [hf, lx] + [tw[tag][0] for tag in ("hf", "lx") if tw[tag]] for l in c["first_py"]) + "\n")
    (out / "numbers.json").write_text(json.dumps(
        {"hf": hf, "lx": lx, "pair": {**pc, "same": same}, "twin_hf": tw["hf"][0] if tw["hf"] else None,
         "twin_lx": tw["lx"][0] if tw["lx"] else None, "twins": pt, "void": void, "outcome": outcome,
         "outcome_by_the_numbers": final}, indent=1) + "\n")
    text = "\n".join(t) + "\n"
    (out / "rows.txt").write_text(text)
    print(text)


alone() if a.only else main()
