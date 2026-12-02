#!/usr/bin/env python3
"""after1151.py LABEL: the mechanical reads of one label's device clips once its job has ended (CPU; numpy, PIL, ffmpeg).

Per clip kept under /home/smarton/fasth3/data/t1151/out/LABEL (drive_t1151.py's NAME.yuv, .json, .start.png):
  facts     copied from the job record (commit, job, switches, attention, speed defaults, device seconds), never typed
  fits      Y as stored of frames 0, 8, 24, 120 against the clip's own start picture (fit1151.py: M2 on 32 px block
            means, M1 on 5x5 means; faithful 0.859 x + 16); a lifted arm also against the picture before the lift (read
            from its source: the start file, or the last frame of the clip it was chained from); an end-frame
            arm's last frame against its end picture
  colour    frame 0's mean Y, Cb, Cr minus the faithful copy's
  drift     frames 8, 24, 120 against frame 0 on still pixels
  method    the standing model accuracy method's forms (method1151.py, a copy of task 1124's method1124.py)
  clips     clips/NAME.mp4 (served recipe, no sound), clips/NAME.stack.mp4 (colour above, difference video below)
  sheet     sheets/NAME.png: start picture | frame 0 | frame 8 | frame 120, whole frame and one unscaled crop, and
            frame 0's luma minus the faithful copy, x16 around grey
  stage f   stage_f.py on arm a (the device's RGB to YUV step)
Prints the text (after1151.sh keeps it as device-LABEL.txt) and writes device-LABEL.json beside it.
"""
import importlib.util
import json
import os
import subprocess
import sys

import numpy as np
from PIL import Image, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


F, M = load("fit1151"), load("method1151")
R = os.environ.get("T1151_R", "/home/smarton/fasth3/data/t1151")
O = os.environ.get("T1151_O", "/home/smarton/fasth3/private/darkening-proof")
ONLY = [t for t in os.environ.get("T1151_ONLY", "").split(",") if t]  # a trial: only these clips
W, H = 1344, 768
RECIPE = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-x264-params",
          "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv", "-threads", "4"]
FRAMES = (0, 8, 24, 120)
CROP = (448, 512, 448, 256)  # x, y, w, h: the darkest third with highlights in it
LABEL = sys.argv[1]
ROOT = os.path.join(R, "out", LABEL)
for d in ("clips", "sheets"):
    os.makedirs(os.path.join(O, d), exist_ok=True)


def rgb_of(frame):  # planar yuv420p uint8 (H*3/2, W) -> RGB uint8, BT.601 limited range, chroma repeated
    y = (frame[:H].astype(np.float32) - 16.0) * (255.0 / 219.0)
    q = H // 4
    u, v = ((np.repeat(np.repeat(frame[H + i * q : H + (i + 1) * q].reshape(H // 2, W // 2), 2, 0), 2, 1).astype(np.float32) - 128.0)
            * (255.0 / 224.0) for i in (0, 1))
    return np.clip(np.stack([y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u], -1).round(), 0, 255).astype(np.uint8)


def last_rgb(path):  # drive_t1151.py's last_frame_rgb: the picture a chained clip starts from, before any lift
    size = H * 3 // 2 * W
    m = np.memmap(path, np.uint8, "r")
    f, q = np.array(m[m.size - size :]).reshape(H * 3 // 2, W), H // 4
    y = (f[:H].astype(np.float32) - 16.0) * (255.0 / 219.0)
    u, v = ((np.asarray(Image.fromarray(f[H + i * q : H + (i + 1) * q].reshape(H // 2, W // 2)).resize((W, H), Image.BILINEAR), np.float32)
             - 128.0) * (255.0 / 224.0) for i in (0, 1))
    return np.clip(np.rint(np.stack([y + 1.402 * v, y - 0.344136 * u - 0.714136 * v, y + 1.772 * u], -1)), 0, 255).astype(np.uint8)


def before_lift(sp):  # the start picture before the driver's lift, from its source (never by undoing the lift)
    if sp.get("chained_from"):
        return last_rgb(os.path.join(ROOT, sp["chained_from"] + ".yuv")), "the last frame of " + sp["chained_from"]
    im = Image.open(sp["file"]).convert("RGB")
    return (np.asarray(im), sp["file"]) if im.size == (W, H) else (None, "%s is %dx%d" % (sp["file"], *im.size))


def lifted(rgb, lift):  # drive_t1151.py's start_picture
    add = lift
    if lift == "shadow":
        add = np.clip(np.rint(3.1 - 0.0115 * (rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32))), 0, None).astype(np.int16)[..., None]
    return np.clip(rgb.astype(np.int16) + add, 0, 255).astype(np.uint8)


def panel(rgb, text, size=None, crop=None):
    im = Image.fromarray(rgb)
    if crop:
        im = im.crop((crop[0], crop[1], crop[0] + crop[2], crop[1] + crop[3]))
    if size:
        im = im.resize(size, Image.LANCZOS)
    d = ImageDraw.Draw(im)
    d.rectangle((0, 0, 8 + 6 * len(text), 14), fill=(0, 0, 0))
    d.text((4, 2), text, fill=(255, 255, 255))
    return im


def sheet(name, start, raw, n, extra=()):
    idx = [i for i in FRAMES if i < n]
    pw, ph = 448, 256
    cols = [("start picture", start)] + [("frame %d" % i, rgb_of(raw[i])) for i in idx] + list(extra)
    faithful = 16.0 + 219.0 / 255.0 * F.luma601(start)
    d = np.clip(128.0 + 16.0 * (raw[0, :H].astype(np.float32) - faithful), 0, 255).astype(np.uint8)
    cols.append(("frame 0 luma - faithful copy, x16", np.stack([d] * 3, -1)))
    out = Image.new("RGB", (pw * len(cols), ph * 2), (0, 0, 0))
    for k, (text, rgb) in enumerate(cols):
        out.paste(panel(rgb, text, size=(pw, ph)), (pw * k, 0))
        out.paste(panel(rgb, text + ", crop x%d y%d unscaled" % CROP[:2], crop=CROP), (pw * k, ph))
    path = os.path.join(O, "sheets", name + ".png")
    out.save(path)
    return path


def export(name, raw):
    clip = os.path.join(O, "clips", name + ".mp4")
    if not os.path.exists(clip):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", "24", "-i", "-",
                        *RECIPE, clip + ".tmp.mp4"], input=np.ascontiguousarray(raw).tobytes(), check=True)
        os.replace(clip + ".tmp.mp4", clip)
    stack = os.path.join(O, "clips", name + ".stack.mp4")
    if not os.path.exists(stack):
        rgb = subprocess.run(["ffmpeg", "-v", "error", "-i", clip, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True, check=True).stdout
        diff = os.path.join(O, "clips", name + ".diff.tmp.mp4")
        M.difference_video(np.frombuffer(rgb, np.uint8).reshape(-1, H, W, 3), diff, codec=RECIPE)
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", clip, "-i", diff, "-filter_complex", "vstack", *RECIPE, stack + ".tmp.mp4"], check=True)
        os.replace(stack + ".tmp.mp4", stack)
        os.remove(diff)
    return clip, stack


def cut(v, n=160):
    s = v if isinstance(v, str) else json.dumps(v)
    return s if len(s) <= n else s[:n] + "..."


def facts(rec, setup):
    keys = ("job", "commit", "forwards", "seed", "seconds", "frames", "size", "pattern_ran", "sol_schedule", "sol_asked", "sol_key",
            "lowres_forwards", "lowres_latent", "ring_matmul_lofi", "sdpa_matmul_fidelity_built", "adapter", "num_inference_steps",
            "noise_sha256", "start_picture", "render_s", "to_denoise_s", "step_s", "sections_s", "attention_log", "warnings")
    out = ["  %s: %s" % (k, cut(rec[k], 400 if k in ("attention_log", "start_picture") else 160)) for k in keys if k in rec]
    for k in ("switches", "requested_sol", "sol_preset", "sol_default_on", "sol_default_on_text", "lowres_defaults", "dit_weight_mode",
              "trace_denoise", "hyperflow", "video_shift", "audio_shift", "transformer_file", "weights"):
        if k in setup:
            out.append("  load.%s: %s" % (k, cut(setup[k], 400)))
    return out


def main():
    names = sorted(f[:-5] for f in os.listdir(ROOT) if f.endswith(".json") and f.startswith(LABEL + "-")) if os.path.isdir(ROOT) else []
    names = [x for x in names if not ONLY or x in ONLY]
    print("== %s: %d clips kept under %s" % (LABEL, len(names), ROOT))
    if os.path.exists(os.path.join(ROOT, "stopped")):
        print("stopped: " + open(os.path.join(ROOT, "stopped")).read()[:400])
    setup = {}
    if os.path.exists(os.path.join(ROOT, "setup.jsonl")):
        for line in open(os.path.join(ROOT, "setup.jsonl")):
            r = json.loads(line)
            if r.get("kind") == "load":
                setup = r
    res = {}
    for name in names:
        rec = json.load(open(os.path.join(ROOT, name + ".json")))
        n = int(rec["raw"]["shape"][0])
        raw = np.memmap(os.path.join(ROOT, name + ".yuv"), dtype=np.uint8, mode="r").reshape(n, H * 3 // 2, W)
        start = np.asarray(Image.open(os.path.join(ROOT, name + ".start.png")).convert("RGB"))
        sp = rec.get("start_picture", {})
        lift = sp.get("lift", 0)
        print("\n== %s (arm %s, lift %s, %d frames)" % (name, rec.get("mode"), lift, n))
        print("facts from the job record:")
        print("\n".join(facts(rec, setup)))
        pic = F.luma601(start)
        out = {"lift": lift, "mode": rec.get("mode"), "job": rec.get("job"), "commit": rec.get("commit"), "frames": n,
               "chained_from": sp.get("chained_from"), "fits": {}, "fits_before_lift": {}, "drift": {}}
        idx = [i for i in FRAMES if i < n]
        ys = {i: raw[i, :H].astype(np.float64) for i in idx}
        print("fits against the clip's own start picture (Y as stored):")
        for i in idx:
            out["fits"][i] = F.fits(pic, ys[i])
            print(F.row("f%d" % i, out["fits"][i]))
        if lift:
            rgb0, src = before_lift(sp)
            if rgb0 is None:
                print("no fit before the lift: " + src)
            else:
                out["lift_reproduced_max_diff"] = int(np.abs(lifted(rgb0, lift).astype(np.int16) - start).max())
                print("fits against the picture before the lift of %s (%s; lifting it again differs from the handed picture by at most %d):"
                      % (lift, src, out["lift_reproduced_max_diff"]))
                before = F.luma601(rgb0)
                for i in idx:
                    out["fits_before_lift"][i] = F.fits(before, ys[i])
                    print(F.row("f%d" % i, out["fits_before_lift"][i]))
        extra = []
        if sp.get("end_file"):
            end = np.asarray(F.cover(Image.open(sp["end_file"]).convert("RGB"), W, H))
            out["end_fit"] = F.fits(F.luma601(end), raw[n - 1, :H].astype(np.float64))
            print("the last frame against the end picture %s (covered to %dx%d):" % (sp["end_file"], W, H))
            print(F.row("f%d" % (n - 1), out["end_fit"]))
            extra = [("frame %d (last)" % (n - 1), rgb_of(raw[n - 1])), ("end picture", end)]
        s = start.astype(np.float64)
        cb = 128.0 + (-37.797 * s[..., 0] - 74.203 * s[..., 1] + 112.0 * s[..., 2]) / 255.0
        cr = 128.0 + (112.0 * s[..., 0] - 93.786 * s[..., 1] - 18.214 * s[..., 2]) / 255.0
        q = H // 4
        out["f0_minus_faithful_ycbcr"] = [round(float(ys[0].mean() - (16.0 + 219.0 / 255.0 * pic).mean()), 2),
                                           round(float(raw[0, H : H + q].mean() - cb.mean()), 2), round(float(raw[0, H + q :].mean() - cr.mean()), 2)]
        print("colour: frame 0's mean Y, Cb, Cr minus the faithful copy's: %+.2f %+.2f %+.2f" % tuple(out["f0_minus_faithful_ycbcr"]))
        if len(idx) == 4:
            b = {i: F.blur(ys[i]) for i in idx}
            still = (np.abs(b[24] - b[8]) < 3) & (np.abs(b[120] - b[24]) < 6)
            print("drift against frame 0 on still pixels (%.0f%% of the frame):" % (100 * still.mean()))
            for i in idx[1:]:
                a, c = np.polyfit(b[0][still], b[i][still], 1)
                out["drift"][i] = {"a": round(float(a), 4), "b": round(float(c), 2), "d30": round(float(a * 30 + c - 30), 2),
                                   "d220": round(float(a * 220 + c - 220), 2), "mean": round(float((b[i][still] - b[0][still]).mean()), 2)}
                print("f%-4d %.3f x %+.1f (%+.1f at 30, %+.1f at 220) | mean %+.2f" % (i, a, c, out["drift"][i]["d30"], out["drift"][i]["d220"], out["drift"][i]["mean"]))
        res[name] = out
        json.dump(res, open(os.path.join(O, "device-%s.json" % LABEL), "w"), indent=1)
        try:
            clip, stack = export(name, raw)
            m = M.method(clip, picture=os.path.join(ROOT, name + ".start.png"), codec=RECIPE, still_camera=True)
            out["method"] = m
            print("model accuracy method (%s; difference video below the colour video: %s):" % (clip, stack))
            print("\n".join("  " + x for x in M.lines(m)))
            print("sheet: " + sheet(name, start, raw, n, extra))
        except Exception as e:  # a failed export never loses the fits above
            print("export, method or sheet failed: %s: %s" % (type(e).__name__, str(e)[:300]))
        res[name] = out
        json.dump(res, open(os.path.join(O, "device-%s.json" % LABEL), "w"), indent=1)
        sys.stdout.flush()
    for name in names:
        if "-a-s" in name:
            print("\n== stage f on %s" % name)
            sys.stdout.flush()
            r = subprocess.run([sys.executable, "-I", "-B", os.path.join(HERE, "stage_f.py"), ROOT, name], capture_output=True, text=True)
            print(r.stdout + r.stderr[-800:])
    return 0


if __name__ == "__main__":
    sys.exit(main())
