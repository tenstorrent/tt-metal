#!/usr/bin/env python3
"""t1188: the ComfyUI CPU reference (R) of Sulphur 3 at 50 steps beside its device twin (T, every change of ours off).

Usage, with the tree's python, -I, from another folder, through fasth3-cpu:
  post1188.py [--root /home/smarton/fasth3/data/t1188] [--out /home/smarton/fasth3/private/sulphur3/cpu-full]
  post1188.py --test DIR     a made-up R and T under DIR: checks this script only, says nothing about the model

Task 1166's post script (t1166/post1166.py), copied and set to this task's rule (RULE.txt in the results folder, written
before anything ran): it exports each clip from its lossless frames (x264 veryfast crf 17, no sharpen), takes M3 and M5
on those exports, M1 on the final latents, M2 on the lossless frames' Y plane, cuts the 4x crops, makes the difference
videos and writes TABLE.txt, numbers.json and sheet/index.html. A clip that is not there yet is left out and named.
The forms are task 1140's method1140.py (sharpness, 5x5 mean, difference video) and /home/smarton/chat-run/dark.py (luma fit).
ComfyUI's outputs are data: .npy is read with allow_pickle off, PNG and wav go through ffmpeg, PIL and the wave module only.
"""
import argparse
import hashlib
import html
import importlib.util
import json
import math
import os
import subprocess
import sys
import wave
import zlib
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "t1140"))
import method1140 as M  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--root", default="/home/smarton/fasth3/data/t1188")
ap.add_argument("--out", default="/home/smarton/fasth3/private/sulphur3/cpu-full")
ap.add_argument("--test")
A = ap.parse_args()
TEST = Path(A.test) if A.test else None
D = TEST / "data" if TEST else Path(A.root)
OUT = TEST / "results" if TEST else Path(A.out)
REF = D / "ref/ex4-s44-f22"
TREE = Path("/home/smarton/fasth3/data/t1188/tree-b6a77fd244e6")
PICTURE = Path("/home/smarton/fasth3/data/t1188/frames/ex4-first-448x256.png")
RULE = Path("/home/smarton/fasth3/private/sulphur3/cpu-full/RULE.txt")
TOKEN = "ex4r-r-f49-t-s44"
LABEL = "s3.d"
W, H, FPS = 448, 256, 24
FRAMES = (0, 8, 21)
WINDOWS = {"W1": ("store sign text", (84, 16, 160, 72)), "W2": ("hedgehog face and spines", (56, 104, 104, 104)),
           "W3": ("rabbit and price sign", (296, 36, 152, 120))}
FF, FP = "/usr/bin/ffmpeg", "/usr/bin/ffprobe"
X264 = "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv"
EXPORT = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-x264-params", X264]
TO_YUV = "scale=out_color_matrix=bt601:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p"  # RGB frames -> BT.601 TV range, as our tree stores
PST = ZoneInfo("America/Los_Angeles")
CLIPS = {"R": ("ComfyUI on CPU, Sulphur 3 at 50 steps", None), "T": ("device twin, Sulphur 3 at 50 steps, our changes off", LABEL)}
# The same tables as drive_t1188.py: what run1188.sh sets for the load, what the driver sets at the request (their off
# values), and what the first block then holds.
LOAD_ENV = {"MINIMAX_H3_AGMM_MODE": "accurate", "MINIMAX_H3_QKV_MM_FIDELITY": "hifi4", "MINIMAX_H3_FF_UP_MM_FIDELITY": "hifi4",
            "MINIMAX_H3_SDPA_MM_FIDELITY": "hifi4", "MINIMAX_H3_STEP_CACHE": "0", "MINIMAX_H3_ADALN_PRECOMPUTE": "0",
            "H3_VAE_DECODER_MM_FIDELITY": "HiFi4"}
REQUEST_ENV = {"H3_SOL_ATTN": "0", "MINIMAX_H3_LOWRES_STEPS": "0"}
FOUR = {"agmm_pins": "False", "ff1_fidelity": "MathFidelity.HiFi4", "qkv_fidelity": "MathFidelity.HiFi4", "sdpa_fidelity": "MathFidelity.HiFi4"}
S3_FILE = "/home/smarton/models/sulphur-3/s3.safetensors"
PAPER = "task 1177's SIZING.md: about 4 h, about 136 GB, 273-299 s a forward, plus about 10 min for load, text and decode"


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL, **kw)


def crc_file(path):
    crc = 0
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            crc = zlib.crc32(chunk, crc)
    return f"{crc:08x}"


def sha16(path):
    return hashlib.sha256(np.load(path, allow_pickle=False).astype("<f4").tobytes()).hexdigest()[:16]


def when(path):
    return datetime.fromtimestamp(path.stat().st_mtime, PST).strftime("%Y-%m-%d %H:%M PST")


def probe(tmp, n):
    p = run([FP, "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames",
             "-of", "csv=p=0", str(tmp)], capture_output=True, text=True)
    assert p.stdout.strip().startswith(f"{W},{H},{FPS}/1,{n}"), p.stdout


def export_r():
    """ComfyUI's decoded frames (PNG, RGB) and its wav -> the same export line as ours; and the lossless Y planes."""
    if not (REF / "done.json").exists():
        return None, None
    n = len(list((REF / "frames").glob("*.png")))
    clip, tmp = OUT / "clips" / f"R-comfyui-s3-{TOKEN}.mp4", OUT / "clips" / ".R.tmp.mp4"
    cmd = [FF, "-v", "error", "-y", "-framerate", str(FPS), "-i", str(REF / "frames/%04d.png")]
    if (REF / "audio.wav").exists():
        cmd += ["-i", str(REF / "audio.wav"), "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k", "-ac", "2"]
    run([*cmd, "-vf", TO_YUV, *EXPORT, "-threads", "4", str(tmp)])
    probe(tmp, n)
    os.replace(tmp, clip)
    raw = run([FF, "-v", "error", "-framerate", str(FPS), "-i", str(REF / "frames/%04d.png"), "-vf", TO_YUV, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"],
              capture_output=True).stdout
    return clip, np.frombuffer(raw, np.uint8).reshape(n, H * 3 // 2, W)[:, :H].astype(np.float32)


def export_ours(label):
    """Our lossless frames (yuv420p as the pipeline returns them) and audio -> the export line; the crc32 is the job's."""
    src, name = D / "out" / label, f"{label}-{TOKEN}"
    if not (src / f"{name}.json").exists():
        return None, None, None
    rec = json.loads((src / f"{name}.json").read_text())
    raw, npy = src / f"{name}.yuv", src / f"{name}.aud.npy"
    n = int(rec["raw"]["shape"][0])
    assert rec["raw"]["shape"] == [n, H * 3 // 2, W] and rec["raw"]["dtype"] == "uint8", rec["raw"]
    assert raw.stat().st_size == n * H * 3 // 2 * W, raw.stat().st_size
    assert crc_file(raw) == rec["crc32"], "the lossless frames do not match the job's crc32"
    x = np.load(npy, allow_pickle=False).astype(np.float32)
    x = x.T if x.ndim == 2 and x.shape[0] <= 8 else x.reshape(len(x), -1)
    pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2")
    wav = OUT / "clips" / f".{name}.wav"
    with wave.open(str(wav), "wb") as f:
        f.setnchannels(pcm.shape[1])
        f.setsampwidth(2)
        f.setframerate(int(rec["sampling_rate"]))
        f.writeframes(pcm.tobytes())
    clip, tmp = OUT / "clips" / f"T-device-{name}.mp4", OUT / "clips" / ".T.tmp.mp4"
    run([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", str(FPS), "-i", str(raw), "-i", str(wav),
         "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k", "-ac", "2", *EXPORT, "-threads", "4", str(tmp)])
    probe(tmp, n)
    os.replace(tmp, clip)
    os.remove(wav)
    return clip, rec, np.fromfile(raw, np.uint8).reshape(n, H * 3 // 2, W)[:, :H].astype(np.float32)


def rgb(clip):
    raw = run([FF, "-v", "error", "-i", str(clip), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], capture_output=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def picture_clip():
    """The start picture through the same conversion and codec as a clip's frame, so a faithful copy reads 1.00."""
    p = OUT / "clips" / "start-picture-one-frame.mkv"
    run([FF, "-v", "error", "-y", "-i", str(PICTURE), "-frames:v", "1", "-vf", TO_YUV, *EXPORT, str(p)])
    return p


def box(a, win):
    x, y, w, h = win
    return a[..., y : y + h, x : x + w]


def measure(clip, pic_gray, pic_rgb):
    g, y = M.read(clip, W, H, "gray"), M.read(clip, W, H, "yuv420p")
    out = {"frames": len(g), "sharpness": {}, "luma": {}}
    for f in FRAMES:
        out["sharpness"][f"f{f}"] = {"whole": M.lap(g[f]) / M.lap(pic_gray),
                                     **{k: M.lap(box(g[f], win)) / M.lap(box(pic_gray, win)) for k, (_, win) in WINDOWS.items()}}
    b = {f: M.blur(y[f]) for f in FRAMES}
    still = np.abs(b[21] - b[8]) < 3  # dark.py's still pixels, at this clip's frames
    x = M.blur(pic_rgb.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32))
    gain, offset = np.polyfit(x.ravel(), b[0].ravel(), 1)
    out["luma"]["f0 against the picture (faithful 0.859 x + 16)"] = [float(gain), float(offset)]
    for f in FRAMES[1:]:
        gain, offset = np.polyfit(b[0][still], b[f][still], 1) if still.sum() >= 100 else (float("nan"), float("nan"))
        out["luma"][f"f{f} against f0 on still pixels"] = [float(gain), float(offset)]
    out["still_share"] = float(still.mean())
    out["mean_luma"] = {f"f{f}": float(y[f].mean()) for f in FRAMES}
    # reported, never deciding: flicker of the still store sign, mean |Y[f+1] - Y[f]| inside W1 over the clip
    out["flicker_w1"] = float(np.abs(np.diff(box(y, WINDOWS["W1"][1]), axis=0)).mean())
    return out, y


def crops(frames, pic_rgb):
    """4x, nearest neighbour: the start picture, then each clip, side by side, one image per window and frame."""
    (OUT / "crops").mkdir(parents=True, exist_ok=True)
    made = []
    for f in FRAMES:
        for k, (what, win) in [*WINDOWS.items(), ("frame", ("whole frame", (0, 0, W, H)))]:
            z = 2 if k == "frame" else 4
            panels = [("start picture", pic_rgb), *[(f"{c}: {CLIPS[c][0]}, frame {f}", a[f]) for c, a in frames.items()]]
            pw, ph = win[2] * z, win[3] * z
            sheet = Image.new("RGB", ((pw + 8) * len(panels), ph + 18), (17, 17, 17))
            draw = ImageDraw.Draw(sheet)
            for i, (cap, a) in enumerate(panels):
                x, y, w, h = win
                im = Image.fromarray(np.ascontiguousarray(a[y : y + h, x : x + w])).resize((pw, ph), Image.NEAREST)
                sheet.paste(im, (i * (pw + 8), 18))
                draw.text((i * (pw + 8) + 2, 3), cap[: pw // 6], fill=(221, 221, 221))
            dst = OUT / "crops" / f"{k}-f{f}.png"
            sheet.save(dst)
            made.append(dst)
    return made


def packing(tag):
    spec = importlib.util.spec_from_file_location(tag, TREE / "models/tt_dit/pipelines/minimax_h3/packing.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[tag] = mod
    spec.loader.exec_module(mod)
    return mod


def pair(o, r):
    import torch

    a, b = o.flatten(), r.flatten()
    mse = float(((a - b) ** 2).mean())
    peak = float(b.max() - b.min())
    return {"pcc": float(torch.corrcoef(torch.stack([a, b]))[0, 1]), "rel_err": float((a - b).norm() / b.norm()),
            "scale": float((a * b).sum() / (b * b).sum()), "psnr_db_peak_is_reference_range": 10 * math.log10(peak * peak / mse) if mse else float("inf"),
            "rows": list(o.shape)}


def latents(rec, label):
    """M1: the twin's final video rows against the reference's final latent (and its last clean estimate), all 7 latent
    frames and, apart, the 6 after the start frame; the start frame's encoded rows against the reference's."""
    import torch

    pk = packing("packing1188")
    out, lat = {}, D / "out" / label / f"{label}-{TOKEN}.lat.npy"
    if not lat.exists():
        return {"missing": str(lat)}
    ours = torch.from_numpy(np.load(lat, allow_pickle=False)).double()
    cond = int((rec.get("decode_geometry") or [0, 0, 0, 0])[3])
    for f in ("latent-video.npy", "x0-48-video.npy", "keyframe0-latent.npy"):
        if not (REF / f).exists():
            out[f] = "the reference did not write it"
            continue
        full = torch.from_numpy(np.load(REF / f, allow_pickle=False)).double()
        r = pk.patchify_video_latents(full, (1, 2, 2))
        if f.startswith("keyframe"):
            kf = lat.with_name(lat.name.replace(".lat.npy", ".kf.npy"))
            if not kf.exists():
                continue
            o = torch.from_numpy(np.load(kf, allow_pickle=False)).double()
            o = o[: r.shape[0]] if o.shape[0] > r.shape[0] else o
        else:
            o = ours[cond:] if ours.shape[0] == r.shape[0] + cond else ours
        if o.shape != r.shape:
            out[f] = f"shapes differ: ours {tuple(o.shape)} (condition rows {cond}), reference {tuple(r.shape)}"
            continue
        out[f] = pair(o, r)
        if not f.startswith("keyframe"):
            first = r.shape[0] // full.shape[2]  # rows of one latent frame; the rows go frame by frame
            assert torch.equal(r[:first], pk.patchify_video_latents(full[:, :, :1], (1, 2, 2))), "rows are not frame by frame"
            out[f]["after_start_frame"] = pair(o[first:], r[first:])
            out[f]["latent_frames"] = int(full.shape[2])
    return out


def frames_pair(a, b):
    """M2: PCC and PSNR on Y planes, a against b: frames 0, 8, 21, all frames, and the lowest single frame's PSNR."""
    n = min(len(a), len(b))
    out = {}
    for key, sel in [*[(f"f{f}", slice(f, f + 1)) for f in FRAMES], (f"all {n} frames", slice(0, n))]:
        x, y = a[:n][sel].ravel().astype(np.float64), b[:n][sel].ravel().astype(np.float64)
        mse = float(((x - y) ** 2).mean())
        out[key] = {"pcc": float(np.corrcoef(x, y)[0, 1]), "psnr_db": 10 * math.log10(255.0 ** 2 / mse) if mse else float("inf")}
    each = []
    for f in range(n):
        mse = float(((a[f].astype(np.float64) - b[f].astype(np.float64)) ** 2).mean())
        each.append(10 * math.log10(255.0 ** 2 / mse) if mse else float("inf"))
    low = int(np.argmin(each))
    out["lowest frame"] = {"frame": low, "psnr_db": each[low]}
    out["all"] = out[f"all {n} frames"]
    return out


def audio_pair(rec, label):
    """Reported, never deciding: cosine of the decoded waveforms. The driver keeps no final audio latent of the twin."""
    r, t = REF / "audio.npy", D / "out" / label / f"{label}-{TOKEN}.aud.npy"
    if not (r.exists() and t.exists() and (REF / "audio.wav").exists()):
        return {"waveform": "not taken: a waveform file is missing"}
    with wave.open(str(REF / "audio.wav"), "rb") as f:
        rate_r = f.getframerate()
    a, b = np.load(r, allow_pickle=False).astype(np.float64), np.load(t, allow_pickle=False).astype(np.float64)
    a, b = a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1])
    out = {"reference": [list(a.shape), rate_r], "twin": [list(b.shape), int(rec["sampling_rate"])]}
    if rate_r != int(rec["sampling_rate"]) or a.shape[0] != b.shape[0]:
        out["waveform"] = "not comparable: sampling rates or channel counts differ"
        return out
    n = min(a.shape[1], b.shape[1])
    if abs(a.shape[1] - b.shape[1]) > 0.02 * n:
        out["waveform"] = "not comparable: lengths differ by more than 2%"
        return out
    a, b = a[:, :n].ravel(), b[:, :n].ravel()
    out["waveform"] = {"cosine": float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) or 1.0)), "samples": n,
                       "rms": [float(np.sqrt((a * a).mean())), float(np.sqrt((b * b).mean()))]}
    return out


def job_of(key):
    """The chain's state file names the broker jobs; a job's log has the job script's file, layout and switch lines."""
    state = HERE / f"{key}.state"
    ids = [x.split()[-1] for x in state.read_text().splitlines() if " job " in x.replace("\t", " ")] if state.exists() else []
    lines = []
    for i in ids:
        # the broker reuses job ids (older logs end in the same _<id>.log): the newest log is this task's job; its
        # lines carry a "[HH:MM:SS] [stdout] " prefix
        for log in sorted(Path("/var/log/tt-device-broker").glob(f"*_{i}.log"))[-1:]:
            for x in log.read_text(errors="replace").splitlines():
                x = x.split("[stdout] ", 1)[-1].strip()
                if x.startswith(("load_switches=", "request_switches=", "file=", "layout=", "SHA=", "LABEL=")):
                    lines.append(f"job {i}: {x}")
    return ids, lines


def validity(rec, label, key):
    """The rule's 'twin validity': each line is (passes, what). All must pass for T to count as a twin."""
    noise, sig = rec.get("noise") or {}, rec.get("sigmas_ref") or {}
    ref_v, ref_a = sha16(REF / "noise-video.npy"), sha16(REF / "noise-audio.npy")
    ids, lines = job_of(key)
    # only the log of the job that made the kept clip proves its load
    lines = [x for x in lines if x.startswith(f"job {rec.get('job')}:")]
    setup = D / "out" / label / "setup.jsonl"
    loads = [json.loads(x) for x in setup.read_text().splitlines() if '"kind": "load"' in x] if setup.exists() else []
    loads = [x for x in loads if str(x.get("job")) == str(rec.get("job"))]
    applied, pattern = rec.get("applied") or {}, str(rec.get("pattern_ran"))
    switch_line = [x.split("load_switches=", 1)[1] for x in lines if "load_switches=" in x]
    in_log = sorted(switch_line[0].strip().strip("'").split()) if switch_line else None
    want = sorted(f"{k}={v}" for k, v in LOAD_ENV.items())
    four_env = [f"{k}={LOAD_ENV[k]}" for k in ("MINIMAX_H3_AGMM_MODE", "MINIMAX_H3_QKV_MM_FIDELITY", "MINIMAX_H3_FF_UP_MM_FIDELITY", "MINIMAX_H3_SDPA_MM_FIDELITY")]
    checks = [
        (noise.get("result") == "replaced" and noise.get("ref_video_file") == ref_v and noise.get("ref_audio_file") == ref_a,
         f"R's start noise taken (sha256 video {ref_v}, audio {ref_a}): {noise.get('result')}, video {noise.get('ref_video_file')}, audio {noise.get('ref_audio_file')}"),
        (sig.get("max_abs_diff") is not None and sig["max_abs_diff"] <= 1e-6, f"sigma list equal to R's: largest difference {sig.get('max_abs_diff')} over {sig.get('ours')} values"),
        (rec.get("forwards") == 49 and len(rec.get("step_s") or []) == 49, f"49 forwards ran: asked {rec.get('forwards')}, timed {len(rec.get('step_s') or [])}"),
        (any(x.endswith(f"file={S3_FILE}") for x in lines) and any(x.endswith("layout=comfy_pruned") for x in lines),
         f"s3.safetensors in the comfy_pruned layout, from the job log: {[x for x in lines if 'file=' in x or 'layout=' in x] or 'no job log line found'}"),
        (rec.get("switches_set_at_request") == {**LOAD_ENV, **REQUEST_ENV} and rec.get("env_set_by_driver") == REQUEST_ENV,
         f"no request switch on: the only switches in the environment at the request are the load's off values and the driver's {REQUEST_ENV} (their off values): {rec.get('switches_set_at_request')}"),
        (pattern == "d" * 49 and str(rec.get("sol_schedule")) == "None" and not rec.get("lowres_forwards") and not rec.get("refine_forwards") and not any(rec.get("step_cache") or []),
         f"Sol out, no low-resolution steps, no step cache: pattern {pattern[:6]}... x{len(pattern)}, schedule {rec.get('sol_schedule')}, "
         f"low-res forwards {rec.get('lowres_forwards')}, refine forwards {rec.get('refine_forwards')}, step cache served {sum(bool(x) for x in rec.get('step_cache') or [])} times"),
        (in_log is not None and in_log == want and all(x in in_log for x in four_env),
         f"the four matmul switches off, from the job log's load_switches line: {switch_line or 'no job log line found'}"),
        (bool(rec.get("four_off")) and all(applied.get(k) == v for k, v in FOUR.items()) and bool(loads) and all(x.get("four_off") for x in loads),
         f"the four matmul switches off, the driver's read of the loaded first block: { {k: applied.get(k) for k in FOUR} }, load record of job {rec.get('job')}: {[x.get('four_off') for x in loads]}"),
        (not rec.get("warnings"), f"the driver's own warnings: {rec.get('warnings') or 'none'}"),
    ]
    return {"jobs": ids, "job_log": lines, "applied": rec.get("applied"), "checks": [[bool(ok), what] for ok, what in checks],
            "valid": all(ok for ok, _ in checks)}


def fmt(v):
    return "   -  " if v is None else f"{v:6.2f}"


def table(n):
    keys = [k for k in CLIPS if k in n["clips"]]
    out = ["Task 1188: Sulphur 3 (s3.safetensors) at 50 steps (49 forwards) on a start frame: ComfyUI on CPU (R) beside the device twin (T)",
           f"start frame ex4 (hedgehog), seed 44, {W}x{H}, 22 frames, the reference's start noise and step list, Euler, shifts 12/3, one model call a step",
           f"rule: {RULE} (written before anything ran); tree of the twin: ltx-rt {n['commit']}; the card's settings beside what we run: {HERE / 'SOURCES-card.md'}", ""]
    for c in keys:
        out.append(f"{c}: {n['rows'][c]}")
    if "T" in n.get("validity", {}):
        v = n["validity"]["T"]
        out += ["", f"T validity (the rule's list): {'all pass' if v['valid'] else 'FAILS'} (jobs {v['jobs']})"] + [f"  {'ok  ' if ok else 'FAIL'} {what}" for ok, what in v["checks"]]
        out.append("  how 'no request switch set' is met: the driver sets H3_SOL_ATTN=0 and MINIMAX_H3_LOWRES_STEPS=0 at the request, their off values; nothing else is set there")
    if keys:
        out += ["", "M3 sharpness as a share of the start picture's own (variance of the Laplacian; 1.00 = as sharp as the picture), on the exports",
                f"{'':24}" + "".join(f"{k + ' ' + CLIPS[k][0][:26]:>32}" for k in keys)]
        for region in ("whole", *WINDOWS):
            for f in FRAMES:
                name = "whole frame" if region == "whole" else f"{region} {WINDOWS[region][0]}"[:20]
                out.append(f"{name:<20} f{f:<3}" + "".join(f"{fmt(n['clips'][k]['sharpness'][f'f{f}'][region]):>32}" for k in keys))
        out += ["", "M5 luma fit, Y as stored (gain x + offset; 5x5 mean), on the exports"]
        for what in n["clips"][keys[0]]["luma"]:
            out.append(f"{what:<50}" + "".join(f"{c}: {n['clips'][c]['luma'][what][0]:.3f} x {n['clips'][c]['luma'][what][1]:+.1f}    " for c in keys))
        out.append(f"{'still pixels, share of the frame':<50}" + "".join(f"{c}: {n['clips'][c]['still_share']:.0%}    " for c in keys))
    if "latents" in n:
        out += ["", "M1 final video latent, T against R (the 7 latent frames; and apart the 6 after the start frame)"]
        for f, v in n["latents"].items():
            if isinstance(v, str):
                out.append(f"  {f}: {v}")
                continue
            out.append(f"  {f}: PCC {v['pcc']:.5f}, PSNR {v['psnr_db_peak_is_reference_range']:.1f} dB (peak = the reference's range), "
                       f"relative error {v['rel_err']:.4f}, scale {v['scale']:.4f}, rows {v['rows']}")
            if "after_start_frame" in v:
                w = v["after_start_frame"]
                out.append(f"  {f}, the {v['latent_frames'] - 1} latent frames after the start frame: PCC {w['pcc']:.5f}, PSNR {w['psnr_db_peak_is_reference_range']:.1f} dB, "
                           f"relative error {w['rel_err']:.4f}, scale {w['scale']:.4f}, rows {w['rows']}")
    for key, what in (("frames_pair", "M2 frames, T against R, the lossless frames' Y plane"),
                      ("frames_pair_export", "for comparison with task 1166's table only: the same on the exports' Y plane")):
        if key in n:
            v = n[key]
            out.append(f"{what}: " + "; ".join(f"{k} PCC {x['pcc']:.4f} PSNR {x['psnr_db']:.1f} dB" for k, x in v.items() if k not in ("lowest frame", "all"))
                       + f"; lowest single frame: f{v['lowest frame']['frame']} at {v['lowest frame']['psnr_db']:.1f} dB")
    if keys:
        out += ["", "reported, never deciding:",
                "  flicker of the still store sign (mean |Y[f+1] - Y[f]| inside W1, grey levels, on the exports): "
                + ", ".join(f"{c} {n['clips'][c]['flicker_w1']:.2f}" for c in keys)]
    if "audio" in n:
        a = n["audio"]
        w = a.get("waveform")
        out.append("  audio, decoded waveforms T against R: " + (w if isinstance(w, str) else f"cosine {w['cosine']:.4f} over {w['samples']} samples a channel, RMS R {w['rms'][0]:.4f} T {w['rms'][1]:.4f}")
                   + (f" (R {a['reference']}, T {a['twin']})" if "reference" in a else "") + "; nobody listened")
        out.append("  audio, final latent: not taken (the twin's driver keeps the video rows only)")
    if n.get("vbench"):
        out.append("  VBench: " + n["vbench"])
    if "rule" in n:
        out += ["", "the rule's number lines (lines d and i are read from the stills and crops, not computed):"] + [f"  {x}" for x in n["rule"]]
    if n.get("sizing"):
        out += ["", "the CPU run beside the paper sizing:", f"  {n['sizing']}", f"  paper sizing ({PAPER})"]
    out += ["", "missing: " + (", ".join(n["missing"]) or "nothing")]
    return out


def rule_lines(n):
    c, out = n["clips"], []
    if not ("R" in c and "T" in c):
        return ["no pair yet: " + ", ".join(n["missing"])]
    s = lambda k, f, region: c[k]["sharpness"][f"f{f}"][region]  # noqa: E731
    lat, fp = n.get("latents", {}).get("latent-video.npy"), n.get("frames_pair")
    holds, fails = {}, {}
    if isinstance(lat, dict):
        holds["a"], fails["f"] = lat["pcc"] >= 0.995, lat["pcc"] < 0.98
        out.append(f"line a (M1 PCC at least 0.995): {lat['pcc']:.5f}: {'holds' if holds['a'] else 'does not hold'}; line f (under 0.98): {'holds' if fails['f'] else 'does not hold'}")
    else:
        out.append(f"lines a and f: no final latent pair ({lat})")
    if fp:
        holds["b"] = fp["all"]["pcc"] >= 0.99 and fp["lowest frame"]["psnr_db"] >= 30.0
        fails["g"] = fp["all"]["pcc"] < 0.95
        out.append(f"line b (M2 PCC at least 0.99, no single frame under 30 dB): PCC {fp['all']['pcc']:.4f}, lowest frame f{fp['lowest frame']['frame']} {fp['lowest frame']['psnr_db']:.1f} dB: "
                   f"{'holds' if holds['b'] else 'does not hold'}; line g (PCC under 0.95): {'holds' if fails['g'] else 'does not hold'}")
    gaps = {(f, r): s("T", f, r) - s("R", f, r) for f in FRAMES for r in ("whole", "W1")}
    holds["c"] = all(abs(v) <= 0.05 for v in gaps.values())
    fails["h"] = any(abs(gaps[f, r]) >= 0.15 for f in (8, 21) for r in ("whole", "W1"))
    out.append("S_T - S_R: " + ", ".join(f"f{f} {r} {gaps[f, r]:+.3f}" for f in FRAMES for r in ("whole", "W1")))
    out.append(f"line c (|S_T - S_R| at most 0.05 at frames 0, 8, 21, whole frame and W1): {'holds' if holds['c'] else 'does not hold'}; "
               f"line h (at least 0.15 at frame 8 or 21): {'holds' if fails['h'] else 'does not hold'}")
    if (abs(gaps[0, "whole"]) > 0.10 or abs(gaps[0, "W1"]) > 0.10) and all(abs(gaps[f, r]) <= 0.10 for f in (8, 21) for r in ("whole", "W1")):
        out.append("frame 0 alone differs by more than 0.10 in S: points at the start-frame encode or the VAE decode, named apart")
    luma = []
    for f in FRAMES[1:]:
        what = f"f{f} against f0 on still pixels"
        (ga, oa), (gb, ob) = c["R"]["luma"][what], c["T"]["luma"][what]
        luma.append(abs(ga - gb) <= 0.05 and abs(oa - ob) <= 5.0)
        out.append(f"luma at frame {f}: R {ga:.3f} x {oa:+.1f}, T {gb:.3f} x {ob:+.1f} (a differs by {abs(ga - gb):.3f}, b by {abs(oa - ob):.1f} levels)")
    holds["e"] = all(luma)
    out.append(f"line e (a of T within 0.05 of R's and b within 5 levels at frames 8 and 21): {'holds' if holds['e'] else 'does not hold'}")
    valid = n.get("validity", {}).get("T", {}).get("valid")
    out.append(f"the twin counts as a twin: {'yes' if valid else 'NO: no comparison by the rule'}")
    missing = [k for k in "abce" if k not in holds]
    if missing:
        out.append(f"numbers alone: not complete, lines {missing} have no number")
    elif any(fails.values()):
        out.append(f"numbers alone: a DOES NOT REPRODUCE line holds ({[k for k, v in fails.items() if v]}); it decides only if the stills and crops show the same (line i)")
    elif all(holds.values()):
        out.append("numbers alone: lines a, b, c and e of REPRODUCES hold; line d is the read of the stills and crops")
    else:
        out.append(f"numbers alone: UNDECIDED, the failed line(s): {[k for k, v in holds.items() if not v]}")
    return out


def sizing():
    done, first = REF / "done.json", REF / "sizing.json"
    if not done.exists():
        return None
    d = json.loads(done.read_text())
    sec = [float(x) for x in d.get("seconds_a_forward") or []]
    text = (f"{len(sec)} forwards, {min(sec):.0f}-{max(sec):.0f} s a forward (median {float(np.median(sec)):.0f} s, sum {sum(sec) / 3600:.2f} h), "
            f"{d.get('threads')} threads, fp32; at the end: {d.get('memory')}") if sec else f"no forward times in done.json; {d.get('memory')}"
    if first.exists():
        f = json.loads(first.read_text())
        text += f"; after the first two forwards ({f.get('seconds_first_two')} s): projected {f.get('projected_hours')} h against the stop line of {f.get('stop_hours')} h, {f.get('memory')}"
    return text


def page(n, made):
    (OUT / "sheet").mkdir(parents=True, exist_ok=True)
    note = OUT / "CONCLUSION.txt"
    out = ["<!doctype html><meta charset=utf-8><title>Sulphur 3 at 50 steps on a start frame: ComfyUI beside the device (task 1188)</title>",
           "<style>body{font:14px sans-serif;background:#111;color:#ddd;margin:16px}video{width:448px;display:block;margin:2px 0}"
           ".c{display:inline-block;vertical-align:top;width:460px;margin:0 10px 24px 0}small{color:#aaa}pre{font-size:12px;overflow-x:auto}img{max-width:100%}</style>",
           "<h1>Sulphur 3 at 50 steps on a start frame: ComfyUI on CPU beside the device twin</h1>",
           f"<pre>{html.escape(note.read_text()) if note.exists() else 'Conclusion: not written yet.'}</pre>",
           "<p>Each clip has its difference video directly below it: each frame minus the one before, absolute value per colour channel, x8. "
           f"All clips: lossless frames encoded with <code>{html.escape(' '.join(EXPORT))}</code>, 24 fps, no sharpen. "
           "An AI read the stills and crops; nobody watched the motion.</p>"]
    for k in n["clips"]:
        out.append(f"<div class=c><b>{k}: {html.escape(CLIPS[k][0])}</b><video controls loop muted preload=metadata src='../clips/{n['files'][k]}'></video>"
                   f"<video controls loop muted preload=metadata src='../diff/diff-{n['files'][k]}'></video><small>{html.escape(n['rows'][k])}</small></div>")
    out.append("<h2>Crops, 4x, nearest neighbour (whole frames 2x)</h2>")
    out += [f"<p><small>{p.name}</small><br><img src='../crops/{p.name}'></p>" for p in made]
    out.append(f"<h2>Numbers</h2><pre>{html.escape(chr(10).join(table(n)))}</pre>")
    out.append(f"<h2>The rule, written before anything ran</h2><pre>{html.escape(RULE.read_text()) if RULE.exists() else 'missing'}</pre>")
    tmp = OUT / "sheet" / ".index.html"
    tmp.write_text("\n".join(out))
    os.replace(tmp, OUT / "sheet" / "index.html")


def fixture():
    """--test: a made-up reference and twin from the start picture (checks the script, not the model)."""
    import torch

    rng = np.random.default_rng(0)
    pic = np.asarray(Image.open(PICTURE).convert("RGB"))
    (REF / "frames").mkdir(parents=True, exist_ok=True)
    for i in range(22):
        Image.fromarray(np.roll(pic, i // 4, axis=1)).save(REF / "frames" / f"{i:04d}.png")
    lat = rng.standard_normal((1, 24, 7, 16, 28)).astype(np.float32)
    for f in ("x0-48-video.npy", "latent-video.npy", "noise-video.npy"):
        np.save(REF / f, lat * (2.0 if f.startswith("latent") else 1.0))
    np.save(REF / "noise-audio.npy", rng.standard_normal((1, 32, 2, 37)).astype(np.float32))
    np.save(REF / "keyframe0-latent.npy", lat[:, :, :1])
    tone = (0.1 * np.sin(np.arange(4800) / 20.0)).astype(np.float32)
    np.save(REF / "audio.npy", np.stack([tone, tone]))
    with wave.open(str(REF / "audio.wav"), "wb") as w:
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(48000)
        w.writeframes((np.stack([tone, tone]).T * 32767.0).astype("<i2").tobytes())
    (REF / "done.json").write_text(json.dumps({"comfyui": "test", "torch": "test", "threads": 4, "frames": 22, "seconds_a_forward": [240.0] * 49, "memory": "test"}))
    rows = packing("packing1188f").patchify_video_latents(torch.from_numpy(lat * 2.0), (1, 2, 2)).numpy()
    src, name = D / "out" / LABEL, f"{LABEL}-{TOKEN}"
    src.mkdir(parents=True, exist_ok=True)
    raw = run([FF, "-v", "error", "-framerate", "24", "-i", str(REF / "frames/%04d.png"), "-vf", "gblur=sigma=0.4," + TO_YUV, "-f", "rawvideo", "-"],
              capture_output=True).stdout
    (src / f"{name}.yuv").write_bytes(raw)
    np.save(src / f"{name}.aud.npy", np.stack([tone, 0.9 * tone]))
    np.save(src / f"{name}.lat.npy", np.concatenate([rows[:112], rows + 0.05 * rng.standard_normal(rows.shape).astype(np.float32)]))
    np.save(src / f"{name}.kf.npy", rows[:112] / 2.0)
    (src / f"{name}.json").write_text(json.dumps({
        "raw": {"shape": [22, H * 3 // 2, W], "dtype": "uint8"}, "crc32": f"{zlib.crc32(raw):08x}", "sampling_rate": 48000, "fps": 24.0,
        "decode_geometry": [7, 16, 28, 112], "noise": {"result": "replaced", "ref_video_file": sha16(REF / "noise-video.npy"), "ref_audio_file": sha16(REF / "noise-audio.npy")},
        "sigmas_ref": {"ours": 50, "reference": 50, "max_abs_diff": 0.0}, "forwards": 49, "step_s": [0.1] * 49, "pattern_ran": "d" * 49,
        "switches_set_at_request": {**LOAD_ENV, **REQUEST_ENV}, "env_set_by_driver": REQUEST_ENV, "warnings": [], "step_cache": [False] * 49,
        "lowres_forwards": 0, "refine_forwards": 0, "applied": FOUR, "four_off": True, "mode": "test", "job": "test", "sol_schedule": "None", "render_s": 1.0}))


def main():
    if TEST:
        fixture()
    for sub in ("clips", "diff", "crops", "sheet"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    pic_clip = picture_clip()
    pic_gray, pic_rgb = M.read(pic_clip, W, H, "gray")[0], rgb(pic_clip)[0]
    commit = (HERE / "COMMIT.run").read_text().split()[0][:12] if (HERE / "COMMIT.run").exists() else "?"
    n = {"clips": {}, "rows": {}, "files": {}, "validity": {}, "missing": [], "picture": str(PICTURE), "export": " ".join(EXPORT), "commit": commit}
    clips, ys, frames, lossless = {}, {}, {}, {}
    rec = None
    r, y_r = export_r()
    if r:
        clips["R"], lossless["R"] = r, y_r
        done = json.loads((REF / "done.json").read_text())
        n["rows"]["R"] = (f"code ComfyUI {str(done.get('comfyui'))[:12]}, its own nodes, the tree's step list as custom sigmas, torch {done.get('torch')}, fp32 on CPU ({done.get('threads')} threads); "
                          "attention: ComfyUI's own (full); changes of ours: none (not our code); prompt kind: start frame; "
                          f"rendered {when(REF / 'done.json')} on blx04's CPU")
        n["sizing"] = sizing()
    else:
        n["missing"].append("R (the reference has not ended)")
    t, rec, y_t = export_ours(LABEL)
    if t:
        clips["T"], lossless["T"] = t, y_t
        if (REF / "noise-video.npy").exists() and (REF / "noise-audio.npy").exists():
            n["validity"]["T"] = validity(rec, LABEL, "twin")
        n["rows"]["T"] = (f"code our tree, ltx-rt {commit}; attention mode {rec.get('mode')}, pattern {str(rec.get('pattern_ran'))[:6]}... ({rec.get('forwards')} forwards), "
                          f"schedule {rec.get('sol_schedule')}; first block at load: {json.dumps(rec.get('applied') or {})}; switches in the environment at the request: {rec.get('switches_set_at_request') or 'none'}; "
                          f"prompt kind: start frame; rendered {when(D / 'out' / LABEL / (LABEL + '-' + TOKEN + '.json'))} on blx04, job {rec.get('job')}; "
                          f"device time {rec.get('render_s')} s (from the job record; no timing run)")
    else:
        n["missing"].append(f"T ({LABEL}: no kept clip)")
    for key, clip in clips.items():
        n["clips"][key], ys[key] = measure(clip, pic_gray, pic_rgb)
        n["files"][key] = clip.name
        frames[key] = rgb(clip)
        M.difference_video(frames[key], OUT / "diff" / f"diff-{clip.name}", EXPORT)
    if "R" in clips and "T" in clips:
        n["latents"] = latents(rec, LABEL)
        n["frames_pair"] = frames_pair(lossless["T"], lossless["R"])
        n["frames_pair_export"] = frames_pair(ys["T"], ys["R"])
        n["audio"] = audio_pair(rec, LABEL)
    vb = OUT / "vbench.txt"
    if vb.exists():
        n["vbench"] = " | ".join(x.strip() for x in vb.read_text().splitlines() if x.strip())
    n["rule"] = rule_lines(n)
    made = crops(frames, pic_rgb) if frames else []
    text = table(n)
    (OUT / "TABLE.txt").write_text("\n".join(text) + "\n")
    (OUT / "numbers.json").write_text(json.dumps(n, indent=1))
    page(n, made)
    print("\n".join(text))
    print(f"POST1188 ok: {OUT / 'TABLE.txt'}, {OUT / 'numbers.json'}, {OUT / 'sheet/index.html'}, {len(made)} crop images in {OUT / 'crops'}")


if __name__ == "__main__":
    main()
