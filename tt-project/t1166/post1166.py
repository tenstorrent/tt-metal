#!/usr/bin/env python3
"""t1166: the ComfyUI CPU reference (R) beside its device twin (T) and the yardstick (Y, base H3 full on the device).

Usage, with the tree's python, -I, from another folder, through fasth3-cpu:
  post1166.py [--root /home/smarton/fasth3/data/t1166] [--out /home/smarton/fasth3/private/erosmax-full-ref]
  post1166.py --test DIR     a made-up R, T and Y under DIR: checks this script only, says nothing about the model

It exports each clip from its lossless frames (x264 veryfast crf 17, no sharpen), measures on those exports by the rule
written before any clip existed (RULE-V1N-REF.txt in the results folder), cuts the 4x crops, makes the difference videos
and writes TABLE.txt, numbers.json and sheet/index.html. A clip that is not there yet is left out and named.
The forms are task 1140's method1140.py (sharpness, 5x5 mean, difference video) and /home/smarton/chat-run/dark.py (luma fit).
ComfyUI's outputs are data: .npy is read with allow_pickle off, PNG and wav go through ffmpeg and PIL only.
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
ap.add_argument("--root", default="/home/smarton/fasth3/data/t1166")
ap.add_argument("--out", default="/home/smarton/fasth3/private/erosmax-full-ref")
ap.add_argument("--test")
A = ap.parse_args()
TEST = Path(A.test) if A.test else None
D = TEST / "data" if TEST else Path(A.root)
OUT = TEST / "results" if TEST else Path(A.out)
REF = D / "ref/ex4-s44-f22"
TREE = Path("/home/smarton/fasth3/data/t1166/tree-4e1ea29b1714")
PICTURE = Path("/home/smarton/fasth3/data/t1166/frames/ex4-first-448x256.png")
TOKEN = "ex4r-r-f49-t-s44"
W, H, FPS = 448, 256, 24
FRAMES = (0, 8, 21)
WINDOWS = {"W1": ("store sign text", (84, 16, 160, 72)), "W2": ("hedgehog face and spines", (56, 104, 104, 104)),
           "W3": ("rabbit and price sign", (296, 36, 152, 120))}
FF, FP = "/usr/bin/ffmpeg", "/usr/bin/ffprobe"
X264 = "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv"
EXPORT = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-x264-params", X264]
TO_YUV = "scale=out_color_matrix=bt601:out_range=tv:flags=accurate_rnd+full_chroma_int,format=yuv420p"  # RGB frames -> BT.601 TV range, as our tree stores
PST = ZoneInfo("America/Los_Angeles")
CLIPS = {"R": ("ComfyUI on CPU, ErosMax full (v1n)", None), "T": ("device twin, ErosMax full (v1n)", "v1n.r"),
         "Y": ("yardstick: base H3 full on the device", "h3.r")}
# sdpa_fidelity None: the attention matmul at the op's own HiFi2 (transformer_block_minimax_h3.py:169 at 4e1ea29b1714:
# LoFi if the pruned speed defaults are on, else None); the same table as drive_t1166.py's FOUR_OFF.
FOUR = {"agmm_pins": "False", "ff1_fidelity": "MathFidelity.HiFi2", "qkv_fidelity": "MathFidelity.HiFi2", "sdpa_fidelity": "None"}


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL, **kw)


def crc_file(path):
    crc = 0
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            crc = zlib.crc32(chunk, crc)
    return f"{crc:08x}"


def when(path):
    return datetime.fromtimestamp(path.stat().st_mtime, PST).strftime("%Y-%m-%d %H:%M PST")


def probe(tmp, n):
    p = run([FP, "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames",
             "-of", "csv=p=0", str(tmp)], capture_output=True, text=True)
    assert p.stdout.strip().startswith(f"{W},{H},{FPS}/1,{n}"), p.stdout


def export_r():
    """ComfyUI's decoded frames (PNG, RGB) and its wav -> the same export line as ours."""
    if not (REF / "done.json").exists():
        return None
    n = len(list((REF / "frames").glob("*.png")))
    clip, tmp = OUT / "clips" / f"R-comfyui-v1n-{TOKEN}.mp4", OUT / "clips" / ".R.tmp.mp4"
    cmd = [FF, "-v", "error", "-y", "-framerate", str(FPS), "-i", str(REF / "frames/%04d.png")]
    if (REF / "audio.wav").exists():
        cmd += ["-i", str(REF / "audio.wav"), "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k", "-ac", "2"]
    run([*cmd, "-vf", TO_YUV, *EXPORT, "-threads", "4", str(tmp)])
    probe(tmp, n)
    os.replace(tmp, clip)
    return clip


def export_ours(label):
    """Our lossless frames (yuv420p as the pipeline returns them) and audio -> the export line; the crc32 is the job's."""
    src, name = D / "out" / label, f"{label}-{TOKEN}"
    if not (src / f"{name}.json").exists():
        return None, None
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
    key = "T" if label == "v1n.r" else "Y"
    clip, tmp = OUT / "clips" / f"{key}-device-{name}.mp4", OUT / "clips" / f".{key}.tmp.mp4"
    run([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", str(FPS), "-i", str(raw), "-i", str(wav),
         "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k", "-ac", "2", *EXPORT, "-threads", "4", str(tmp)])
    probe(tmp, n)
    os.replace(tmp, clip)
    os.remove(wav)
    return clip, rec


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
    return a[y : y + h, x : x + w]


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
                im = Image.fromarray(np.ascontiguousarray(box(a, win))).resize((pw, ph), Image.NEAREST)
                sheet.paste(im, (i * (pw + 8), 18))
                draw.text((i * (pw + 8) + 2, 3), cap[: pw // 6], fill=(221, 221, 221))
            dst = OUT / "crops" / f"{k}-f{f}.png"
            sheet.save(dst)
            made.append(dst)
    return made


def latents(rec, label):
    """First pass only: the twin's final video rows against the reference's last clean estimate and its latent after latent-out."""
    import torch

    spec = importlib.util.spec_from_file_location("packing1166", TREE / "models/tt_dit/pipelines/minimax_h3/packing.py")
    packing = importlib.util.module_from_spec(spec)
    sys.modules["packing1166"] = packing
    spec.loader.exec_module(packing)
    out, lat = {}, D / "out" / label / f"{label}-{TOKEN}.lat.npy"
    if not lat.exists():
        return {"missing": str(lat)}
    ours = torch.from_numpy(np.load(lat, allow_pickle=False)).double()
    cond = int((rec.get("decode_geometry") or [0, 0, 0, 0])[3])
    for f in ("x0-48-video.npy", "latent-video.npy", "keyframe0-latent.npy"):
        if not (REF / f).exists():
            out[f] = "the reference did not write it"
            continue
        r = packing.patchify_video_latents(torch.from_numpy(np.load(REF / f, allow_pickle=False)).double(), (1, 2, 2))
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
        a, b = o.flatten(), r.flatten()
        mse = float(((a - b) ** 2).mean())
        peak = float(b.max() - b.min())
        out[f] = {"pcc": float(torch.corrcoef(torch.stack([a, b]))[0, 1]), "rel_err": float((a - b).norm() / b.norm()),
                  "scale": float((a * b).sum() / (b * b).sum()), "psnr_db_peak_is_reference_range": 10 * math.log10(peak * peak / mse) if mse else float("inf"),
                  "rows": list(o.shape)}
    return out


def frames_pair(a, b):
    n = min(len(a), len(b))
    out = {}
    for key, sel in [*[(f"f{f}", slice(f, f + 1)) for f in FRAMES], (f"all {n} frames", slice(0, n))]:
        x, y = a[:n][sel].ravel().astype(np.float64), b[:n][sel].ravel().astype(np.float64)
        mse = float(((x - y) ** 2).mean())
        out[key] = {"pcc": float(np.corrcoef(x, y)[0, 1]), "psnr_db": 10 * math.log10(255.0 ** 2 / mse) if mse else float("inf")}
    return out


def job_of(key):
    """The chain's state file names the broker job; its log has the job script's load_switches line."""
    # <key>2.state is the second round (jobs 276 and 277 of the first ended at the tree's served-length check, no clip).
    ids = []
    for state in (HERE / f"{key}.state", HERE / f"{key}2.state"):
        ids += [x.split()[-1] for x in state.read_text().splitlines() if " job " in x.replace("\t", " ")] if state.exists() else []
    lines = []
    for i in ids:
        # the broker reuses job ids (two older logs end in _293.log): the newest log is this task's job; its lines
        # carry a "[HH:MM:SS] [stdout] " prefix
        for log in sorted(Path("/var/log/tt-device-broker").glob(f"*_{i}.log"))[-1:]:
            for x in log.read_text(errors="replace").splitlines():
                x = x.split("[stdout] ", 1)[-1].strip()
                if x.startswith(("load_switches=", "file=", "SHA=")):
                    lines.append(f"job {i}: {x}")
    return ids, lines


def validity(rec, label, key):
    """The twin's own checks (the rule's 'twin validity'): each line is (passes, what)."""
    noise, sig = rec.get("noise") or {}, rec.get("sigmas_ref") or {}
    ref_sha = hashlib.sha256(np.load(REF / "noise-video.npy", allow_pickle=False).astype("<f4").tobytes()).hexdigest()[:16]
    ids, lines = job_of(key)
    # only the log of the job that made the kept clip proves its load
    lines = [x for x in lines if x.startswith(f"job {rec.get('job')}:")]
    setup = D / "out" / label / "setup.jsonl"
    loads = [json.loads(x) for x in setup.read_text().splitlines() if '"kind": "load"' in x] if setup.exists() else []
    # as with the log: only the load of the job that made the kept clip (job 277's record says False for the same
    # values: its driver's table asked for the string "MathFidelity.HiFi2" at sdpa_fidelity)
    loads = [x for x in loads if str(x.get("job")) == str(rec.get("job"))]
    expected_file = {"v1n.r": "v1n.safetensors", "h3.r": "none"}[label]
    checks = [
        (noise.get("result") == "replaced" and noise.get("ref_video_file") == ref_sha, f"start noise replaced by the reference's (sha256 {ref_sha}): {noise.get('result')}, file {noise.get('ref_video_file')}"),
        (sig.get("max_abs_diff") is not None and sig["max_abs_diff"] <= 1e-6, f"sigma list equal to the reference's: largest difference {sig.get('max_abs_diff')} over {sig.get('ours')} values"),
        (rec.get("forwards") == 49 and len(rec.get("step_s") or []) == 49, f"49 forwards ran: asked {rec.get('forwards')}, timed {len(rec.get('step_s') or [])}, pattern {rec.get('pattern_ran')}"),
        (not rec.get("switches_set_at_request") and not rec.get("env_set_by_driver"), f"no switch set at the request: {rec.get('switches_set_at_request')}"),
        (any("load_switches='' " in x for x in lines), f"no switch set at load, from the job log: {[x for x in lines if 'load_switches' in x] or 'no job log line found'}"),
        (any(x.endswith(f"file={expected_file}") or f"/{expected_file}" in x for x in lines if "file=" in x), f"model file in the job log: {[x for x in lines if 'file=' in x]}"),
        (not rec.get("warnings"), f"the driver's own warnings: {rec.get('warnings') or 'none'}"),
    ]
    if label == "v1n.r":
        applied = rec.get("applied") or {}
        checks.append((bool(rec.get("four_off")) and all(applied.get(k) == v for k, v in FOUR.items()) and bool(loads) and all(x.get("four_off") for x in loads),
                       f"the four speed defaults off at load: {{k: applied[k] for the four}} = { {k: applied.get(k) for k in FOUR} }, load record of job {rec.get('job')}: {[x.get('four_off') for x in loads]}"))
    return {"jobs": ids, "job_log": lines, "applied": rec.get("applied"), "checks": [[bool(ok), what] for ok, what in checks],
            "valid": all(ok for ok, _ in checks)}


def fmt(v):
    return "   -  " if v is None else f"{v:6.2f}"


def table(n):
    keys = [k for k in CLIPS if k in n["clips"]]
    out = ["Task 1166: ErosMax full (v1n) at 50 steps (49 forwards) on a start frame: ComfyUI on CPU beside the device twin",
           f"start frame ex4 (hedgehog), seed 44, {W}x{H}, the reference's start noise, Euler, shifts 12/3, no guidance, no negative prompt",
           f"rule: {OUT / 'RULE-V1N-REF.txt'}", "",
           "sharpness as a share of the start picture's own (variance of the Laplacian; 1.00 = as sharp as the picture)",
           f"{'':24}" + "".join(f"{k + ' ' + CLIPS[k][0][:26]:>32}" for k in keys)]
    for region in ("whole", *WINDOWS):
        for f in FRAMES:
            name = "whole frame" if region == "whole" else f"{region} {WINDOWS[region][0]}"[:20]
            out.append(f"{name:<20} f{f:<3}" + "".join(f"{fmt(n['clips'][k]['sharpness'][f'f{f}'][region]):>32}" for k in keys))
    out += ["", "luma fit, Y as stored (gain x + offset; 5x5 mean)"]
    for what in next(iter(n["clips"].values()))["luma"]:
        out.append(f"{what:<50}" + "".join(f"{c}: {n['clips'][c]['luma'][what][0]:.3f} x {n['clips'][c]['luma'][what][1]:+.1f}    " for c in keys))
    out.append(f"{'still pixels, share of the frame':<50}" + "".join(f"{c}: {n['clips'][c]['still_share']:.0%}    " for c in keys))
    out.append("")
    for c in keys:
        out.append(f"{c}: {n['rows'][c]}")
    for c in ("T", "Y"):
        if c in n.get("validity", {}):
            v = n["validity"][c]
            out += ["", f"{c} validity: {'all pass' if v['valid'] else 'FAILS'} (jobs {v['jobs']})"] + [f"  {'ok  ' if ok else 'FAIL'} {what}" for ok, what in v["checks"]]
    if "latents" in n:
        out += ["", "first pass only, T against R: final video latent"]
        for f, v in n["latents"].items():
            out.append(f"  {f}: " + (v if isinstance(v, str) else f"PCC {v['pcc']:.5f}, PSNR {v['psnr_db_peak_is_reference_range']:.1f} dB (peak = the reference's range), "
                                                              f"relative error {v['rel_err']:.4f}, scale {v['scale']:.4f}, rows {v['rows']}"))
    if "frames_pair" in n:
        out.append("first pass only, T against R: exported frames (Y plane): "
                   + "; ".join(f"{k} PCC {v['pcc']:.4f} PSNR {v['psnr_db']:.1f} dB" for k, v in n["frames_pair"].items()))
    if "rule" in n:
        out += ["", "the rule's number lines (the crop lines b and d are read from the crops, not computed):"] + [f"  {x}" for x in n["rule"]]
    out += ["", "missing: " + (", ".join(n["missing"]) or "nothing")]
    return out


def rule_lines(n):
    c, out = n["clips"], []
    s = lambda k, f, region: c[k]["sharpness"][f"f{f}"][region]  # noqa: E731
    if "R" in c and "T" in c:
        gaps = {(f, r): s("R", f, r) - s("T", f, r) for f in FRAMES for r in ("whole", "W1")}
        a = all(gaps[f, r] <= 0.10 for f in (8, 21) for r in ("whole", "W1"))
        cc = all(gaps[f, r] >= 0.20 for f in (8, 21) for r in ("whole", "W1"))
        text = ", ".join(f"f{f} {r} {gaps[f, r]:+.2f}" for f in FRAMES for r in ("whole", "W1"))
        out.append(f"S_R - S_T: {text}")
        out.append(f"line a (R at most 0.10 above T at frames 8 and 21, whole frame and W1): {'holds' if a else 'does not hold'}")
        out.append(f"line c (R at least 0.20 above T at frames 8 and 21, whole frame and W1): {'holds' if cc else 'does not hold'}")
        if abs(gaps[0, "whole"]) > 0.10 or abs(gaps[0, "W1"]) > 0.10:
            out.append("frame 0 differs by more than 0.10: points at the start-frame encode or the VAE decode; it does not decide a or c")
        for what in c["R"]["luma"]:
            (ga, oa), (gb, ob) = c["R"]["luma"][what], c["T"]["luma"][what]
            if abs(ga - gb) > 0.05 or abs(oa - ob) > 5:
                out.append(f"luma, a separate finding: {what}: R {ga:.3f} x {oa:+.1f}, T {gb:.3f} x {ob:+.1f}")
    for k in ("R", "T"):
        if k in c and "Y" in c:
            soft = [f for f in FRAMES if s(k, f, "whole") < s("Y", f, "whole") - 0.15]
            out.append(f"{k} against the yardstick Y, whole frame: " + ", ".join(f"f{f} {s(k, f, 'whole') - s('Y', f, 'whole'):+.2f}" for f in FRAMES)
                       + (f": soft at this size at frames {soft}" if soft else ": not soft at this size (no frame more than 0.15 below Y)"))
        elif k in c:
            out.append(f"{k}: no yardstick Y, so absolute softness at this size is not decided")
    return out


def page(n, made):
    (OUT / "sheet").mkdir(parents=True, exist_ok=True)
    note = OUT / "CONCLUSION.txt"
    out = ["<!doctype html><meta charset=utf-8><title>ErosMax full at 50 steps on a start frame: ComfyUI beside the device (task 1166)</title>",
           "<style>body{font:14px sans-serif;background:#111;color:#ddd;margin:16px}video{width:448px;display:block;margin:2px 0}"
           ".c{display:inline-block;vertical-align:top;width:460px;margin:0 10px 24px 0}small{color:#aaa}pre{font-size:12px;overflow-x:auto}img{max-width:100%}</style>",
           "<h1>ErosMax full (v1n) at 50 steps on a start frame: ComfyUI on CPU beside the device twin</h1>",
           f"<p>{html.escape(note.read_text()) if note.exists() else 'Conclusion: not written yet.'}</p>",
           "<p>Each clip has its difference video directly below it: each frame minus the one before, absolute value per colour channel, x8. "
           f"All clips: lossless frames encoded with <code>{html.escape(' '.join(EXPORT))}</code>, 24 fps, no sharpen; the measures are made on these files. "
           "An AI read the stills and crops; nobody watched the motion.</p>"]
    for k in n["clips"]:
        out.append(f"<div class=c><b>{k}: {html.escape(CLIPS[k][0])}</b><video controls loop muted preload=metadata src='../clips/{n['files'][k]}'></video>"
                   f"<video controls loop muted preload=metadata src='../diff/diff-{n['files'][k]}'></video><small>{html.escape(n['rows'][k])}</small></div>")
    out.append("<h2>Crops, 4x, nearest neighbour (whole frames 2x)</h2>")
    out += [f"<p><small>{p.name}</small><br><img src='../crops/{p.name}'></p>" for p in made]
    out.append(f"<h2>Numbers</h2><pre>{html.escape(chr(10).join(table(n)))}</pre>")
    rule = OUT / "RULE-V1N-REF.txt"
    out.append(f"<h2>The rule, written before any clip existed</h2><pre>{html.escape(rule.read_text()) if rule.exists() else 'missing'}</pre>")
    tmp = OUT / "sheet" / ".index.html"
    tmp.write_text("\n".join(out))
    os.replace(tmp, OUT / "sheet" / "index.html")


def fixture():
    """--test: a made-up reference, twin and yardstick from the start picture (checks the script, not the model)."""
    import torch

    rng = np.random.default_rng(0)
    pic = np.asarray(Image.open(PICTURE).convert("RGB"))
    (REF / "frames").mkdir(parents=True, exist_ok=True)
    for i in range(22):
        Image.fromarray(np.roll(pic, i // 4, axis=1)).save(REF / "frames" / f"{i:04d}.png")
    lat = rng.standard_normal((1, 24, 7, 16, 28)).astype(np.float32)
    for f in ("x0-48-video.npy", "latent-video.npy", "noise-video.npy"):
        np.save(REF / f, lat * (2.0 if f.startswith("latent") else 1.0))
    np.save(REF / "keyframe0-latent.npy", lat[:, :, :1])
    (REF / "done.json").write_text(json.dumps({"comfyui": "test", "torch": "test", "threads": 4, "frames": 22}))
    spec = importlib.util.spec_from_file_location("packing1166f", TREE / "models/tt_dit/pipelines/minimax_h3/packing.py")
    packing = importlib.util.module_from_spec(spec)
    sys.modules["packing1166f"] = packing
    spec.loader.exec_module(packing)
    rows = packing.patchify_video_latents(torch.from_numpy(lat), (1, 2, 2)).numpy()
    sha = hashlib.sha256(lat.astype("<f4").tobytes()).hexdigest()[:16]
    for label, sigma in (("v1n.r", 1.2), ("h3.r", 0.01)):
        src, name = D / "out" / label, f"{label}-{TOKEN}"
        src.mkdir(parents=True, exist_ok=True)
        raw = run([FF, "-v", "error", "-framerate", "24", "-i", str(REF / "frames/%04d.png"), "-vf", f"gblur=sigma={sigma}," + TO_YUV, "-f", "rawvideo", "-"],
                  capture_output=True).stdout
        (src / f"{name}.yuv").write_bytes(raw)
        np.save(src / f"{name}.aud.npy", np.zeros((2, 4800), np.float32))
        np.save(src / f"{name}.lat.npy", np.concatenate([rows[:112], rows + 0.05 * rng.standard_normal(rows.shape).astype(np.float32)]))
        np.save(src / f"{name}.kf.npy", rows[:112])
        (src / f"{name}.json").write_text(json.dumps({
            "raw": {"shape": [22, H * 3 // 2, W], "dtype": "uint8"}, "crc32": f"{zlib.crc32(raw):08x}", "sampling_rate": 48000, "fps": 24.0,
            "decode_geometry": [7, 16, 28, 112], "noise": {"result": "replaced", "ref_video_file": sha}, "sigmas_ref": {"ours": 50, "reference": 50, "max_abs_diff": 0.0},
            "forwards": 49, "step_s": [0.1] * 49, "pattern_ran": "d" * 49, "switches_set_at_request": {}, "env_set_by_driver": {}, "warnings": [],
            "applied": FOUR, "four_off": True, "mode": "test", "job": "test", "sol_schedule": "None", "render_s": 1.0}))


def main():
    if TEST:
        fixture()
    for sub in ("clips", "diff", "crops", "sheet"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    pic_clip = picture_clip()
    pic_gray, pic_rgb = M.read(pic_clip, W, H, "gray")[0], rgb(pic_clip)[0]
    n = {"clips": {}, "rows": {}, "files": {}, "validity": {}, "missing": [], "picture": str(PICTURE), "export": " ".join(EXPORT)}
    commit = (HERE / "COMMIT.run").read_text().split()[0][:12] if (HERE / "COMMIT.run").exists() else "?"
    clips, ys, frames, recs = {}, {}, {}, {}
    r = export_r()
    if r:
        clips["R"] = r
        done = json.loads((REF / "done.json").read_text())
        n["rows"]["R"] = (f"code ComfyUI {str(done.get('comfyui'))[:12]} with the card's nodes, torch {done.get('torch')}, fp32 on CPU ({done.get('threads')} threads); "
                          "attention: ComfyUI's own (full, no sparsity node); speed defaults of ours: none (not our code); prompt kind: start frame; "
                          f"rendered {when(REF / 'done.json')} on blx04's CPU")
    else:
        n["missing"].append("R (the reference has not ended)")
    for key, (_, label) in CLIPS.items():
        if not label:
            continue
        clip, rec = export_ours(label)
        if not clip:
            n["missing"].append(f"{key} ({label}: no kept clip)")
            continue
        clips[key], recs[key] = clip, rec
        if (REF / "noise-video.npy").exists():
            n["validity"][key] = validity(rec, label, key.lower() if key == "Y" else "twin")
        ap_ = rec.get("applied") or {}
        n["rows"][key] = (f"code our tree, ltx-rt {commit}; attention mode {rec.get('mode')}, pattern {str(rec.get('pattern_ran'))[:6]}... ({rec.get('forwards')} forwards), "
                          f"schedule {rec.get('sol_schedule')}; speed defaults at load: {json.dumps(ap_)}; switches set: {rec.get('switches_set_at_request') or 'none'}; "
                          f"prompt kind: start frame; rendered {when(D / 'out' / label / (label + '-' + TOKEN + '.json'))} on blx04, job {rec.get('job')}; "
                          f"device time {rec.get('render_s')} s (from the job record)")
    for key, clip in clips.items():
        n["clips"][key], ys[key] = measure(clip, pic_gray, pic_rgb)
        n["files"][key] = clip.name
        frames[key] = rgb(clip)
        M.difference_video(frames[key], OUT / "diff" / f"diff-{clip.name}", EXPORT)
    if "R" in clips and "T" in clips:
        n["latents"] = latents(recs["T"], "v1n.r")
        n["frames_pair"] = frames_pair(ys["T"], ys["R"])
    n["rule"] = rule_lines(n)
    made = crops(frames, pic_rgb) if frames else []
    text = table(n)
    (OUT / "TABLE.txt").write_text("\n".join(text) + "\n")
    (OUT / "numbers.json").write_text(json.dumps(n, indent=1))
    page(n, made)
    print("\n".join(text))
    print(f"POST1166 ok: {OUT / 'TABLE.txt'}, {OUT / 'numbers.json'}, {OUT / 'sheet/index.html'}, {len(made)} crop images in {OUT / 'crops'}")


if __name__ == "__main__":
    main()
