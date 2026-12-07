#!/usr/bin/env python3
"""t1422: the artifact measures the shared scripts lack, read from a clip's lossless frames (.yuv) and its audio.

  extra OUT.jsonl NAME YUV FIRST_PICTURE LAST_PICTURE|- [AUD.npy RATE]
      one row: tile seams, chunk joins, sign-text pulse, start and end of the clip, last frame against the last
      picture, colour shift, banding and grain crawl on the smoothest still window, audio by its own quality
  served YUV PICTURE OUT.mp4
      serving-like export for the cross-check with front-door clips: t1345's copies of serving's ToneHold and
      4-frame pin, then hqdn3d=0.0001:0.0001:6:4.5,unsharp=5:5:0.5:5:5:0 and the same x264 line
  wav AUD.npy RATE OUT.wav
  audcos OUT.jsonl LABEL A.npy B.npy
"""
import importlib.util
import json
import os
import re
import subprocess
import sys
import tempfile
import wave

import numpy as np
from PIL import Image

W, H = 1344, 768
T = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TEXT, LEAVES = (1150, 300, 192, 192), (0, 270, 192, 192)  # first.py's two still windows
SERVED_VF = "hqdn3d=0.0001:0.0001:6:4.5,unsharp=5:5:0.5:5:5:0"


def r3(x):
    return round(float(x), 3)


def m5():
    spec = importlib.util.spec_from_file_location("measure1345", os.path.join(T, "t1345", "measure1345.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def planes(pic):
    """A picture as BT.601 limited-range Y, U, V planes (full size), the clip's own matrix."""
    rgb = np.asarray(Image.open(pic).convert("RGB"), dtype=np.float32)
    if rgb.shape[:2] != (H, W):
        raise SystemExit(f"picture {rgb.shape[1]}x{rgb.shape[0]} is not {W}x{H}")
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    y = 16 + (65.481 * r + 128.553 * g + 24.966 * b) / 255
    u = 128 + (-37.797 * r - 74.203 * g + 112.0 * b) / 255
    v = 128 + (112.0 * r - 93.786 * g - 18.214 * b) / 255
    return y, u, v


def blur(a, k=5):
    c = np.cumsum(np.cumsum(np.pad(a, ((k, 0), (k, 0))), 0), 1)
    return (c[k:, k:] - c[:-k, k:] - c[k:, :-k] + c[:-k, :-k]) / (k * k)


def lap(f):
    return float((-4 * f[1:-1, 1:-1] + f[:-2, 1:-1] + f[2:, 1:-1] + f[1:-1, :-2] + f[1:-1, 2:]).var())


def highpass(y):
    """y less its centred 5x5 mean, on the pixels whose whole 5x5 window is inside."""
    y = y.astype(np.float32)
    return y[2:-2, 2:-2] - blur(y)[4:, 4:]


def win(a, box):
    x, y, w, h = box
    return a[..., y:y + h, x:x + w]


def spike(p, k):
    """Each sample against the median of its k neighbours on each side."""
    pad = np.pad(p, k, mode="reflect")
    view = np.lib.stride_tricks.sliding_window_view(pad, 2 * k + 1)
    med = np.median(np.delete(view, k, axis=1), axis=1)
    return p / np.maximum(med, 1e-3)


def seams(v, yp, frames):
    """Tile seams: the mean luma step across each column (row) line against its 12 neighbours on each side, as a
    ratio to the same figure of the start picture, mean of `frames`. A decode tile line shows as a ratio well over 1
    at the same place in every frame."""
    out = {}
    for name, axis in (("x", 1), ("y", 0)):
        def ratio(y):
            return spike(np.abs(np.diff(y, axis=axis)).mean(axis=1 - axis), 12)
        s = np.mean([ratio(v[t, :H].astype(np.float32)) for t in frames], axis=0) / np.maximum(ratio(yp), 1.0)
        s[:16] = 0
        s[-16:] = 0
        top = np.argsort(s)[::-1][:4]
        out[name] = {"max": r3(s[top[0]]), "at": int(top[0]) + 1, "top": [[int(i) + 1, r3(s[i])] for i in top]}
    return out


def smooth_window(yp, size=192, step=48, margin=16):
    best = None
    for y in range(margin, H - size - margin + 1, step):
        for x in range(margin, W - size - margin + 1, step):
            val = lap(yp[y:y + size, x:x + size])
            if best is None or val < best[0]:
                best = (val, (x, y, size, size))
    return best[1]


def audio(npy, rate):
    a = np.load(npy).astype(np.float64).squeeze()
    if a.ndim == 2 and a.shape[0] < a.shape[1]:
        a = a.T
    mono = a if a.ndim == 1 else a.mean(axis=1)
    out = {"shape": list(a.shape), "rate": rate, "seconds": r3(len(mono) / rate), "peak": r3(np.abs(a).max()),
           "clipped_share": float(np.mean(np.abs(a) >= 0.999)), "dc": float(mono.mean()),
           "rms_dbfs": r3(20 * np.log10(max(np.sqrt(np.mean(mono ** 2)), 1e-9)))}
    hop = rate // 2
    rms = [np.sqrt(np.mean(mono[i:i + rate] ** 2)) for i in range(0, max(len(mono) - rate, 1), hop)]
    out["quietest_s_dbfs"] = r3(20 * np.log10(max(min(rms), 1e-9)))
    out["loudest_s_dbfs"] = r3(20 * np.log10(max(max(rms), 1e-9)))
    spec = np.abs(np.fft.rfft(mono * np.hanning(len(mono)))) ** 2
    f = np.fft.rfftfreq(len(mono), 1 / rate)
    out["share_above_8k"] = r3(spec[f > 8000].sum() / max(spec.sum(), 1e-12))
    with tempfile.TemporaryDirectory() as d:
        w = os.path.join(d, "a.wav")
        write_wav(a, rate, w)
        err = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", w, "-af", "ebur128", "-f", "null", "-"],
                             capture_output=True, text=True).stderr
    m = re.findall(r"I:\s+(-?[\d.]+) LUFS", err)
    lra = re.findall(r"LRA:\s+(-?[\d.]+) LU", err)
    out["lufs"] = float(m[-1]) if m else None
    out["lra"] = float(lra[-1]) if lra else None
    return out


def write_wav(a, rate, out):
    a = np.asarray(a, dtype=np.float64).squeeze()
    if a.ndim == 2 and a.shape[0] < a.shape[1]:
        a = a.T
    pcm = np.rint(np.clip(a, -1, 1) * 32767).astype("<i2")
    with wave.open(out, "wb") as f:
        f.setnchannels(1 if pcm.ndim == 1 else pcm.shape[1])
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(pcm.tobytes())


def cmd_extra(a):
    dst, name, yuv, first, last = a[:5]
    if os.path.exists(dst) and any(json.loads(x)["clip"] == name for x in open(dst) if x.strip()):
        return
    v = np.memmap(yuv, np.uint8, "r").reshape(-1, H * 3 // 2, W)
    n = v.shape[0]
    yp, up, vp = planes(first)
    row = {"clip": name, "frames": n}
    at = [t for t in (24, 72, 120, 168, 216) if t < n]
    row["seams"] = seams(v, yp, at)

    # frame-to-frame series: whole frame, the two still windows, and the step of the frame mean
    whole, text, leaves, mean = np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n)
    prev = None
    for t in range(n):
        y = v[t, :H].astype(np.float32)
        mean[t] = y.mean()
        if prev is not None:
            d = np.abs(y - prev)
            whole[t], text[t], leaves[t] = d.mean(), win(d, TEXT).mean(), win(d, LEAVES).mean()
        prev = y
    still = (text + leaves) / 2
    step = np.abs(np.diff(mean, prepend=mean[0]))
    body = slice(24, n - 8)
    sp = spike(still, 4)
    top = [int(i) for i in np.argsort(sp[9:n - 8])[::-1][:3] + 9]
    phase = [float(still[24:][(np.arange(24, n) % 8) == p].mean()) for p in range(8)]
    worst = int(np.argmax(phase))
    row["joins"] = {"max": r3(sp[top[0]]), "frame": top[0], "top": [[t, r3(sp[t])] for t in top],
                    "p8": r3(phase[worst] / np.mean([x for i, x in enumerate(phase) if i != worst])), "p8_phase": worst,
                    "whole_max": r3(spike(whole, 4)[9:n - 8].max()), "whole_frame": int(np.argmax(spike(whole, 4)[9:n - 8])) + 9}
    row["text_pulse"] = r3(text[24:].max() / max(np.median(text[24:]), 1e-3))
    row["leaves_pulse"] = r3(leaves[24:].max() / max(np.median(leaves[24:]), 1e-3))
    row["start"] = {"motion_x": r3(whole[1:9].mean() / max(np.median(whole[body]), 1e-3)),
                    "still_x": r3(still[1:9].mean() / max(np.median(still[body]), 1e-3)), "flash": r3(step[1:9].max())}
    row["end"] = {"motion_x": r3(whole[n - 8:].mean() / max(np.median(whole[body]), 1e-3)),
                  "still_x": r3(still[n - 8:].mean() / max(np.median(still[body]), 1e-3)), "flash": r3(step[n - 8:].max())}
    row["mean_step"] = {"body_median": r3(np.median(step[body])), "body_max": r3(step[body].max()),
                        "body_max_frame": int(np.argmax(step[body])) + 24}
    if last != "-":
        yl, _, _ = planes(last)
        ye = v[n - 1, :H].astype(np.float32)
        mse = float(np.mean((ye - yl) ** 2))
        row["last"] = {"luma": r3(ye.mean() - yl.mean()), "detail": r3(lap(ye[16:-16, 16:-16]) / lap(yl[16:-16, 16:-16])),
                       "psnr": r3(10 * np.log10(255.0 ** 2 / max(mse, 1e-9))),
                       "luma_m8": r3(v[n - 9, :H].astype(np.float32).mean() - yl.mean())}

    def uv(t):
        u = v[t, H:H + H // 4].reshape(H // 2, W // 2).astype(np.float32)
        c = v[t, H + H // 4:].reshape(H // 2, W // 2).astype(np.float32)
        return [r3(u.mean() - up.mean()), r3(c.mean() - vp.mean())]
    frames = [t for t in (0, 8, 24, 96, 120, n - 1) if t < n]
    row["colour"] = {str(t): uv(t) for t in frames}
    row["luma_mean"] = {str(t): r3(mean[t] - yp.mean()) for t in frames}

    box = smooth_window(yp)
    row["smooth_window"] = list(box)
    band = {}
    for t in [t for t in (24, 96, 120) if t < n]:
        y = win(v[t, :H], box).astype(np.int16)
        s = np.lib.stride_tricks.sliding_window_view(y, (3, 3))
        band[str(t)] = {"flat_share": r3((s.max(axis=(2, 3)) == s.min(axis=(2, 3))).mean()), "levels": int(len(np.unique(y))),
                        "grain": r3(highpass(y).std())}
    row["banding"] = band
    crawl, prev = [], None
    for t in range(24, n, 2):
        hp = highpass(win(v[t, :H], box))
        if prev is not None:
            crawl.append(float(np.abs(hp - prev).mean()))
        prev = hp
    row["grain_crawl"] = r3(np.mean(crawl))
    if len(a) >= 7 and os.path.exists(a[5]):
        row["audio"] = audio(a[5], int(a[6]))
    with open(dst, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


def cmd_served(a):
    yuv, pic, out = a[:3]
    m = m5()
    v = np.fromfile(yuv, np.uint8).reshape(-1, H * 3 // 2, W)
    rgb = np.asarray(Image.open(pic).convert("RGB"), dtype=np.uint8)
    hold = m.ToneHold(rgb)
    hold(v)
    m.pin_first_frame(v, rgb, 4, m.SHARPEN_AMOUNT)
    m.encode(v, out + ".tmp.mp4", SERVED_VF)
    os.replace(out + ".tmp.mp4", out)
    print(json.dumps({"out": out, "tone_off": round(hold._off, 2), "tone_drift": round(hold._drift, 2), "pin": 4, "vf": SERVED_VF}))


def cmd_wav(a):
    write_wav(np.load(a[0]), int(a[1]), a[2])


def cmd_audcos(a):
    dst, label, x, y = a[:4]
    if os.path.exists(dst) and any(json.loads(r)["label"] == label for r in open(dst) if r.strip()):
        return
    p, q = np.load(x).astype(np.float64).ravel(), np.load(y).astype(np.float64).ravel()
    n = min(len(p), len(q))
    row = {"label": label, "a": x, "b": y, "samples": n,
           "cosine": round(float(np.dot(p[:n], q[:n]) / max(np.linalg.norm(p[:n]) * np.linalg.norm(q[:n]), 1e-12)), 5)}
    with open(dst, "a") as f:
        f.write(json.dumps(row) + "\n")
    print(json.dumps(row), flush=True)


if __name__ == "__main__":
    {"extra": cmd_extra, "served": cmd_served, "wav": cmd_wav, "audcos": cmd_audcos}[sys.argv[1]](sys.argv[2:])
