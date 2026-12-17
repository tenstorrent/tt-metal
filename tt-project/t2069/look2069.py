#!/usr/bin/env python3
"""Task 2069: the look files and signal rows of one pair (control and one arm, seed 42), from the job's raw files.

  fasth3-cpu python look2069.py <job out dir> <arm> <private dir>

Reads <out>/frames/<name>.yuv (yuv420p 1344x768, the frames as the device decoded them), <name>.audio.npy and
<name>.wav. Writes into <private dir>:
  raw-frames/<name>-f<NNN>-luma.png   the luma plane of frames 14-20 and 31-37, exact values
  look/<place>-f<a>-<b>.png           what I look at: per column one frame; rows control still, control |f - f-1| x8,
                                      arm still, arm |f - f-1| x8 (crop enlarged with nearest neighbour)
  listen/<name>-4.20-8.65s.wav        the samples 4.20-8.65 s of the raw wav, copied unchanged
  rows-look.json                      flicker rows of the two places and sound signal rows (no listen, no verdict)
"""
import json
import sys
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

W, H, N = 1344, 768, 243
PLACES = {"rail": (1190, 219, 136, 42), "reel": (620, 428, 61, 34)}  # x, y, w, h (price rail, hose reel)
WINDOWS = ((15, 19), (32, 36))
SR = 32000
T0, T1 = 4.20, 8.65


def luma(path):
    m = np.memmap(path, dtype=np.uint8, mode="r", shape=(N, H * 3 // 2, W))
    return m[:, :H, :]


def crop(y, n, box):
    x, t, w, h = box
    return y[n, t : t + h, x : x + w].astype(np.int16)


def big(a, k):
    return np.repeat(np.repeat(np.clip(a, 0, 255).astype(np.uint8), k, axis=0), k, axis=1)


def sheet(ys, names, place, a, b, out):
    box = PLACES[place]
    k = 3 if box[2] > 100 else 6
    cw, ch = box[2] * k, box[3] * k
    cols = list(range(a, b + 1))
    img = Image.new("L", (cw * len(cols) + 8 * (len(cols) - 1), (ch + 14) * 4), 0)
    d = ImageDraw.Draw(img)
    row = 0
    for y, name in zip(ys, names):
        for kind in ("still", "|f - f-1| x8"):
            for c, n in enumerate(cols):
                cell = crop(y, n, box) if kind == "still" else np.abs(crop(y, n, box) - crop(y, n - 1, box)) * 8
                img.paste(Image.fromarray(big(cell, k)), (c * (cw + 8), row * (ch + 14) + 14))
                d.text((c * (cw + 8) + 2, row * (ch + 14) + 1), f"{name} f{n} {kind}", fill=255)
            row += 1
    img.save(out)


def flicker(y, box):
    x, t, w, h = box
    r = y[:, t : t + h, x : x + w].astype(np.int16)
    return np.abs(r[1:] - r[:-1]).mean(axis=(1, 2))  # d[i] is the change into frame i + 1


def flicker_row(d):
    top = np.argsort(d)[::-1][:8] + 1
    by17 = d[np.arange(16, len(d), 17)]  # the change into frames 17, 34, 51, ...
    rest = np.delete(d, np.arange(16, len(d), 17))
    return {
        "mean_from_f24": round(float(d[23:].mean()), 3),
        "median": round(float(np.median(d)), 3),
        "into_f17_34_51_etc_mean": round(float(by17.mean()), 3),
        "other_frames_mean": round(float(rest.mean()), 3),
        "f15_19": [round(float(v), 2) for v in d[14:19]],
        "f32_36": [round(float(v), 2) for v in d[31:36]],
        "top8_frames": [[int(n), round(float(d[n - 1]), 2)] for n in top],
    }


def db(v):
    return round(float(20 * np.log10(max(v, 1e-9))), 2)


def band(x, lo, hi):
    f = np.fft.rfft(x)
    fr = np.fft.rfftfreq(len(x), 1 / SR)
    f[(fr < lo) | (fr > hi)] = 0
    return np.fft.irfft(f, len(x))


def sound_row(a):
    left, right = a[0].astype(np.float64), a[1].astype(np.float64)
    mid, side = (left + right) / 2, (left - right) / 2
    rms = lambda v: float(np.sqrt((v * v).mean()))
    fr = mid[: len(mid) // 640 * 640].reshape(-1, 640)  # 20 ms
    e = np.sqrt((fr * fr).mean(axis=1))
    s, t = int(T0 * SR), int(T1 * SR)
    return {
        "peak": round(float(np.abs(a).max()), 4),
        "samples_at_full_scale": int((np.abs(a) >= 0.999).sum()),
        "rms_dbfs": db(rms(mid)),
        "rms_dbfs_4.20_8.65s": db(rms(mid[s:t])),
        "side_over_mid_db": round(db(rms(side)) - db(rms(mid)), 2),
        "side_over_mid_db_voice_band_300_3400": round(
            db(rms(band(side, 300, 3400))) - db(rms(band(mid, 300, 3400))), 2
        ),
        "left_right_corr": round(float(np.corrcoef(left, right)[0, 1]), 4),
        "noise_floor_dbfs_p10_of_20ms": db(float(np.percentile(e, 10))),
        "loud_frames_dbfs_p90_of_20ms": db(float(np.percentile(e, 90))),
    }


def cos(a, b):
    a, b = a.ravel().astype(np.float64), b.ravel().astype(np.float64)
    return round(float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12)), 4)


def main():
    out, arm, priv = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    names = [f"control-s42", f"{arm}-s42"]
    for sub in ("raw-frames", "look", "listen"):
        (priv / sub).mkdir(parents=True, exist_ok=True)
    ys = [luma(out / "frames" / f"{n}.yuv") for n in names]
    rows = {"frames": {}, "sound": {}, "files": {}}
    for y, name in zip(ys, names):
        for a, b in WINDOWS:
            for n in range(a - 1, b + 2):
                Image.fromarray(np.ascontiguousarray(y[n])).save(priv / "raw-frames" / f"{name}-f{n:03d}-luma.png")
        rows["frames"][name] = {p: flicker_row(flicker(y, box)) for p, box in PLACES.items()}
    for place in PLACES:
        for a, b in WINDOWS:
            sheet(ys, names, place, a, b, priv / "look" / f"{place}-f{a}-{b}.png")
    aud = [np.load(out / f"{n}.audio.npy") for n in names]
    for a, name in zip(aud, names):
        rows["sound"][name] = sound_row(a)
        with wave.open(str(out / f"{name}.wav")) as w:
            p = w.getparams()
            w.setpos(int(T0 * p.framerate))
            data = w.readframes(int((T1 - T0) * p.framerate))
        with wave.open(str(priv / "listen" / f"{name}-4.20-8.65s.wav"), "wb") as w:
            w.setparams(p)
            w.writeframes(data)
    s, t = int(T0 * SR), int(T1 * SR)
    rows["sound"]["arm_against_control"] = {
        "waveform_cosine": cos(aud[0], aud[1]),
        "waveform_cosine_4.20_8.65s": cos(aud[0][:, s:t], aud[1][:, s:t]),
    }
    lat = [out / f"{n}.audio-latents.npz" for n in names]
    if all(p.exists() for p in lat):
        za, zb = (np.load(p) for p in lat)
        rows["sound"]["arm_against_control"]["final_audio_latents_cosine"] = {
            k: cos(za[k], zb[k]) for k in za.files if k in zb.files and za[k].shape == zb[k].shape
        }
    (priv / "rows-look.json").write_text(json.dumps(rows, indent=1))
    print(json.dumps(rows))


main()
