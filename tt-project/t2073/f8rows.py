"""Task 2073, step 4 (Flash at 8 forwards): frame and word-window rows of the arms, from files only.

  f8rows.py frames <out.json> <sheet.png> <first.png> <last.png> <label>=<mp4> ...
      frame 0 against the first picture and the last frame against the last picture (PSNR, dB; the picture resized to the
      clip's size with Lanczos when it differs), and a contact sheet of frames 0 / middle / last.
  f8rows.py words <out.json> <listen dir> <rows.jsonl[,rows.jsonl...]> <label>=<wav> ...
      the windows of the words make / carrots / instantly, placed by the recognizer's word times around its word "grow"
      (make = the word two before, carrots = the word before, instantly = the word after; the text judges no word):
      level of the mid channel (dB re full scale), share of 10 ms hops that are voiced and their median f0
      (autocorrelation, 70-500 Hz, 40 ms frames, voiced when the normalised peak is over 0.45), and the raw cut of the
      stereo wav (50 ms each side) as a listening copy.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np


def _frames(mp4):
    p = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=width,height,nb_frames",
            "-of",
            "csv=p=0",
            mp4,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    w, h, n = (int(x) for x in p.stdout.strip().split(",")[:3])
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", mp4, "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
        capture_output=True,
        check=True,
    ).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)


def _psnr(a, b):
    mse = float(np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2))
    return round(10 * np.log10(255.0**2 / mse), 2) if mse else float("inf")


def frames(out, sheet, first, last, pairs):
    from PIL import Image

    rows, tiles = {}, []
    for label, mp4 in pairs:
        f = _frames(mp4)
        h, w = f.shape[1:3]
        pic = [np.asarray(Image.open(p).convert("RGB").resize((w, h), Image.LANCZOS)) for p in (first, last)]
        rows[label] = {
            "frames": len(f),
            "frame0_vs_first_psnr": _psnr(f[0], pic[0]),
            "last_vs_last_psnr": _psnr(f[-1], pic[1]),
            "frame0_vs_last_psnr": _psnr(f[0], pic[1]),
            "last_vs_first_psnr": _psnr(f[-1], pic[0]),
        }
        tiles.append(np.concatenate([f[0][::3, ::3], f[len(f) // 2][::3, ::3], f[-1][::3, ::3]], axis=1))
    Image.fromarray(np.concatenate(tiles, axis=0)).save(sheet)
    Path(out).write_text(json.dumps(rows, indent=1))
    for k, v in rows.items():
        print(k, json.dumps(v))


def _f0(x, rate):
    n, hop, lo, hi = int(0.04 * rate), int(0.01 * rate), int(rate / 500), int(rate / 70)
    f0s, total = [], 0
    for i in range(0, max(1, len(x) - n), hop):
        seg = x[i : i + n] - np.mean(x[i : i + n])
        total += 1
        e = float(np.dot(seg, seg))
        if e < 1e-6 * n:
            continue
        ac = np.correlate(seg, seg, "full")[n - 1 :] / e
        k = lo + int(np.argmax(ac[lo:hi]))
        if ac[k] > 0.45:
            f0s.append(rate / k)
    return (round(len(f0s) / total, 2) if total else 0.0), (round(float(np.median(f0s)), 1) if f0s else None)


def words(out, listen, rows_files, pairs):
    import soundfile as sf

    recs = {}
    for rf in rows_files.split(","):
        for line in Path(rf).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                recs[r["label"]] = r
    res = {}
    for label, wav in pairs:
        x, rate = sf.read(wav, dtype="float32", always_2d=True)
        ws = recs[label]["words"]
        clean = ["".join(c for c in w[0].lower() if c.isalpha()) for w in ws]
        if "grow" not in clean:
            res[label] = {"error": "the recognizer's text has no word 'grow'", "text": recs[label].get("text")}
            continue
        g = clean.index("grow")
        res[label] = {}
        for name, i in (("make", g - 2), ("carrots", g - 1), ("instantly", g + 1)):
            if not 0 <= i < len(ws):
                continue
            t0, t1 = max(0.0, ws[i][1] - 0.05), ws[i][2] + 0.05
            cut = x[int(t0 * rate) : int(t1 * rate)]
            mid = cut.mean(axis=1)
            share, f0 = _f0(mid, rate)
            f = Path(listen) / f"{label}-{name}-{t0:.2f}-{t1:.2f}.wav"
            sf.write(f, cut, rate, subtype="PCM_16")
            res[label][name] = {
                "recognizer_word": ws[i][0],
                "prob": ws[i][3],
                "t0": round(t0, 2),
                "t1": round(t1, 2),
                "level_db": round(10 * np.log10(float(np.mean(mid**2)) + 1e-12), 1),
                "peak": round(float(np.abs(cut).max()), 3),
                "voiced_share": share,
                "f0_hz": f0,
                "copy": str(f),
            }
            print(label, name, json.dumps({k: v for k, v in res[label][name].items() if k != "copy"}))
    Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    pairs = lambda a: [tuple(s.split("=", 1)) for s in a]
    if sys.argv[1] == "frames":
        frames(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], pairs(sys.argv[6:]))
    else:
        words(sys.argv[2], sys.argv[3], sys.argv[4], pairs(sys.argv[5:]))
