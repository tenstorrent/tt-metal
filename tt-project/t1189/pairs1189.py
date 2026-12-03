"""pairs1189.py <settle folder> <label folder> [<label folder> ...]

Playable clips and pairs of task #1189's device clips (CPU only; run through fasth3-cpu with python -I).
Per case (c4-s42, ex4-s44) of a label folder: each arm's clip alone with its sound, and one pair, fix off left and
fix on right, labelled, 1280 wide, the difference video (frame to frame, x8) under each colour video.
Export: x264 veryfast crf 17, no sharpen, from the job's lossless yuv frames; the pair and the PSNR are made from
the exported clips. In these clips forwards 2-4 start from the authors' saved states, so the arms differ little.
"""
import json
import subprocess
import sys
import wave
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

FFMPEG = "/usr/bin/ffmpeg"
X264 = ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p"]
W, H, FPS, RATE = 448, 256, 24, 32000
CASES = ("c4-s42", "ex4-s44")


def sound(stem, wav):
    a = np.load(f"{stem}.aud.npy").astype(np.float32).squeeze()
    if a.ndim == 2 and a.shape[0] < a.shape[1]:
        a = a.T
    a = (a.clip(-1, 1) * 32767).astype("<i2")
    with wave.open(str(wav), "wb") as f:
        f.setnchannels(1 if a.ndim == 1 else a.shape[1])
        f.setsampwidth(2)
        f.setframerate(RATE)
        f.writeframes(a.tobytes())


def export(stem, clip):
    wav = clip.with_suffix(".wav")
    sound(stem, wav)
    subprocess.run([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}",
                    "-framerate", str(FPS), "-i", f"{stem}.yuv", "-i", str(wav), *X264, "-c:a", "aac", "-b:a", "192k",
                    str(clip)], check=True)
    wav.unlink()


def decode(clip):
    raw = subprocess.run([FFMPEG, "-v", "error", "-i", str(clip), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)


def difference(frames):
    d = np.abs(np.diff(frames.astype(np.int16), axis=0)) * 8
    return np.concatenate([np.zeros_like(d[:1]), d]).clip(0, 255).astype(np.uint8)


def labelled(frame, text, width=640):
    high = round(frame.shape[0] * width / frame.shape[1] / 2) * 2
    band = Image.new("RGB", (width, 28), (0, 0, 0))
    ImageDraw.Draw(band).text((6, 8), text, fill=(255, 255, 255))
    body = np.asarray(Image.fromarray(frame).resize((width, high), Image.LANCZOS))
    return np.concatenate([np.asarray(band), body], axis=0)


def pair(left, right, names, clip):
    dl, dr = difference(left), difference(right)

    def sheet(i):
        top = np.concatenate([labelled(left[i], names[0]), labelled(right[i], names[1])], axis=1)
        low = np.concatenate([labelled(dl[i], "frame-to-frame difference x8"),
                              labelled(dr[i], "frame-to-frame difference x8")], axis=1)
        return np.concatenate([top, low], axis=0)

    first = sheet(0)
    proc = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s",
                             f"{first.shape[1]}x{first.shape[0]}", "-framerate", str(FPS), "-i", "pipe:0", *X264,
                             str(clip)], stdin=subprocess.PIPE)
    for i in range(min(len(left), len(right))):
        proc.stdin.write(sheet(i).tobytes())
    proc.stdin.close()
    if proc.wait():
        raise RuntimeError(f"pair export failed: {clip}")


def psnr(a, b):
    n = min(len(a), len(b))
    mse = ((a[:n].astype(np.float64) - b[:n].astype(np.float64)) ** 2).reshape(n, -1).mean(axis=1)
    per = 10 * np.log10(255.0 ** 2 / np.maximum(mse, 1e-12))
    return float(per.mean()), float(per.min()), int(per.argmin())


def main():
    out = Path(sys.argv[1])
    for sub in ("clips", "pairs"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    for folder in map(Path, sys.argv[2:]):
        label = folder.name
        rows = [json.loads(line) for line in (folder / "errs.jsonl").read_text().splitlines() if line.strip()]
        job = sorted({str(r.get("job")) for r in rows})
        for case in CASES:
            got = {}
            for arm in ("off", "on"):
                stem = folder / f"{label}-{case}-{arm}"
                if not (Path(f"{stem}.json").exists() and Path(f"{stem}.yuv").exists()):
                    print(f"{label} {case} {arm}: no clip at {stem}")
                    continue
                rec = json.loads(Path(f"{stem}.json").read_text())
                clip = out / "clips" / f"{label}.{case}.{arm}.mp4"
                export(stem, clip)
                got[arm] = (clip, decode(clip), str(rec.get("tree", "?"))[:12])
                print(f"{label} {case} {arm}: {clip} ({len(got[arm][1])} frames, tree {got[arm][2]})")
            if len(got) < 2:
                continue
            tail = f"blx04 job {','.join(job)}, 12-02, tree {got['on'][2]}; forwards 2-4 from the authors' states"
            clip = out / "pairs" / f"{label}.{case}.off-vs-on.mp4"
            pair(got["off"][1], got["on"][1], (f"{case} fix OFF | {tail}", f"{case} fix ON | {tail}"), clip)
            mean, low, at = psnr(got["off"][1], got["on"][1])
            print(f"{label} {case} pair: {clip}; off against on on the exports: PSNR mean {mean:.2f} dB, "
                  f"lowest {low:.2f} dB at frame {at}")


if __name__ == "__main__":
    main()
