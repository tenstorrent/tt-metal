#!/usr/bin/env python3
"""t1108: the CPU side of one arm's clips (run through fasth3-cpu, python -I).

  post1108.py export <job out folder> <output folder>   every kept clip with raw frames: the served stream recipe
      (x264 veryfast crf 17, no sharpen, yuv420p, with the clip's own sound) from the lossless frames, into
      <output folder>/clips/<clip>.mp4; one line a clip in clips/index.jsonl. A rerun skips what it holds.
  post1108.py strips <output folder> <clip>...          per clip, from its export: strips/<clip>.jpg, the frames at
      0/25/50/75/100% side by side, and strips/look/<clip>.jpg, the frames at 0/50/100% one under another (larger).
  post1108.py sheet <output folder>                     per seed: strips/sheet-s<seed>.jpg, every arm's strip that is
      there, one under another, each with its name.
"""
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

FF = "/usr/bin/ffmpeg"
ARMS = (("m025", "Mystic 0.25, 8 forwards"), ("v1t", "10Eros-Max Turbo, 8 forwards"), ("hf", "HyperFlow, 8 forwards"), ("lx", "LightX2V, 4 forwards"))
MARKS = (0.0, 0.25, 0.5, 0.75, 1.0)


def export(out, dest):
    out, clips = Path(out), Path(dest) / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    index = clips / "index.jsonl"
    have = {}
    if index.exists():
        for line in index.read_text().splitlines():
            r = json.loads(line)
            if r.get("ok"):
                have[r["clip"]] = r
    recs = {}
    for line in (out / "results.jsonl").read_text().splitlines() if (out / "results.jsonl").exists() else []:
        r = json.loads(line)
        recs[r["clip"]] = r  # the last record of a name is the kept one
    bad = 0
    for name, r in recs.items():
        raw, wav, dst = out / "frames" / f"{name}.yuv", out / "frames" / f"{name}.audio.npy", clips / f"{name}.mp4"
        if name in have and dst.exists() and have[name]["frames_sha256"] == r["frames_sha256"]:
            continue
        if not raw.exists():
            print(f"post1108: {name}: no raw frames", flush=True)
            bad += 1
            continue
        t, h32, w = r["frames_shape"]
        h = h32 * 2 // 3
        if raw.stat().st_size != t * h32 * w:
            print(f"post1108: {name}: raw frames are {raw.stat().st_size} bytes, not {t * h32 * w}", flush=True)
            bad += 1
            continue
        cmd = [FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", str(int(r["fps"])), "-i", str(raw)]
        pcm, sound = out / "frames" / f"{name}.f32le.tmp", None
        if wav.exists():
            a = np.load(wav).astype(np.float32)
            a = a.reshape(1, -1) if a.ndim == 1 else a.reshape(-1, a.shape[-1])
            a = a if a.shape[0] <= 8 else a.T  # channels first
            np.ascontiguousarray(a.T).tofile(pcm)
            sound = {"channels": int(a.shape[0]), "samples": int(a.shape[1]), "rate": int(r["sampling_rate"])}
            cmd += ["-f", "f32le", "-ar", str(sound["rate"]), "-ac", str(sound["channels"]), "-i", str(pcm)]
        cmd += ["-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-threads", "4"]
        # the sound is cut to the picture's length, never the picture to the sound's
        cmd += ["-c:a", "aac", "-b:a", "192k", "-t", f"{(t + 0.5) / float(r['fps']):.6f}"] if sound else ["-an"]
        tmp = clips / f"{name}.tmp.mp4"
        rc = subprocess.run(cmd + ["-movflags", "+faststart", str(tmp)]).returncode
        pcm.unlink(missing_ok=True)
        n = 0
        if rc == 0:
            p = subprocess.run(["/usr/bin/ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                                "stream=nb_read_packets", "-of", "csv=p=0", str(tmp)], capture_output=True, text=True)  # fmt: skip
            n = int(p.stdout.strip() or 0)
        ok = rc == 0 and n == t
        row = {"clip": name, "ok": ok, "frames": n, "size": [w, h], "fps": r["fps"], "sound": sound, "from": str(raw),
               "frames_sha256": r["frames_sha256"], "export": "x264 veryfast crf 17, no sharpen, yuv420p, aac 192k",
               "bytes": tmp.stat().st_size if tmp.exists() else 0}  # fmt: skip
        if ok:
            tmp.replace(dst)
        else:
            tmp.unlink(missing_ok=True)
            bad += 1
        with index.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"post1108: {name}: {'ok' if ok else f'FAILED rc {rc} frames {n} of {t}'} {row['bytes'] >> 10} KB", flush=True)
    print(f"post1108: {len(recs)} clips on record, {bad} bad", flush=True)
    return 1 if bad else 0


def grab(mp4, size):
    """The frames at MARKS of the clip, RGB, scaled to size."""
    p = subprocess.run(["/usr/bin/ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                        "stream=nb_read_packets", "-of", "csv=p=0", str(mp4)], capture_output=True, text=True)  # fmt: skip
    n = int(p.stdout.strip())
    idx = [min(n - 1, int(round(m * (n - 1)))) for m in MARKS]
    sel = "+".join(f"eq(n\\,{i})" for i in idx)
    w, h = size
    raw = subprocess.run([FF, "-v", "error", "-i", str(mp4), "-vf", f"select={sel},scale={w}:{h}:flags=bicubic", "-vsync", "0",
                          "-f", "rawvideo", "-pix_fmt", "rgb24", "-threads", "4", "pipe:1"], capture_output=True).stdout  # fmt: skip
    a = np.frombuffer(raw, np.uint8).reshape(-1, h, w, 3)
    if len(a) != len(idx):
        raise RuntimeError(f"{mp4}: {len(a)} frames of {len(idx)}")
    return [Image.fromarray(x) for x in a], idx, n


def strips(dest, names):
    dest = Path(dest)
    (dest / "strips" / "look").mkdir(parents=True, exist_ok=True)
    bad = 0
    for name in names:
        mp4 = dest / "clips" / f"{name}.mp4"
        try:
            fr, idx, n = grab(mp4, (672, 384))
            strip = Image.new("RGB", (672 * 5, 384 + 22), "black")
            d = ImageDraw.Draw(strip)
            for i, (im, k, m) in enumerate(zip(fr, idx, MARKS)):
                strip.paste(im, (672 * i, 22))
                d.text((672 * i + 6, 5), f"{name}  {int(m * 100)}%  frame {k} of {n}", fill="white")
            strip.save(dest / "strips" / f"{name}.jpg", quality=90)
            big, _, _ = grab(mp4, (1008, 576))
            look = Image.new("RGB", (1008, 576 * 3), "black")
            for i, k in enumerate((0, 2, 4)):
                look.paste(big[k], (0, 576 * i))
            look.save(dest / "strips" / "look" / f"{name}.jpg", quality=88)
            print(f"post1108: strip {name}: frames {idx} of {n}", flush=True)
        except Exception as e:  # noqa: BLE001 - one bad clip does not stop the others
            print(f"post1108: strip {name} FAILED: {type(e).__name__}: {e}", flush=True)
            bad += 1
    return 1 if bad else 0


def sheet(dest):
    dest = Path(dest)
    for seed in (42, 43, 44):
        rows = [(label, dest / "strips" / f"main-{arm}-ex4-s{seed}.jpg") for arm, label in ARMS]
        rows = [(label, Image.open(p)) for label, p in rows if p.exists()]
        if not rows:
            continue
        w = rows[0][1].width
        out = Image.new("RGB", (w, sum(im.height + 24 for _, im in rows)), "black")
        d, y = ImageDraw.Draw(out), 0
        for label, im in rows:
            d.text((6, y + 6), f"tt-metal main, case ex4 (hedgehog), start frame only, seed {seed}: {label}", fill="yellow")
            out.paste(im, (0, y + 24))
            y += im.height + 24
        out.save(dest / "strips" / f"sheet-s{seed}.jpg", quality=90)
        print(f"post1108: sheet-s{seed}.jpg: {len(rows)} arms", flush=True)
    return 0


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "export":
        sys.exit(export(sys.argv[2], sys.argv[3]))
    if mode == "strips":
        sys.exit(strips(sys.argv[2], sys.argv[3:]))
    if mode == "sheet":
        sys.exit(sheet(sys.argv[2]))
    sys.exit(f"unknown mode {mode}")
