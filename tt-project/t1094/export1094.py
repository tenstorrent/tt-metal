#!/usr/bin/env python3
"""t1094: the raw frames of a job folder -> a crc-checked lossless copy -> the one export of this task.

    python3 -I export1094.py <job out folder> <exports folder>

For every kept record of <out>/results.jsonl with raw frames: x264 qp 0 copy (<id>.qp0.mp4), decoded back and
compared by crc32 with the driver's own crc of the frames it wrote; only a matching copy frees the raw file. Then
the export every measure of this task reads: x264 veryfast crf 17 yuv420p, no sharpen, from the lossless copy,
with the clip's sound (aac) when the driver saved it. One line a clip in <exports>/index.jsonl; a rerun skips
what it holds. Exit 1 when a copy did not match (its raw frames stay).
"""
import json
import os
import subprocess
import sys
import wave
import zlib

import numpy as np

FF = "/usr/bin/ffmpeg"


def run(cmd):
    p = subprocess.run(cmd, capture_output=True)
    if p.returncode:
        raise RuntimeError(f"{cmd[0]} rc {p.returncode}: {p.stderr[-400:]!r}")
    return p.stdout


def main(out, exports):
    os.makedirs(exports, exist_ok=True)
    index = f"{exports}/index.jsonl"
    have = {json.loads(ln)["id"] for ln in open(index) if ln.strip()} if os.path.exists(index) else set()
    tag = os.path.basename(out.rstrip("/")).split("-", 1)[1]  # the weights file: v1tm025 or v1t
    bad = 0
    for line in open(f"{out}/results.jsonl"):
        r = json.loads(line)
        if not r.get("kept") or "crc32" not in r or r["name"].startswith("2s-"):  # 2s: the trilinear path check, not exported
            continue
        cid, raw = f"{tag}-{r['name']}", f"{out}/{r['name']}.yuv"
        if cid in have or not os.path.exists(raw):
            continue
        t, h32, w = r["raw"]["shape"]
        h, fps = h32 * 2 // 3, f"{r['fps']:g}"
        loss, tmp, clip = f"{exports}/{cid}.qp0.mp4", f"{exports}/{cid}.tmp.mp4", f"{exports}/{cid}.mp4"
        run([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", fps, "-i", raw,
             "-c:v", "libx264", "-preset", "veryfast", "-qp", "0", "-pix_fmt", "yuv420p", "-threads", "4", "-an", tmp])
        back = run([FF, "-v", "error", "-threads", "4", "-i", tmp, "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"])
        crc = f"{zlib.crc32(back):08x}"
        rec = {"id": cid, "name": r["name"], "file": tag, "frames": t, "width": w, "height": h, "fps": r["fps"],
               "crc32": r["crc32"], "job": r.get("job")}
        if crc != r["crc32"] or len(back) != t * h32 * w:
            bad += 1
            os.remove(tmp)
            print(f"{cid}: lossless copy crc {crc} is not the frames' {r['crc32']}: raw kept", flush=True)
            continue
        del back
        os.replace(tmp, loss)
        sound = []
        aud = f"{out}/{r['name']}.aud.npy"
        if os.path.exists(aud):
            x = np.load(aud)
            x = x.T if x.ndim == 2 and x.shape[0] <= 8 else x.reshape(len(x), -1)
            pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2")
            with wave.open(f"{exports}/{cid}.wav", "wb") as f:
                f.setnchannels(pcm.shape[1])
                f.setsampwidth(2)
                f.setframerate(int(r.get("sampling_rate", 48000)))
                f.writeframes(pcm.tobytes())
            sound = ["-i", f"{exports}/{cid}.wav"]
        run([FF, "-v", "error", "-y", "-i", loss, *sound, "-map", "0:v", *(["-map", "1:a", "-c:a", "aac", "-b:a", "192k"] if sound else ["-an"]),
             "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-threads", "4", tmp])
        os.replace(tmp, clip)
        os.remove(raw)
        rec.update(lossless=loss, clip=clip, export="x264 veryfast crf 17 yuv420p, no sharpen, from the lossless copy",
                   bytes=os.path.getsize(clip))
        with open(index, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(f"{cid}: lossless copy matches ({crc}), export {rec['bytes']} bytes", flush=True)
    print(f"exports of {out}: {bad} bad", flush=True)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
