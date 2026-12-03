#!/usr/bin/env python3
"""post1200.py --export <label>: export of task #1200's kept clip (host CPU, through fasth3-cpu, python -I).

From tt-project/t1177/post1177.py's export step. For each <name>.json in /home/smarton/fasth3/data/t1200/out/<label>/
without <name>.mp4 in the result folder /home/smarton/fasth3/private/sulphur3/hf8-cause/: the lossless frames are
checked against the job's crc32 and encoded with the one export line (x264 veryfast crf 17, 24 fps, AAC 192k stereo,
no sharpen: the served stream recipe); the job's record goes into index.jsonl there, with the clip's sha256.
The lossless frames stay until the task's hand-off (nothing is deleted here). Writes only under the result folder
and the label's own folder (the .wav)."""
import hashlib
import json
import os
import subprocess
import sys
import wave
import zlib
from pathlib import Path

import numpy as np

R = Path("/home/smarton/fasth3/data/t1200/out")
OUT = Path("/home/smarton/fasth3/private/sulphur3/hf8-cause")
W, H, FPS = 1344, 768, 24
X264 = "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv"
EXPORT = f"-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params {X264}"
FF, FP = "/usr/bin/ffmpeg", "/usr/bin/ffprobe"


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL, **kw)


def crc_file(path):
    crc = 0
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            crc = zlib.crc32(chunk, crc)
    return f"{crc:08x}"


def export(src, name, rec):
    raw, npy = src / f"{name}.yuv", src / f"{name}.aud.npy"
    n = int(rec["raw"]["shape"][0])
    assert rec["raw"]["shape"] == [n, H * 3 // 2, W] and rec["raw"]["dtype"] == "uint8", rec["raw"]
    assert raw.stat().st_size == n * H * 3 // 2 * W, raw.stat().st_size
    assert crc_file(raw) == rec["crc32"], "the lossless frames do not match the job's crc32"
    x = np.load(npy, allow_pickle=False).astype(np.float32)
    x = x.T if x.ndim == 2 and x.shape[0] <= 8 else x.reshape(len(x), -1)
    pcm = (np.clip(x, -1.0, 1.0) * 32767.0).astype("<i2")
    wav = src / f"{name}.wav"
    with wave.open(str(wav), "wb") as f:
        f.setnchannels(pcm.shape[1])
        f.setsampwidth(2)
        f.setframerate(int(rec["sampling_rate"]))
        f.writeframes(pcm.tobytes())
    clip, tmp = OUT / f"{name}.mp4", OUT / f".{name}.tmp.mp4"
    run([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", str(FPS), "-i", str(raw), "-i", str(wav),
         "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k", "-ac", "2", *EXPORT.split(), "-threads", "4", str(tmp)])
    p = run([FP, "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames",
             "-of", "csv=p=0", str(tmp)], capture_output=True, text=True)
    assert p.stdout.strip().startswith(f"{W},{H},{FPS}/1,{n}"), p.stdout
    os.replace(tmp, clip)
    return clip


def main():
    assert len(sys.argv) == 3 and sys.argv[1] == "--export", sys.argv
    src = R / sys.argv[2]
    OUT.mkdir(parents=True, exist_ok=True)
    for marker in sorted(src.glob("*.json"), key=lambda p: p.stat().st_mtime):
        name = marker.stem
        clip = OUT / f"{name}.mp4"
        try:
            if not clip.exists():
                rec = json.loads(marker.read_text())
                clip = export(src, name, rec)
                row = dict(rec, clip=str(clip), clip_sha256=hashlib.sha256(clip.read_bytes()).hexdigest()[:16], export=EXPORT + ", 24 fps, AAC 192k stereo")
                with open(OUT / "index.jsonl", "a") as f:
                    f.write(json.dumps(row) + "\n")
            print(f"POST1200 {name}: {clip}", flush=True)
        except Exception as e:  # the lossless frames stay
            print(f"POST1200 FAILED {name}: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main()
