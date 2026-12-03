#!/usr/bin/env python3
"""post1239.py --export <label>: export and strip of task #1239's clips (a copy of task #1187's post1187.py) (host CPU, through fasth3-cpu).

Written before any clip of the task existed. For each <name>.json in /home/smarton/fasth3/data/t1239/out/<label>/
without clips/<name>.mp4 in the result folder: the lossless frames are checked against the job's crc32, encoded with the
one export line (x264 veryfast crf 17, 24 fps, AAC 192k stereo, no sharpen), the strip (0/25/50/75/100%) is cut from the
export, a row goes to clips/index.jsonl and the lossless frames are deleted. The export half of task #1140's
post1140.py, with this task's folders. Run with `python -I` from another directory than the clips."""
import hashlib
import json
import os
import re
import subprocess
import sys
import wave
import zlib
from pathlib import Path

import numpy as np

R = Path("/home/smarton/fasth3/data/t1239/out")
OUT = Path("/home/smarton/fasth3/private/sulphur3/tip-vs-main")
ARM_OF = {"de": "A", "lm": "M"}  # the driver's arm token -> the arm letter of RULE-TVM.txt and stop1239.py
STRIP = Path(__file__).resolve().parent.parent / "t1140" / "strip1140.py"
W, H, FPS = 1344, 768, 24
X264 = "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv"
EXPORT = f"-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params {X264}"
FF, FP = "/usr/bin/ffmpeg", "/usr/bin/ffprobe"
NAME = re.compile(r"^s3-ex4s-10-f49-(de|lm)-s(\d+)$")
KEEP = ("name", "label", "job", "case", "kind", "seconds", "seed", "forwards", "mode", "arm_env", "size", "frames", "prompt_sha256",
        "weights", "pattern_ran", "lowres_forwards", "sol_schedule", "noise_sha256", "latent_sha256", "crc32", "audio_sha256",
        "render_s", "to_denoise_s", "step_s", "sections_s", "warnings", "tree", "num_inference_steps", "video_shift", "audio_shift",
        "load_env", "load_switches", "applied", "variant", "host", "rendered")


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
    clip, tmp = OUT / "clips" / f"{name}.mp4", OUT / "clips" / f".{name}.tmp.mp4"
    run([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", str(FPS), "-i", str(raw), "-i", str(wav),
         "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k", "-ac", "2", *EXPORT.split(), "-threads", "4", str(tmp)])
    p = run([FP, "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames",
             "-of", "csv=p=0", str(tmp)], capture_output=True, text=True)
    assert p.stdout.strip().startswith(f"{W},{H},{FPS}/1,{n}"), p.stdout
    os.replace(tmp, clip)
    return clip, [raw, npy, wav]


def export_label(label):
    src = R / label
    for d in ("clips", "strips"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    for marker in sorted(src.glob("*.json"), key=lambda p: p.stat().st_mtime):
        name = marker.stem
        if not NAME.match(name):
            continue
        clip, strip = OUT / "clips" / f"{name}.mp4", OUT / "strips" / f"{name}.jpg"
        rec = json.loads(marker.read_text())
        try:
            scratch = []
            if not clip.exists():
                clip, scratch = export(src, name, rec)
                row = {k: rec.get(k) for k in KEEP}
                row.update(arm=ARM_OF[rec["mode"]], vae_encoder_dtype=rec.get("vae_encoder_dtype"), vae_encoder_leaves=rec.get("vae_encoder_leaves"),
                           commit=rec.get("commit"), clip=str(clip), clip_sha256=hashlib.sha256(clip.read_bytes()).hexdigest()[:16],
                           export=EXPORT + ", 24 fps, AAC 192k stereo")
                with open(OUT / "clips" / "index.jsonl", "a") as f:
                    f.write(json.dumps(row) + "\n")
            if not strip.exists():
                run([sys.executable, "-I", str(STRIP), str(OUT / "strips"), str(clip)], stdout=subprocess.DEVNULL)
            assert clip.exists() and strip.exists(), (clip, strip)
            for f in scratch:
                f.unlink(missing_ok=True)
            print(f"POST1239 {name}: {clip}", flush=True)
        except Exception as e:  # one bad clip does not hold the others; its lossless frames stay
            print(f"POST1239 FAILED {name}: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    assert len(sys.argv) == 3 and sys.argv[1] == "--export", "usage: post1239.py --export <label>"
    export_label(sys.argv[2])
