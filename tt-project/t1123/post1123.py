#!/usr/bin/env python3
"""post1123.py <label>: the crf 17 export and the strip of every clip the label's jobs have kept (host CPU).

For each <name>.json in /home/smarton/fasth3/data/t1123/out/<label>/ without clips/<name>.mp4 in the result folder:
the lossless frames are checked against the job's crc32, encoded with the task's one export line (24 fps, AAC 192k
stereo, no sharpen), the strip (0/25/50/75/100%) is cut from the export, and the lossless frames are deleted (the
data limit). It runs no measure and cuts no crop: crop1123.py and pair1123.sh do that once the cell's clean end is exported.
Run with `python -I` through tt-project/harness/bin/fasth3-cpu (the chain does)."""
import hashlib
import json
import os
import subprocess
import sys
import wave
import zlib
from pathlib import Path

import numpy as np

R = Path("/home/smarton/fasth3/data/t1123/out")
OUT = Path("/home/smarton/fasth3/private/lightx2v-10eros")
D = Path(__file__).resolve().parent
W, H, N, FPS = 1344, 768, 243, 24
X264 = "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv"
EXPORT = f"-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params {X264}"


def crc_file(path):
    crc = 0
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            crc = zlib.crc32(chunk, crc)
    return f"{crc:08x}"


def export(src, name, rec):
    raw, npy = src / f"{name}.yuv", src / f"{name}.aud.npy"
    assert rec["raw"]["shape"] == [N, H * 3 // 2, W] and rec["raw"]["dtype"] == "uint8", rec["raw"]
    assert raw.stat().st_size == N * H * 3 // 2 * W, raw.stat().st_size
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
    subprocess.run(["/usr/bin/ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{W}x{H}", "-r", str(FPS),
                    "-i", str(raw), "-i", str(wav), "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k", "-ac", "2",
                    *EXPORT.split(), "-threads", "4", str(tmp)], check=True, stdin=subprocess.DEVNULL)
    p = subprocess.run(["/usr/bin/ffprobe", "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries",
                        "stream=width,height,r_frame_rate,nb_read_frames", "-of", "csv=p=0", str(tmp)],
                       check=True, capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert p.stdout.strip().startswith(f"{W},{H},{FPS}/1,{N}"), p.stdout
    os.replace(tmp, clip)
    return clip, [raw, npy, wav]


def main(label):
    src = R / label
    (OUT / "clips").mkdir(parents=True, exist_ok=True)
    (OUT / "strips").mkdir(parents=True, exist_ok=True)
    for marker in sorted(src.glob("*.json")):
        name = marker.stem
        clip, strip = OUT / "clips" / f"{name}.mp4", OUT / "strips" / f"{name}.jpg"
        rec = json.loads(marker.read_text())
        try:
            scratch = []
            if not clip.exists():
                clip, scratch = export(src, name, rec)
                row = {k: rec.get(k) for k in ("name", "label", "job", "case", "prompt_kind", "seed", "forwards", "run_kind", "attention_mode",
                                               "attention", "pattern_ran", "lowres_first_steps_ran", "defaults", "weights", "adapter",
                                               "video_shift", "audio_shift", "video_sigmas", "audio_sigmas", "noise_sha256", "latent_sha256", "crc32", "audio_sha256",
                                               "render_s", "to_denoise_s", "step_s", "sections_s")}
                row.update(clip=str(clip), clip_sha256=hashlib.sha256(clip.read_bytes()).hexdigest()[:16], export=EXPORT + ", 24 fps, AAC 192k stereo")
                with open(OUT / "clips" / "index.jsonl", "a") as f:
                    f.write(json.dumps(row) + "\n")
            if not strip.exists():
                subprocess.run([sys.executable, "-I", str(D / "strip1123.py"), str(OUT / "strips"), str(clip)], check=True, stdin=subprocess.DEVNULL)
            assert clip.exists() and strip.exists(), (clip, strip)
            for f in scratch:
                f.unlink(missing_ok=True)
            print(f"POST1123 {name}: {clip} {strip}", flush=True)
        except Exception as e:  # one bad clip does not hold the others; its lossless frames stay
            print(f"POST1123 FAILED {name}: {type(e).__name__}: {e}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
