#!/usr/bin/env python3
"""post1125.py <label> | --pair LEFT.mp4 RIGHT.mp4 TEXT_LEFT TEXT_RIGHT OUT.mp4: export and pairs of task #1125 (host
CPU, through fasth3-cpu).

<label>: for each <name>.json in /home/smarton/fasth3/data/t1125/out/<label>/ without clips/<name>.mp4 in the result
folder: the lossless frames are checked against the job's crc32, encoded with the one export line (x264 veryfast crf 17,
24 fps, AAC 192k stereo, no sharpen), the strip (0/25/50/75/100%) is cut from the export and the lossless frames are
deleted. clips/index.jsonl gets the clip's row: what ran (sampler, sigma lists, attention pattern, the speed defaults
still on) and the seconds of each forward and section as the job has them.
--pair: one playable side-by-side clip, the reference left, labelled, 1280 px wide, the right clip's sound.
Temporal crops are cut by TOOL/crops.py in the result folder, on regions picked by eye as RULE.txt there says.
Run with `python -I` from another directory than the clips."""
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import wave
import zlib
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

R = Path("/home/smarton/fasth3/data/t1125/out")
OUT = Path("/home/smarton/fasth3/private/turbo-sampler")
D = Path(__file__).resolve().parent
W, H, FPS = 1344, 768, 24
X264 = "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv"
EXPORT = f"-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params {X264}"
FF, FP = "/usr/bin/ffmpeg", "/usr/bin/ffprobe"
# .r/.rd/.rb: twins of the ComfyUI reference, at their own size; .b/.rb: the four speed defaults switched back; .L: the landing head
NAME = re.compile(r"^(v1t|m025)(\.(rd?|b|rb|L))?-(ex1|ex4|ex4i|alley|c4r|ex4r)-(10|r)-f(\d+)-([elgctknp])-s(\d+)$")
KEEP = ("name", "label", "job", "case", "kind", "seconds", "seed", "forwards", "mode", "arm_env", "arm_sinks", "size", "frames", "prompt_sha256",
        "weights", "pattern_ran", "lowres_forwards", "lowres_latent", "sol_schedule", "sol_asked", "ring_matmul_lofi", "noise_sha256",
        "latent_sha256", "crc32", "audio_sha256", "render_s", "to_denoise_s", "step_s", "sections_s", "warnings", "attention_log", "sampler",
        "video_sigmas", "audio_sigmas", "step_cache", "decode_profile", "frame_files", "num_inference_steps")


def run(cmd, **kw):
    return subprocess.run(cmd, check=True, stdin=subprocess.DEVNULL, **kw)


def font(sz):
    for p in ("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        if os.path.exists(p):
            return ImageFont.truetype(p, sz)
    return ImageFont.load_default()


def crc_file(path):
    crc = 0
    with open(path, "rb") as f:
        while chunk := f.read(1 << 24):
            crc = zlib.crc32(chunk, crc)
    return f"{crc:08x}"


def export(src, name, rec):
    raw, npy = src / f"{name}.yuv", src / f"{name}.aud.npy"
    n, tall, w = (int(v) for v in rec["raw"]["shape"])
    h = tall * 2 // 3
    assert rec["raw"]["dtype"] == "uint8" and tall == h * 3 // 2 and ((w, h) == (W, H) or rec.get("reference")), rec["raw"]
    assert raw.stat().st_size == n * tall * w, raw.stat().st_size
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
    run([FF, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "yuv420p", "-s", f"{w}x{h}", "-r", str(FPS), "-i", str(raw), "-i", str(wav),
         "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "192k", "-ac", "2", *EXPORT.split(), "-threads", "4", str(tmp)])
    p = run([FP, "-v", "error", "-select_streams", "v:0", "-count_frames", "-show_entries", "stream=width,height,r_frame_rate,nb_read_frames",
             "-of", "csv=p=0", str(tmp)], capture_output=True, text=True)
    assert p.stdout.strip().startswith(f"{w},{h},{FPS}/1,{n}"), p.stdout
    os.replace(tmp, clip)
    return clip, [wav] if rec.get("reference") else [raw, npy, wav]  # a twin keeps its lossless frames for the reference sheet


def export_label(label):
    src = R / label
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
                row.update(clip=str(clip), clip_sha256=hashlib.sha256(clip.read_bytes()).hexdigest()[:16], export=EXPORT + ", 24 fps, AAC 192k stereo")
                with open(OUT / "clips" / "index.jsonl", "a") as f:
                    f.write(json.dumps(row) + "\n")
            if not strip.exists():
                run([sys.executable, "-I", str(D / "strip1125.py"), str(OUT / "strips"), str(clip)], stdout=subprocess.DEVNULL)
            assert clip.exists() and strip.exists(), (clip, strip)
            for f in scratch:
                f.unlink(missing_ok=True)
            print(f"POST1125 {name}: {clip}", flush=True)
        except Exception as e:  # one bad clip does not hold the others; its lossless frames stay
            print(f"POST1125 FAILED {name}: {type(e).__name__}: {e}", flush=True)


def pair(left, right, text_l, text_r, out, tmpdir):
    fontfile = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"
    tl, tr = Path(tmpdir) / "l.txt", Path(tmpdir) / "r.txt"
    tl.write_text(text_l)
    tr.write_text(text_r)
    draw = "drawtext=fontfile={f}:textfile={t}:x=8:y=8:fontsize=15:fontcolor=white:box=1:boxcolor=black@0.6"
    tmp = out.with_name("." + out.name)
    run([FF, "-hide_banner", "-loglevel", "error", "-y", "-i", str(left), "-i", str(right), "-filter_complex",
         f"[0:v]scale=640:-2,{draw.format(f=fontfile, t=tl)}[l];[1:v]scale=640:-2,{draw.format(f=fontfile, t=tr)}[r];[l][r]hstack=shortest=1[v]",
         "-map", "[v]", "-map", "1:a?", "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-pix_fmt", "yuv420p", "-c:a", "copy",
         "-threads", "4", "-f", "mp4", str(tmp)])
    os.replace(tmp, out)


if __name__ == "__main__":
    for d in ("clips", "strips", "pairs"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "--pair":
        left, right, text_l, text_r, out = sys.argv[2:7]
        with tempfile.TemporaryDirectory() as tmpdir:
            pair(Path(left), Path(right), text_l, text_r, Path(out), tmpdir)
        print(f"POST1125 pair {out}", flush=True)
    else:
        export_label(sys.argv[1])
