#!/usr/bin/env python3
"""post1115.py <label> [<note file>]: the export and the strip of every clip the label's jobs have kept (host CPU).

For each <name>.json in /home/smarton/fasth3/data/t1115/out/<label>/ without a row in rows.jsonl of the result folder:
the lossless frames are checked against the job's crc32 and encoded with the served stream's recipe (x264 veryfast
crf 17, no sharpen, 24 fps, AAC 192k stereo); the strip is built with the relayer's tool from that export
(/home/smarton/chat-run/fsheet.py, run with `python -I` from the strips folder: start picture, frames 0, 8, 25%, 50%,
75%, last, last picture), its printed line is the clip's numbers, and the lossless frames are deleted.
A reference-only clip is set against its own two pictures: that is the ceiling of the measure after the export.
The numeric halves of RULE.txt (P1, P3: NCC > 0.90) are marked here; the stills (P2, P4, background) are read after.
With a note file: one message naming the new strips is written there (nothing when there is none).
Run with `python -I` through tt-project/harness/bin/fasth3-cpu (the chain does)."""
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

R = Path("/home/smarton/fasth3/data/t1115/out")
OUT = Path("/home/smarton/fasth3/private/ref-anchor")
FSHEET = "/home/smarton/chat-run/fsheet.py"
W, H, N, FPS = 1344, 768, 158, 24
X264 = "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv"
EXPORT = f"-c:v libx264 -preset veryfast -crf 17 -pix_fmt yuv420p -x264-params {X264}"
NCC_MIN = 0.90
MODEL = {"m": "Mystic (v1tm025)", "t": "10Eros-Max Turbo (v1t)", "lx": "LightX2V"}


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


def strip(name, clip, first, last):
    """The relayer's sheet of one clip and the numbers its line prints."""
    out = OUT / "strips" / f"{name}.jpg"
    p = subprocess.run([sys.executable, "-I", FSHEET, str(out), str(first), str(last) if last else "-", str(clip)], check=True,
                       capture_output=True, text=True, stdin=subprocess.DEVNULL, cwd=OUT / "strips")
    line = p.stdout.strip().splitlines()[-1]
    m = re.search(r"frame 0 vs start picture NCC (-?[\d.]+) PSNR (-?[\d.]+) dB \| frame 8 NCC (-?[\d.]+)", line)
    assert m, line
    nums = {"ncc_first": float(m.group(1)), "psnr_first": float(m.group(2)), "ncc_frame8": float(m.group(3))}
    m = re.search(r"last frame vs last picture NCC (-?[\d.]+) PSNR (-?[\d.]+) dB", line)
    if m:
        nums.update(ncc_last=float(m.group(1)), psnr_last=float(m.group(2)))
    return out, line, nums


def main(label, note=None):
    src = R / label
    for sub in ("clips", "strips"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    rows = OUT / "rows.jsonl"
    seen = {json.loads(x)["name"] for x in rows.read_text().splitlines()} if rows.exists() else set()
    new, failed = [], 0
    for marker in sorted(src.glob("*.json"), key=lambda p: p.stat().st_mtime):
        name = marker.stem
        if name in seen:
            continue
        rec = json.loads(marker.read_text())
        try:
            clip, scratch = OUT / "clips" / f"{name}.mp4", []
            if not clip.exists():
                clip, scratch = export(src, name, rec)
            cell = Path(os.environ.get("T1115_FRAMES", "/home/smarton/fasth3/data/t1115/frames")) / f"{label}-{rec['case']}-f{rec['forwards']}"
            pictures = rec["pictures"] or {a: f"{cell}-{a}.png" for a in ("first", "last")}  # reference-only: its own two frames
            out, line, nums = strip(name, clip, pictures["first"], pictures.get("last"))
            anchored = bool(rec["anchors"])
            row = {k: rec.get(k) for k in ("name", "label", "job", "tree", "case", "seed", "forwards", "kind", "design", "anchors", "attention",
                                           "pattern_ran", "weights", "crc32", "noise_sha256", "packed", "render_s", "step_s", "prompt_sha256")}
            row.update(nums, clip=str(clip), strip=str(out), line=line, pictures=pictures,
                       picture_sha256={a: hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16] for a, p in pictures.items()},
                       clip_sha256=hashlib.sha256(clip.read_bytes()).hexdigest()[:16], export=EXPORT + ", 24 fps, AAC 192k stereo",
                       P1=(nums["ncc_first"] > NCC_MIN) if anchored else None,
                       P3=(nums["ncc_last"] > NCC_MIN) if "last" in rec["anchors"] else None)
            with open(rows, "a") as f:
                f.write(json.dumps(row) + "\n")
            for path in scratch:
                path.unlink(missing_ok=True)
            new.append(row)
            print(f"post1115 {name}: {line}", flush=True)
        except Exception as e:  # one clip's failure does not hold the others
            failed += 1
            print(f"post1115 {name}: FAILED {type(e).__name__}: {str(e)[:300]}", flush=True)
    shown = [r for r in new if r["anchors"]]
    if note and shown:
        say = lambda ok: "pass" if ok else "MISS"
        # Under 2000 characters: a longer alert is cut (job 056's was).
        text = [f"H3 reference job with a start and a last picture (task 1115), {MODEL.get(label, label)}, 6 s 1344x768, tree {shown[0]['tree'][:12]}: "
                f"{len(shown)} new strip(s) in {OUT}/strips/ (<clip>.jpg), clips in clips/. RULE.txt asks NCC > {NCC_MIN} on frame 0 (P1) and on "
                f"the last frame (P3). Per clip: frame 0 NCC/PSNR, frame 8 NCC, last frame NCC/PSNR."]
        for r in shown:
            part = f"- {r['name']}{' (dense)' if r['attention'].startswith('dense') else ''}: {r['ncc_first']:.3f}/{r['psnr_first']:.1f} dB {say(r['P1'])}, f8 {r['ncc_frame8']:.3f}"
            if r["P3"] is not None:
                part += f", last {r['ncc_last']:.3f}/{r['psnr_last']:.1f} dB {say(r['P3'])}"
            text.append(part)
        text.append("Name: model-case-steps-request-seed (a1 = sheet + start picture, a2 = sheet + start + last picture). Not checked yet: no jump or fade "
                    "after frame 0, the character and the background, read from the stills next by an AI; no VBench. The argument is on ltx-rt "
                    "(3159993419c8, judged on Mystic).")
        Path(note).write_text("\n".join(text) + "\n")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
