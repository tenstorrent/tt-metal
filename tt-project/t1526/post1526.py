#!/usr/bin/env python3
"""post1526.py: task 1526's model-free reads, from files only (CPU light). gain1526.py imports its helpers.
  post1526.py bytes   the byte compares of chain1526.sh's jobs 7-10, written to <root>/BYTES.txt: each request of the
                      head (flashon-u15, flashon-u10) against the base (flashon-b15, flashon-b10), and the base's 15 s
                      text clip (mo, seed 44) against the OFF arm's (flashoff-mo). One line per request, `SAME` when
                      frames_sha256, the audio sha256 and the bucket are all there and equal, else `DIFF` with the reason.
  post1526.py cost    the serving cost of the new rung, from the ON-mo job (flashon-mo): the `end_mesh_trace ... MB per
                      device` lines of its log and the call seconds of its warm clip (every render of it).
Root: /home/smarton/fasth3/data/t1526 (T1526_ROOT replaces it, for the unit tests); clips under <root>/out/<label>.
Frames: the sha256 each clip's json carries (of the yuv420 bytes the driver kept). Audio: the json's audio_sha256, else
sha256 of the samples in frames/<clip>.audio.npy. Bucket: the json's `bucket` (the rung _select_bucket returned), else
the `packed sequence N -> bucket B` lines of run.log before the clip's own `T1205 clip <name>:` line.
"""
import hashlib
import json
import os
import re
import sys
from pathlib import Path

ROOT = Path(os.environ.get("T1526_ROOT", "/home/smarton/fasth3/data/t1526"))
OUT = ROOT / "out"
BUCKET_LINE = re.compile(r"packed sequence \d+ -> bucket (\d+)")
CLIP_LINE = re.compile(r"T1205 clip ([A-Za-z0-9_-]+): ")
PAIRS = [  # request, head label, base label
    ("ex4s-n362-f6-a-s44", "flashon-u15", "flashon-b15", "15 s first keyframe"),
    ("ex4s-n362-f6-e-s44", "flashon-u15", "flashon-b15", "15 s first + last"),
    ("ex4s-n243-f6-e-s44", "flashon-u10", "flashon-b10", "10 s first + last"),
    ("mos-n243-f6-t-s44", "flashon-u10", "flashon-b10", "10 s text"),
    ("mos-n124-f6-t-s44", "flashon-u5", "flashon-b5", "5 s text"),  # alone in its process
    ("mos-n362-f6-t-s44", "flashoff-mo", "flashon-b15", "15 s text: the OFF arm of the head against the base"),
]


def log_buckets(label):
    """clip name -> the buckets its log lines name (the last render of a clip wins)."""
    out, pending = {}, []
    f = OUT / label / "run.log"
    if not f.exists():
        return out
    for line in f.read_text(errors="replace").splitlines():
        m = BUCKET_LINE.search(line)
        if m:
            pending.append(int(m.group(1)))
            continue
        m = CLIP_LINE.search(line)
        if m:
            out[m.group(1)] = pending
            pending = []
    return out


def clips(label, warm=False):
    """plan token -> the clip's json, with audio_sha256, bucket and bucket_from filled in. Timed clips, or with
    warm=True the warm-up clips."""
    out, logs = {}, None
    for f in sorted((OUT / label).glob(f"{label}-*.json")):
        tok = f.name[len(label) + 1 : -5]
        if tok.startswith("w") != warm:
            continue
        j = json.loads(f.read_text())
        if j.get("audio_sha256") is None:
            a = OUT / label / "frames" / f"{label}-{tok}.audio.npy"
            if a.exists():
                import numpy as np

                j["audio_sha256"] = hashlib.sha256(np.ascontiguousarray(np.load(a)).tobytes()).hexdigest()
        j["bucket_from"] = "json"
        if j.get("bucket") is None:
            logs = log_buckets(label) if logs is None else logs
            seen = logs.get(f"{label}-{tok}") or []
            j["bucket"], j["buckets_seen"], j["bucket_from"] = (seen[-1] if seen else None), seen, "log"
        out[tok] = j
    return out


def forwards(j):
    """Seconds of each forward: the gaps of the DenoiseStep events, the first from the start of the denoise."""
    t = j.get("step_t") or []
    return [b - a for a, b in zip([(j.get("marks") or {}).get("denoising:start", 0.0)] + t, t)]


def write(name, lines):
    text = "\n".join(lines) + "\n"
    tmp = ROOT / (name + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, ROOT / name)
    sys.stdout.write(text)


def bytes_step():
    lines = ["BYTES (task 1526): head H against base B, sha256 of frames and audio, and the bucket (padded length)"]
    data, same = {}, 0
    for tok, h, b, what in PAIRS:
        for label in (h, b):
            if label not in data:
                data[label] = clips(label)
        H, B = data[h].get(tok), data[b].get(tok)
        if H is None or B is None:
            gone = " and ".join(x for x, c in ((h, H), (b, B)) if c is None)
            lines.append(f"{what} ({tok}) {h} vs {b}: DIFF (not compared: no clip under {gone})")
            continue
        why = []
        for k in ("frames_sha256", "audio_sha256", "bucket"):
            if H.get(k) is None or B.get(k) is None:
                why.append(f"{k} missing")
            elif H[k] != B[k]:
                why.append(f"{k} differs")
        same += not why
        lines.append(
            f"{what} ({tok}) {h} vs {b}: {'SAME' if not why else 'DIFF'} "
            f"(frames {str(H.get('frames_sha256'))[:12]} | {str(B.get('frames_sha256'))[:12]}, audio {str(H.get('audio_sha256'))[:12]} | {str(B.get('audio_sha256'))[:12]}, "
            f"bucket {H.get('bucket')} | {B.get('bucket')}, call {H.get('call_s')} | {B.get('call_s')} s, trees {str(H.get('tree'))[:12]} | {str(B.get('tree'))[:12]}, "
            f"jobs {H.get('job')} | {B.get('job')}){': ' + ', '.join(why) if why else ''}"
        )
    lines.append(f"BYTES TOTAL: {same} of {len(PAIRS)} SAME")
    write("BYTES.txt", lines)
    return 0 if same == len(PAIRS) else 1


def cost():
    label = "flashon-mo"
    f = OUT / label / "run.log"
    n = 0
    if f.exists():
        for line in f.read_text(errors="replace").splitlines():
            if "end_mesh_trace" in line and "MB per device" in line:
                n += 1
                print(f"serving cost, trace memory ({label}): {line.strip()[:300]}")
    if not n:
        print(f"serving cost, trace memory ({label}): no end_mesh_trace line in {f}")
    f, n = OUT / label / "results.jsonl", 0
    if f.exists():
        for line in f.read_text().splitlines():
            j = json.loads(line)
            if j.get("warm_up_clip"):
                n += 1
                print(f"serving cost, warm clip ({j.get('clip')}, job {j.get('job')}): call {j.get('call_s')} s, bucket {j.get('bucket')}, first clip of its process {j.get('first_clip_of_process')}")
    if not n:
        print(f"serving cost, warm clip ({label}): no warm-up clip in {f}")
    return 0


if __name__ == "__main__":
    mode = sys.argv[1:] and sys.argv[1]
    if mode == "bytes":
        sys.exit(bytes_step())
    if mode == "cost":
        sys.exit(cost())
    sys.exit("usage: post1526.py bytes|cost")
