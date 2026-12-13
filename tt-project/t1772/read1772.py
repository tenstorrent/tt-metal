"""read1772.py [out dir] [label]: the rows of task 1772's three-clip job from its own records (no device).

Per clip: frames, the audio decode seconds (the driver's audio:start/audio:end section marks), the whole call, the
hashes; clip 3 against clip 1 (hashes, and the sound's PCC when the hashes differ); the sound track of each clip:
duration against the picture's, the longest silent block, the loudness (RMS, dBFS) and its quietest half second.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/smarton/fasth3/data/t1772/out")
LABEL = sys.argv[2] if len(sys.argv) > 2 else "t1772lx-served"
NAMES = [f"{LABEL}-lex4s-n{n}-f4-a-s44{r}" for n, r in ((243, ""), (124, ""), (243, "-r2"))]

recs = {}
for line in (OUT / "results.jsonl").read_text().splitlines():
    r = json.loads(line)
    recs[r.get("clip") or r.get("name")] = r


def db(x):
    return round(20 * np.log10(max(float(np.sqrt(np.mean(np.square(x, dtype=np.float64)))), 1e-9)), 2)


def sound(name, r):
    w = np.load(OUT / "frames" / f"{name}.audio.npy").astype(np.float32)
    sr = int(r["sampling_rate"])
    mono = w.reshape(-1, w.shape[-1]).mean(axis=0)
    quiet = np.abs(mono) < 1e-4
    edges = np.flatnonzero(np.diff(np.concatenate(([0], quiet.view(np.int8), [0]))))
    longest = int((edges[1::2] - edges[::2]).max()) if edges.size else 0
    half = sr // 2
    blocks = [db(mono[i : i + half]) for i in range(0, mono.size - half + 1, half)]
    return w, {
        "sound_s": round(w.shape[-1] / sr, 3),
        "longest_silent_s": round(longest / sr, 3),
        "rms_dbfs": db(mono),
        "quietest_half_s_dbfs": min(blocks),
        "peak": round(float(np.abs(w).max()), 3),
    }


waves = {}
for name in NAMES:
    r = recs.get(name)
    if r is None:
        print(json.dumps({"clip": name, "missing": True}))
        continue
    m = r.get("marks", {})
    n = int(re.search(r"-n(\d+)-", name).group(1))
    row = {
        "clip": name,
        "frames": n,
        "picture_s": round(n / float(r["fps"]), 3),
        "frames_shape": r.get("frames_shape"),
        "audio_decode_s": round(m["audio:end"] - m["audio:start"], 3) if "audio:end" in m and "audio:start" in m else None,
        "call_s": r.get("call_s"),
        "frames_sha": r["frames_sha256"][:12],
        "audio_sha": r["audio_sha256"][:12],
        "latent_sha": r.get("latent_sha256"),
        "audio_shape": r.get("audio_shape"),
    }
    waves[name], s = sound(name, r)
    row.update(s)
    print(json.dumps(row))

a, c = recs.get(NAMES[0]), recs.get(NAMES[2])
if a and c:
    same = {k: a.get(k) == c.get(k) for k in ("frames_sha256", "audio_sha256", "latent_sha256")}
    if not same["audio_sha256"] and waves[NAMES[0]].shape == waves[NAMES[2]].shape:
        x, y = waves[NAMES[0]].ravel().astype(np.float64), waves[NAMES[2]].ravel().astype(np.float64)
        same["audio_pcc"] = round(float(np.corrcoef(x, y)[0, 1]), 6)
        same["audio_max_abs_diff"] = float(np.abs(x - y).max())
    print(json.dumps({"clip3_equals_clip1": same}))
