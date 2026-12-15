# Task 1923: one row per fetched clip (project host, CPU, under fasth3-cpu): S (wall shimmer in PATCH), F (still-area
# flicker on the crf 17 export), F23 (the same on a crf 23 copy made with the serving worker's x264 line), as
# RULE.txt names them. Rows go to <clips>/measures.jsonl; a clip that has a row is skipped.
#   rows1923.py <clips folder>
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from measure1923 import PATCH, flick, patch_mean, shimmer_map

D = sys.argv[1]
OUT = os.path.join(D, "measures.jsonl")
X264 = "colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0"
done = set()
if os.path.exists(OUT):
    done = {json.loads(line)["clip"] for line in open(OUT) if line.strip()}
os.makedirs(os.path.join(D, "enc23"), exist_ok=True)
for name in sorted(f for f in os.listdir(D) if f.endswith(".mp4") and not f.startswith(".")):
    if name in done:
        continue
    p, q = os.path.join(D, name), os.path.join(D, "enc23", name)
    arm, seed, sharp = name[:-4].split("-")
    try:
        a, _, n = shimmer_map(p)
        fl = flick(p)
        cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", p, "-c:v", "libx264", "-preset", "veryfast"]
        cmd += ["-crf", "23", "-pix_fmt", "yuv420p", "-x264-params", X264, "-threads", "4", "-r", "24", "-an"]
        subprocess.run(cmd + [q + ".tmp.mp4"], check=True)
        os.replace(q + ".tmp.mp4", q)
        f23 = flick(q)
    except Exception as exc:  # noqa: BLE001
        print(f"rows1923: {name}: {type(exc).__name__}: {str(exc)[:200]}", file=sys.stderr, flush=True)
        continue
    row = {
        "clip": name,
        "arm": arm,
        "seed": int(seed[1:]),
        "sharpen": int(sharp[1:]) / 100,
        "S": round(patch_mean(a, PATCH), 4),
        "F": round(fl["still_quarter"], 4),
        "F23": round(f23["still_quarter"], 4),
        "frames": fl["frames"] + 24,
        "bytes": os.path.getsize(p),
    }
    with open(OUT, "a") as f:
        f.write(json.dumps(row) + "\n")
    print("T1923 MEASURE " + json.dumps(row), flush=True)
