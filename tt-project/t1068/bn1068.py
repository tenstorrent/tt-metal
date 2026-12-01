#!/usr/bin/env python3
"""Task 1068: F / A of each listed window from /home/smarton/chat-run/bandnoise.py itself, over frames 0-80.

  bn1068.py WINDOWS.json OUT.jsonl
bandnoise.py reads a whole clip, so each clip's first 81 frames go to a lossless copy in a temp folder first
(x264 qp 0, deleted after its windows are read). bandnoise.py runs with -I from that temp folder.
"""
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clips1068 import clips  # noqa: E402
from pitch1068 import SEG, WIN  # noqa: E402

BN = "/home/smarton/chat-run/bandnoise.py"


def main(wfile, out):
    wins = json.load(open(wfile))
    done = set()
    if os.path.exists(out):
        done = {json.loads(l)["clip"] for l in open(out)}
    with tempfile.TemporaryDirectory(prefix="t1068-") as tmp, open(out, "a") as fo:
        for tag, _, _, _, path in clips():
            if tag in done or not wins.get(tag):
                continue
            cut = f"{tmp}/{tag}.mp4"
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", path, "-frames:v", str(SEG), "-an", "-c:v", "libx264",
                            "-qp", "0", "-preset", "ultrafast", "-threads", "4", "-vsync", "passthrough", cut], check=True)
            specs = [f"{cut}@{x}:{y}:{WIN}:{WIN}" for x, y in wins[tag]]
            r = subprocess.run([sys.executable, "-I", BN] + specs, cwd=tmp, check=True, capture_output=True, text=True)
            for (x, y), line in zip(wins[tag], r.stdout.strip().splitlines()):
                b1 = json.loads(line)["b1"]
                f, a = b1.split("=")[0].split("/")
                fo.write(json.dumps({"clip": tag, "x": x, "y": y, "F": float(f), "A": float(a), "b1": b1}) + "\n")
            fo.flush()
            os.remove(cut)
            print(tag, len(specs), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
