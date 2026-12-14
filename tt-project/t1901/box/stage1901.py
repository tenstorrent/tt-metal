"""tt-project/t1901/box/stage1901.py <job folder>: CPU-only staging step of task 1901 on yyz2-d30u08 (no device).

1. Pictures the plan needs beyond the three source pairs: mirrored copies (D of in-A, E of in-B, F of the voice pair,
   with F's prompt text changed in one word order) and a mirrored, dimmed copy (G of in-B), so that every first + last
   clip reads pictures the process has not seen. 2. weights.json: sha256, size and mtime of every weights file the Flash
   t2va worker reads (the driver checks size and mtime against it at job start).
"""
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image, ImageEnhance, ImageOps

K = Path(sys.argv[1])
T = Path("/mnt/raid/smarton/fasth3-d30u08")
V = Path("/mnt/raid/smarton/fasth3-t1793/in/voice")
SRC = {"D": T / "t1857/in-A", "E": T / "t1857/in-B", "F": V, "G": T / "t1857/in-B"}

for name, src in SRC.items():
    out = K / "in" / name
    out.mkdir(parents=True, exist_ok=True)
    for pic in ("first.png", "last.png"):
        img = ImageOps.mirror(Image.open(src / pic).convert("RGB"))
        if name == "G":
            img = ImageEnhance.Brightness(img).enhance(0.9)
        img.save(out / pic)
        print("picture", out / pic, img.size)
text = (V / "prompt.txt").read_text().strip()
(K / "in/F/prompt.txt").write_text("Seen in a mirror, the same scene plays out again. " + text + "\n")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    stat = os.stat(path)
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": h.hexdigest()}


roots = [T / "models/minimax-h3" / d for d in ("text_encoder", "vae", "audio_vae", "tokenizer", "scheduler", "audio_scheduler",
                                               "processor")]
roots += [T / "models/minimax-h3/model_index.json", Path("/mnt/raid/smarton/fasth3-t1793/flash/fl2va_bf16")]
files = []
for root in roots:
    if root.is_file():
        files.append(root)
    else:
        for base, _, names in os.walk(root, followlinks=True):
            files += [Path(base) / n for n in names]
t = time.time()
with ThreadPoolExecutor(3) as pool:
    rows = list(pool.map(sha, sorted(files)))
(K / "weights.json.tmp").write_text(json.dumps({"at": time.strftime("%Y-%m-%d %H:%M:%S %z"), "files": rows}, indent=0) + "\n")
os.replace(K / "weights.json.tmp", K / "weights.json")
print(f"weights {len(rows)} files {sum(r['size'] for r in rows) / 2**30:.1f} GiB in {time.time() - t:.0f} s")
