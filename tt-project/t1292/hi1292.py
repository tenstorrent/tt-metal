"""hi1292.py: task 1292, beside the five-frame mean luma: highlights and colour of the same five frames of each export.
Numbers only, added after the result (not part of RULE-BRACKET.txt): they say whether a low mean is a dim picture
(low highlights, low colour) or a frame that shows darker things. CPU only:
  tt-project/harness/bin/fasth3-cpu python_env/bin/python -I tt-project/t1292/hi1292.py
"""
import json
import subprocess
from pathlib import Path

import numpy as np

X = Path("/home/smarton/fasth3/data/t1292/out/cmp")
W, H = 1344, 768
CLIPS = [("a44", 124, 44), ("m44", 141, 44), ("l44", 158, 44), ("a45", 124, 45), ("m45", 141, 45), ("l45", 158, 45), ("pin", 158, 44)]


PICK = {158: [0, 40, 79, 120, 157], 124: [0, 31, 62, 93, 123]}  # the table's five frames (rows1292.py)


def picks(n):
    return PICK.get(n) or [round(i * (n - 1) / 4) for i in range(5)]


def frames(mp4, idx):
    sel = "+".join(f"eq(n\\,{i})" for i in idx)
    raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(mp4), "-vf", f"select='{sel}'", "-vsync", "0", "-pix_fmt", "yuv420p", "-f", "rawvideo", "-"],
                         check=True, capture_output=True).stdout
    size = W * H * 3 // 2
    assert len(raw) == size * len(idx), (mp4, len(raw))
    for k in range(len(idx)):
        b = np.frombuffer(raw, np.uint8, size, k * size)
        y = b[: W * H].astype(np.float32)
        u = b[W * H : W * H * 5 // 4].astype(np.float32) - 128
        v = b[W * H * 5 // 4 :].astype(np.float32) - 128
        yield y, np.sqrt(u * u + v * v)


out = {}
for k, n, seed in CLIPS:
    rows = [(y.mean(), np.percentile(y, 50), np.percentile(y, 95), np.percentile(y, 99), c.mean()) for y, c in frames(X / f"{k}-crf17.mp4", picks(n))]
    m = np.mean(rows, axis=0)
    out[k] = {"frames": n, "seed": seed, "mean": round(float(m[0]), 1), "p50": round(float(m[1]), 1), "p95": round(float(m[2]), 1),
              "p99": round(float(m[3]), 1), "chroma": round(float(m[4]), 1), "p95_rows": [round(float(r[2]), 1) for r in rows]}
    print(f"hi: {k} ({n} frames, seed {seed}): mean {out[k]['mean']}, median {out[k]['p50']}, 95th percentile {out[k]['p95']}, "
          f"99th {out[k]['p99']}, mean chroma distance {out[k]['chroma']}; 95th percentile by frame {'/'.join(map(str, out[k]['p95_rows']))}")
(X / "hi1292.json").write_text(json.dumps(out, indent=1))
