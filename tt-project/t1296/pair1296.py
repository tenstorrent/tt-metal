#!/usr/bin/env python3
"""pair1296.py: task 1296's picture agreement of clip pairs. For the five frames of the rule, the PCC of the luma
plane and the mean absolute luma difference between two clips' x264 crf-17 exports: the CPU clip against the device
clip at each length, and the two device clips at 158 frames as the scale. Writes PAIR-CPU.txt into the cpu folder.
A read only; RULE-CPU.txt has no row on it, so its lines are observations, not readings by the rule.
CPU only:  FASTH3_CPU_THREADS=2 TTP_TASK_ID=1296-read tt-project/harness/bin/fasth3-cpu \
           /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I tt-project/t1296/pair1296.py
"""
import subprocess
from pathlib import Path

import numpy as np

B = Path("/home/smarton/fasth3/data/t1296")
C = Path("/home/smarton/fasth3/private/lx-ref-dark/cpu")
X = Path("/home/smarton/fasth3/data/t1292/out/cmp")
W, H = 1344, 768
FF = ["/usr/bin/ffmpeg", "-v", "error", "-threads", "2"]
F158, F124 = [0, 40, 79, 120, 157], [0, 31, 62, 93, 123]
PAIRS = [("124 frames: CPU against device as served (job 561)", F124, B / "ref/ex4-124-s44/cpu.mp4", X / "a44-crf17.mp4"),
         ("158 frames: CPU against device set like main (job 574)", F158, B / "ref/ex4-158-s44/cpu.mp4", X / "pin-crf17.mp4"),
         ("158 frames: device as served (job 477) against device set like main (job 574)", F158, X / "l44-crf17.mp4",
          X / "pin-crf17.mp4")]


def luma(mp4, n):
    out = subprocess.run(FF + ["-i", str(mp4), "-vf", f"select=eq(n\\,{n})", "-frames:v", "1", "-f", "rawvideo",
                               "-pix_fmt", "gray", "-"], stdout=subprocess.PIPE, check=True).stdout
    assert len(out) == W * H, (mp4, n, len(out))
    return np.frombuffer(out, np.uint8).astype(np.float64)


lines = ["Picture agreement of clip pairs on the five frames of the rule (crf-17 exports, luma plane).",
         "Observations: RULE-CPU.txt has no row on it. PCC 1 = the same picture; mad = mean absolute luma difference.", ""]
for name, frames, a, b in PAIRS:
    rows = []
    for n in frames:
        x, y = luma(a, n), luma(b, n)
        rows.append((n, float(np.corrcoef(x, y)[0, 1]), float(np.abs(x - y).mean())))
    lines.append(name)
    lines.append("  " + "  ".join(f"f{n}: PCC {p:.3f} mad {m:.1f}" for n, p, m in rows))
    lines.append(f"  mean PCC {np.mean([r[1] for r in rows]):.3f}, mean mad {np.mean([r[2] for r in rows]):.1f}")
    lines.append("")
(C / "PAIR-CPU.txt").write_text("\n".join(lines))
print("\n".join(lines))
