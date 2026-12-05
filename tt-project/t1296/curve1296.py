#!/usr/bin/env python3
"""curve1296.py: task 1296's per-frame level. Mean luma of every frame of each clip of the read (the CPU clips made
with the authors' code and the device clips of task 1292), all on their x264 crf-17 exports, decoded one frame at a
time. Writes CURVE-CPU.txt and curve-cpu.json into the cpu folder. A read only; RULE-CPU.txt has no row on the curve,
so its lines are observations, not readings by the rule.
CPU only:  FASTH3_CPU_THREADS=2 TTP_TASK_ID=1296-read tt-project/harness/bin/fasth3-cpu \
           /home/smarton/fasth3/data/t1124/venv-ref/bin/python -I tt-project/t1296/curve1296.py
"""
import json
import subprocess
from pathlib import Path

import numpy as np

B = Path("/home/smarton/fasth3/data/t1296")
C = Path("/home/smarton/fasth3/private/lx-ref-dark/cpu")
X = Path("/home/smarton/fasth3/data/t1292/out/cmp")
W, H = 1344, 768
SIZE = W * H * 3 // 2
LINE = 103.0
FF = ["/usr/bin/ffmpeg", "-v", "error", "-threads", "2"]
CLIPS = [("cpu158", 158, "CPU, the authors' code, fp32", B / "ref/ex4-158-s44/cpu.mp4"),
         ("cpu124", 124, "CPU, the authors' code, fp32", B / "ref/ex4-124-s44/cpu.mp4"),
         ("pin", 158, "device, set like main (job 574)", X / "pin-crf17.mp4"),
         ("l44", 158, "device as served (job 477)", X / "l44-crf17.mp4"),
         ("a44", 124, "device as served (job 561)", X / "a44-crf17.mp4")]


def means(mp4):
    p = subprocess.Popen(FF + ["-i", str(mp4), "-f", "rawvideo", "-pix_fmt", "yuv420p", "-"], stdout=subprocess.PIPE)
    out = []
    while True:
        raw = p.stdout.read(SIZE)
        if len(raw) < SIZE:
            break
        out.append(float(np.frombuffer(raw, np.uint8, W * H).mean()))
    p.wait()
    return out


res, lines = {}, ["Per-frame mean luma of each clip (crf-17 exports; line %.0f). Observations: RULE-CPU.txt has no row on the curve." % LINE, ""]
for key, n, what, mp4 in CLIPS:
    if not mp4.exists():
        lines.append(f"{key}: {what}, {n} frames: no clip on disk")
        continue
    m = means(mp4)
    if len(m) != n:
        lines.append(f"{key}: {what}: {len(m)} frames decoded, {n} expected: not read")
        continue
    a = np.array(m)
    settled = float(a[60:].mean())
    under = [i for i in range(n) if a[i] < LINE]
    near = [i for i in range(n) if abs(a[i] - settled) < 3.0]
    r = dict(what=what, frames=n, frame0=round(m[0], 1), last=round(m[-1], 1), minimum=round(float(a.min()), 1),
             minimum_at=int(a.argmin()), maximum=round(float(a.max()), 1), maximum_at=int(a.argmax()),
             first_under_line=under[0] if under else None, frames_under_line=len(under),
             mean_from_60=round(settled, 1), first_within_3_of_it=near[0] if near else None,
             mean_0_123=round(float(a[:124].mean()), 1), mean_124_on=round(float(a[124:].mean()), 1) if n > 124 else None,
             every_8th={str(i): round(m[i], 1) for i in range(0, n, 8)}, all=[round(x, 1) for x in m])
    res[key] = r
    lines += [f"{key}: {what}, {n} frames",
              f"  frame 0 {r['frame0']}, last {r['last']}, lowest {r['minimum']} at frame {r['minimum_at']}, "
              f"highest {r['maximum']} at frame {r['maximum_at']}",
              f"  first frame under {LINE:.0f}: {r['first_under_line']}; frames under it: {r['frames_under_line']} of {n}",
              f"  mean of frames 60 to the end {r['mean_from_60']}; first frame within 3 of it: {r['first_within_3_of_it']}",
              f"  mean of frames 0-123 {r['mean_0_123']}" + (f"; of frames 124-{n - 1} {r['mean_124_on']}" if n > 124 else ""),
              "  every 8th: " + " ".join(f"{i}:{v:.1f}" for i, v in ((int(k), v) for k, v in r["every_8th"].items())), ""]

tmp = C / "CURVE-CPU.txt.tmp"
tmp.write_text("\n".join(lines) + "\n")
tmp.rename(C / "CURVE-CPU.txt")
tmp = C / "curve-cpu.json.tmp"
tmp.write_text(json.dumps(res, indent=1) + "\n")
tmp.rename(C / "curve-cpu.json")
print("\n".join(lines)[:3800])
