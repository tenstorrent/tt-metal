#!/usr/bin/env python3
"""sizeonly1185.py SIZING.json [cpushare.tsv] [--f1 SECONDS]: the numbers for a 'not runnable at this size' result.

Prints the first forward's wall time, the cores the arm really had (cpushare.tsv rows of cpushare1185.sh), and which
picture size or frame count would fit the 12 h line, by a two-point fit of seconds a forward over video tokens n:
  t(n) = a n + b n^2   through   task 1124's LightX2V forwards at 448x256, 124 frames (n = 4256: 38 latent frames,
                                 the condition frame among them, x 112 tokens; 1151.5, 1363.8, 1347.3, 1393.0 s,
                                 /home/smarton/fasth3/data/t1124/ref-ex4-lx/progress.jsonl)
                       and       this run's forward 1 at 1344x768, 39 frames (n = 13104: 13 x 1008).
  b <= 0 (no quadratic part in the two points) falls back to t = forward 1 x n / 13104; a < 0 (steeper than
  quadratic) to t = forward 1 x (n / 13104)^2. The two points ran under different host loads (task 1124's alone or
  not is not on record; this run shared CPUs 16-23), so read the fit with the cores line beside it.
Tokens of a layout: (5 (frames - 5) / 17 + 3) x (width / 32) x (height / 32); frames are 17 k + 5.
The 12 h line as in sizing1185.py: 12 forwards + 2 x (decode and export, 876 s x pixels x frames over task 1124's)
+ 2 x 900 s. A fit through two points is an estimate, not a measurement: nothing here was run at the sizes it lists.
Run with the system python and -I; reads its two files only.
"""
import json
import sys

N1, T1 = 4256, (1151.5 + 1363.8 + 1347.3 + 1393.0) / 4
N2 = 13104
LIMIT_S, OVERHEAD_S, DEC1124_S, PIX1124 = 43200, 900, 876, 448 * 256 * 124
F1_START = 1796266601  # 18:56:41 PST 12-02, the noise draws just before forward 1 (cpu-lx/run.log)

argv = sys.argv[1:]
skip = {argv.index("--f1") + 1} if "--f1" in argv else set()
args = [a for i, a in enumerate(argv) if not a.startswith("--") and i not in skip]
size = json.load(open(args[0])) if args else {}
if "--f1" in sys.argv:
    f1, bound = float(sys.argv[sys.argv.index("--f1") + 1]), False
elif "forward_1_s" in size:
    f1, bound = float(size["forward_1_s"]), False
else:
    f1, bound = float(size["forward_1_s_at_least"]), True
print(f"forward 1 at 1344x768, 39 frames: {'over ' if bound else ''}{f1:.0f} s of wall time"
      f"{' (still running when stopped: every figure below is a lower bound)' if bound else ''}")
for k in ("verdict", "projection_h", "projection_h_at_least", "memory_gb_at_forward_1", "memory_gb_live"):
    if k in size:
        print(f"  {k}: {size[k]}")

if len(args) > 1:
    rows = [line.split("\t") for line in open(args[1]) if line.strip()]
    lx = [(int(r[0]), int(r[3]), int(r[4]), int(r[5])) for r in rows if r[1] == "cpu-lx"]
    end = F1_START + f1
    win = [r for r in lx if r[0] <= end + 60]
    if len(win) > 1:
        dt = win[-1][0] - win[0][0]
        print(f"cores the arm had, {dt} s of forward 1 sampled (from {win[0][0] - F1_START} s into it): "
              f"{(win[-1][1] - win[0][1]) / 100 / dt:.2f} of its 4 threads; CPUs 16-23 together "
              f"{(win[-1][2] - win[0][2]) / 100 / dt:.2f} of 8 busy; MemAvailable lowest "
              f"{min(r[3] for r in win) / 1048576:.0f} GB")

den = N1 * N2 * (N2 - N1)
a, b = (T1 * N2 * N2 - f1 * N1 * N1) / den, (f1 * N1 - T1 * N2) / den
if b <= 0:
    a, b = f1 / N2, 0.0
elif a < 0:  # steeper than quadratic between the two points: quadratic through this run's point alone
    a, b = 0.0, f1 / N2 / N2
print(f"fit: t(n) = {a:.4g} n + {b:.4g} n^2 s (448x256 x 124 frames: {T1:.0f} s at n = {N1}; "
      f"forward 1 here: {f1:.0f} s at n = {N2}; quadratic part at n = {N2}: {b * N2 * N2 / f1:.0%})")
print(f"{'size':>10} {'frames':>6} {'tokens':>6} {'s a forward':>11} {'12 forwards + decodes + loads, h':>32}  fits 12 h")
for w, h, fr in ((1344, 768, 39), (1344, 768, 22), (1120, 640, 39), (896, 512, 39), (672, 384, 39), (448, 256, 39)):
    n = (5 * (fr - 5) // 17 + 3) * (w // 32) * (h // 32)
    t = a * n + b * n * n
    total = 12 * t + 2 * DEC1124_S * w * h * fr / PIX1124 + 2 * OVERHEAD_S
    print(f"{w:>5}x{h:<4} {fr:>6} {n:>6} {t:>11.0f} {total / 3600:>32.1f}  {'yes' if total <= LIMIT_S else 'no'}"
          f"{'  (22 frames: no frame 24)' if fr < 25 else ''}")
