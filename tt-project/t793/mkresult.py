#!/usr/bin/env python3
"""t793: write a run's result.json (hand-off) from the rows on record. Usage: mkresult.py <run_dir> <status> [extra.md]
The table text below is the deliverable; rows added later go into ROWS / RECON / DIST / LEFT."""
import json, os, subprocess, sys, time
run_dir, status = sys.argv[1], sys.argv[2]
P = "/home/smarton/fasth3/tt-metal/tt-project"
HDR = ("| model | clip | arm | clip s | text encode | preamble | forward 1 | later forwards each | VAE decode | audio | other | job | node |\n"
       "|---|---|---|---|---|---|---|---|---|---|---|---|---|\n")
ROWS = [
 "| 10Eros-Max | 10 s | dense | 10.51 (10.43-10.52) | 0.20 | 0.11 | 2.15 | 2161 ms | 1.43 | 0.06 | 0.05 | Slurm 240611 | exabox bh-glx-120-a07u08 |",
 "| 10Eros-Max | 10 s | Sol | 8.56 (8.53-8.65) | 0.21 | 0.11 | 2.13 | 1513 ms | 1.45 | 0.06 | 0.04 | Slurm 240611 | exabox bh-glx-120-a07u08 |",
 "| 10Eros-Max | 10 s | dense | 10.05 (9.68-10.43) | 0.33 | 0.14 | 1.88 | 1886 ms | 1.95 (1.65-2.25) | 0.06 | 0.05 | 730 | blx04 g15blx04 |",
 "| 10Eros-Max | 10 s | Sol | 9.68 (8.90-10.46) | 0.25 | 0.13 | 1.87 | 1428 ms | 3.00 (2.24-3.76) | 0.07 | 0.08 | 736 | blx04 g15blx04 |",
 "| 10Eros-Max | 10 s | Sol | 8.66 (7.96-9.39) | 0.21 | 0.11 | 1.88 | 1425 ms | 2.07 (1.37-2.76) | 0.06 | 0.03 | 811 | blx04 g15blx04 |",
 "| 10Eros-Max | 10 s | Sol, all 4 sparse | 8.09 (7.85-9.49) | 0.21 | 0.10 | 1.44 | 1426 ms | 1.93 (1.68-3.35) | 0.06 | 0.04 | 811 | blx04 g15blx04 |",
 "| 10Eros-Max | 6 s | dense | 5.47 (5.43-5.47) | 0.19 | 0.11 | 1.05 | 1053 ms | 0.85 | 0.04 | 0.04 | 811 | blx04 g15blx04 |",
 "| 10Eros-Max | 6 s | Sol | 4.62 (4.61-4.63) | 0.19 | 0.11 | 1.05 | 774 ms | 0.85 | 0.05 | 0.04 | 811 | blx04 g15blx04 |",
 "| 10Eros-Max | 5 s | dense | 4.63 (4.54-5.07) | 0.19 | 0.11 | 0.73 | 730 ms | 1.27 (1.20-1.75) | 0.05 | 0.04 | 811 | blx04 g15blx04 |",
 "| 10Eros-Max | 5 s | Sol | 3.70 (3.66-4.34) | 0.20 | 0.12 | 0.73 | 581 ms | 0.80 (0.77-1.43) | 0.05 | 0.04 | 811 | blx04 g15blx04 |",
 "| 10Eros-Max fl2v | 6 s | dense | 6.17 (6.12-6.49) | 0.42 | 0.10 | 1.13 | 1135 ms | 0.86 (0.85-1.17) | 0.05 | 0.05 | 811 | blx04 g15blx04 |",
 "| 10Eros-Max fl2v | 6 s | Sol | 6.52 (6.41-6.63) | 0.46 | 0.12 | 1.13 | 940 ms | 1.74 (1.65-1.80) | 0.05 | 0.06 | 811 | blx04 g15blx04 |",
]
ROWS_TAIL = [
 "| LightX2V | 10 s | dense | 12.21 (12.09-12.32) | 0.20 | 0.12 | 2.23 | 2233 ms | 2.85 (2.73-2.93) | 0.06 | 0.03 | 769 | blx04 g15blx04 |",
 "| LightX2V | 10 s | Sol | 9.85 (8.79-10.12) | 0.21 | 0.11 | 2.23 | 1567 ms | 2.49 (1.44-2.66) | 0.06 | 0.03 | 769 | blx04 g15blx04 |",
 "| LightX2V | 6 s | dense | 6.17 (6.11-6.93) | 0.20 | 0.12 | 1.19 | 1197 ms | 0.91 (0.89-1.76) | 0.05 | 0.05 | 787 | blx04 g15blx04 |",
 "| LightX2V | 6 s | Sol | 5.02 (5.01-5.64) | 0.19 | 0.11 | 1.19 | 839 ms | 0.88 (0.87-1.50) | 0.05 | 0.05 | 787 | blx04 g15blx04 |",
 "| standard H3, 50 steps | 6 s | dense | 60.25 (60.17-61.06) | 0.21 | 0.14 | 1.21 | 1203 ms (x48) | 0.89 (0.87-1.68) | 0.05 | 0.03 | 797 | blx04 g15blx04 |",
 "| standard H3, 50 steps | 6 s | Sol | 43.67 (43.38-43.99) | 0.25 | 0.15 | 1.21 | 850 ms (x48) | 1.13 (0.90-1.42) | 0.04 | 0.06 | 797 | blx04 g15blx04 |",
]
RECON = [
 "- 10Eros-Max 10 s (exabox, paired): 10.489 -> 8.578 s (-1.911). Later forwards 2161 -> 1513 ms x 3 = -1.943 expected, -1.932 measured; tail, VAE decode and other +0.020; residue 0.000.",
 "- 10Eros-Max 10 s (blx04 jobs 730/736, one arm per job): 1.83 s expected from the step, 0.37 s seen in the clip; the rest is VAE decode on a busy host (+1.05 s in the Sol job) and small stage differences. The exabox pair replaces it as the 10 s row.",
 "- 10Eros-Max 10 s, default Sol -> all 4 forwards sparse (blx04 job 811): 8.671 -> 8.475 s (-0.196). First forward 1.88 -> 1.44 s = -0.439; later forwards +0.004; VAE decode +0.255 (busy-host swing, 1.37-3.35 s per rep); other stages -0.003; residue 0.000. A sparse first forward is worth 0.44 s per 10 s clip.",
 "- 10Eros-Max 6 s: 5.454 -> 4.620 s (-0.833). Later forwards 1053 -> 774 ms x 3 = -0.838 expected, -0.832 measured; residue 0.000.",
 "- 10Eros-Max 5 s: 4.749 -> 3.900 s (-0.849). Later forwards 730 -> 581 ms x 3 = -0.447 expected, -0.440 measured; VAE decode -0.410 (host spread: 0.75-1.75 s per generation in both arms); text encode +0.006; residue 0.000.",
 "- 10Eros-Max fl2v 6 s: 6.261 -> 6.519 s (+0.257: the Sol clip is slower here). Later forwards 1135 -> 940 ms x 3 = -0.585 expected, -0.580 measured; VAE decode +0.767 (1.65-1.80 s in the three Sol reps, 0.85-1.17 s in the dense ones); other stages +0.073; residue 0.000. The slow decode fell on the Sol arm in two of this task's cells and on the dense arm in two others, and the t2v 6 s cell of the same job had 0.85 s in both arms: it is the busy-host VAE decode swing #792 reported, not Sol. fl2v adds a first-frame VAE encode of 0.11-0.12 s (not a table column).",
]
RECON_TAIL = [
 "- LightX2V 10 s: 12.205 -> 9.586 s (-2.619). Later forwards -1.999 expected, -1.977 measured; VAE decode -0.640 (host spread, not Sol); residue 0.000.",
 "- LightX2V 6 s: 6.401 -> 5.224 s (-1.178). Later forwards -1.073 expected, -1.065 measured; VAE decode -0.099; residue 0.000.",
 "- standard H3 6 s: 60.492 -> 43.680 s (-16.813). Later steps 1203 -> 850 ms x 48 = -16.946 expected, -16.900 measured; text encode +0.068, preamble -0.017, other +0.025; residue 0.000.",
]
DIST = [
 "- 10Eros-Max 10 s (the same clip as NVIDIA's 3.73 s; exabox pair): dense 10.42 s = 2.79x (+6.69 s); Sol 8.46 s = 2.27x (+4.73 s). Sparse step 1.43x over dense (the line is 1.55x = 1394 ms; 119 ms per step to cut).",
 "- 10Eros-Max 10 s on blx04 (job 811): default Sol 8.57 s = 2.30x (+4.84 s); all 4 sparse 8.00 s = 2.14x (+4.27 s), the closest row to the 3.73 s line. Sparse forward 1426 ms against this node's dense 1886 ms (job 730, another job): 1.32x (line 1217 ms; 209 ms to cut).",
 "- 10Eros-Max 6 s (NVIDIA publishes none; 2.25 s by interpolation): dense 5.37 s = 2.39x (+3.12 s); Sol 4.53 s = 2.01x (+2.28 s). Sparse step 1.36x (line 679 ms; 94 ms to cut).",
 "- 10Eros-Max 5 s (NVIDIA 1.65 s): dense 4.53 s = 2.74x (+2.88 s); Sol 3.60 s = 2.18x (+1.95 s). Sparse step 1.26x (line 471 ms; 110 ms to cut).",
 "- 10Eros-Max fl2v 6 s (2.25 s): dense 5.97 s = 2.65x (+3.72 s); Sol 6.29 s = 2.79x (+4.04 s; about 5.4 s with the dense arm's VAE decode, derived). Sparse step 1.21x (line 732 ms; 208 ms to cut): the lowest in the table.",
]
DIST_TAIL = [
 "- LightX2V 10 s: dense 12.12 s = 3.25x (+8.39 s); Sol 9.76 s = 2.62x (+6.03 s). Sparse step 1.43x (126 ms to cut).",
 "- LightX2V 6 s: dense 6.06 s = 2.70x (+3.81 s); Sol 4.92 s = 2.19x (+2.67 s) against 2.25 s. Sparse step 1.43x (67 ms to cut).",
 "- standard H3, 50 steps, 6 s: sparse step 1.42x (line 776 ms; 74 ms to cut). NVIDIA has no 6 s row and no optimized 49-forward row; its Base H3 (49 forwards, 8 GB200) is about 27.5 s at 6 s by interpolation: dense 60.25 s clip = 2.19x, Sol 43.67 s clip = 1.59x.",
 "- HyperFlow: #772's rows (6 s, jobs 720 and 723, no stage lines): 1.37x t2v, 1.28x fl2v.",
]
extra = json.load(open(sys.argv[3])) if len(sys.argv) > 3 else {}
rows = ROWS + extra.get("rows", []) + ROWS_TAIL
recon = RECON + extra.get("recon", []) + RECON_TAIL
dist = DIST + extra.get("dist", []) + DIST_TAIL
left = extra.get("left", "")
msg = ("Scoreboard, task #793 (1344x768, t2v with audio, 4 forwards unless marked; one Blackhole Galaxy 4x8; "
       "median (range) of 3 timed reps with both arms in one job, seconds (jobs 730 and 736: one arm per job, 2 reps); clip = text encode, denoise, VAE and audio decode, no export; a denoise tail of 0.02-0.03 s per clip is not shown). "
       "Sol = today's default (first forward dense). Rows from different nodes are not an A/B.\n\n"
       + HDR + "\n".join(rows) + "\n\n"
       "Per-step saving times the steps, plus each stage, against the clip change (mean of 3 reps):\n" + "\n".join(recon) + "\n\n"
       "Distance to the two lines (NVIDIA's whole-clip time against our text encode + denoise + VAE decode, which is the clip minus about 0.1 s of audio decode and bookkeeping; 1.55x per sparse step):\n" + "\n".join(dist) + "\n\n"
       + left + "\n\nNo row meets either line. Notes: tt-project/t793/NOTES.md; plan rows updated in tt-project/t775/NOTES.md.")
r = {"status": status, "message": msg, "no_push": "measurement and notes only"}
r.update(extra.get("result", {}))
tmp = os.path.join(run_dir, "result.json.tmp"); json.dump(r, open(tmp, "w"), indent=1); os.rename(tmp, os.path.join(run_dir, "result.json"))
if os.environ.get("T793_MD"):
    open(os.environ["T793_MD"], "w").write("## Full table (all measured rows)\n\n" + msg.rsplit("\n\n", 2)[0] + "\n")
print(len(msg), "chars;", status)
