# t793: same-clip scoreboard for the 3.7 s target (o93, plan #775 task A; continues #784)

Status 05:20 PST 11-27: every cell of the spec is measured (10Eros-Max 10 s, 6 s, 5 s and fl2v 6 s; LightX2V 10 s
and 6 s; standard H3 at 50 steps, 6 s), plus the 10 s arm with all four forwards sparse. Every paired row reconciles
to 0.000 s. No row meets either acceptance line. Not measured here: HyperFlow (rows are #772's) and the all-sparse
arm at 6 s (still derived in t775). Nothing lands from this task: measurement and notes only.

## Full table (all measured rows)

Scoreboard, task #793 (1344x768, t2v with audio, 4 forwards unless marked; one Blackhole Galaxy 4x8; median (range) of 3 timed reps with both arms in one job, seconds (jobs 730 and 736: one arm per job, 2 reps); clip = text encode, denoise, VAE and audio decode, no export; a denoise tail of 0.02-0.03 s per clip is not shown). Sol = today's default (first forward dense). Rows from different nodes are not an A/B.

| model | clip | arm | clip s | text encode | preamble | forward 1 | later forwards each | VAE decode | audio | other | job | node |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10Eros-Max | 10 s | dense | 10.51 (10.43-10.52) | 0.20 | 0.11 | 2.15 | 2161 ms | 1.43 | 0.06 | 0.05 | Slurm 240611 | exabox bh-glx-120-a07u08 |
| 10Eros-Max | 10 s | Sol | 8.56 (8.53-8.65) | 0.21 | 0.11 | 2.13 | 1513 ms | 1.45 | 0.06 | 0.04 | Slurm 240611 | exabox bh-glx-120-a07u08 |
| 10Eros-Max | 10 s | dense | 10.05 (9.68-10.43) | 0.33 | 0.14 | 1.88 | 1886 ms | 1.95 (1.65-2.25) | 0.06 | 0.05 | 730 | blx04 g15blx04 |
| 10Eros-Max | 10 s | Sol | 9.68 (8.90-10.46) | 0.25 | 0.13 | 1.87 | 1428 ms | 3.00 (2.24-3.76) | 0.07 | 0.08 | 736 | blx04 g15blx04 |
| 10Eros-Max | 10 s | Sol | 8.66 (7.96-9.39) | 0.21 | 0.11 | 1.88 | 1425 ms | 2.07 (1.37-2.76) | 0.06 | 0.03 | 811 | blx04 g15blx04 |
| 10Eros-Max | 10 s | Sol, all 4 sparse | 8.09 (7.85-9.49) | 0.21 | 0.10 | 1.44 | 1426 ms | 1.93 (1.68-3.35) | 0.06 | 0.04 | 811 | blx04 g15blx04 |
| 10Eros-Max | 6 s | dense | 5.47 (5.43-5.47) | 0.19 | 0.11 | 1.05 | 1053 ms | 0.85 | 0.04 | 0.04 | 811 | blx04 g15blx04 |
| 10Eros-Max | 6 s | Sol | 4.62 (4.61-4.63) | 0.19 | 0.11 | 1.05 | 774 ms | 0.85 | 0.05 | 0.04 | 811 | blx04 g15blx04 |
| 10Eros-Max | 5 s | dense | 4.63 (4.54-5.07) | 0.19 | 0.11 | 0.73 | 730 ms | 1.27 (1.20-1.75) | 0.05 | 0.04 | 811 | blx04 g15blx04 |
| 10Eros-Max | 5 s | Sol | 3.70 (3.66-4.34) | 0.20 | 0.12 | 0.73 | 581 ms | 0.80 (0.77-1.43) | 0.05 | 0.04 | 811 | blx04 g15blx04 |
| 10Eros-Max fl2v | 6 s | dense | 6.17 (6.12-6.49) | 0.42 | 0.10 | 1.13 | 1135 ms | 0.86 (0.85-1.17) | 0.05 | 0.05 | 811 | blx04 g15blx04 |
| 10Eros-Max fl2v | 6 s | Sol | 6.52 (6.41-6.63) | 0.46 | 0.12 | 1.13 | 940 ms | 1.74 (1.65-1.80) | 0.05 | 0.06 | 811 | blx04 g15blx04 |
| LightX2V | 10 s | dense | 12.21 (12.09-12.32) | 0.20 | 0.12 | 2.23 | 2233 ms | 2.85 (2.73-2.93) | 0.06 | 0.03 | 769 | blx04 g15blx04 |
| LightX2V | 10 s | Sol | 9.85 (8.79-10.12) | 0.21 | 0.11 | 2.23 | 1567 ms | 2.49 (1.44-2.66) | 0.06 | 0.03 | 769 | blx04 g15blx04 |
| LightX2V | 6 s | dense | 6.17 (6.11-6.93) | 0.20 | 0.12 | 1.19 | 1197 ms | 0.91 (0.89-1.76) | 0.05 | 0.05 | 787 | blx04 g15blx04 |
| LightX2V | 6 s | Sol | 5.02 (5.01-5.64) | 0.19 | 0.11 | 1.19 | 839 ms | 0.88 (0.87-1.50) | 0.05 | 0.05 | 787 | blx04 g15blx04 |
| standard H3, 50 steps | 6 s | dense | 60.25 (60.17-61.06) | 0.21 | 0.14 | 1.21 | 1203 ms (x48) | 0.89 (0.87-1.68) | 0.05 | 0.03 | 797 | blx04 g15blx04 |
| standard H3, 50 steps | 6 s | Sol | 43.67 (43.38-43.99) | 0.25 | 0.15 | 1.21 | 850 ms (x48) | 1.13 (0.90-1.42) | 0.04 | 0.06 | 797 | blx04 g15blx04 |

Per-step saving times the steps, plus each stage, against the clip change (mean of 3 reps):
- 10Eros-Max 10 s (exabox, paired): 10.489 -> 8.578 s (-1.911). Later forwards 2161 -> 1513 ms x 3 = -1.943 expected, -1.932 measured; tail, VAE decode and other +0.020; residue 0.000.
- 10Eros-Max 10 s (blx04 jobs 730/736, one arm per job): 1.83 s expected from the step, 0.37 s seen in the clip; the rest is VAE decode on a busy host (+1.05 s in the Sol job) and small stage differences. The exabox pair replaces it as the 10 s row.
- 10Eros-Max 10 s, default Sol -> all 4 forwards sparse (blx04 job 811): 8.671 -> 8.475 s (-0.196). First forward 1.88 -> 1.44 s = -0.439; later forwards +0.004; VAE decode +0.255 (busy-host swing, 1.37-3.35 s per rep); other stages -0.003; residue 0.000. A sparse first forward is worth 0.44 s per 10 s clip.
- 10Eros-Max 6 s: 5.454 -> 4.620 s (-0.833). Later forwards 1053 -> 774 ms x 3 = -0.838 expected, -0.832 measured; residue 0.000.
- 10Eros-Max 5 s: 4.749 -> 3.900 s (-0.849). Later forwards 730 -> 581 ms x 3 = -0.447 expected, -0.440 measured; VAE decode -0.410 (host spread: 0.75-1.75 s per generation in both arms); text encode +0.006; residue 0.000.
- 10Eros-Max fl2v 6 s: 6.261 -> 6.519 s (+0.257: the Sol clip is slower here). Later forwards 1135 -> 940 ms x 3 = -0.585 expected, -0.580 measured; VAE decode +0.767 (1.65-1.80 s in the three Sol reps, 0.85-1.17 s in the dense ones); other stages +0.073; residue 0.000. The slow decode fell on the Sol arm in two of this task's cells and on the dense arm in two others, and the t2v 6 s cell of the same job had 0.85 s in both arms: it is the busy-host VAE decode swing #792 reported, not Sol. fl2v adds a first-frame VAE encode of 0.11-0.12 s (not a table column).
- LightX2V 10 s: 12.205 -> 9.586 s (-2.619). Later forwards -1.999 expected, -1.977 measured; VAE decode -0.640 (host spread, not Sol); residue 0.000.
- LightX2V 6 s: 6.401 -> 5.224 s (-1.178). Later forwards -1.073 expected, -1.065 measured; VAE decode -0.099; residue 0.000.
- standard H3 6 s: 60.492 -> 43.680 s (-16.813). Later steps 1203 -> 850 ms x 48 = -16.946 expected, -16.900 measured; text encode +0.068, preamble -0.017, other +0.025; residue 0.000.

Distance to the two lines (NVIDIA's whole-clip time against our text encode + denoise + VAE decode, which is the clip minus about 0.1 s of audio decode and bookkeeping; 1.55x per sparse step):
- 10Eros-Max 10 s (the same clip as NVIDIA's 3.73 s; exabox pair): dense 10.42 s = 2.79x (+6.69 s); Sol 8.46 s = 2.27x (+4.73 s). Sparse step 1.43x over dense (the line is 1.55x = 1394 ms; 119 ms per step to cut).
- 10Eros-Max 10 s on blx04 (job 811): default Sol 8.57 s = 2.30x (+4.84 s); all 4 sparse 8.00 s = 2.14x (+4.27 s), the closest row to the 3.73 s line. Sparse forward 1426 ms against this node's dense 1886 ms (job 730, another job): 1.32x (line 1217 ms; 209 ms to cut).
- 10Eros-Max 6 s (NVIDIA publishes none; 2.25 s by interpolation): dense 5.37 s = 2.39x (+3.12 s); Sol 4.53 s = 2.01x (+2.28 s). Sparse step 1.36x (line 679 ms; 94 ms to cut).
- 10Eros-Max 5 s (NVIDIA 1.65 s): dense 4.53 s = 2.74x (+2.88 s); Sol 3.60 s = 2.18x (+1.95 s). Sparse step 1.26x (line 471 ms; 110 ms to cut).
- 10Eros-Max fl2v 6 s (2.25 s): dense 5.97 s = 2.65x (+3.72 s); Sol 6.29 s = 2.79x (+4.04 s; about 5.4 s with the dense arm's VAE decode, derived). Sparse step 1.21x (line 732 ms; 208 ms to cut): the lowest in the table.
- LightX2V 10 s: dense 12.12 s = 3.25x (+8.39 s); Sol 9.76 s = 2.62x (+6.03 s). Sparse step 1.43x (126 ms to cut).
- LightX2V 6 s: dense 6.06 s = 2.70x (+3.81 s); Sol 4.92 s = 2.19x (+2.67 s) against 2.25 s. Sparse step 1.43x (67 ms to cut).
- standard H3, 50 steps, 6 s: sparse step 1.42x (line 776 ms; 74 ms to cut). NVIDIA has no 6 s row and no optimized 49-forward row; its Base H3 (49 forwards, 8 GB200) is about 27.5 s at 6 s by interpolation: dense 60.25 s clip = 2.19x, Sol 43.67 s clip = 1.59x.
- HyperFlow: #772's rows (6 s, jobs 720 and 723, no stage lines): 1.37x t2v, 1.28x fl2v.

## Measured so far (blx04, node g15blx04, one Blackhole Galaxy 4x8; 10Eros-Max, 4 forwards, 1344x768, t2v with audio)

Mean of the 2 warm timed reps of each job (the first timed rep of a process is shown apart); seconds unless marked.

| clip | arm | gen wall (reps) | first rep | text encode | preamble | forward 1 | later forwards (each) | VAE decode (reps) | audio decode | other | job |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 s (243 f) | dense | 10.05 (10.43, 9.68) | 10.21 | 0.33 | 0.14 | 1.88 | 1886 ms | 1.95 (2.25, 1.65) | 0.06 | 0.05 | 730 |
| 10 s (243 f) | Sol (default: first step dense) | 9.68 (10.46, 8.90) | 10.36 | 0.25 | 0.13 | 1.87 | 1428 ms | 3.00 (3.76, 2.24) | 0.07 | 0.08 | 736 |

- Against NVIDIA's 3.73 s (8 B300) for this clip: dense 2.70x their time (+6.32 s), Sol 2.60x (+5.95 s).
  Text encode + denoise + VAE decode alone: 9.97 s dense, 9.57 s Sol.
- Per-step line (1.55x over dense): Sol's later steps are 1.32x faster (1886 -> 1428 ms); the line is 1217 ms,
  211 ms per step still to cut.
- 0 program-cache misses in every timed rep. Step times repeat within 1%.
- The VAE decode is slow and uneven in these jobs: 1.65-3.76 s per rep, against 1.34-1.37 s for the same decode in
  job 685 (21:06 PST 11-26). #772's 10 s job at the same hour shows the same spread (1.61-3.62 s). The host was busy
  (load average 31-42 on 64 cores, other tasks' CPU work), and the decode's host side is what moves. With a 1.35 s
  decode the clip would be about 9.4 s dense and 8.0 s Sol (derived, not measured). The batched 10 s cell (both arms
  in one process, host load logged with each gen) is the check; `s2.plan`'s one-arm repeats are dropped.
- Job 730 ended "failed, exit 7": that is `run793.sh`'s own out-of-time code, not a fault. The dense arm took 279 s
  (first kernel compile at 243 frames), the Sol arm then loaded for 109 s and no gen fit before the 570 s budget.
  Log tail: `[t793] sol: out of time, progress kept` / `T793_EXIT=7` / `STATUS: failed EXIT CODE: 7 RUNTIME: 402.0s`;
  the broker's post-job gate found the device healthy (32/32 chips, no reset). Job 736 finished the Sol arm.
- 6 s rows already on record from #772 (same tree and box, jobs 720 and 723; wall and later steps only):
  t2v dense 5.80 s, 1048 ms per step; t2v hf1 (Sol without sinks) 5.53 s, 765 ms (1.37x); fl2v dense 6.40 s, 1136 ms;
  fl2v hf1 5.57 s, 890 ms (1.28x). #772 has no default-Sol or LightX2V row at 6 s, so the batched cells measure them here.

## Measured, batched form: LightX2V, 4 forwards, 10 s and 6 s (blx04, node g15blx04)

Both arms in one process, interleaved (dense, Sol, Sol, dense, dense, Sol), one model load, 3 timed traced reps per
arm, 0 program-cache misses in every timed rep. Median (range) of the 3 reps; seconds unless marked. `sol` is
`H3_SOL_ATTN=1` alone, so forward 1 is dense in both arms. Output of `python3 tt-project/t793/table793alt.py`.

| clip | arm | clip wall | text encode | preamble | forward 1 | later forwards (each) | denoise tail | VAE decode | audio decode | other | text encode + denoise + VAE decode | job |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10 s (243 f) | dense | 12.21 (12.09-12.32) | 0.20 (0.18-0.22) | 0.12 (0.11-0.12) | 2.23 (2.22-2.23) | 2233 ms (2233-2235) | 0.02 | 2.85 (2.73-2.93) | 0.06 | 0.03 (0.03-0.07) | 12.12 (11.97-12.23) | 769 |
| 10 s (243 f) | sol | 9.85 (8.79-10.12) | 0.21 (0.20-0.22) | 0.11 | 2.23 (2.22-2.24) | 1567 ms (1563-1594) | 0.02 | 2.49 (1.44-2.66) | 0.06 | 0.03 (0.03-0.04) | 9.76 (8.71-10.03) | 769 |
| 6 s (158 f) | dense | 6.17 (6.11-6.93) | 0.20 (0.20-0.22) | 0.12 (0.11-0.14) | 1.19 (1.18-1.20) | 1197 ms (1186-1199) | 0.02 | 0.91 (0.89-1.76) | 0.05 | 0.05 (0.03-0.06) | 6.06 (6.01-6.85) | 787 |
| 6 s (158 f) | sol | 5.02 (5.01-5.64) | 0.19 (0.19-0.21) | 0.11 (0.11-0.13) | 1.19 (1.18-1.19) | 839 ms (835-843) | 0.03 | 0.88 (0.87-1.50) | 0.05 | 0.05 (0.05-0.06) | 4.92 (4.90-5.55) | 787 |

Reconciliation (means of the 3 reps of each arm; stage differences against the clip difference):

- 10 s, dense -> sol: clip 12.205 -> 9.586 s (-2.619 s). Later steps 2233 -> 1567 ms x 3 = -1.999 s expected,
  -1.977 s measured. The other stages: VAE decode -0.640, text encode +0.006, preamble -0.005, forward 1 +0.007,
  other -0.011. Sum -2.619 s, residue 0.000 s.
- 6 s, dense -> sol: clip 6.401 -> 5.224 s (-1.178 s). Later steps 1197 -> 839 ms x 3 = -1.073 s expected,
  -1.065 s measured. The other stages: VAE decode -0.099, text encode -0.011, preamble -0.007. Sum -1.178 s,
  residue 0.000 s.
- Of the 10 s clip gain, 2.0 s is Sol and 0.64 s is not: Sol does not touch the VAE decode, and one Sol rep decoded
  in 1.44 s while the other five reps of the cell took 2.5-2.9 s (host load average 41-52 on 64 cores during the
  cell). With equal decode times the Sol clip is about 10.2 s, not 9.6-9.9 s. At 6 s the first rep of each arm had
  the slow decode (1.76 s dense, 1.50 s Sol, host load 78-88); the other four are 0.87-0.91 s.
- Forward 1 costs the same in both arms (2.23 s at 10 s, 1.19 s at 6 s): Sol's default keeps it dense. That is one
  whole dense step that the sparse arm still pays; a sparse forward 1 would save about 0.67 s at 10 s and 0.36 s at
  6 s (derived from the later steps, not measured).

Distance to the two acceptance lines:

- Whole clip against NVIDIA (10 s: 3.73 s on 8 B300; 6 s: not published, 2.25 s by interpolation), text encode +
  denoise + VAE decode: 10 s dense 12.12 s (3.25x their time, +8.39 s), 10 s sol 9.76 s (2.62x, +6.03 s); 6 s dense
  6.06 s (2.70x, +3.81 s), 6 s sol 4.92 s (2.19x, +2.67 s).
- Sparse step against the dense step (line 1.55x): 10 s 2233 -> 1567 ms = 1.43x (line 1441 ms, 126 ms per step
  still to cut); 6 s 1197 -> 839 ms = 1.43x (line 772 ms, 67 ms per step still to cut).
- LightX2V's dense step is slower than 10Eros-Max's on this node (other jobs: 2233 against 1886 ms at 10 s, 18%;
  1197 against 1048 ms at 6 s, 14%), and its Sol gain is larger (1.43x against 1.32x at 10 s).

Job 769 ended "failed, exit 1" after it had finished the 10 s cell (`done` written, 3 whole cycles, rows valid).
It failed in the untimed switch gen of the next cell (158 frames). First error line:
`E RuntimeError: audio CCL is not prepared for this decoder/shape; warm before capture`
(`models/tt_dit/models/audio_vae/vocoder_ltx.py:497`). Log tail: `FAILED ...test_t793_alt.py::test_t793_alt[blackhole-4x8]
- RuntimeError: audio CCL is not prepared for this decoder/shape; warm before capture` / `1 failed, 2 warnings in
227.79s` / `Closing devices in cluster completed` / `[t793] lightx2v pytest rc=1, cells left 2 -> 1, gens 0 -> 10,
job_s=259` / `[t793] lightx2v did not pass`. Cause: a fault of this task's driver, not of the model or the box. At a
cell start the driver released only the denoise traces; the audio decoder's trace of the last clip length stayed
live, and the vocoder refuses its eager warm for a new shape while another of its traces is live
(`vocoder_ltx.py:485-497`). The chain's next job (787) ran the 6 s cell alone and passed. Fix (03:05 PST, driver
only, checked by `py_compile`, not yet run on a device): `_force_cold` now calls `pipeline.release_traces()`, the
pipeline's own full release, as #790's driver does since its job 782. The copy in the queued exabox run's folder was
replaced too (old copy kept beside it as `test_t793_alt.py.before-release-fix`). Worst case of the fix is the old
behaviour: one cell per job, progress kept.

Jobs and box time so far for the batched rows: blx04 2 jobs (769: 259 s, 787: 255 s; 8.6 box-minutes, 20 gens);
exabox 1 CPU build job (240160) and 1 device job (240207, 9.3 node-minutes of its 10-minute limit, kernel compile only, no row).

## Measured, batched form: 10Eros-Max 10 s paired (exabox) and standard H3 50 steps 6 s (blx04)

Same method as the LightX2V rows: both arms in one process, interleaved, one model load, 3 timed traced reps per arm.
Median (range); seconds unless marked. Rows from different nodes are not compared with each other.

| model | clip | arm | forwards | clip wall | text encode | preamble | forward 1 | later forwards each | VAE decode | audio | other | text encode + denoise + VAE decode | job | node |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10Eros-Max | 10 s (243 f) | dense | 4 | 10.51 (10.43-10.52) | 0.20 | 0.11 | 2.15 (2.12-2.16) | 2161 ms (2143-2162) | 1.43 (1.43-1.44) | 0.06 | 0.05 | 10.42 | Slurm 240611 | exabox bh-glx-120-a07u08 |
| 10Eros-Max | 10 s (243 f) | Sol | 4 | 8.56 (8.53-8.65) | 0.21 | 0.11 | 2.13 (2.13-2.16) | 1513 ms (1499-1522) | 1.45 (1.43-1.47) | 0.06 | 0.04 | 8.46 | Slurm 240611 | exabox bh-glx-120-a07u08 |
| standard H3 | 6 s (158 f) | dense | 49 (50 steps) | 60.25 (60.17-61.06) | 0.21 | 0.14 | 1.21 | 1203 ms (1199-1203) | 0.89 (0.87-1.68) | 0.05 | 0.03 | 60.17 | 797 | blx04 g15blx04 |
| standard H3 | 6 s (158 f) | Sol | 49 (50 steps) | 43.67 (43.38-43.99) | 0.25 | 0.15 | 1.21 | 850 ms (842-857) | 1.13 (0.90-1.42) | 0.04 | 0.06 | 43.57 | 797 | blx04 g15blx04 |

Reconciliation (mean of 3 reps each; per-step saving times the steps it applies to, plus each stage outside the steps):
- 10Eros-Max 10 s, exabox: clip 10.489 -> 8.578 s (-1.911 s). Later steps 2161 -> 1513 ms x 3 = -1.943 s expected,
  -1.932 s measured; denoise tail +0.011, VAE decode +0.015, other -0.006; residue 0.000 s. This is the paired form
  of the 730/736 row: on a quiet node the VAE decode is 1.43-1.47 s in every rep and the whole Sol saving shows in
  the clip time (the blx04 pair showed 0.37 s of it because its VAE decode swung by 1.05 s).
- standard H3 6 s, blx04: clip 60.492 -> 43.680 s (-16.813 s). Later steps 1203 -> 850 ms x 48 = -16.946 s expected,
  -16.900 s measured; text encode +0.068, preamble -0.017, other +0.025; residue 0.000 s. The timed reps of job 797
  had program-cache misses (17 dense, 4 Sol in all): the step time is steady across reps (1199-1203 and 842-857 ms),
  so they did not move the row by more than its range.

Distance to the two acceptance lines:
- 10Eros-Max 10 s (exabox): dense 2.79x NVIDIA's 3.73 s (+6.69 s); Sol 2.27x (+4.73 s). Sparse step 1.43x over
  dense (line 1.55x = 1394 ms; 119 ms per step still to cut).
- standard H3 6 s: sparse step 1.42x over dense (line 1.55x = 776 ms; 74 ms per step still to cut). NVIDIA
  publishes no 6 s row and no optimized 49-forward row: its Base H3 rows (49 forwards, 8 GB200) are 18.25 s at 5 s
  and 50.66 s at 10 s, about 27.5 s at 6 s by interpolation; against that, dense is 2.19x and Sol 1.59x. Against
  the 4-forward 6 s figure (2.25 s, interpolated) the row is 26.7x and 19.4x, which is a different recipe.

## Measured, batched form: 10Eros-Max 6 s, 5 s and fl2v 6 s with stage lines (blx04 job 811)

Both arms in one process, interleaved, one model load for both cells, 3 timed traced reps per arm, 0 program-cache
misses in every timed rep. Median (range); seconds unless marked. Host load average about 115 during the job.
The fl2v rows have one more stage, the first-frame VAE encode (0.11 s dense, 0.12 s Sol), not in the table's columns.

| model | clip | arm | forwards | clip wall | text encode | preamble | forward 1 | later forwards each | VAE decode | audio | other | text encode + denoise + VAE decode | job | node |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10Eros-Max | 6 s (158 f) | dense | 4 | 5.47 (5.43-5.47) | 0.19 | 0.11 | 1.05 (1.04-1.05) | 1053 ms (1045-1054) | 0.85 (0.84-0.85) | 0.04 | 0.04 | 5.37 (5.35-5.39) | 811 | blx04 g15blx04 |
| 10Eros-Max | 6 s (158 f) | Sol | 4 | 4.62 (4.61-4.63) | 0.19 | 0.11 | 1.05 | 774 ms (772-774) | 0.85 (0.84-0.85) | 0.05 | 0.04 | 4.53 (4.52-4.55) | 811 | blx04 g15blx04 |
| 10Eros-Max | 5 s (124 f) | dense | 4 | 4.63 (4.54-5.07) | 0.19 | 0.11 | 0.73 | 730 ms (723-732) | 1.27 (1.20-1.75) | 0.05 | 0.04 | 4.53 (4.45-4.99) | 811 | blx04 g15blx04 |
| 10Eros-Max | 5 s (124 f) | Sol | 4 | 3.70 (3.66-4.34) | 0.20 | 0.12 | 0.73 | 581 ms (581-583) | 0.80 (0.77-1.43) | 0.05 | 0.04 | 3.60 (3.57-4.24) | 811 | blx04 g15blx04 |
| 10Eros-Max fl2v | 6 s (158 f) | dense | 4 | 6.17 (6.12-6.49) | 0.42 (0.41-0.44) | 0.10 | 1.13 | 1135 ms (1131-1136) | 0.86 (0.85-1.17) | 0.05 | 0.05 | 5.97 (5.92-6.27) | 811 | blx04 g15blx04 |
| 10Eros-Max fl2v | 6 s (158 f) | Sol | 4 | 6.52 (6.41-6.63) | 0.46 (0.44-0.47) | 0.12 | 1.13 | 940 ms (940-941) | 1.74 (1.65-1.80) | 0.05 | 0.06 | 6.29 (6.18-6.40) | 811 | blx04 g15blx04 |

Reconciliation (mean of 3 reps each):
- 6 s: clip 5.454 -> 4.620 s (-0.833 s). Later steps 1053 -> 774 ms x 3 = -0.838 s expected, -0.832 s measured;
  residue 0.000 s.
- 5 s: clip 4.749 -> 3.900 s (-0.849 s). Later steps 730 -> 581 ms x 3 = -0.447 s expected, -0.440 s measured; VAE
  decode -0.410 s; text encode +0.006; residue 0.000 s. The VAE decode difference is not Sol's: at 124 frames the
  decode took 0.75-1.75 s per generation in both arms of this process (dense 0.78 in an untimed gen, then 1.75, 1.27,
  1.20; Sol 1.43, 0.80, 0.77), on a host with load average 115. Sol's own saving at 5 s is the 0.44 s in the steps.
- fl2v 6 s: clip 6.261 -> 6.519 s (+0.257 s: Sol's clip is slower in this cell). Later steps 1135 -> 940 ms x 3 =
  -0.585 s expected, -0.580 s measured; VAE decode +0.767 s; text encode +0.028, first-frame VAE encode +0.006,
  preamble +0.006, denoise tail +0.017, other +0.016; residue 0.000 s. The VAE decode took 1.65-1.80 s in all three
  timed Sol reps and 0.85, 0.86 and 1.17 s in the dense ones; one untimed Sol gen of the same process decoded in
  0.87 s. Across this task's cells the slow decode fell on the Sol arm twice (here; job 736) and on the dense arm
  twice (LightX2V 10 s; the 5 s cell above), and the t2v 6 s cell of the same job had 0.85 s in both arms, so this
  is the busy-host decode swing #792 reported (msg 1096), not an effect of Sol. With equal decodes Sol saves 0.58 s.

Distance to the two acceptance lines (NVIDIA's time against text encode + denoise + VAE decode):
- 6 s (NVIDIA publishes none; 2.25 s by interpolation): dense 5.37 s, 2.39x (+3.12 s); Sol 4.53 s, 2.01x (+2.28 s).
  Sparse step 1.36x over dense (line 1.55x = 679 ms; 94 ms per step still to cut).
- 5 s (NVIDIA 1.65 s on 8 B300): dense 4.53 s, 2.74x (+2.88 s); Sol 3.60 s, 2.18x (+1.95 s). Sparse step 1.26x
  (line 1.55x = 471 ms; 110 ms per step still to cut): the shorter the clip, the smaller Sol's gain per step.
- fl2v 6 s (2.25 s by interpolation): dense 5.97 s, 2.65x (+3.72 s); Sol 6.29 s, 2.79x (+4.04 s; about 5.4 s and
  2.4x with the dense arm's decode, derived). Sparse step 1.21x (line 1.55x = 732 ms; 208 ms per step still to
  cut): the lowest ratio in the table (#772's fl2v rows: 1136 -> 890 ms, 1.28x, for its hf1 arm).

## Measured, batched form: 10Eros-Max 10 s, all four forwards sparse against default Sol (blx04 job 811)

Same job and model load as the 6 s, 5 s and fl2v cells; `solall` is `H3_SOL_ATTN=1 H3_SOL_DENSE_STEPS=0`, `sol` is
`H3_SOL_ATTN=1` alone (first forward dense). 3 timed reps per arm, 0 program-cache misses in every timed rep.

| model | clip | arm | forwards | clip wall | text encode | preamble | forward 1 | later forwards each | VAE decode | audio | other | text encode + denoise + VAE decode | job | node |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 10Eros-Max | 10 s (243 f) | Sol, all sparse | 4 | 8.09 (7.85-9.49) | 0.21 | 0.10 | 1.44 | 1426 ms (1423-1430) | 1.93 (1.68-3.35) | 0.06 | 0.04 | 8.00 (7.76-9.39) | 811 | blx04 g15blx04 |
| 10Eros-Max | 10 s (243 f) | Sol (default) | 4 | 8.66 (7.96-9.39) | 0.21 | 0.11 | 1.88 (1.88-1.89) | 1425 ms (1423-1431) | 2.07 (1.37-2.76) | 0.06 | 0.03 | 8.57 (7.85-9.30) | 811 | blx04 g15blx04 |

Reconciliation (mean of 3 reps each), default Sol -> all sparse: clip 8.671 -> 8.475 s (-0.196 s). First forward
1.88 -> 1.44 s = -0.439 s; later forwards 1425 -> 1426 ms x 3 = +0.004 s; VAE decode +0.255 s (busy-host swing:
1.37-3.35 s per rep in this cell); text encode +0.006, denoise tail -0.009; residue 0.000 s. Making the first
forward sparse is worth 0.44 s per 10 s clip; the #775 derivation (7.5 s with a 1.35 s VAE decode) holds: 8.00 s
here with a 1.93 s decode.

Distance: all sparse 8.00 s against NVIDIA's 3.73 s is 2.14x (+4.27 s); default Sol 8.57 s is 2.30x (+4.84 s). The
sparse forward against the dense forward of this node (1886 ms, job 730, another job): 1.32x (line 1.55x = 1217 ms;
209 ms per forward still to cut). The paired exabox row gives 1.43x on its node.

## Exabox outcome and the change of plan (05:00 PST 11-27)

Exabox run `t793-e1-1127T095047` on bh-glx-120-a07u08: 1 CPU build job (240160) and 4 device jobs of 10 minutes
(240207 kernel compile only, 240329, 240611, 240668; each ended out of time with progress kept, exit 75 by design).
One cell of five finished (`243:t2v:dense+sol`, the rows above). A 6 s cell cannot finish there in a 10-minute job:
start-up and load take about 70 s and each untimed warm-up generation at 158 frames takes 135-169 s (about 30 s on
blx04); a cell has 4 arm switches, so about 700 s. The coordinator's update of 04:57 PST allows exabox jobs of up to
30 minutes, but the wrapper still refuses `--time` above 10 (`tt-project/exabox/submit.sh:96`) and the harness rule
caps a device job at 600 s on every path, so no longer job was queued. Instead: chain `exachain793` stopped, the run
cancelled through the wrapper (including pending job 240741), its finished cell fetched (`t793/exafetch.sh` ->
`/home/smarton/fasth3/data/t793/out_exa`), and the 4 cells left went to blx04, where a whole cell takes 125-160 s
and 2 or 3 cells fit one 10-minute broker job (`alt2.plan`: `158:t2v:dense+sol`, `124:t2v:dense+sol`,
`158:fl2v:dense+sol`, `243:t2v:solall+sol`; chain `chain793alt2`, first job 811 at 05:05 PST).

Per-arm progress (item 3 of that update) was not added to the driver: on blx04 a cell runs whole in one process, so
no arm or warm-up is repeated, and a row built from arms of two jobs would break the rule that both arms come from
ONE job. The second cell of job 811 is the first device run of the `release_traces()` fix (job 769's audio trace
failure).

Jobs and box time for the batched rows, all: blx04 4 jobs (769: 259 s, 787: 255 s, 797: 458 s, 811: 451 s with
all four cells of `alt2.plan`; 23.7 box-minutes, 70 gens); exabox 1 CPU build job and 4 device jobs (10-minute limit each; 28.5 node-minutes used by the Slurm records in
`tt-project/exabox/JOBS.md`: 9.3, 6.6, 8.0 and 4.5; 1 cell), and one more queued job (240741) cancelled before it started.

## Reconciliation of the 10 s 4-forward row

Question (user, msg 1050): Sol saves 458 ms per forward (1886 -> 1428), about 1.8 s over 4, but the clip only drops
10.05 -> 9.68 s (0.37 s). Where are the other 1.46 s?

Answer: 0.46 s is real (forward 1 runs dense under Sol, so only 3 forwards save), 1.05 s is VAE decode running slower
in the Sol job on a busy host (noise: the decode is the same code in both arms), and the rest nets to -0.05 s.
The arms ran in two broker jobs 10 minutes apart (730 at 23:46 PST, 736 at 23:56 PST), not in one job.

Per run and arm, seconds, from `/home/smarton/fasth3/data/t793/out/eros4_f243_t2v/{dense,sol}/results.jsonl` (every
row sums to its clip time within 1 ms; 0 program-cache misses; no file export inside the timed clip):

| run (seed) | arm | clip | text encode | preamble | forward 1 | forwards 2-4 (each) | denoise tail | VAE decode | audio decode | other |
|---|---|---|---|---|---|---|---|---|---|---|
| first timed (0) | dense | 10.205 | 0.268 | 0.144 | 1.860 | 5.594 (1.864, 1.863, 1.867) | 0.026 | 2.190 | 0.056 | 0.067 |
| first timed (0) | Sol | 10.361 | 0.226 | 0.135 | 1.860 | 4.267 (1.425, 1.419, 1.423) | 0.019 | 3.736 | 0.057 | 0.062 |
| | Sol - dense | +0.156 | -0.042 | -0.009 | 0.000 | -1.328 | -0.007 | +1.546 | +0.001 | -0.005 |
| repetition 1 (1) | dense | 10.427 | 0.405 | 0.147 | 1.873 | 5.650 (1.883, 1.888, 1.878) | 0.016 | 2.249 | 0.056 | 0.033 |
| repetition 1 (1) | Sol | 10.459 | 0.255 | 0.116 | 1.870 | 4.291 (1.430, 1.428, 1.433) | 0.043 | 3.760 | 0.078 | 0.047 |
| | Sol - dense | +0.032 | -0.151 | -0.031 | -0.003 | -1.359 | +0.028 | +1.511 | +0.023 | +0.014 |
| repetition 2 (2) | dense | 9.681 | 0.257 | 0.123 | 1.877 | 5.669 (1.892, 1.894, 1.883) | 0.016 | 1.649 | 0.056 | 0.034 |
| repetition 2 (2) | Sol | 8.903 | 0.239 | 0.147 | 1.877 | 4.275 (1.432, 1.423, 1.420) | 0.019 | 2.244 | 0.056 | 0.046 |
| | Sol - dense | -0.778 | -0.018 | +0.023 | -0.001 | -1.394 | +0.003 | +0.595 | 0.000 | +0.012 |
| mean of repetitions 1-2 | Sol - dense | -0.373 | -0.084 | -0.004 | -0.002 | -1.376 | +0.016 | +1.053 | +0.011 | +0.013 |

The expected 4 x 0.458 = 1.834 s against the measured 0.373 s leaves 1.461 s:

| part | s | kind | lever |
|---|---|---|---|
| Forward 1 runs dense in both arms (1.87 s; default `H3_SOL_DENSE_STEPS=1`), so 3 forwards save, not 4 | 0.458 | real | 445 ms per clip if forward 1 runs sparse too (`H3_SOL_DENSE_STEPS=0`, as job 685 ran: first step 1400 ms). Quality decides it: #772 (Sol defaults per model) |
| VAE decode slower in the Sol job (3.76, 2.24 s) than in the dense job (2.25, 1.65 s) | 1.053 | noise, busy host | Against the quiet 1.35 s (job 685: 1.35-1.37 s dense, 1.34 s Sol, one job) the decode lost 0.3-2.4 s per clip here: on average 0.6 s in the dense job and 1.65 s in the Sol job. Lever: keep the decode's host part off contended cores (#792 splits device and host time) |
| Text encode (one slow dense run, 0.405 s against about 0.25 s) | -0.084 | noise | none (text encode itself is 250 ms) |
| Preamble, forward 1, denoise tail, audio decode, other | +0.034 | noise | none |
| Sum | 1.461 | | |

- Repetition 1 shows no gain because the 1.359 s saved in forwards 2-4 (plus 0.18 s in text encode and preamble) was
  eaten by a VAE decode 1.511 s slower (3.760 against 2.249 s). Repetition 2 shows 0.78 s because the decode was only
  0.595 s slower (2.244 against 1.649 s) against 1.394 s saved in the forwards.
- Mask pre-pass: no cost outside the sparse forwards. Forward 1 costs the same in both arms (within 3 ms), and the
  first sparse forward costs the same as the later ones (1425-1432 against 1419-1433 ms). The pre-pass sits inside
  each sparse forward's 1428 ms (attention with pre-pass about 730 ms of it, t764/NOTES.md).
- Warm-up: none in the steps (the first timed run's forwards match the later runs within 1.5%). The first timed
  run of each process is kept out of the table mean anyway.
- Real cost Sol does not touch, at quiet-box values: forward 1 1.87 s, VAE decode 1.35 s, text encode 0.25 s,
  preamble 0.13 s, audio decode 0.06 s, other 0.05 s = 3.7 s of a Sol clip that would be 8.0 s on a quiet box
  (9.4 s dense). Inside each sparse forward about 690 ms is not attention (cross-chip matmuls 527, other kernels 93,
  idle and dispatch about 65; t775/NOTES.md section 2): #769's and task B's levers.
- Levers by size: decode back to its quiet time 300-2400 ms per clip on a busy box; sparse forwards to the 1.55x
  line 3 x 211 = 633 ms; forward 1 sparse 445 ms.
- Not proven by these logs: that the Sol job's extra decode time is only host load, since the arms ran in
  different jobs. Job 685 (both arms in one quiet job, decode equal within 30 ms) says it is. The rerun with both
  arms alternating in one exabox job settles it.

## Plan for the rows left (batched; replaces the one-arm plans `s1.plan` and `s2.plan`)

Rule (coordinator updates of 00:55 and 01:20 PST, user msgs 1050, 1057, 1064): every row has both arms in ONE job,
alternating, one model load, at least 3 timed reps each, stage times per rep; median and range are reported, and a row
only when its stage differences add up to its clip difference. Device work goes to exabox; blx04 is shared with
users, who go first.

How one job runs (`test_t793_alt.py`): the model is loaded once and runs the cells that fit into the job's 600 s.
A cell is one clip length and request shape with two arms. Inside a cell the arms are interleaved in mirrored order
(cycle 0: a b, cycle 1: b a, cycle 2: a b), seed = cycle, 3 timed traced gens per arm. This is the reading of
"alternating (dense, Sol, dense, Sol)" taken here, for two reasons: the pipeline drops its traces whenever the Sol
setting of a request changes (`pipeline_minimax_h3.py:3419-3443`), so every arm switch needs one untimed eager gen
before a timed one, and the mirrored order needs 4 such switches per cell instead of 6; and each arm sits equally
early and late in the job, so a drift of the box over the job cancels. A row uses only the gens of one process (the
cell's `done` file names it); a cell cut short is run again from its start by the next job.

Arms: `dense` (no `H3_SOL_*`), `sol` (`H3_SOL_ATTN=1` alone: forward 1 dense, 2 dense layers, tau 1.0, sinks on;
#772 calls it `d1`), `solall` (`H3_SOL_ATTN=1 H3_SOL_DENSE_STEPS=0`: every forward sparse, the lever the
reconciliation above names). Dropped: tau 0 and tau -100 (ruled out by #772's tau sweep), and the one-arm repeats
of the 10 s rows (`s2.plan`'s 3 more reps). The batched 10 s cell is not a repeat of jobs 730 and 736: it is the
paired row the rule asks for, and it settles whether the Sol job's slower VAE decode was host load.

| where | model | cells (frames:request:arms), in job order | jobs expected | box time expected |
|---|---|---|---|---|
| exabox, node bh-glx-120-a07u08, one run of `tt-project/exabox/submit.sh` (`--time 10 --repeat 12`) | 10Eros-Max, 4 forwards | 243:t2v:dense+sol, 158:t2v:dense+sol, 124:t2v:dense+sol, 158:fl2v:dense+sol, 243:t2v:solall+sol | 1 CPU build job, 2-4 jobs that compile kernels for the new tree, 4-5 measuring jobs | 60-90 node-minutes on one node |
| blx04 (g15blx04), broker jobs through `blx04-submit.sh`, preemptable | LightX2V (4 forwards) | 243:t2v:dense+sol, 158:t2v:dense+sol (one model load for both) | 2-3 | 20-30 min |
| blx04 | standard H3 (50 steps) | 158:t2v:dense+sol, 3 cycles wanted, counted from 1 whole cycle, switch gens at 2 steps | 1-2 | 10-20 min |

Against the one-arm plan (11 jobs left in `s1.plan` and `s2.plan`, each with its own model load, about 110
box-minutes of blx04): 5 jobs or fewer on blx04 (30-50 min) and one exabox run on one node.

Why this split: exabox holds the converted weights of 10Eros-Max only (complete since Slurm job 240095 rendered the
6 s clip warm on bh-glx-120-a07u08: 10.43 s and 10.49 s for 8 forwards). The LightX2V LoRA and the standard-H3
converted weights are not staged there, and staging them is a cache fill this task was told not to start, so those
two models run on blx04. Rows of one cell always share a node; an exabox row is never set against a blx04 row as an
A/B (different AI clock and host), only against NVIDIA's figures and the 1.55x line.

Standard H3 at 50 steps: one timed gen is about 55 s or more, so three cycles (6 timed gens and 4 switch gens) do not
fit one 600 s job. The cell asks for 3 cycles, counts when at least 1 whole cycle is in, and runs its untimed switch
gens at 2 steps; the notes will say how many reps the row has, and the timed gens' `cache_misses` show whether a
2-step switch gen left compile work to a timed gen.

The exabox run uses its own remote tree (`trees/t793`, from the local worktree `tt-project/worktrees/t793` at
60a701ca0a6f) because a tree with a queued job cannot take a second run and another task's tree must not be moved.
Its kernel cache starts empty; the first jobs compile kernels and end with exit 75, which `--repeat` reruns. It was
submitted before #800's recipe note because it only reads the 10Eros-Max weight cache, which is complete.

HyperFlow is in acceptance line 2 but not in this task's cell list; its dense and sparse rows are #772's
(`tt-project/t772/NOTES.md`).

## What runs

- `exachain793.sh` (detached as `exachain793`, run 3027): submits the exabox run, waits for it, fetches it to
  `/home/smarton/fasth3/data/exabox/<run>` and merges its `out/` into `/home/smarton/fasth3/data/t793/out_exa`.
  State `exa.state`, log `exa.log`, one line per run in `exa.results`, end marker `exa.done` (0 = every cell done).
  One more run on the same node if cells are left and the last job still made progress. Job script `exa793.sh`.
- `chain793alt.sh alt1.plan` (detached as `chain793alt`, run 3027): one blx04 broker job per plan line
  (`run793alt.sh`), each 600 s or below and preemptable. It submits only while the broker shows no running or queued
  job (so its job starts at once and is not cancelled in the queue by sulphur's users-first guard), and tries a line
  up to 12 times while it makes progress or was preempted. State `alt1.state`, results `alt1.results`, end marker
  `alt1.done`. Tree `tt-project/worktrees/t772` at 60a701ca0a6f, caches `/home/smarton/fasth3/data/t772/{jit,dit_cache/all}`.
- Exabox run `t793-e1-1127T095047` (node bh-glx-120-a07u08, AI clock 32x1350) at 03:08 PST: CPU build job 240160
  done (02:16 PST); device job 240207 (02:43-02:53 PST) compiled kernels for the new tree until pytest's timeout
  (kernel cache 0 -> 2332 M, no cell done, exit 75 by design: `[exa793] progress kept, cells left: run it again`);
  job 240329 (repeat 2 of 12) is pending behind six other FastH3 jobs for the two nodes FastH3 may use.
- blx04 chain at 03:08 PST: unit `lx2v` done (jobs 769, 787); unit `h3-50` waits for a broker with no job running or
  queued (sulphur's and #790's jobs hold it).
- What changed for user msgs 1057 and 1064 (orders o126, o128): the blx04 jobs no longer wait for 03:00 PST or for
  sulphur's stream-proof file; they run in the gaps as preemptable batch jobs after `ttp occupancy blx04 --step test`
  (inside `blx04-submit.sh`), and the bulk (5 of 8 cells) is on exabox.

## Stage lines (method of #697, tt-project/t697/NOTES.md:286-293)

Per gen, from the pipeline's own section events and a stamp at each step's start (a class-level wrap of
`set_sol_dense_step`, logging only): `encoder_s` (text encode), `vae_encode_s` (first frame, fl2v), `preamble_s`
(denoise start to first step start), `step1_s`, `step_ms` (steps 2..n), `denoise_tail_s`, `audio_s`, `vae_s`,
`other_s` (wall minus all sections), `cache_misses`. Together they are the gen's wall time, so the differences of a
cell's two arms must sum to its clip difference; `table793alt.py` checks this per cell (tolerance 0.03 s) and prints
the cell as not reported when it fails.

## Where results are

- Batched cells: `<root>/<model>_f<frames>_<task>/<arm>+<arm>/` with `results.jsonl` (one line per gen: `kind`
  switch or timed, `cycle`, `arm`, `run` = job.pid, `box`), `done` (JSON: run, cycles) and one mp4. Roots:
  `/home/smarton/fasth3/data/t793/out_exa` (exabox) and `/home/smarton/fasth3/data/t793/out_alt` (blx04; job logs in `logs/`).
- Table of the batched cells: `python3 tt-project/t793/table793alt.py` (median and range per stage, job and node per
  row, the reconciliation line per cell, the distance to both acceptance lines).
- One-arm rows of the first night (10 s, jobs 730 and 736): `/home/smarton/fasth3/data/t793/out/`, table
  `python3 tt-project/t793/table793.py` (also reads #772's 6 s arms).
- Exabox job rows (Slurm id, node, start, end): `tt-project/exabox/JOBS.md`.

## Rows already on record from #772 (same tree, blx04; wall and later steps only, no stage lines)

- 10Eros-Max 4 forwards, 6 s (158 f), t2v and fl2v: dense = blx04 job 720, hf1 = job 723
  (`/home/smarton/fasth3/data/t772/out/eros4_f158/{dense,hf1}/`). They stay in the table as #772's rows until the
  batched 6 s cells are in.

## Next step

None for this task: the table is complete (top of this file) and `tt-project/t775/NOTES.md` carries the measured
rows. Left derived there: the all-sparse arm at 6 s. HyperFlow rows with stage lines are #772's.
No picture compare between Sol runs at 10 s (#773: two runs of one seed differ by 18-25 dB there).
