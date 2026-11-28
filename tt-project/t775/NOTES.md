# t775: e2e gap plan to NVIDIA's 3.7 s (user #975, relayed #990, updated by #993 and #999)

Plan only. No device job ran in this task. Written 2026-11-26 about 22:10 PST.
All numbers are for MiniMax H3 at 1344x768 on one Blackhole Galaxy (32 chips, 4x8: TP 4 x SP 8),
10Eros-Max unless said otherwise. "Step" = one DiT forward. LTX is stopped (user #978): nothing
here proposes LTX work.

Acceptance lines this plan and every task it proposes carry (user #975, user #999):
1. e2e at NVIDIA's 3.7 s for the same clip ("match nvidia or better").
2. On every sparse step at least 1.55x over the dense step of the same tree, on 10Eros-Max,
   HyperFlow, standard H3 and LightX2V.

## 0. Plain answer

- The same clip (10 s, 243 frames, 4 forwards, t2v with audio) takes us 10.05 s dense and 9.68 s
  with today's default Sol (first step dense, 3 sparse), measured by #793 on blx04 (jobs 730, 736;
  t793/NOTES.md). The VAE decode ran slow on a busy host in those jobs (1.65-3.76 s per rep against
  1.35 s in job 685); with a 1.35 s decode the clip is about 9.4 s dense and 8.0 s Sol (derived).
  Both arms in one job on a quiet exabox node (bh-glx-120-a07u08, Slurm job 240611, median of 3
  reps): 10.51 s dense, 8.56 s Sol, VAE decode 1.43-1.47 s; the 1.91 s saving is the 3 sparse steps.
  NVIDIA: 3.73 s on 8 B300, 3.35 s on 8 GB200.
- Attention plan (#766's tasks) plus #769 gets the clip to about 6.0 s. The levers below with
  measured sizes (matmuls, other kernels, VAE, before and after the steps) get it to about 5.2 s.
  NVIDIA's own sparse-trained 4-step checkpoint would give about 4.6 s.
- **3.7 s is not reached by levers with measured sizes.** It is reached only if one unproven
  lever passes quality: running the first steps at low resolution on H3 alone (about 3.7-4.0 s
  likely, 2.7-3.2 s best case). If a full-resolution dense first step must stay (the vendor
  recipes keep one), every figure above is 0.7-0.8 s worse.
- The two unknowns that move the result most: (1) low-res first steps on H3 alone (1.1-1.9 s at
  4 forwards, about 2.9 s at 8); (2) sparse attention at 10% kept with a kernel whose cost follows
  kept blocks (0.6-1.0 s). Then cross-chip matmul kernel efficiency at LoFi (0.3-0.6 s).

## 1. Same-setting table

| | NVIDIA | Ours today | Source |
|---|---|---|---|
| Model | MiniMax H3 + FastH3 Preview v1 4-step adapter, file `dense-datafree` (trained with dense attention), with Sol attention applied at run time. Corrected 2026-11-27 18:15 PST by #899: this cell said 'trained with VSA at 90% sparsity', which is wrong for the 3.7 s run (`Sol-H3/README.md:117-123`, `download_checkpoints.py:46-51`, `h3_runtime/lora.py:6-10`, `h3_runtime/engine.py:326-334` under `tt-project/state/runs/3048/src/sana/models/minimax_h3/`); trained VSA at 90% is stage 1 of NVIDIA's two-stage Spark pipeline at 672x384 | 10Eros-Max (4 forwards as served), HyperFlow (8), LightX2V (4), h3 (50) | Sol-H3 page; HF card FastVideo/FastVideo-FastH3-4-step-Preview-v1-VSA-DataFree; sulphur PUBLIC_API.md:136-142 |
| Forwards | 4, single stage at full resolution | 4 (10Eros as served), 8 | Sol-H3 Table 1 note ("Sol-H3: 4 DiT forwards") |
| Clip | 1344x768, 24 fps, 5 s = 124 frames, 10 s = 243 frames, t2v with stereo audio | 1344x768, 6 s = 158 frames, 10 s = 243 frames | Sol-H3 page |
| Hardware | 8 B300 (page) or 8 GB200 (paper) | 32 Blackhole chips | |
| Precision | not stated on the page; paper: MXFP8 GEMMs in blocks 2-46, INT8/FP8 on the wire, BF16 elsewhere | bf16, LoFi ring attention, HiFi2 matmuls | Sol-H3 sections 3.2, 3.3 |
| Time includes | text encode, denoise, video and audio VAE decode, sync; not model load, compile, warm-up or MP4 encode; median of 3 after 1 warm-up (page), of 5 after 2 (paper) | gen wall: same stages, no export | Sol-H3 Table 1 note |
| 10 s, 4 forwards | **3.732 s** (8 B300), 3.350 s (8 GB200); 6.99 s / 6.21 s on 4 GPUs | measured by #793 (blx04 jobs 730, 736; mean of 2 warm reps): dense 10.05 s (10.43, 9.68), default Sol (first step dense) 9.68 s (10.46, 8.90); earlier dense 9.69 s (t748/NOTES.md:9); paired on exabox bh-glx-120-a07u08 (Slurm job 240611, median of 3 reps): dense 10.51 s, default Sol 8.56 s; Sol all-sparse measured on blx04 (job 811, paired with default Sol, median of 3 reps): 8.09 s against 8.66 s, first forward 1.44 against 1.88 s, VAE decode 1.9-2.1 s on a busy host (7.5 s with a 1.35 s decode); served f102 10.10 s | Sol-H3 page; Sol-H3 Table 1 |
| 5 s, 4 forwards | 1.653 s (8 B300), 1.434 s (8 GB200) | measured by #793 (blx04 job 811; both arms in one job, median of 3 reps): dense 4.63 s, default Sol 3.70 s (later steps 730 -> 581 ms, 1.26x; of the 0.93 s between them 0.44 s is Sol, the rest VAE decode spread on a busy host) | t793/NOTES.md |
| 6 s, 4 forwards | not published; 2.25 s by interpolation (17.5 ms per frame) | measured by #772 (blx04 jobs 720, 723; no stage lines): dense 5.80 s, Sol with a dense first step and no sinks 5.53 s; Sol all-sparse 4.3 s is still derived (jobs 688/690); with stage lines by #793 (blx04 job 811, median of 3 reps): dense 5.47 s, default Sol 4.62 s (later steps 1053 -> 774 ms, 1.36x); served 6.48 s | t793/NOTES.md |
| LightX2V (`h3-lightx2v`), 4 forwards | no row for this adapter; the clip targets above apply | measured by #793 (blx04 jobs 769, 787; both arms in one job, median of 3 reps): 10 s dense 12.21 s, default Sol 9.85 s; 6 s dense 6.17 s, default Sol 5.02 s | t793/NOTES.md |
| 8 forwards (HyperFlow, 10Eros-8) | not published for 8 GPUs; about 6.2 s (10 s) and 3.65 s (6 s) if NVIDIA's per-forward time is doubled | 10 s: dense 16.8-17.0 s, Sol 13.1 s (job 685); 6 s: dense 9.6-9.7 s, Sol 7.4 s (job 690) | t764/NOTES.md |
| 50 steps (h3) | Base H3, 49 forwards, 8 GB200: 18.25 s (5 s), 50.66 s (10 s). No optimized 49-step row | measured by #793 at 6 s (blx04 job 797; both arms in one job, median of 3 reps): dense 60.25 s, default Sol 43.67 s (later steps 1203 -> 850 ms, 1.42x). NVIDIA's Base H3 is about 27.5 s at 6 s by interpolation: 2.19x and 1.59x | Sol-H3 Table 1; t793/NOTES.md |

Targets: 10 s 4 forwards 3.7 s (user's bar; the paper's own figure is 3.35 s). 6 s 4 forwards
2.25 s (interpolated, not published). 8 forwards 6.2 s and 3.65 s (derived, not published).
We have never run NVIDIA's checkpoint.

## 2. Whole-clip budget (ms, sources by file:line)

Data: `/home/smarton/fasth3/data/t764/out_after_f243/run.log` (job 685, 10 s),
`/home/smarton/fasth3/data/t764/out_before_f158/run.log` (job 688, 6 s), t764/NOTES.md (job 690).

### 10 s, 8 forwards

| Stage | Dense LoFi | Sol, all 8 sparse | Source |
|---|---|---|---|
| Text encode | 253 | 253 | t697/NOTES.md:286 (job 702; job 685 prints no line for it) |
| Preamble (rope, noise) | 100-200 | 100 | run.log:1780, 1852, 2051 |
| First step | 1900 | 1400 | run.log:1780, 2051 |
| 7 steady steps | 13100-13200 (1873-1888 each) | 9900 (1414 each) | run.log:1780, 1852, 2051, 2123 |
| VAE decode | 1350-1370 | 1340 | run.log:1822, 1894, 2093 |
| Audio decode | 85 | 85 | t697/NOTES.md:292 |
| Other host | 84 | 84 | t697/NOTES.md:293 |
| Sum | 16.9 s | 13.2 s | |
| Measured gen wall | 16.80 / 17.04 s | 13.11 s | run.log:1835, 1907, 2106 |

One dense step at 10 s (ms): ring attention 1165 (50 calls x 23.3; t748/NOTES.md:11) + cross-chip
matmuls 527 (FF up 189, to_qkv 144, to_out 107, FF down 87; t765/NOTES.md:36-42) + other kernels
93 (RMS norm 52, heads 17, small matmul 14, gather 10; t697/NOTES.md:302-309) + idle 20-30
(t765/NOTES.md:10-26) = 1805-1815 against 1873-1888 measured. 60-80 ms per step is unattributed
(per-step host dispatch or drift between the profiled trees); task B's profile settles it.
One Sol step: attention with pre-pass 730 (50 x 14.6; t764/NOTES.md) + the same 527 + 93 + 25
+ about 40 = 1414.

### 6 s, 8 forwards

| Stage | Dense | Sol after tree | Source |
|---|---|---|---|
| Text + preamble | about 350 | about 350 | scaled; not printed |
| First step | 1000 | 800 | out_before_f158/run.log:591; t764/NOTES.md 6 s table |
| 7 steady steps | 7300 (1042-1049) | 5300 (762-763) | run.log:591, 648; t764/NOTES.md |
| VAE decode | 830-850 (8 waves, 252 units) | 860-880 | run.log:618, 675 |
| Other | about 100-150 | about 100-150 | remainder |
| Measured gen wall | 9.62-9.70 s | 7.36-7.47 s | run.log:631, 688; t764/NOTES.md |

One dense step at 6 s: attention 610 (50 x 12.2) + matmuls 349 (t765/NOTES.md:44) + other about
60 (scaled, not measured) + idle 35-41.

### 4 forwards (same clip as NVIDIA)

10 s, measured by #793 (blx04 jobs 730 and 736, mean of 2 warm reps, t793/NOTES.md):
dense 10.05 s = text encode 0.33 + preamble 0.14 + first step 1.88 + 3 x 1.886 + VAE decode 1.95
+ audio 0.06 + other 0.05; default Sol (first step dense) 9.68 s = 0.25 + 0.13 + 1.87 + 3 x 1.428
+ 3.00 + 0.07 + 0.08. Sol's later steps are 1.32x faster than dense (1886 -> 1428 ms). The VAE
decode was slow and uneven on a busy host (1.65-3.76 s per rep; 1.35 s in job 685).
The same pair in one job on exabox bh-glx-120-a07u08 (Slurm job 240611, median of 3 reps): dense
10.51 s = 0.20 + 0.11 + 2.15 + 3 x 2.161 + 1.43 + 0.06 + 0.05 (+ 0.03 denoise tail); default Sol
8.56 s = 0.21 + 0.11 + 2.13 + 3 x 1.513 + 1.45 + 0.06 + 0.04. Later steps 1.43x; clip -1.911 s =
later steps -1.932 + tail, VAE and other +0.020, residue 0.000. Not comparable with the blx04
rows as an A/B (another node).
Sol with all 4 steps sparse at 10 s is measured (#793 blx04 job 811, median of 3 reps): 8.09 s =
text encode 0.21 + preamble 0.10 + first step 1.44 + 3 x 1.426 + VAE decode 1.93 + audio 0.06 +
other 0.04, against 8.66 s for default Sol in the same job (first step 1.88): the sparse first step
saves 0.44 s. The derivation 100 + 4 x 1414 + 1350 + 420 = 7.5 s holds for a 1.35 s VAE decode.
Still derived: 4.3 s all-sparse at 6 s. Measured at 6 s by #772 (jobs 720 and 723, t2v): 5.80 s dense and 5.53 s for its hf1 arm
(Sol with a dense first step, no sinks).

LightX2V, 4 forwards, measured by #793 (blx04 jobs 769 and 787; both arms in one job, median of 3
reps, t793/NOTES.md):
10 s dense 12.21 s = text encode 0.20 + preamble 0.12 + first step 2.23 + 3 x 2.233 + VAE decode
2.85 + audio 0.06 + other 0.05; default Sol 9.85 s = 0.21 + 0.11 + 2.23 + 3 x 1.567 + 2.49 + 0.06 +
0.05. 6 s dense 6.17 s = 0.20 + 0.12 + 1.19 + 3 x 1.197 + 0.91 + 0.05 + 0.07; default Sol 5.02 s =
0.19 + 0.11 + 1.19 + 3 x 0.839 + 0.88 + 0.05 + 0.08. Sol's later steps are 1.43x faster than dense
at both lengths. The dense step is 18% slower than 10Eros-Max's at 10 s and 14% at 6 s (other jobs,
same node). The 10 s VAE decode was slow on a busy host again (2.5-2.9 s in five of six reps). The
stage figures are medians per stage, so a line can miss its clip median by a few hundredths.

10Eros-Max 6 s and 5 s, measured by #793 (blx04 job 811; both arms in one job, median of 3 reps):
6 s dense 5.47 s = text encode 0.19 + preamble 0.11 + first step 1.05 + 3 x 1.053 + VAE decode 0.85
+ audio 0.04 + other 0.04 (+ 0.02 denoise tail); default Sol 4.62 s = 0.19 + 0.11 + 1.05 + 3 x 0.774
+ 0.85 + 0.05 + 0.04. 5 s (124 frames) dense 4.63 s = 0.19 + 0.11 + 0.73 + 3 x 0.730 + 1.27 + 0.05 +
0.04; default Sol 3.70 s = 0.20 + 0.12 + 0.73 + 3 x 0.581 + 0.80 + 0.05 + 0.04. The 5 s VAE decode
swung between 0.75 and 1.75 s per generation in both arms (busy host); Sol's own saving is 0.83 s at
6 s and 0.44 s at 5 s.

Standard H3 (`h3`), 50 steps (49 forwards counted after the first), 6 s, measured by #793 (blx04
job 797; both arms in one job, median of 3 reps): dense 60.25 s = text encode 0.21 + preamble 0.14
+ first step 1.21 + 48 x 1.203 + VAE decode 0.89 + audio 0.05 + other 0.03; default Sol 43.67 s =
0.25 + 0.15 + 1.21 + 48 x 0.850 + 1.13 + 0.04 + 0.06. Clip -16.813 s = later steps -16.900 + text
encode 0.068 - preamble 0.017 + other 0.025, residue 0.000. Later steps 1.42x.

### Unmeasured, each with the one job that measures it (all 600 s or below; task A)

| Stage or row | Job |
|---|---|
| 4-forward rows with stage lines, 10 s / 6 s / NVIDIA's exact 124 frames, Sol off and on | measured: #793 Slurm job 240611 (10 s, exabox) and blx04 job 811 (6 s, 5 s) |
| Text encode and the "other" 0.3-0.4 s on today's tree | measured in the same jobs: text encode 0.19-0.21 s, preamble 0.11 s, audio 0.05 s, other 0.04 s |
| fl2v first-frame VAE encode today (0.22 s in t721) | measured: 0.11-0.12 s (#793 blx04 job 811, fl2v 6 s: dense 6.17 s, default Sol 6.52 s with a slow VAE decode in the Sol reps; later steps 1135 -> 940 ms, 1.21x; text encode 0.42-0.46 s) |
| 50-step `h3` e2e with stage lines | measured: #793 job 797 at 6 s (`h3-lightx2v`: jobs 769, 787) |
| Export and mux on today's server (old: 2.83 s at 10 s, 2.09 s at 6 s; sulphur docs/speed/baseline-2026-11-10.md:24-27) | sulphur's `PERF|finalize` line from one served request (asked by note; not our gen wall and not in NVIDIA's metric) |

## 3. Why FF and to_qkv need an all-gather (question 3a)

A dense linear layer needs all 5376 input features for each output; each chip holds 1344. For the
expanding layers (FF up, to_qkv) the cheapest transport is to gather the input (99 MB at 10 s)
and compute each chip's quarter of the outputs. The other way round (partial sums, then
reduce-scatter) moves the larger output (about 396 MB for FF up). FF down already uses that form
because it contracts. Token-local with replicated weights (SP 32 x TP 1) needs the whole 66 GB DiT
on each 32 GB chip: it does not fit, and bf8 weights were rejected on quality. So the layout is
right; #765 measured the gather itself at 20 GB/s over 3.8 ms, under two fabric links. What is
left is kernel efficiency: these matmuls run at 62-69% of HiFi2 FPU peak and only 35-42% of LoFi
peak. A half-size gather (bfp8 activations on the wire, like NVIDIA's INT8/FP8 wire formats) is
worth an arm only if task B's zone profile shows the op waits on receive.

## 4. Levers (seconds saved per clip; low / likely / high)

Baseline for "saved": the clip after the attention tasks (#767, #768, #772, #773) and #769 land at
their likely values: step 1040 ms at 10 s (attention 480, matmuls 400, other 93, idle and host
65), 625 ms at 6 s. That is 6.0 s for the 10 s 4-forward clip and 10.1 s at 8 forwards.

| # | Lever | 10 s, 4 fwd | 10 s, 8 fwd | 6 s, 4 fwd | Quality risk | What changes | Device time | CPU now | Task |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Low-res first steps on H3 alone: first half of the steps at 672x384, x2 latent upscale, rest at full res sparse | 0.8 / 1.3 / 1.9 | 2.0 / 2.9 / 3.5 | 0.4 / 0.65 / 1.1 | high, unproven | pipeline schedule, a low-res shape for the DiT, latent upscaler | about 4 h | yes | E (new) |
| 2 | NVIDIA's sparse-trained 4-step checkpoint at 10% kept | 0 / 0.6 / 1.0 | none (no 8-step weights) | 0 / 0.35 / 0.6 | medium-high | weights, VSA mask into the sparse ring kernel | about 3 h | yes | D (new) |
| 3 | Cross-chip matmuls beyond #769: to_out and FF down at LoFi with balanced pins, first and last blocks kept HiFi2, then the kernel fix a zone profile points to | 0.08 / 0.3 / 0.57 | 0.15 / 0.6 / 1.15 | 0.05 / 0.2 / 0.35 | medium (fidelity arms) | `agmm_config.py`, `mmrs_config.py`, AGMM and MMRS kernels | about 2 h | yes | B (new) |
| 4 | VAE decode: several units per chip per call, tile overlap 64 to 32 px, matmul pins, host tail | 0.1 / 0.3 / 0.6 | same | 0.06 / 0.19 / 0.37 | low (batching), medium (overlap, fidelity) | `vae_minimax_h3.py` | about 1.5 h | yes | C (new) |
| 5 | Other step kernels, idle, per-step host: fuse residual + RMS norm + modulation, SwiGLU | 0 / 0.1 / 0.25 | 0 / 0.2 / 0.5 | 0 / 0.06 / 0.15 | low | block ops | inside B | yes | B |
| 6 | Before and after the steps: text encode beside the preamble, audio decode on the 24 chips the last VAE wave leaves idle, encoder gathers | 0.05 / 0.1 / 0.25 | same | same | none | pipeline ordering | inside C | yes | C |
| 7 | Later-step tau (1.0, 1.25, 1.5) once the kernel follows kept blocks | 0 / 0.1 / 0.2 | 0 / 0.2 / 0.4 | 0 / 0.05 / 0.1 | medium | Sol schedule | none new | - | #772 (note) |
| 8 | Half-size gather payload (bfp8 on the wire) | 0 / 0 / 0.2 | 0 / 0 / 0.4 | 0 / 0 / 0.1 | medium | AGMM transport | inside B, only if receive-bound | - | B |
| 9 | Reference KV cache for fl2v keyframe tokens | at most 0.06 | at most 0.15 | less | medium | - | - | - | none: 2112 of about 79k tokens (policy.py:73) |
| 10 | Export and mux (streamed encode) | outside gen wall: up to 2-2.8 s of served latency | same | up to 2 s | none | sulphur's worker | sulphur | - | sulphur (note) |

Spikes for the unknowns: lever 1: first find a public H3 x2 latent upscaler, else latent
interpolation plus re-noise; one 6 s quality job against the full-res clip decides whether to go
on. Lever 2: licence, then a dense 4-forward run of the checkpoint for quality before any sparse
work. Lever 3: one single-op zone profile of the four matmuls. Lever 4: one VAE-only job at 1, 2
and 4 units per chip per call.

Cost of the vendor quality rails (owner #772; they add time against #764's all-sparse rows):
- Each full-res dense step kept: +0.47 s at 10 s and +0.28 s at 6 s today; +0.7 to 0.8 s and
  +0.4 s after the plan. HyperFlow keeps 2 of 8, FastH3 1 of 4, H3-Base 5 of 49.
- Layers 0-1 dense: +27 ms per sparse step at 10 s, +11 ms at 6 s.

### What 32 chips can do that 8 GPUs can't (question 3e)

- Yes, already used: 32-way VAE unit parallelism (one unit per chip per wave).
- Yes, small: audio decode on the 24 chips idle in the last VAE wave at 10 s (392 units = 12
  full waves + 8); text encode beside the preamble. Together at most 0.2 s (lever 6).
- No: re-sharding (MACs per chip are the same under any split; weights do not fit below TP 4).
- No: splitting along time (steps are sequential; time windows are a fixed sparse mask, which Sol
  already covers).
- Only for 50-step `h3`: the two CFG forwards on two 16-chip halves, and only if the fixed
  per-call cost dominates. Note to #774, no task.
- Throughput only, not e2e: prefetching the next request.

### Closed, not re-proposed

Idle removal (#765: real idle is 20-30 ms per step, not 9-14%), denoise and VAE tracing, VAE
readback, pack-thread SwiGLU, host-precomputed AdaLN, bf8 weights, CCL fusion rework, chunk
sweep, K/V transfer, the upstream perf bundle. Not duplicated: #764/#777, #767, #768, #769, #772,
#773, #774, #778.

## 5. Levers in the four sources (user #999), per model

Correction: no vendor keeps few-step attention dense. HyperFlow's 8-step pipeline runs Sol after
2 dense steps; FastH3 at 4 steps runs sparse after 1 dense step; NVIDIA runs Sol on distilled
LTX-2.5 stage 2. The line in plan #766 and message #989, and that plan's 1.3x target, are retired.

Sources (web text, read as data):
- HyperFlow repo, README section "Sol-Attn" and `src/hyperflow_h3/sol_attn.py`
  (github.com/Video-Rebirth/hyperflow): `SolAttnRecipe(dense_steps=2, dense_layers=(0,1), tau=1.0,
  thresh_type="diag", sink_tokens=0)`; step 7.8 to 4.9 s on 1 H200 (1.59x), 2.15 to 1.4 s on 4
  H200 (1.54x); fl2va 124 frames 1344x768; PSNR about 23 dB, audio cosine 0.88 against dense;
  e2e only 7-13% faster because "the DiT is 15 s of a 65 s pipeline"; "Ring attention is not
  supported". Over 8 steps with 2 dense, 1.59x per sparse step is about 1.39x on denoise.
- Sol-H3, arXiv 2609.35110 (arxiv.org/html/2609.35110): sections 3.1-3.6, 5, 6.1-6.4, Table 1.
- Sol3, arXiv 2611.32562: Appendix B ("FastH3 performs 4 denoising steps, with full attention in
  the first step"; H3-Base 49 steps with 5 dense); Table A1 FastH3 243 frames on one RTX PRO
  6000: dense 42.4 s; Sol-Attn 74.8% sparsity, 25.7 s, attention 2.64x, e2e 1.48x; Sol3 85.4%,
  23.4 s, 2.72x, 1.50x; PSNR against dense 16.3-16.8 dB.
- LTX-2.5 page (nvlabs.github.io/Sana/Sol-Engine/LTX25/), section 04: distilled pipeline (8-step
  stage 1, 3-step stage 2, NVFP4, 4K 5 s), Sol-Attn on stage 2: stage 2 3.09x, e2e 1.90x on an RTX
  5090. Evidence only (LTX is stopped).
- Not confirmed: whether Sol-H3's Table 1 runs keep the first of the 4 forwards dense (section
  3.4 gives tau for three sparse steps, which fits 1 dense + 3 sparse); the page's precision; any
  optimized 8-step or 49-step H3 number on 8 GPUs. Glean was not available (needs sign-in).

| Source lever | 10Eros-Max | HyperFlow | h3 (50) | LightX2V | Saves at 10 s / 6 s | Risk | Owner |
|---|---|---|---|---|---|---|---|
| Dense first steps, then sparse (2 of 8; 1 of 4; 5 of 49) | yes: 1 of 4, 2 of 8 | yes: 2 of 8 | yes: 5 of 50 | yes: 1 of 4 | costs 0.47 / 0.28 s per dense step against all-sparse; it is the quality rail | lowers risk | #772 |
| Dense layers 0-1 | yes | yes | yes | yes | costs 27 / 11 ms per sparse step | lowers risk | #772 |
| Diag threshold, tau 1.0, no sinks (HyperFlow) | yes, start point | yes | yes | yes | sets density 0.20-0.25: today 1.33x / 1.37x per step | medium (PSNR about 23 dB) | #772 |
| Tau rising by step: 1.0, 1.25, 1.5 (Sol-H3 3.4) | yes | yes | yes | yes | 0.1-0.4 / 0.05-0.2 s once the kernel follows kept blocks; about 0 today | medium | #772, #767 |
| Text and audio queries dense, their K/V always attended (Sol-H3 3.4) | yes | yes | yes | yes | costs little (prefix is under 7% of tokens); protects speech | lowers risk | #772 |
| Kernel cost follows kept blocks (Sol kernel: 0.30 of dense at 20% kept) | yes | yes | yes | yes | 0.5-1.0 / 0.3-0.5 s at 4 fwd; double at 8 | none | #767, #768, #773 |
| Hierarchical routing (Sol3: 85% against 75% sparsity) | yes | yes | yes | yes | small: 2.72x against 2.64x attention on FastH3 | low | #773 (note) |
| Sparse-trained weights at 90% (FastH3 VSA) | new checkpoint, 4 fwd only | no | no | no | 0.6 / 0.35 s | medium-high | D (new) |
| Two-stage low-res then high-res with latent mapping (Sol-H3 3.1) | NVIDIA's stage 2 is LTX-2.5: stopped (user #978). H3-only variant: yes, unproven | same | same | same | 1.3 / 0.65 s at 4 fwd, 2.9 / 1.7 s at 8. NVIDIA on 1 GB200: 9.48 to 6.85 s (5 s), 24.3 to 14.9 s (10 s) | high | E (new) |
| Kernel fusion: residual + RMS norm + modulation; QK norm + RoPE; SwiGLU (3.5) | yes | yes | yes | yes | 0.1-0.2 / 0.06-0.1 s | low | B (new) |
| Packed QKV, one exchange (3.2) | already so: to_qkv is one fused op | - | - | - | 0 | - | none |
| INT8/FP8 wire formats (3.2) | only if receive-bound | same | same | same | 0-0.4 s | medium | B (new) |
| MXFP8 GEMMs in blocks 2-46, first and last blocks BF16 (3.3) | yes: LoFi matmuls with boundary blocks at HiFi2 | yes | yes | yes | 0.3-0.6 / 0.2-0.35 s with #769 | medium | #769 (note), B |
| Reference KV cache (5) | fl2v only, small | same | same | same | at most 0.06 s | medium | none |
| VAE tile batching, one call for all clips (3.6: 1.16 to 0.60 s, then 0.36 s compiled) | yes | yes | yes | yes | 0.3 / 0.19 s | low | C (new) |
| Step cache (LTX page; #774) | no | no | yes | no | #774's numbers | medium | #774 |
| LoRA kept as a branch (3.5), prompt cache, AdaLN precompute (4) | quality or repeat-prompt only; AdaLN closed | | | | 0 | - | none |

Per-sparse-step bar (acceptance line 2): today 10Eros-Max is 1.33x at 10 s (1414 against 1880
ms) and 1.37x at 6 s (762 against 1046); #793's paired rows give 1.36x at 6 s (774 against 1053; the bar is 679) and 1.26x at 5 s (581 against 730; the bar is 471). HyperFlow was 1.21x at 10 s before #764's fix; LightX2V is
1.43x at 10 s (1567 against 2233 ms; the bar is 1441) and at 6 s (839 against 1197; the bar is 772),
measured by #793; standard H3 is 1.42x at 6 s (850 against 1203 ms; the bar is 776; job 797); 10Eros-Max paired on exabox is 1.43x at 10 s (1513 against 2161 ms; the bar is 1394). 1.55x at 10 s needs 1213 ms per step: about
10.6 ms per attention layer with pre-pass against 14.6 today (23.3 dense). At 6 s it needs about
675 ms: 4.8 ms per layer against 6.5 today, below the kernel's fixed cost, so 6 s depends on #767.
Non-attention gains speed both steps alike and lower the ratio, so the bar is read against the
dense step of the same tree: after this plan dense is about 1625 ms and the sparse step must be
1048 ms or less at 10 s (likely 940: 1.73x); at 6 s 905 and 584 (likely 555: 1.63x).

## 6. Arithmetic to the target

Step after this plan (ms): 10 s sparse = attention 480 + matmuls 325 + other 80 + idle and host
55 = 940 (790 with the sparse-trained checkpoint at 10% kept; best case 543); 10 s dense 1625;
low-res step about 300 (250-400; unmeasured). 6 s sparse 555 (465; best 326). VAE 1.05 s at 10 s
(best 0.75), 0.67 s at 6 s (best 0.5). Before and after the steps 0.35 s (best 0.25).

| Clip | Target | Today dense / Sol | Attention plan + #769 | + B, C | + D | + E on 10Eros | + D + E | Best case |
|---|---|---|---|---|---|---|---|---|
| 10 s, 4 fwd | 3.7 | 10.05 / 9.68 measured (#793); 10.51 / 8.56 paired on exabox; 9.4 / 8.0 with a 1.35 s VAE decode; all-sparse 8.09 measured (7.5 with a 1.35 s decode) | 6.0 | 5.2 | 4.6 | 4.0 | 3.7 | 2.7-3.2 |
| 6 s, 4 fwd | 2.25 (interp.) | 5.47 / 4.62 measured (#793 job 811); 5.80 / 5.53 measured (#772; Sol with a dense first step); 4.3 all-sparse derived | 3.8 | 3.2 | 2.8 | 2.6 | 2.4 | 1.8-2.0 |
| 10 s, 8 fwd | 6.2 (derived) | 16.9 / 13.1 | 10.1 | 8.9 | - | 6.5 | - | 4.8-6.4 |
| 6 s, 8 fwd | 3.65 (derived) | 9.65 / 7.4 | 6.2 | 5.4 | - | 4.1 | - | 3.0-3.9 |

All rows assume every full-res step is sparse. Keep one full-res dense first step and add 0.7-0.8
s at 10 s and 0.4 s at 6 s (two for HyperFlow's recipe: double). With E the dense steps are the
low-res ones, which is why E matters twice.

Does it reach the target? 10 s, 4 forwards: no with sized levers (5.2 s for 10Eros-Max as served,
4.6 s with NVIDIA's checkpoint); yes at the likely value only with D and E together, both
unproven on TT. 6 s: no at likely values (2.4-3.2 s against 2.25 s). 8 forwards: no without E
(8.9 s against 6.2 s); close with E (6.5 s). `h3-lightx2v` is measured now (10 s 12.21 s dense, 9.85 s Sol;
6 s 6.17 s and 5.02 s): further from the target than 10Eros-Max because its dense step is 14-18%
slower; no lever arithmetic of its own yet. `h3` at 50 steps is measured at 6 s (60.25 s dense,
43.67 s Sol, #793 job 797): 96% of the clip is the 48 later steps, so only per-step levers count there.

Floor and what sets it: with every lever at its best case the 10 s 4-forward clip is 2.7-3.2 s.
The FPU-peak bound is about 1.4-1.5 s, so silicon is not the limit. What sets the likely floor:
the sparse kernel's fixed cost (6.8 ms per call whatever the mask, t767/NOTES.md:44), matmul
kernels at 35-42% of LoFi peak, the 28-tile VAE, and whether quality allows low-res first steps.

## 7. Second device box

Exabox is allowed (user #993): sbatch only, self-ending jobs, idle nodes only, at most 2 nodes for
all of FastH3, `bh_wan_machines` first. Read-only `ssh exabox-login sinfo` at about 21:36 PST
11-26: `bh_wan_machines` has 16 nodes: 7 idle, 2 allocated, 4 drained, 3 down. Of the idle ones
five have enough free host memory (bh-glx-120-a06u02 214 GB, a06u08 245, a07u02 321, a07u08 317,
a08u02 508); a09u02 (103 GB) and a09u08 (6 GB) are short. About 43 bh-glx nodes are idle across
all partitions. `/data` has 10 T free. Staging needs: a build of the H3 branch (CMake configure
alone took 3466 s on the login node in October, so build inside a batch job), weights under
`/data/smarton/fasth3/models`, a cold program-cache build split into resumable jobs, one smoke
job. About half a day unattended. Task #778 is doing it and hands over
`tt-project/exabox/submit.sh`; this plan adds no staging task.

## 8. Tasks, in order of seconds (all urgent, priority 1, claude / claude-fable-5-2 / xhigh)

| # | Title | Kind | Device time | Depends on | Starts now |
|---|---|---|---|---|---|
| E | Low-res first steps on H3 alone | spike, then code | about 4 h, exabox node 1 | #778 for device | yes: upscaler search, schedule code, CPU tests |
| D | NVIDIA's sparse-trained 4-step checkpoint on TT | spike, then code | about 3 h, exabox node 2 | #778; sparse timing after #767 | yes: licence, download, loader, CPU tests |
| B | DiT non-attention step time beyond #769 | profile, then code | about 2 h, exabox node 1 | #778; e2e arms after #769 | yes: single-op harness, CPU tests |
| C | VAE decode and the stages outside the steps | code | about 1.5 h, exabox node 2 | #778 | yes: unit batching and tile tests on CPU |
| A | Same-clip scoreboard: the unmeasured rows | measure | about 40 min, first free node | #778 | no |

Notes to running tasks instead of new ones: #772 (count dense first steps in e2e; rising tau;
dense text and audio queries; audio check), #769 (keep first and last blocks at HiFi2 as the
quality rail for LoFi matmuls), #773 (Sol3 routing is a small gain), #774 (CFG on two halves).
blx04 stays with the attention tasks, one job at a time. Both arms of every A/B run on one node.

Schedule (PST, at agent speed): plan lands 11-26 about 22:15. CPU work of B, C, D, E starts at
once. Device rows start when #778 hands over (expected 11-27 morning). Task A's rows and B's
profile by 11-27 midday; C's batching spike and D's dense quality run by 11-27 evening; E's first
quality verdict 11-28; quality gates and landings on ltx-rt 11-28 to 11-29. D's sparse timing
waits on #767's kernel.

## 9. What changed for the two updates

- #993 (exabox allowed): device work is scheduled across blx04 (attention tasks) and two exabox
  nodes; no staging task (it is #778).
- #999: the "dense on few-step" claim and the 1.3x target are gone; section 5 maps every source
  lever to the four models with an owner; the 1.55x per-sparse-step bar is an acceptance line;
  the arithmetic now carries the dense first steps the vendor recipes keep (0.7-0.8 s each at
  10 s); two levers are new from the sources: low-res first steps on H3 alone (task E) and VAE
  unit batching (task C); NVIDIA's two-stage with an LTX-2.5 second stage is listed as blocked by
  the LTX stop.
