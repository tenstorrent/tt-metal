# t772 result rows (committed at each wake; times PST)

Per sparse step against the dense step of the same tree and box; `e2e s` is the whole clip (dense steps counted);
PSNR and audio cosine against the dense clip of the same seed and task (gate: >= 23 dB and >= 0.88 at 6 s).
Raw rows: /home/smarton/fasth3/data/t772/out/<cell>/<arm>/results.jsonl (blx04) and .../out_exa/ (exabox).

## 6 s (158 frames), 1344x768, seeds 0 and 1, as of 01:10 PST 11-27
blx04 broker jobs: eros8 dense 703, hf 707, d1 713; hyperflow dense 715, hf 716, d1 717; eros4 dense 720, hf1 723, d1 752.

| cell | arm | task | n | ms/step dense | ms/step arm | x step | e2e s | x e2e | switch s | PSNR dB | audio cos | box |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| eros4_f158 | d1 | t2v | 2 | 1045.4 | 770.1 | 1.357 | 5.13 | 1.152 | 5.814 | 20.17 {'0': 20.02, '1': 20.33} | 0.8991 {'0': 0.8934, '1': 0.9048} | blx04 |
| eros4_f158 | d1 | fl2v | 2 | 1135.8 | 941.8 | 1.206 | 6.276 | 1.01 |  | 18.81 {'0': 19.31, '1': 18.32} | 0.8206 {'0': 0.8482, '1': 0.7929} | blx04 |
| eros4_f158 | dense | t2v | 2 | 1045.4 | 1045.4 | 1.0 | 5.909 | 1.0 | 5.531 |   |   | blx04 |
| eros4_f158 | dense | fl2v | 2 | 1135.8 | 1135.8 | 1.0 | 6.341 | 1.0 |  |   |   | blx04 |
| eros4_f158 | hf1 | t2v | 2 | 1045.4 | 765.2 | 1.366 | 5.667 | 1.043 | 5.374 | 19.73 {'0': 19.32, '1': 20.13} | 0.8266 {'0': 0.8492, '1': 0.8041} | blx04 |
| eros4_f158 | hf1 | fl2v | 2 | 1135.8 | 891.1 | 1.275 | 5.617 | 1.129 |  | 18.46 {'0': 19.27, '1': 17.66} | 0.8168 {'0': 0.8172, '1': 0.8164} | blx04 |
| eros8_f158 | d1 | t2v | 2 | 1047.8 | 771.1 | 1.359 | 8.774 | 1.176 | 9.234 | 16.41 {'0': 16.46, '1': 16.37} | 0.7415 {'0': 0.5735, '1': 0.9095} | blx04 |
| eros8_f158 | d1 | fl2v | 2 | 1135.2 | 940.4 | 1.207 | 10.169 | 1.103 |  | 16.38 {'0': 16.35, '1': 16.4} | 0.4765 {'0': 0.467, '1': 0.486} | blx04 |
| eros8_f158 | dense | t2v | 2 | 1047.8 | 1047.8 | 1.0 | 10.318 | 1.0 | 10.04 |   |   | blx04 |
| eros8_f158 | dense | fl2v | 2 | 1135.2 | 1135.2 | 1.0 | 11.221 | 1.0 |  |   |   | blx04 |
| eros8_f158 | hf | t2v | 2 | 1047.8 | 766.4 | 1.367 | 9.013 | 1.145 | 9.231 | 19.34 {'0': 18.36, '1': 20.33} | 0.6176 {'0': 0.4039, '1': 0.8312} | blx04 |
| eros8_f158 | hf | fl2v | 2 | 1135.2 | 888.9 | 1.277 | 9.803 | 1.145 |  | 17.68 {'0': 17.78, '1': 17.57} | 0.6411 {'0': 0.6726, '1': 0.6095} | blx04 |
| hyperflow_f158 | d1 | t2v | 2 | 1192.7 | 842.4 | 1.416 | 8.366 | 1.311 | 8.855 | 17.73 {'0': 18.47, '1': 17.0} | 0.6453 {'0': 0.8701, '1': 0.4206} | blx04 |
| hyperflow_f158 | d1 | fl2v | 2 | 1304.7 | 1052.7 | 1.239 | 10.316 | 1.17 |  | 18.47 {'0': 18.35, '1': 18.59} | 0.8393 {'0': 0.87, '1': 0.8086} | blx04 |
| hyperflow_f158 | dense | t2v | 2 | 1192.7 | 1192.7 | 1.0 | 10.966 | 1.0 | 10.817 |   |   | blx04 |
| hyperflow_f158 | dense | fl2v | 2 | 1304.7 | 1304.7 | 1.0 | 12.065 | 1.0 |  |   |   | blx04 |
| hyperflow_f158 | hf | t2v | 2 | 1192.7 | 832.8 | 1.432 | 9.345 | 1.173 | 9.711 | 19.31 {'0': 20.25, '1': 18.38} | 0.5989 {'0': 0.4454, '1': 0.7524} | blx04 |
| hyperflow_f158 | hf | fl2v | 2 | 1304.7 | 948.8 | 1.375 | 10.745 | 1.123 |  | 21.31 {'0': 21.27, '1': 21.36} | 0.5532 {'0': 0.6972, '1': 0.4092} | blx04 |

No arm passes the gate (best: eros4 d1 t2v 20.2 dB / 0.90, fl2v 18.8 dB / 0.82) and none reaches 1.55x per sparse step.

## 10 s (243 frames)
Only the Sol repeat pair exists so far (blx04 jobs 731 eros8 hf.r2, 737 hyperflow hf.r2): two Sol gens of one seed
differ by 18-25 dB (#773), so 10 s is judged by VBench and the look, not PSNR. Dense, hf/hf1 and d1 at 243 frames for
10Eros-Max run on exabox (exa.results); HyperFlow and LightX2V wait for blx04.

## Where the clip time goes (order #1050): 10Eros-Max 4 forwards, 6 s, blx04 jobs 720 (dense), 723 (hf1), 752 (d1)
whole clip = to first step done (prompt, setup, dense first step) + 3 later steps + after denoise (decode, export); residue 0.00 s.

| task | arm | clip s | to step 1 s | 3 steps s | after denoise s | box |
|---|---|---|---|---|---|---|
| t2v | dense | 5.91 | 1.39 | 3.13 | 1.39 | blx04 |
| t2v | hf1 | 5.67 | 1.42 | 2.30 | 1.95 | blx04 |
| t2v | d1 | 5.13 | 1.42 | 2.31 | 1.40 | blx04 |
| fl2v | dense | 6.34 | 1.84 | 3.41 | 1.09 | blx04 |
| fl2v | hf1 | 5.62 | 1.94 | 2.67 | 1.00 | blx04 |
| fl2v | d1 | 6.28 | 2.09 | 2.83 | 1.36 | blx04 |

Sol saves 0.83 s (t2v) and 0.58-0.74 s (fl2v) in the 3 later steps; the first step is dense and costs 0.03-0.24 s more with
Sol; the stage after denoise moves between 0.96 and 2.12 s from clip to clip and hides the saving in two rows (n=2 each).

## Base H3 (50 steps, t2v, seed 0), 6 s, blx04 job 768 (dense and Sol in one job, one model load)
| arm | dense + sparse steps | ms/step dense | ms/step sparse | x step | clip s | x clip | PSNR dB | audio cos | box |
|---|---|---|---|---|---|---|---|---|---|
| dense | 49 + 0 | 1200 | - | 1.00 | 61.34 | 1.00 | - | - | blx04 |
| nv10 (NVIDIA's recipe: 10 dense steps, 2 dense layers, tau 1.0, no sinks) | 10 + 39 | 1202 | 832 | 1.44 | 45.88 | 1.34 | 21.7 | 0.51 | blx04 |

Reconciliation: 39 sparse steps x 369 ms = 14.34 s in the steps; setup and first step +0.01 s; after denoise 2.09 -> 0.96 s
(1.14 s, the clip-to-clip swing of that stage, not Sol); sum 15.46 s = the clip change, residue 0.00 s. Quality on one seed is
below the first-pass marks (23 dB, audio 0.88): a first-pass miss; base H3's default is open until VBench and the 5-seed look.

## HyperFlow and LightX2V, 6 s and 10 s, seeds 0 and 1, as of 04:50 PST 11-27 (run 3074)
blx04 broker jobs, one model load per job, dense and Sol arms in the same job: hyperflow 794, 799; lightx2v 795, 798
(logs /home/smarton/fasth3/data/t772/out/batch/run.log). Arms: `all` 0 dense steps / 0 dense layers; `d1` 1 / 2;
`d2` 2 / 2; `tau05` d1 at tau 0.5 (all four with sinks); `hf` 2 / 2 and `hf1` 1 / 2 without sinks; tau 1.0 unless said.
HyperFlow runs 8 forwards (dense + sparse steps: all 0 + 8, d1/hf1 1 + 7, d2/hf 2 + 6); LightX2V runs 4 (all 0 + 4,
d1/hf1/tau05 1 + 3, d2/hf 2 + 2). `ms/step` is the mean of steps 2..N, so for d2/hf it holds one dense step; in these
rows `x step` is taken on the sparse steps only. 243-frame Sol rows here ran before the pre-pass race fix (task #794,
commits a182fbb4a6a5 + 9142aca30618): **pre-fix: speed only**, their PSNR and audio columns are no gate evidence.

| cell | arm | task | n | ms/step dense | ms/step arm | x step | e2e s | x e2e | switch s | PSNR dB | audio cos |
|---|---|---|---|---|---|---|---|---|---|---|---|
| hyperflow_f158 | all | t2v | 2 | 1192.7 | 829.5 | 1.438 | 8.243 | 1.33 |  | 15.91 {'0': 16.35, '1': 15.46} | 0.869 {'0': 0.8369, '1': 0.9012} |
| hyperflow_f158 | all | fl2v | 2 | 1304.7 | 1047.0 | 1.246 | 10.652 | 1.133 |  | 16.71 {'0': 16.86, '1': 16.57} | 0.8338 {'0': 0.9035, '1': 0.7641} |
| hyperflow_f158 | d1 | t2v | 2 | 1192.7 | 842.4 | 1.416 | 8.366 | 1.311 | 8.855 | 17.73 {'0': 18.47, '1': 17.0} | 0.6453 {'0': 0.8701, '1': 0.4206} |
| hyperflow_f158 | d1 | fl2v | 2 | 1304.7 | 1052.7 | 1.239 | 10.316 | 1.17 |  | 18.47 {'0': 18.35, '1': 18.59} | 0.8393 {'0': 0.87, '1': 0.8086} |
| hyperflow_f158 | d2 | t2v | 2 | 1192.7 | 843.4 | 1.414 | 9.624 | 1.139 |  | 18.89 {'0': 19.87, '1': 17.91} | 0.8153 {'0': 0.8589, '1': 0.7716} |
| hyperflow_f158 | d2 | fl2v | 2 | 1304.7 | 1052.2 | 1.24 | 11.182 | 1.079 |  | 21.51 {'0': 21.42, '1': 21.6} | 0.8776 {'0': 0.873, '1': 0.8821} |
| hyperflow_f158 | dense | t2v | 2 | 1192.7 | 1192.7 | 1.0 | 10.966 | 1.0 | 10.817 |   |   |
| hyperflow_f158 | dense | fl2v | 2 | 1304.7 | 1304.7 | 1.0 | 12.065 | 1.0 |  |   |   |
| hyperflow_f158 | hf | t2v | 2 | 1192.7 | 832.8 | 1.432 | 9.345 | 1.173 | 9.711 | 19.31 {'0': 20.25, '1': 18.38} | 0.5989 {'0': 0.4454, '1': 0.7524} |
| hyperflow_f158 | hf | fl2v | 2 | 1304.7 | 948.8 | 1.375 | 10.745 | 1.123 |  | 21.31 {'0': 21.27, '1': 21.36} | 0.5532 {'0': 0.6972, '1': 0.4092} |
| hyperflow_f158 | tau05 | t2v | 2 | 1192.7 | 952.5 | 1.252 | 10.027 | 1.094 |  | 17.67 {'0': 18.96, '1': 16.38} | 0.6544 {'0': 0.9185, '1': 0.3903} |
| hyperflow_f158 | tau05 | fl2v | 2 | 1304.7 | 1135.4 | 1.149 | 12.63 | 0.955 |  | 20.5 {'0': 20.18, '1': 20.82} | 0.9469 {'0': 0.933, '1': 0.9608} |
| hyperflow_f243 | d1 | t2v | 2 | 2237.8 | 1614.8 | 1.386 | 16.141 | 1.246 |  | 17.35 {'0': 16.83, '1': 17.87} | 0.7855 {'0': 0.7933, '1': 0.7778} |
| hyperflow_f243 | d1 | fl2v | 2 | 2598.3 | 1884.8 | 1.379 | 18.578 | 1.272 |  | 18.88 {'0': 19.08, '1': 18.68} | 0.8861 {'0': 0.8908, '1': 0.8814} |
| hyperflow_f243 | dense | t2v | 2 | 2237.8 | 2237.8 | 1.0 | 20.105 | 1.0 |  |   |   |
| hyperflow_f243 | dense | fl2v | 2 | 2598.3 | 2598.3 | 1.0 | 23.622 | 1.0 |  |   |   |
| hyperflow_f243 | hf | t2v | 2 | 2237.8 | 1600.2 | 1.398 | 15.987 | 1.258 |  | 20.19 {'0': 21.19, '1': 19.18} | 0.823 {'0': 0.8427, '1': 0.8033} |
| hyperflow_f243 | hf | fl2v | 2 | 2598.3 | 1708.1 | 1.521 | 18.02 | 1.311 |  | 21.73 {'0': 21.18, '1': 22.28} | 0.6647 {'0': 0.5117, '1': 0.8177} |
| hyperflow_f243 | hf.r2 | t2v | 2 | 2237.8 | 1601.3 | 1.397 | 17.459 | 1.152 | 17.414 | 81.53 {'0': 24.92, '1': 138.13} | 0.9813 {'0': 0.9626, '1': 1.0} |
| hyperflow_f243 | hf.r2 | fl2v | 2 | 2598.3 | 1715.8 | 1.514 | 18.341 | 1.288 |  | 26.95 {'0': 25.36, '1': 28.54} | 0.9838 {'0': 0.9946, '1': 0.973} |
| lightx2v_f158 | all | t2v | 2 | 1187.8 | 823.3 | 1.443 | 4.983 | 1.3 |  | 13.41 {'0': 15.76, '1': 11.06} | 0.9198 {'0': 0.9192, '1': 0.9204} |
| lightx2v_f158 | all | fl2v | 2 | 1301.9 | 1047.8 | 1.243 | 5.912 | 1.169 |  | 16.69 {'0': 16.54, '1': 16.84} | 0.8254 {'0': 0.8663, '1': 0.7844} |
| lightx2v_f158 | d1 | t2v | 2 | 1187.8 | 835.2 | 1.422 | 5.0 | 1.296 |  | 21.45 {'0': 21.83, '1': 21.06} | 0.9539 {'0': 0.9569, '1': 0.9509} |
| lightx2v_f158 | d1 | fl2v | 2 | 1301.9 | 1053.4 | 1.236 | 6.088 | 1.136 |  | 26.41 {'0': 27.0, '1': 25.82} | 0.8742 {'0': 0.8991, '1': 0.8493} |
| lightx2v_f158 | dense | t2v | 2 | 1187.8 | 1187.8 | 1.0 | 6.479 | 1.0 |  |   |   |
| lightx2v_f158 | dense | fl2v | 2 | 1301.9 | 1301.9 | 1.0 | 6.914 | 1.0 |  |   |   |
| lightx2v_f158 | hf | t2v | 2 | 1187.8 | 827.9 | 1.435 | 5.427 | 1.194 |  | 29.52 {'0': 29.73, '1': 29.32} | 0.9567 {'0': 0.9639, '1': 0.9496} |
| lightx2v_f158 | hf | fl2v | 2 | 1301.9 | 951.1 | 1.369 | 6.252 | 1.106 |  | 32.48 {'0': 32.49, '1': 32.46} | 0.885 {'0': 0.8706, '1': 0.8993} |
| lightx2v_f158 | hf1 | t2v | 2 | 1187.8 | 828.2 | 1.434 | 4.954 | 1.308 |  | 21.26 {'0': 21.49, '1': 21.03} | 0.8286 {'0': 0.7218, '1': 0.9355} |
| lightx2v_f158 | hf1 | fl2v | 2 | 1301.9 | 951.0 | 1.369 | 5.837 | 1.185 |  | 25.84 {'0': 26.57, '1': 25.11} | 0.6386 {'0': 0.5275, '1': 0.7497} |
| lightx2v_f158 | tau05 | t2v | 2 | 1187.8 | 941.5 | 1.262 | 5.292 | 1.224 |  | 23.12 {'0': 23.92, '1': 22.32} | 0.9522 {'0': 0.944, '1': 0.9604} |
| lightx2v_f158 | tau05 | fl2v | 2 | 1301.9 | 1137.8 | 1.144 | 6.388 | 1.082 |  | 27.76 {'0': 28.42, '1': 27.09} | 0.7611 {'0': 0.6253, '1': 0.8969} |
| lightx2v_f243 | d1 | t2v | 2 | 2230.2 | 1577.1 | 1.414 | 9.682 | 1.219 |  | 22.39 {'0': 24.38, '1': 20.4} | 0.9541 {'0': 0.9574, '1': 0.9508} |
| lightx2v_f243 | d1 | fl2v | 2 | 2594.2 | 1893.6 | 1.37 | 10.591 | 1.282 |  | 25.9 {'0': 25.39, '1': 26.41} | 0.8811 {'0': 0.9296, '1': 0.8327} |
| lightx2v_f243 | dense | t2v | 2 | 2230.2 | 2230.2 | 1.0 | 11.798 | 1.0 |  |   |   |
| lightx2v_f243 | dense | fl2v | 2 | 2594.2 | 2594.2 | 1.0 | 13.581 | 1.0 |  |   |   |
| lightx2v_f243 | hf1 | t2v | 2 | 2230.2 | 1556.2 | 1.433 | 9.349 | 1.262 |  | 22.15 {'0': 24.53, '1': 19.77} | 0.8793 {'0': 0.9208, '1': 0.8379} |
| lightx2v_f243 | hf1 | fl2v | 2 | 2594.2 | 1710.0 | 1.517 | 9.972 | 1.362 |  | 25.8 {'0': 25.56, '1': 26.04} | 0.7324 {'0': 0.7426, '1': 0.7221} |

First-pass marks (PSNR >= 23 dB and audio cosine >= 0.88 against dense, both tasks):
- LightX2V `hf` at 6 s passes on seeds 0 and 1 (t2v 29.5 dB / 0.957, fl2v 32.5 dB / 0.885); on 5 seeds its fl2v audio
  misses the mark (next section). Every other LightX2V arm misses one first-pass mark (tau05 fl2v audio 0.761, d1 t2v 21.5 dB, hf1 audio 0.64-0.83, all 13-17 dB).
- HyperFlow: no arm passes (best d2 fl2v 21.5 dB / 0.878; tau05 fl2v 20.5 dB / 0.947; t2v 16-20 dB on every arm).
- hf.r2 against hf at 243 frames is the pre-fix repeat of one seed (24.9-28.5 dB): the race #794 fixes.

## LightX2V `hf` on 5 seeds, 6 s and 10 s, as of 05:20 PST 11-27 (run 3074)
`hf` = 2 dense steps of 4, 2 dense layers, tau 1.0, no sinks (`H3_SOL_ATTN=1 H3_SOL_DENSE_STEPS=2 H3_SOL_DENSE_LAYERS=2
H3_SOL_SINKS=0`). blx04 broker jobs 795 + 808 (158 frames) and 798 + 810 (243 frames; job 810 ran dense seeds 2-4 and
all 5 `hf` seeds with the pre-pass race fix, commits a182fbb4a6a5 + 9142aca30618, box tag `blx04 fix794`). Weights:
base /home/smarton/models/minimax-h3 with LoRA minimax_h3_fl2v_turbo_4step_v1.3_768p_bf16. Medians over the seeds.

| cell | arm | task | n | ms/step dense | ms/step sparse | x step | clip s | x clip | PSNR dB (seeds 0-4) | audio cos (seeds 0-4) | marks |
|---|---|---|---|---|---|---|---|---|---|---|---|
| lightx2v_f158 | dense | t2v | 5 | 1190.8 | - | 1.0 | 6.185 | 1.0 | | | |
| lightx2v_f158 | dense | fl2v | 5 | 1302.2 | - | 1.0 | 6.925 | 1.0 | | | |
| lightx2v_f158 | hf | t2v | 5 | 1190.8 | 829.8 | 1.435 | 5.316 | 1.163 | 30.11 (29.73, 29.32, 29.98, 30.93, 30.6) | 0.9347 (0.9639, 0.9496, 0.9246, 0.9017, 0.9336) | pass |
| lightx2v_f158 | hf | fl2v | 5 | 1302.2 | 951.0 | 1.369 | 6.158 | 1.125 | 32.2 (32.49, 32.46, 31.91, 31.55, 32.57) | 0.8733 (0.8706, 0.8993, 0.8637, 0.7928, 0.94) | audio below the first-pass mark |
| lightx2v_f243 | dense | t2v | 5 | 2236.0 | - | 1.0 | 11.715 | 1.0 | | | |
| lightx2v_f243 | dense | fl2v | 5 | 2596.5 | - | 1.0 | 13.92 | 1.0 | | | |
| lightx2v_f243 | hf | t2v | 5 | 2236.0 | 1554.8 | 1.438 | 9.39 | 1.248 | 30.36 (31.6, 30.49, 30.94, 29.86, 28.9) | 0.8787 (0.9326, 0.8656, 0.8765, 0.8919, 0.8271) | audio 0.001 below the first-pass mark |
| lightx2v_f243 | hf | fl2v | 5 | 2596.5 | 1706.3 | 1.522 | 10.831 | 1.285 | 32.4 (32.62, 32.75, 31.81, 33.02, 31.78) | 0.8567 (0.9181, 0.9018, 0.7994, 0.8682, 0.796) | audio below the first-pass mark |

Dense + sparse steps: dense 4 + 0, `hf` 2 + 2. Stills (dense | hf at mid clip) for all 5 seeds and both tasks:
/home/smarton/fasth3/data/t772/out/stills/lightx2v_f{158,243}_hf_{t2v,fl2v}_s{0..4}.png; the two looked at
(f158 t2v s1, fl2v s3) show the same scene with no visible loss.

Where the clip time goes (medians per column; to step 1 = prompt, setup and step 1; steps 2-4; after denoise = decode, export):

| cell | task | arm | to step 1 s | step 2 s | step 3 s | step 4 s | after denoise s | sum s | clip s | residue s |
|---|---|---|---|---|---|---|---|---|---|---|
| f158 | t2v | dense | 1.518 | 1.191 | 1.191 | 1.191 | 1.083 | 6.174 | 6.185 | 0.011 |
| f158 | t2v | hf | 1.516 | 1.192 | 0.832 | 0.829 | 0.937 | 5.306 | 5.316 | 0.010 |
| f158 | fl2v | dense | 2.051 | 1.304 | 1.301 | 1.303 | 0.960 | 6.918 | 6.925 | 0.007 |
| f158 | fl2v | hf | 2.019 | 1.300 | 0.954 | 0.948 | 0.950 | 6.171 | 6.158 | -0.013 |
| f243 | t2v | dense | 2.575 | 2.236 | 2.236 | 2.230 | 2.471 | 11.748 | 11.715 | -0.033 |
| f243 | t2v | hf | 2.568 | 2.240 | 1.554 | 1.555 | 1.448 | 9.366 | 9.390 | 0.024 |
| f243 | fl2v | dense | 3.385 | 2.596 | 2.597 | 2.597 | 2.742 | 13.917 | 13.920 | 0.003 |
| f243 | fl2v | hf | 3.367 | 2.596 | 1.712 | 1.704 | 1.450 | 10.829 | 10.831 | 0.002 |

The residue is the medians being taken per column. Sol's own saving is the two sparse steps: 0.72 s (t2v) and 0.70 s
(fl2v) at 6 s, 1.36 s and 1.78 s at 10 s. At 10 s the stage after denoise is 1.44-1.47 s on some clips and 2.1-3.4 s
on others in every arm (dense: 9 of 10 clips slow; hf: 9 of 10 fast; d1 and hf1 mixed), so 1.0-1.3 s of the 10 s clip
difference in the first table is that stage, not Sol. Counting the steps only: 6 s 6.19 -> 5.47 s (1.13x) and
6.93 -> 6.22 s (1.11x); 10 s 11.72 -> 10.36 s (1.13x) and 13.92 -> 12.14 s (1.15x). Denoise alone (4 steps): 1.18x and
1.16x at 6 s, 1.18x and 1.21x at 10 s, against the 1.3x target; no arm reaches 1.55x per sparse step
(best 1.52x, fl2v at 10 s).

First gen after a change of Sol request, kernels already compiled (kind cold): 5.90, 6.73 s (t2v) and 6.83, 7.09 s
(fl2v) at 6 s; 12.11 and 12.76 s at 10 s. Dense first gens after model load: 26-30 s (t2v), 12-18 s (fl2v) at 6 s.

## LightX2V `d2` on 5 seeds, 6 s, as of 05:40 PST 11-27 (run 3074, blx04 job 813)
`d2`: 2 dense steps + 2 sparse steps, first 2 blocks dense, sinks on, tau 1.0 (`H3_SOL_ATTN=1` alone on the landing
branch since 2de4abecc017). Dense rows: jobs 808 and earlier, same seeds and prompts.

| cell | arm | task | n | ms/step dense | ms/sparse step | x step | e2e s | x e2e | PSNR dB | audio cos |
|---|---|---|---|---|---|---|---|---|---|---|
| lightx2v_f158 | d2 | t2v | 5 | 1190.8 | 840.3 | 1.417 | 5.358 | 1.154 | 30.02 {29.85, 29.23, 29.88, 30.76, 30.4} | 0.9639 {0.9546, 0.9794, 0.9645, 0.9549, 0.966} |
| lightx2v_f158 | d2 | fl2v | 5 | 1302.2 | 1057.0 | 1.232 | 6.374 | 1.086 | 32.57 {32.81, 32.64, 32.42, 32.13, 32.85} | 0.9664 {0.9083, 0.9866, 0.9728, 0.9832, 0.9811} |

Both first-pass marks hold on both tasks (PSNR >= 23 dB, audio >= 0.88); every seed's audio is above 0.90.
Frame by frame (tt-project/t772/frames772.py, log runs/3074/frd2.log): the lowest single frame is 27.99 dB on t2v
(seed 2, last frame) and 27.15 dB on fl2v (seed 2, frame 98); 5th percentile per clip 28.4-29.9 dB (t2v) and
29.6-31.3 dB (fl2v). Sheets `out/stills/lightx2v_f158_d2_{t2v,fl2v}_frames.png` (per seed dense over d2: worst frame
and 4 evenly spaced, quarter size): same scene, pose, light and breath cloud in every pair, no visible loss at that
size. Not done: a look at full size, and VBench (running: `vb158c` dense + hf, `vb158d` d2; verdict files
`/home/smarton/fasth3/data/t772/vb/vbench_lightx2v_f158.{hf,d2}.txt`).

Where the clip time goes (medians of 5 timed clips, s):

| task | arm | to step 1 | steps 2-4 | after denoise | sum | clip |
|---|---|---|---|---|---|---|
| t2v | dense | 1.518 | 1.191, 1.191, 1.191 | 1.083 | 6.174 | 6.185 |
| t2v | d2 | 1.531 | 1.190, 0.842, 0.840 | 0.964 | 5.367 | 5.358 |
| fl2v | dense | 2.051 | 1.304, 1.301, 1.303 | 0.960 | 6.918 | 6.925 |
| fl2v | d2 | 2.034 | 1.304, 1.059, 1.054 | 0.925 | 6.377 | 6.374 |

Sol's own saving is the two sparse steps: 0.70 s (t2v) and 0.49 s (fl2v). The rest of the clip difference (0.12 s and
0.06 s) is the after-denoise and to-step-1 stages moving between jobs, not Sol. Steps only: 6.19 -> 5.49 s (1.13x)
and 6.93 -> 6.43 s (1.08x). Denoise alone (4 steps): 1.17x and 1.10x, against the 1.3x target. The sinks cost fl2v
about 105 ms per sparse step against `hf` (1057 vs 951 ms): its prefix holds the two condition frames.
First gen in job 813 (model load, kernels cached): 32.56 s (t2v), then 13.56 s (fl2v).
10 s: `d2` at 243 frames with the #794 fix is queued (chain `c6x772`, line lx10d2, rows `c6.results`).

## First-pass numbers per model (05:40 PST 11-27); the verdict rule was corrected at 08:06 PST, see the task 821 section
Marks: mean PSNR >= 23 dB and mean audio cosine >= 0.88 against dense, both tasks, then VBench and the look.
- LightX2V (4 forwards): `d2` passes both marks at 6 s on 5 seeds on both tasks (30.0 / 32.6 dB, audio 0.964 /
  0.966) and the quarter-size look; it gives 1.13x (t2v) and 1.08x (fl2v) on the 6 s clip. Still open before a
  default-on: VBench at 6 s, `d2` at 10 s with the #794 fix, and the serving cost below. `hf` (no sinks) is faster
  but is below the audio mark (fl2v 6 s 0.873, t2v 10 s 0.879, fl2v 10 s 0.857). Default: open until those are in.
- HyperFlow (8 forwards): first pass at 6 s on 2 seeds, best d2 fl2v 21.5 dB / 0.878. Default: open, waits for VBench
  and the side-by-side sheet (task 828).
- 10Eros-Max (8 and 4 forwards): first pass at 6 s on 2 seeds, best eros4 d1 20.2 dB / 0.90. Default: open, waits for
  VBench and the side-by-side sheet (task 828).
  Measured on beta7 (10Eros_Max_h3_8stepTURBO_beta7_fix1.safetensors); the v1.0 row (d1 and dense) comes from the
  card-arms task (#807).
- Base H3 (50 steps): nv10 21.7 dB / 0.51 on one seed (first pass only). Default: open.
- Sent to sulphur as notes 18bc81e5b8459c41, e07e5a6ca634c8e6 (corrects the 10 s clip times) and 26e6502297408d19
  (LightX2V `d2` passed the first marks at 6 s; nothing to change on their side yet).

Serving cost that a default-on would also have to solve: the pipeline keeps one Sol request (rows per device, packed
length, sink length) and the sparse op compiles the packed length into its kernels, so each new prompt length pays a
compile, one untraced gen and a recapture, and warm-up over several rungs captures little (each rung is a new request).

## Exabox (10Eros-Max, 243 and 158 frames): no Sol rows
Runs t772-b243-1127T102559 (Slurm jobs 240290 build, 240550, 240601, 240646, 240683 on bh-glx-120-a07u02) and
t772-c158-1127T102905 (240294 build, 240575, 240643 on bh-glx-120-a07u08) ended with only 2 timed dense gens at 243
frames. The last job of each made no progress: `[exa772] pytest rc=124 passed=0, timed gens 2 -> 2, kernel cache
0 M -> 0 M, arms left: 7` then `no progress in this job (no new timed gen, no new kernels): failed`, `T772_EXIT=6`
(c158: `pytest rc=0 passed=1, timed gens 2 -> 2, kernel cache 2165 M -> 0 M, arms left: 8`). The kernel cache did not
survive between jobs there, so a cold Sol arm does not fit a 10-minute job. Logs:
/home/smarton/fasth3/data/exabox/t772-b243-1127T102559/ and .../t772-c158-1127T102905/.

## Task 821 (08:35 PST 11-27): LightX2V `d2` at 10 s on 5 seeds, rows with the #794 fix
Verdict rule (user message 1143, coordinator 08:06 PST): PSNR and audio cosine are a first pass, never a drop by
themselves. A model's Sol default is decided by VBench not worse than dense on the same seeds plus the side-by-side
look (task 828's sheet, /home/smarton/fasth3/private/sol-sheet/index.html); visible artifacts or tile seams fail it.
Until both are in, a default is "open". The "stays dense" and "fails" wording above was changed to match.

`d2` = 2 dense + 2 sparse steps (4 forwards), 2 dense blocks, sinks, tau 1. 243 frames, 1344x768, blx04, means of the 5
timed gens per task. d2 rows: job c6, 08:00-08:02 PST, every row `box: blx04 fix794`
(/home/smarton/fasth3/data/t772/out/lightx2v_f243/d2/results.jsonl). Dense rows: #772 (seeds 2-4 with the fix).

| task | step dense -> sparse | clip dense -> d2 | d2: to step 1 + 3 steps + after denoise | PSNR dB (seeds 0-4) | audio cosine (seeds 0-4) |
|---|---|---|---|---|---|
| t2v | 2234 -> 1579 ms (1.41x) | 11.59 -> 9.90 s | 2.602 + 5.397 + 1.903 = 9.902 s | 30.31 (31.48, 30.51, 30.88, 29.76, 28.93) | 0.947 (0.982, 0.958, 0.969, 0.950, 0.876) |
| fl2v | 2594 -> 1894 ms (1.37x) | 13.96 -> 11.22 s | 3.392 + 6.390 + 1.437 = 11.219 s | 32.62 (32.75, 32.85, 32.30, 33.10, 32.11) | 0.977 (0.981, 0.976, 0.983, 0.981, 0.965) |

- Reconcile: the three parts add up to the clip, residue 0.00 s. The two sparse steps save 1.31 s (t2v) and 1.40 s
  (fl2v). The clip difference is bigger (1.69 and 2.74 s) only because the dense rows' after-denoise stage was slower
  (2.31 and 2.78 s mean against 1.90 and 1.44 s): host load, not Sol.
- Lowest single frame: t2v 26.9 dB, fl2v 27.8 dB. Sheets: /home/smarton/fasth3/data/t821/view/stills/ (dense over d2).
- After-denoise stage: the swing is the VAE decode's wait on the host clip-assembly worker (`blend`,
  vae_minimax_h3.py 1676-1691): fast gens decode in 1.34-1.37 s, slow ones in 2.2-3.3 s. The dense 243-frame rows
  ran at 03:49-03:50 and 05:01-05:03 PST with about 20 scoring processes on the box (vbcap.log's first line, 06:23 PST:
  scoring=20, load 121): 9 of 10 gens took 2.09-3.35 s. Under the cap of 4 (c6, load about 35): 8 of 10 took
  1.42-1.49 s and 2 were slow (t2v s0 2.755 s, the first timed gen after the cold one; t2v s3 2.331 s). Host load
  explains most of it; a rarer swing remains (follow-up in the hand-off).
- VBench at 6 s (5 seeds, 4 dimensions, text and image): all 8 rows within the dense seed spread
  (/home/smarton/fasth3/data/t772/vb/vbench_lightx2v_f158.d2.txt). Dense / d2: t2v subject 0.9563 / 0.9558,
  background 0.9607 / 0.9686, motion 0.9927 / 0.9925, imaging 0.6994 / 0.7002; fl2v subject 0.9599 / 0.9612,
  background 0.9758 / 0.9739, motion 0.9922 / 0.9922, imaging 0.7108 / 0.7097.
- VBench at 10 s, state at 18:05 PST 11-27 (scores under /home/smarton/fasth3/data/t821/vb, table by
  tt-project/t821/vbpart821.py): three dimensions are in on 5 seeds, all 6 rows within spread. motion_smoothness is
  scoring on blx04 (3 of the 4 scoring places, list /home/smarton/fasth3/data/t821/vb/list.motion). The exabox scoring
  was given up at 17:57 PST: its node bh-glx-120-a06u08 was inside another user's job (242228); our job 242129 ran out
  of its 30 minutes with 12 clips left, and 242262 and 242130 were cancelled at 18:02 PST before they started.

| mode | dimension | dense | d2 | gap | dense seed sd | n | verdict |
|---|---|---|---|---|---|---|---|
| t2v | subject_consistency | 0.9257 | 0.9211 | -0.0045 | 0.0320 | 5 | within spread |
| t2v | background_consistency | 0.9485 | 0.9456 | -0.0028 | 0.0225 | 5 | within spread |
| t2v | imaging_quality | 0.6714 | 0.6779 | +0.0064 | 0.0250 | 5 | within spread |
| fl2v | subject_consistency | 0.9577 | 0.9589 | +0.0012 | 0.0024 | 5 | within spread |
| fl2v | background_consistency | 0.9743 | 0.9734 | -0.0008 | 0.0018 | 5 | within spread |
| fl2v | imaging_quality | 0.7066 | 0.7048 | -0.0019 | 0.0053 | 5 | within spread |

- Look at full size, 20 pairs (5 seeds x text and image x 6 s and 10 s, the worst frame of each): no tile seams, grid,
  banding or ghosting in any d2 frame; 19 pairs look the same, one (6 s text, seed 3) is slightly softer in the
  background. Sheet: /home/smarton/fasth3/private/sol-lightx2v-sheet/index.html.
- Audio by itself, after sulphur's export, dense / d2 loudness: 6 s text -16.8 / -17.6 LUFS, 6 s image -23.4 / -22.7,
  10 s text -18.2 / -19.3, 10 s image -20.7 / -20.6; gaps inside the dense seed spread (1.5-3.9 LU); no clipping; true
  peak, range, noise floor and voiced share level (rows on the sheet).
- LightX2V's Sol default: open until the two 10 s motion rows are in. The default-on commit 125ca19e051 (LightX2V
  only, keyed by the LoRA file stem; `H3_SOL_ATTN=0` turns it off) is host-tested and held off the branch; it goes on
  the branch as soon as those rows are not worse than dense (order o167: no ask needed).
- Serving (#822, commits 08faf0b67c0, d6365b59f89, 6c2990900b6 on the branch): Sol follows the prompt length at run
  time and the warm-up runs one dense and one sparse step. blx04 jobs 896 (before) and 893 (after), 243 frames, image
  job: first request 20.08 -> 16.43 s (6 -> 1 denoise programs compiled), first request at a second prompt length
  16.64 -> 11.70 s (2 -> 0 programs), going back to a seen length 5.13/5.16 -> 3.42/3.40 s to step 1; Sol off is
  bit-identical. Job 893 was marked failed by two wrong checks in the driver (fixed in 6153787befa); its rows are whole.
- Presets on the device (17:02-17:09 PST, 243 frames, t2v seed 0, 8 forwards): job 900, `H3_SOL_PRESET=10eros-max`
  (tau 1.13, 2 dense steps, 0 dense blocks, sinks) and job 904, HyperFlow picked from the adapter (tau 1.0, 2 dense
  steps, 2 dense blocks, no sinks): each clip and its audio have the same sha256 as the #828 sheet clip made with the
  explicit variables. Job 908: the pre-pass device unit tests on the branch, 12 passed, 24 skipped.
- Job 902 (a traced run with two traces per size, to measure trace memory) failed in 1.5 s: the pipeline refuses a
  traced denoise with these settings (pipeline_minimax_h3.py:875, "use_persistent_ccl_buffers=False relies on a host
  sync before each all-gather-matmul, which a traced denoise does not replay"). A traced Sol run cannot be made with
  the serving settings on 4x8, so Sol adds no trace memory there; not rerun.

### 20:00 PST 11-27 (run 3320): 10 s motion rows still scoring; the switch goes to review, the default-on is held

- Motion scoring at 10 s: 12 of 20 clips scored at 19:56 PST (seeds 0-2 of both arms and both tasks); logs in
  `/home/smarton/fasth3/data/t821/vb/motion/`. First read on 3 seeds, dense / d2 (gap, dense seed sd): t2v 0.9925 /
  0.9922 (-0.0002, 0.0011); fl2v 0.9930 / 0.9930 (+0.0000, 0.0001). Not the verdict: the two rows need 5 seeds.
- Branch head 421b7614fb9 (switch, presets, warm-up, pre-pass) handed to the independent review in run 3320. The
  default-on commit 125ca19e051 is held (local tag `t821-default-on-held`), not on the branch.
- A 6 s-only default (user msg #1320) was not built: the schedule is one per pipeline (`_sol_schedule`; a change
  releases the denoise traces and marks every bucket cold) and warm-up (`_run_forced`) runs a short clip on every
  rung, so a default keyed by clip length needs a per-rung schedule and a mixed-length device test. It is the
  follow-up's work only if the 10 s motion rows do not pass.

### 21:50 PST 11-27 (run 3335): all 8 rows at 10 s are in and inside the spread; the switch branch re-handed to review

- 10 s VBench, dense / d2 on 5 seeds (`/home/smarton/fasth3/data/t772/vb/vbench_lightx2v_f243.d2.txt`, written by
  `tt-project/t821/finish821.sh` at 21:45 PST; 20 of 20 clips scored on all four dimensions). The two rows that were
  missing, motion_smoothness (gap, dense seed sd): t2v 0.9922 / 0.9920 (-0.0001, 0.0010); fl2v 0.9932 / 0.9932
  (+0.0000, 0.0004). All 8 rows read "within spread". The file's "MISSING 10 clip pairs ... ex2" line names the
  second prompt set, which this task never made: the rows are ex1 x seeds 0-4.
- Verdict for LightX2V `d2`: passes at 6 s and at 10 s (VBench not worse than dense on 8 + 8 rows, the look on 20
  pairs, audio by its own quality). The default-on is task #941's (coordinator update 20:35 PST): one commit per
  clip length. This task built and landed no default.
- Branch `ttp/t821-lightx2v-sol-d2-10-s-rows-and-vbench-ver` is now #929's head 2ddd6135864 plus three review-fix
  commits (7babc36576b, c22cd30b852, 68f6f0cb4f2), pushed. The review had refused head 421b7614fb9 for size before
  it ran. Four fresh ponytail lanes: three failed (tests on hand-written fakes; `SolPrepass.prepare`'s test-only
  private-constants mode; a pipeline test that stubbed `__call__`), each block fixed; the fourth passes at
  68f6f0cb4f2 with 6 notes. 220 CPU tests pass; `ttp checks --target origin/ltx-rt` passes (the rerun of the added
  tests is skipped: the unit-test script collects none of them).
- c22cd30b852 changed device code (the pre-pass takes its route constants from the caller; the route kernels lost
  the unused compile-time argument 6; `set_sol_request` needs `constants`). Device check: blx04 unit job 973
  (`run821.sh unit2`: the 12 pre-pass tests and the two one-layer Sol attention cases). Result: the
  `Result of unit job` line at the end of this subsection, added by `tt-project/t821/handoff973.sh` once the job ended.
- `tt-project/t821/lightx2v-default-6s.patch` is a head start for #941 (3 files, +30 -3, applies on 68f6f0cb4f2;
  with it `test_sol_schedule_minimax_h3.py` gives 36 passed). It is not on any branch.
- Result of unit job 973 (21:42-21:54 PST 11-27): no test ran. `run821.sh unit2` added
  `test_transformer_minimax_h3.py::test_minimax_h3_attention_sol`, whose module imports
  `diffusers.models.transformers.transformer_minimax_h3` (the minimax-h3 diffusers branch); blx04's `python_env` does
  not have it, so pytest stopped at collection (`collected 0 items / 1 error`, 7.90 s, exit 4). A fault of the job
  script's choice of tests, not of the code: the device was not exercised. That test cannot be collected on this box.
- Rerun (run 3352, 22:58 PST): chain `chain821d` (`tt-project/t821/chain821d.sh`), key `unit3`, `run821.sh` mode `unit`
  (only `test_sol_prepass_minimax_h3.py -k "4x8 and not bench and not tau_scan"`, the mode job 908 passed in) on head
  68f6f0cb4f26. Result: the `unit3.N` row of `tt-project/t821/chain821d.results`; pass = `completed exit=0`,
  `/home/smarton/fasth3/data/t821/out/unit3/ok` and `N passed` in `.../out/unit3/run.last.log`. It runs beside the
  review (urgent rule); the hand-off of run 3352 is `done` on the CPU checks.
