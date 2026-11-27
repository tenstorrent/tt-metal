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
below the first-pass marks (23 dB, audio 0.88): no pass yet, base stays dense until VBench and the 5-seed look.
