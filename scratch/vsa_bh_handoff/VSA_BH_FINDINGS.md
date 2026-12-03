# MiniMax-H3 VSA vs dense on one Blackhole Galaxy (4x8): findings

Measured 2026-12-02 / 03 on BH 4x8 Galaxies (TP 4 / SP 8, 2 links, 8 KB fabric payload) via tt-sbatch. Small result
files are in `bh_results/` next to this file; generated videos and full logs stay on the cluster NFS under
`/data/jameslee/h3_bh_results/` (not portable).

## Bottom line

- **VSA wins when the request's prefix (text + references + audio) is a small share of the sequence, roughly ties in
  the middle, and loses when dense reference rows dominate.** At TDP 130 W: clear wins below ~20 % prefix (-25 % to
  -59 %), ties from ~25 % to ~50 % (within about +/-5 %), losses above ~50 % (+8 % to +19 %, worst at REF2VA-H 5 s, 75 %
  prefix). Without a power pin the crossover sits lower (~20-25 %), because the cap slows dense more than VSA. The
  merged policy (PR #66767) keeps every prefix row dense ("exempt": dense queries, always-kept keys); only the target
  video is sparsified, so a large reference prefix leaves the sparse op's fixed cost with little to save.
- End to end (real generation, same Galaxy, TDP pinned at 130 W): VSA is 24-34 % faster on REF2VA-L at 10-15 s, a
  wash on REF2VA-M, and **7-17 % slower on REF2VA-H**.
- sadesoye's own `test_vsa_attention` shows the same split (all 23 cases at 130 W in section 2a'; with the pipeline's
  padding it predicts every end-to-end result above to within ~6 points): VSA -59 % on his no-reference 15 s case, and slower than
  dense on the REF2VA-H 15 s layout (+2.3 % sustained at 130 W, every one of 20 runs per arm).

## 1. End-to-end generation, same node, TDP 130 W (the valid matrix)

`test_pdd_bench_samples_minimax_h3.py` (PR #66767's benchmark test), FastH3-Omni-8-Step-V1 export, H3 benchmark
assets, 1344x768, 24 fps, seed 42, 8 forwards. Job 251430 on bh-glx-120-c04u14, dense then VSA in one job,
`TT_METAL_TDP_LIMIT_WATTS=130` verified on all 32 chips before and during each arm. Metric: `denoise_s` (the 8
forwards). Files: `bh_results/e2e_matrix_130w_samenode/`.

| case (references) | 5 s dense / VSA | 10 s dense / VSA | 15 s dense / VSA |
|---|---|---|---|
| REF2VA-L (1 img, 1 vid, 1 aud) | 14.41 / 13.71 s (-5 %) | 29.81 / 22.52 s (-24 %) | 52.07 / 34.34 s (-34 %) |
| REF2VA-M (3 img, 2 vid, 2 aud) | 34.49 / 37.39 s (+8 %) | 57.92 / 54.67 s (-6 %) | 87.85 / 88.86 s (+1 %) |
| REF2VA-H (6 img, 3 vid, 3 aud) | 69.84 / 81.77 s (**+17 %**) | 116.43 / 125.66 s (+8 %) | 158.12 / 168.41 s (+7 %) |
| SIZE-V (1 video, 47.6 MB) | 26.17 / 28.02 s (+7 %) | 63.14 / 61.47 s (-3 %) | 94.37 / 96.95 s (+3 %) |

Packed lengths (rows, from the pipeline log; dense pads to a multiple of 256, VSA to its own minimum):

| case | 5 s | 10 s | 15 s |
|---|---|---|---|
| REF2VA-L | 54,211 | 89,887 | 125,563 |
| REF2VA-M | 96,515 | 132,191 | 167,867 |
| REF2VA-H | 147,235 | 195,173 | 230,849 |
| SIZE-V | 81,640 | 139,734 | 175,410 |

Mapping to the UC labels used in earlier WH/BH work: UC4 = REF2VA-L 15 s, UC5 = REF2VA-M 10 s / 15 s,
UC6 = REF2VA-H 15 s, UC7 = SIZE-V 15 s (packed lengths match exactly).

Earlier same-node REF2VA-H 15 s run without a TDP pin (bh-glx-120-b05u02, job 250880): dense 134.65 s, VSA 152.28 s
(+13 %). `bh_results/e2e_ref2va_h_15s_samenode_uncapped/`.

## 2. sadesoye's `test_vsa_attention`

One `MiniMaxH3Attention` call, random activations, both arms padded to the same rung, `perf_only` variants.

### 2a. Definitive A/B at 130 W (job 251541, bh-glx-120-b05u08)

Arms alternated dense / vsa / dense / vsa in separate processes, `SCRATCH_REPEATS=10` timed warm runs each, TDP 130 W
verified on 32 chips in every process. `bh_results/test_vsa_attention_definitive_130w/`.

| case | dense median (r1, r2) | VSA median (r1, r2) | ranges over 20 runs | VSA vs dense |
|---|---|---|---|---|
| `ref2va-h-15s` (230,849 rows, rung 240,640) | 380.0, 377.4 ms | 387.0, 387.5 ms | dense 375.1-380.6, VSA 386.6-388.1 | **+2.3 %**, slower in every run |
| `15s-1344x768` (109,101 rows, rung 120,320; control) | 93.6, 93.3 ms | 37.9, 38.1 ms | dense 84.7-94.0, VSA 37.6-38.1 | -59 % |

Under the 130 W cap dense slows as it runs (first warm run ~353 ms, then 375-380 ms); VSA stays flat. First warm run
only: dense 353.2, VSA 381.6 ms (+8 %).

### 2a'. Every test_vsa_attention case at 130 W (jobs 253377 c08u08 + 253431 c05u14)

All 23 `perf_only` cases, dense / vsa alternated in separate processes, 2 rounds x `SCRATCH_REPEATS=10`, TDP 130 W
verified on 32 chips in every process; value = mean of the two round medians. `e2e-*` cases are the 12 benchmark
requests with the prefix segments the pipeline logged, padded per arm as the pipeline pads (dense: packed length;
VSA: its tile minimum); the other cases pad both arms to the listed ladder rung. Job 253377 lost its /tmp tree after 13
runs; 253431 reran the rest. `bh_results/test_vsa_attention_all_130w/`.

| case | prefix share | rung dense / VSA | dense | VSA | VSA vs dense | end-to-end (sec. 1) |
|---|---|---|---|---|---|---|
| quick-aligned | 20 % | 18,944 | 3.52 ms | 4.51 ms | +28 % | |
| quick-ragged-straggler | 15 % | 20,224 | 3.40 ms | 3.90 ms | +15 % | |
| 5s-1344x768 | 1.2 % | 45,312 | 13.39 ms | 9.37 ms | -30 % | |
| 15s-1344x768 | 1.1 % | 120,320 | 92.13 ms | 37.61 ms | -59 % | |
| 15s-1img | 3.0 % | 125,440 | 98.92 ms | 45.05 ms | -54 % | |
| 15s-ref12k | 11 % | 147,712 | 125.22 ms | 66.42 ms | -47 % | |
| 15s-ref32k | 24 % | 173,824 | 165.34 ms | 165.46 ms | +0.1 % | |
| 15s-ref64k | 38 % | 204,544 | 238.14 ms | 236.30 ms | -0.8 % | |
| 15s-ref97k | 48 % | 240,640 | 334.71 ms | 332.59 ms | -0.6 % | |
| ref2va-m-10s | 45 % | 147,712 | 135.62 ms | 128.59 ms | -5.2 % | |
| ref2va-h-15s | 53 % | 240,640 | 370.58 ms | 386.70 ms | +4.4 % | |
| e2e-ref2va-l-5s | 31 % | 54,272 / 59,904 | 23.11 ms | 22.67 ms | -1.9 % | -5 % |
| e2e-ref2va-l-10s | 19 % | 90,112 / 93,696 | 57.26 ms | 43.24 ms | -24.5 % | -24 % |
| e2e-ref2va-l-15s | 14 % | 125,696 / 132,096 | 111.62 ms | 68.28 ms | -38.8 % | -34 % |
| e2e-ref2va-m-5s | 61 % | 96,768 / 102,400 | 68.87 ms | 78.31 ms | +13.7 % | +8 % |
| e2e-ref2va-m-10s | 45 % | 132,352 / 136,704 | 122.43 ms | 115.87 ms | -5.4 % | -6 % |
| e2e-ref2va-m-15s | 36 % | 167,936 / 175,104 | 190.85 ms | 198.46 ms | +4.0 % | +1 % |
| e2e-ref2va-h-5s | 75 % | 147,456 / 153,600 | 149.42 ms | 177.32 ms | +18.7 % | +17 % |
| e2e-ref2va-h-10s | 63 % | 195,328 / 200,192 | 257.24 ms | 283.16 ms | +10.1 % | +8 % |
| e2e-ref2va-h-15s | 53 % | 230,912 / 238,592 | 352.78 ms | 382.76 ms | +8.5 % | +7 % |
| e2e-size-v-5s | 54 % | 81,664 / 87,552 | 49.76 ms | 55.83 ms | +12.2 % | +7 % |
| e2e-size-v-10s | 48 % | 139,776 / 143,872 | 137.16 ms | 136.24 ms | -0.7 % | -3 % |
| e2e-size-v-15s | 38 % | 175,616 / 182,272 | 208.81 ms | 216.77 ms | +3.8 % | +3 % |

With pipeline padding, the single attention layer predicts the end-to-end result for every one of the 12 requests to
within ~6 points, with the same sign everywhere except two near-ties. At 130 W the reference-prefix sweep cases (ladder
rung for both arms) sit at a tie from 24 % to 48 % prefix, where the uncapped run (2b) showed +4 % to +18 %: the cap
slows dense more than VSA. The `quick-*` cases are too small for VSA's fixed overhead to pay off.

### 2b. His cases plus a reference-prefix sweep, no TDP pin, one warm run each (job 251248, bh-glx-120-c05u14)

`bh_results/test_vsa_attention_sweep/`.

| case | prefix share | dense | VSA | VSA vs dense |
|---|---|---|---|---|
| `5s-1344x768` (his) | 1.2 % | 13.95 ms | 9.64 ms | -31 % (VSA check PCC 0.99968) |
| `15s-1344x768` (his) | 1.1 % | 97.16 ms | 39.96 ms | -59 % (VSA check PCC 0.99974) |
| `15s-1img` (pshah's single-image layout) | 3 % | 103.7 ms | 47.9 ms | -54 % |
| `15s-ref12k` | 11 % | 148.1 ms | 74.4 ms | -50 % |
| `15s-ref32k` | 24 % | 182.2 ms | 189.1 ms | +4 % |
| `15s-ref64k` | 38 % | 270.0 ms | 303.6 ms | +12 % |
| `ref2va-m-10s` | 45 % | 150.4 ms | 157.8 ms | +5 % |
| `15s-ref97k` | 48 % | 397.9 ms | 470.3 ms | +18 % |
| `ref2va-h-15s` | 53 % | 434.9 ms | 550.7 ms | +27 % |

## 3. How to reproduce the "VSA slower" case

Branch `jameslee/vsa_bh_handoff_scratch` (this branch). On one BH Galaxy:

```bash
export TT_METAL_TDP_LIMIT_WATTS=130 SCRATCH_REPEATS=10
pytest -s --timeout=99999 "models/tt_dit/tests/models/minimax_h3/test_vsa_attention_minimax_h3.py::test_vsa_attention[blackhole-dense-perf_only-ref2va-h-15s-4x8sp1tp0nl2_ring_is_fsdp0]"
pytest -s --timeout=99999 "models/tt_dit/tests/models/minimax_h3/test_vsa_attention_minimax_h3.py::test_vsa_attention[blackhole-vsa-perf_only-ref2va-h-15s-4x8sp1tp0nl2_ring_is_fsdp0]"
```

Compare the `SCRATCH_REPEATS ... median=` lines. The control (`15s-1344x768`) shows VSA ahead under identical
conditions. End to end, the clearest loss is REF2VA-H 5 s:

```bash
MINIMAX_H3_PDD_EXPORT=<FastH3-Omni-8-Step-V1> H3BENCH_ASSETS=<H3 bench assets> MINIMAX_H3_MODEL_PATH=<MiniMax-H3> \
H3BENCH_CASES=REF2VA-H H3BENCH_SECONDS=5 PDD_ATTENTION=<dense|vsa> TT_METAL_TDP_LIMIT_WATTS=130 \
pytest -s models/tt_dit/tests/models/minimax_h3/test_pdd_bench_samples_minimax_h3.py -k "not 4x8_line and not 4x8_WH and not TRACED"
```

Run both arms on the same Galaxy (see section 6) and compare `denoise_s` in the `BENCH_RESULT` lines.
`H3BENCH_SECONDS` is a scratch override on this branch.

## 4. What `REF2VA_H_15S_SEGMENTS` is

The packed prefix of the REF2VA-H 15 s request: every row before the 107 x 1008 = 107,856-row target video, split
wherever the row type tag changes (`prefix_segments_from_layout`). It is identical to the segments the pipeline logged
for the real request. Row counts are exact; the group names are a reading of `packing_ref2va.py`, not verified by
dumping tags.

| group | num entries | rows per entry | total rows | vision blocks |
|---|---|---|---|---|
| image labels | 6 | 6 | 36 | 0 |
| image vision blocks | 6 | 1010 | 6,060 | 6 |
| video 1 label + first timestamp | 1 | 12 | 12 | 0 |
| video 1 timestamps | 1 | 6 | 6 | 0 |
| video 1 vision blocks | 2 | 1010 | 2,020 | 2 |
| video 2 label + first timestamp | 1 | 12 | 12 | 0 |
| video 2 timestamps | 4 | 6 | 24 | 0 |
| video 2 vision blocks | 5 | 1010 | 5,050 | 5 |
| video 3 label + first timestamp | 1 | 12 | 12 | 0 |
| video 3 timestamps | 7 | 6 | 42 | 0 |
| video 3 vision blocks | 8 | 1010 | 8,080 | 8 |
| prompt text + 3 audio labels | 1 | 1533 | 1,533 | 0 |
| reference latents (6 images + 3 videos) | 1 | 97776 | 97,776 | 0 |
| audio (reference clips + 15 s target) | 1 | 2330 | 2,330 | 0 |
| **total** | **45** | | **122,993** | **21** |

122,993 rows = 53 % of the 230,849-row sequence, all dense under the merged policy. The single 97,776-row
reference-latent run (42 % of the sequence) is the main reason VSA loses here.

## 5. Explained discrepancies

- **pshah, "4x8 15 s: 3.74 s/forward VSA vs 6.06 dense" (commit 069337f4716):** from
  `test_pdd_ref2va_end_to_end[15s_768p]`, which uses ONE reference image (prefix ~3 %). VSA wins ~50 % there in both
  attention tests (`15s-1img`, scratch `pdd_1img_15s`).
- **sadesoye's PR end-to-end table (REF2VA-H 15 s: 198 s, VSA only):** consistent with measured VSA denoise
  (~152-168 s) plus encode/decode. The PR has no dense column. An earlier claim that 198 s "did not fit" came from
  multiplying standalone attention-test times by 400 layer calls; the attention tests overstate absolute per-layer time
  (coarser padding, layer timed in isolation). Do not extrapolate attention-test ms to request time.
- **PR merge vs later main:** the scratch harness at PR #66767's merge commit `284e53ac464` gives the same UC6 numbers
  as main of 2026-11-30 (sparse op 516.6 vs 516.4 ms); TDM-108 load balancing sped up smaller cases (UC4 sparse op
  115 -> 77 ms) but did not change UC6. `bh_results/scratch_harness_at_pr66767_merge/`.

## 6. Pitfalls found (do not repeat)

- **Never split a perf A/B across Galaxies.** The first matrix ran dense on c04u14 and VSA on c05u08 and showed VSA
  winning everywhere (`bh_results/INVALID_e2e_matrix_splitnode/`, kept for the record). c04u14 at its default power
  limit ran dense 14-21 % slower than the same node at 130 W; REF2VA-H 15 s dense took 180.7 s there vs 134.7 s on
  b05u02. Run both arms in one job on one node, with `TT_METAL_TDP_LIMIT_WATTS` pinned and verified (the runtime logs
  `firmware TDP limit on chip N is now W W`; "leaving ... as it is" means it was rejected).
- The device profiler CSV on BH is in 1350 MHz cycles; `scripts/analyze_sum_profile.py` assumes 1 GHz (divide by 1.35).
- `stack_check.sh` needs gawk (`strtonum`); the dev container has mawk. Margins in
  `bh_results/scratch_harness_main/stack_spare_bh.txt` were computed on the login node.
- The H3 PDD bench needs `torchaudio` (absent in the dev container) for reference-audio resampling; install
  `torchaudio==2.11.0+cpu` to match torch 2.11.0.

## 7. Scratch-harness results (attention layer, no TDP pin)

`test_scratch_vsa_ref_policy.py`, job 249527 on bh-glx-120-c09u02, one layer, traced median of 6 replays, both arms at
the ref2va-ladder rung. UC6 / UC5 10 s use the PR's exact segments; UC4 / UC5 15 s / UC7 are synthetic from logged
lengths. `bh_results/scratch_harness_main/summary.txt`.

| UC | dense | VSA main (kept) | VSA vs dense |
|---|---|---|---|
| UC4 15 s | 163.6 ms | 105.6 ms (0.34) | -35 % |
| UC5 10 s | 168.6 ms | 190.0 ms (0.73) | +13 % |
| UC5 15 s | 232.7 ms (own rung; 287.4 at VSA's rung) | 314.8 ms (0.63) | +35 % (+10 % equal length) |
| UC6 15 s | 451.4 ms | 573.3 ms (0.80) | +27 % |
| UC7 15 s | 298.3 ms | 343.1 ms (0.66) | +15 % |
| pshah 1-image 15 s | 85.2 ms | 45.4 ms (0.15) | -47 % |

UC6 sparse op internals (BH): floor at 1 % kept 115.9 ms vs dense 413.9 ms; 60 Q blocks per core, 8 per pass, 8 passes
(WH: 105 / 6 / 18); fit 19.5 ms + 10.7 ms per pass; roles 14 producers / 84 consumers / 12 own-read per device (matches
the factory rules on all 110 cores).

## Provenance

| item | value |
|---|---|
| Tree for all runs | this branch, on `jameslee/vsa_wh_fixes` (4bd9eb56717, WH-gated kernel changes only) over main `a98a1131f38` (2026-11-30, includes PR #66767 as `284e53ac464`) |
| Container | `ghcr.io/tenstorrent/tt-metal/tt-metalium/ubuntu-22.04-dev-amd64:latest`, Python 3.10, torch 2.11.0+cpu |
| Inputs (cluster only) | export `FastH3-Omni-8-Step-V1` and H3 bench assets copied from `/data/pshah/...` to `/data/jameslee/h3-pdd-inputs/`; base model `/mnt/weka/model-weights/video/MiniMaxAI/MiniMax-H3` |
| Job scripts (cluster only) | `/data/jameslee/jobs/cmds/minimax-h3-{pdd-matrix-bh.inc,pdd-matrix-samenode-bh,vsa-attn-definitive-bh,vsa-attn-sadesoye-bh,vsa-floor-bh}.sh` |
