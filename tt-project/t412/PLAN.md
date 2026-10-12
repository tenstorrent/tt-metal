# t412: FastH3 Turbo parallel work list

Written 2026-10-11 22:45 PDT (task #412, plan only; no device jobs, no code).

## Where we are

- FastH3 Turbo (fasth3 fl2va, LightX2V 4-step adapter v1.0), 768p 5 s, 4x8, blx01 at the 900 MHz clamp
  (t407/PLAN.md, blx01 job 643, #330):
  text 0.75, VAE encode 0.24, denoise 5.84 (1.46 s/step), VAE decode 1.01, audio 0.08, total 7.96 s.
- Targets: 1080p 10 s in 7 s; 6 s in 5 s. 10 s dense is about 3 s/step, so about 12 s denoise;
  #409 (VSA) is the main lever there (t209: 1.94 s/forward at 10 s with VSA 0.9).
- Org reference (H3 Speed Tracker gdoc 19ktLSH43iztiDwuM5PKQ4T8nojqy4nwqs_lFhNb_zgM): LightX2V 4-step FL2VA,
  1x BH Galaxy: 8.0 / 15.9 / 25.6 s for 5 / 10 / 15 s video; 4x BH Galaxy: 6.8 / 9.6 / 13.9 s.
  PR #57745 (Turbo pipeline) reports pipeline-only 4.57 / 10.77 / 19.36 s on BH.
- Open, not duplicated here: #408 baseline 10 s/6 s, #409 VSA port, #410 VAE decode output path,
  #411 AdaLN host numerics, #413 upstream scan, #414 other-DiT survey.

## Findings that shape the list

1. Host gaps between stages are negligible: stages sum to 7.913 s of 7.956 s total (0.043 s). (t407 stage table)
2. First-step overhead is about 0.15 s (5.835 - 3 x 1.42 steady). (t330/NOTES.md, t407)
3. On 4x8 the denoise is compute-bound (~5k rows/device at 5 s); tracing gained nothing in steady state
   at 3424 rows/device (traced 1835 vs untraced 1745 ms/step), only the first step. (models/tt_dit/models/MiniMaxH3.md)
4. VAE decode tracing was measured as not worth it (6.887 vs 6.934 s, 768P/15 s). (MiniMaxH3.md)
5. VAE decode per work unit: matmul 36.6%, SDPA 30.7%, op-to-op gap 32.1%; most matmuls run at 26-52%
   of peak with input in DRAM and no program_config; only 28 of 32 devices are used per wave. (MiniMaxH3.md)
6. VAE decode at 5 s: device 0.50 s, readback/join 0.40 s, host 0.41 s. #410 owns the last two. (t407)
7. Host bicubic upscale 768p->1080p takes 6.9 s for 10 s video. (t407)
8. ff1 already uses fused all-gather+matmul (AGMM), ff2 fused matmul+reduce-scatter (MMRS); the MMRS
   rule engine is within 5% of swept for any tile-aligned M (avg +1.9%, worst +5.3%). (mmrs_config.py, mmrs_rules.py)
9. The Qwen3-VL text encoder and vision tower have no trace capture (0.75 s stage);
   pipelines/qwenimage/text_encoder.py is in-repo prior art for a traced text encoder. (pipeline_minimax_h3.py)
10. 4x8 preset: trace_denoise off, use_persistent_ccl_buffers False; a synchronize_device runs every step. (pipeline_minimax_h3.py `_PRESETS_BH`, denoise loop)
11. No per-op Tracy profile of the H3/Turbo DiT denoise step exists in tt-project or MiniMaxH3.md.
12. bf8 weights: FAST_H3_FP8 (PR #59880) gave -4.5 to -6% at 5 s, -10% at 15 s, but PSNR 20-24.5 dB
    vs bf16 (t407); PR #58677 (MINIMAX_H3_FAST recipe) uses bf8 block weights with per-phase SDPA fidelity.

## Not recommended (with reason)

- Host-gap overlap between stages: 0.043 s to gain (finding 1).
- VAE decode trace: measured upstream, no gain (finding 4).
- CCL fusion rework: already fused, rules within 5% (finding 8). Only the M-value check in T7 below.
- Full denoise trace as a speed task: steady state is compute-bound (finding 3). At most one A/B inside T7.
- 3-step Turbo, LTX 8+2-style step cuts: quality risk, already rejected in kind.
- TP/SP layout changes before the profile (T1) says where time goes.
- Already rejected: conv3d vol2col reuse, norm+SiLU fold into conv3d, conv VAE LoFi, adapter v1.2 fused in bf16.

## Tasks

Common rules for every device job: blx01 only (blx03 down, g15blx02 paused), through its broker,
one config or one A/B pair per job (both arms in ONE job, same seed and clock), -t = measured +50% and
at most 600 s, warm deadline 400 s, cold-JIT fill as its own job on a fresh tree, run device-lint.sh first.
Quality gate for any speed change: PCC/PSNR against the off arm on the same seed, then VBench and visuals
on seeds 0-4 when in doubt. Timings at the 900 MHz clamp are relative only.

### T1. Per-op profile of one Turbo denoise step (5 s, then 10 s)
- Kind: research (measure). Device: yes, 1 job per length; Tracy build on blx01 /var/tmp/fasth3
  (check /var/tmp < 85% first; lint refuses at 88%). Unmeasured: -t 600, profile only steps 1-2.
- Depends on: #408 (10 s config). The 5 s job can go now.
- Gain: none directly; decides T5, T6 and T7 and the bf8 subset.
- Acceptance: table of the top 20 ops by device time per step (matmul, SDPA, CCL, eltwise, layout),
  device-busy vs wall per step, op-to-op gap %, written to tt-project/t<id>/PROFILE.md with job id.
  Method: t334/PROFILE.md (blx01 job 452).

### T2. Trace the Qwen3-VL text encoder and vision tower
- Kind: code. Device: one A/B job (trace off/on, seed 0), about 2 x 220 s -> -t 600.
- Depends on: none. Prior art: pipelines/qwenimage/text_encoder.py; skill tt-model-bringup:tt-enable-tracing.
- Gain: 0.3-0.5 s of the 0.75 s text stage (and the vision tower part of VAE-encode/keyframe path).
- Acceptance: prompt embeddings bit-identical (or PCC >= 0.9999) off vs on; stage time drop quoted
  from the pipeline log; video PSNR off vs on >= 40 dB.

### T3. Device upscale 768p -> 1080p
- Kind: code. Device: one A/B job (host bicubic vs device), 10 s length; unmeasured -> -t 600.
- Depends on: #408 (10 s run path); rebase on #410 before the device job (same output path).
- Gain: about -6 s at 10 s 1080p (host 6.9 s), about -3 s at 5-6 s. Largest single item for the 1080p target.
- Acceptance: device output PSNR >= 40 dB vs host bicubic on seeds 0-4 frames; no visible seams at
  tile/device boundaries (still frame shown); upscale stage time quoted.

### T4. H3 VAE decode device compute
- Kind: code. Device: one A/B job at 5 s (-t 600), then one at 10 s.
- Depends on: none for code; rebase on #410 before the device job. Distinct from #410 (output path).
- Scope: matmul program_configs and L1 inputs for the decoder matmuls (26-52% of peak today), SDPA
  chunk sizes in the VAE attention, and wave packing so 32 not 28 devices work (finding 5).
- Gain: 0.1-0.2 s at 5 s, about double at 10 s.
- Acceptance: decoded frames PCC >= 0.999 / PSNR >= 40 dB vs unchanged decode of the same latents;
  VAE device time quoted from the log.

### T5. bf8 weight subset by linear family
- Kind: code + host numerics. Device: none for the screen; one A/B job for the chosen subset (-t 600).
- Depends on: T1 (which families dominate), #409 landed (measure on the VSA path). Rebase on PR #59880 / #58677.
- Scope: host-only bfp8 round-trip of each linear family (qkv, out, ff1, ff2, adaln, audio) on the
  Turbo v1.0 fused weights, rank by output error on recorded activations; pick only families that stay
  near bf16; leave attention-critical ones in bf16.
- Gain: 3-6% denoise at 5 s, up to 10% at 10-15 s, if the subset holds quality.
- Acceptance: PSNR off vs on >= 30 dB on seed 0, then seeds 0-4 visuals with no new artifacts
  (the full-bf8 path at 20-24.5 dB is the failure case to beat).

### T6. VSA block size and sparsity tuning for TT tiles
- Kind: code + measure. Device: one A/B per setting (-t = #409's measured A/B +50%).
- Depends on: #409.
- Scope: block sizes that map to 32x32 tiles and the 8-way SP split, top-k sparsity sweep around
  #409's default, one setting per job.
- Gain: 0.1-0.3 s/step at 10 s beyond #409.
- Acceptance: per-step time quoted; PSNR vs #409 default >= 30 dB and seeds 0-4 visuals clean.

### T7. 6 s and 10 s sequence fit on 4x8 (memory, rungs, fused-op configs)
- Kind: research + code. Device: none for the budget; optionally one A/B job.
- Depends on: #408 (config and measured lengths).
- Scope (CPU): per-device memory budget for 6/10/15 s (activations, KV, CCL buffers); bucket ladder rung
  for 6 s; check that the 6 s and 10 s per-device M values hit AGMM/MMRS fused paths and sane ring SDPA
  chunk sizes. Optional single A/B: use_persistent_ccl_buffers (or trace_denoise) on 4x8 to remove the
  ~0.15 s first-step overhead.
- Gain: avoids OOM/fallback at 10 s; up to 0.15 s from the optional A/B.
- Acceptance: written budget table and config check; if the A/B runs, output bit-identical and first
  step time quoted.

### Upstream ports from #413 (tt-project/t413/UPSTREAM.md), added 2026-10-12 per coordinator

Build each from `ttp/t408-turbo-10s-6s-baseline` (builds are not device jobs); each new build gets its own
cold-JIT fill job first. Workload: Turbo v1.0, 768p fl2va 5 s, seed 0, 4 steps. One 5 s arm is ~220 s wall
(t330 jobs 642/643), so a pair is ~440 s: keep one warm run per arm and -t 600; split nothing further.

- U1. Port #58676 (fbd0af7e10f): tile-row AdaLN, one-hot gathers instead of ttnn.embedding, norm-weight fold.
  Manual port (16 files, 19 hunks; clashes with the precomputed-AdaLN path, which stays opt-in).
  Both arms in one build behind the env flag. Gain: upstream -4.4%/step, est. -0.25 s per 5 s clip.
  Accept: bit-identical to off arm, else PCC/PSNR then seeds 0-4. Depends on: none (coordinate file overlap with #411).
- U2. Cherry-pick #56023 (27cecf3f7c1): Blackhole NoC MID-register write skip. Full rebuild; check ltx-rt
  custom kernels that call raw NoC APIs. Two builds, both arms in one job, each its own process and
  TT_METAL_HOME. Gain: est. 1-2%/step (ring SDPA ~2.5%). Accept: bit-identical outputs. Depends on: none.
- U3. Cherry-pick #59325 (d5461453b44) + #58517 + #58343 + #55792: minimal_matmul writer deferral and host
  dispatch caching. Same two-build setup as U2. Gain: est. 0-3% of matmul time plus tens of ms of host
  dispatch per clip. Accept: bit-identical outputs; denoise s/step and host time per step quoted.
  Depends on: none (stack on U2's build if U2 passes, to save a rebuild).

## blx01 device order

1. #408 jobs (baseline 10 s / 6 s), already queued.
2. #409 VSA continuation A/B at 10 s (already queued).
3. U1 #58676 AdaLN port A/B (cold-JIT fill first).
4. U2 #56023 NoC A/B (cold-JIT fill per build first).
5. U3 #59325 + host-dispatch A/B (cold-JIT fill per build first).
6. T1 profile at 5 s, on the tree with the passing ports; then T1 at 10 s.
7. #410 A/B.
8. T2 text-encoder trace A/B.
9. T4 VAE compute A/B (after #410).
10. T3 device upscale A/B (after #410).
11. T7 optional CCL-buffer A/B.
12. T6 VSA tuning jobs, one per setting.
13. T5 bf8 subset A/B, last (needs T1 and #409).
Ports go first: they are bit-identical, cheap to gate, and the profile should see the ported tree.

## Plugins worth enabling

tt-model-bringup (tt-enable-tracing, datatype-sweep, optimize, graph-fusing), tt-debug-tools (tt-profiler).
