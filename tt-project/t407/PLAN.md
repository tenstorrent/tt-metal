# t407 — FastH3 next steps after #400, and #194 PR status

Written 2026-10-12 (PDT). Read-only plan task: no device jobs, no code changes.

## 0. #400 verdict: precomputed AdaLN

**Not shown to be quality-neutral. Keep it opt-in; do not turn it on by default on the FastH3 branch.**

- What #400 ran: the HyperFlow 8-step working point (`MINIMAX_H3_TURBO_POINT=hyperflow`, NFE 8),
  not the Turbo v1.0 4-step baseline. Settings: fl2va, keyframe kf_t2va_f0.png, seeds 0-4,
  blx01 jobs 818-826, 900 MHz clamp.
- Speed: off 1.4575 s/step, on 1.3856 s/step (n=10). That is -4.9%, relative only. Per seed:
  -3.3 / -4.1 / -4.3 / -9.0 / -3.7%. Seed 3's -9.0% includes one slow off-arm replay.
- Quality off vs on:
  - PSNR 25.3-29.7 dB, RGB PCC 0.908-0.968, SSIM 0.83-0.94.
  - Seed 0 last-frame PCC is 0.731.
  - Seed 1's "on" clip adds a second blurred fox crossing the background at 2.5 s and 4.5 s (still
    t400/s1_bg_crop_2.5s_4.5s.jpg on ttp/t400-adaln-seeds).
- Caveat: the gap does not prove that "on" is the worse arm.
  - "On" projects in fp32 on the host and stores the result as bf16.
  - "Off" (resident_adaln) projects on the device in bf16.
  - Ghost foxes also appear without AdaLN precompute (v1.2 t2va, #330).
  - What would settle it: a host check of each arm's error against an fp32 reference (task 5).
- Value if it passes: about 0.07 s/step, roughly 0.3 s at 4 steps. It also frees 26 GB of device
  DRAM, which may matter at 10 s.
- Cost: a 38 GB disk cache per schedule/adapter. The blx01 copy was deleted.
- Upstream: PR #58676 (AdaLN through the fused norm's tile-row map, opt-in schedule cache) merged to
  main on 2026-10-09. `adaln_tilerow.py` is on main; our Turbo branch does not have it.

## 1. FastH3 e2e stage timings vs the brief's targets

Targets: 10 s 1080p video in 7 s; 6 s video in 5 s. All numbers below were taken at blx01's
900 MHz AICLK clamp and are relative only (user #230).

**Measured (Turbo 4-step, 768p 1344x768, fl2va, 124 frames = 5.17 s of video).** blx01 job 643
(#330), v1.2 adapter, repo perf table:

| Stage | s |
|---|---|
| Text Encoding | 0.7465 |
| VAE Encode | 0.2385 |
| Denoising (total) | 5.8350 |
| Denoising (per step) | 1.4587 |
| VAE Decoding | 1.0133 |
| Audio Decoding | 0.0796 |
| Total Pipeline | 7.9562 |

- Denoise is 73% of the total, VAE decode 13%, text 9%.
- VAE decode breakdown: device 0.50 s; readback/join 0.40 s; host residual 0.41 s.
  Readback is 0.30 GB of fp32. Some H3 VAE conv3d layers fall back to the blocking path.
- With the v1.0 adapter (now the default, #397), t2va seed 0 at the clamp: denoise 5.18 s,
  pipeline 6.72 s.

**Not measured yet:**

- Turbo at 10 s. The test has 5/10/15 s durations.
- Turbo at 6 s. There is no 6 s parameter.
- Any 1080p output. The Turbo adapters are 768p, so 1080p needs an upscale. The slow-H3 run
  (t209) used a host bicubic upscale that took 6.9 s for 10 s of video.

**Estimates (not measurements):**

- 10 s 768p Turbo, dense attention: about 3 s/step × 4 steps ≈ 12 s of denoise alone.
- 10 s with VSA 0.9: t209 measured 1.94 s per forward at 10 s on the slow-H3 VSA lineage, so
  about 7.8 s of denoise.

**Gap to the targets:**

- 6 s in 5 s: the 5.17 s clip already takes 7.96 s (6.72 s with v1.0) at the clamp.
- 10 s 1080p in 7 s: we need roughly 2.5-3x. That needs sparse attention plus a device upscale
  plus the VAE output-path fixes, before any lower-precision work.

## 2. Ranked next tasks (at most 5)

Rules for every device task:

- Box: blx01, through its own broker. blx03 and g15blx02 are paused.
- One project job at a time on the box. One config, or one A/B pair with both arms in the same job.
- Job timeout: measured time +50%, at most 600 s, with a 400 s warm deadline.
- Job scripts use `timeout --foreground -k 10` and a per-step watchdog of 90 s or less.
- Cold JIT fill runs as its own job, before the timed job.
- Quality gates, in order: PCC/PSNR, then VBench, then visuals on 5 seeds when in doubt.
- Timings come from the repo's perf table, quoted verbatim, and are relative only at the clamp.

1. **Measure the Turbo v1.0 baseline at 10 s and 6 s** (fl2va, seed 0, 768p).
   - Add a 6 s entry to DURATIONS_S.
   - One job per duration, after a separate JIT-fill job.
   - Quality: measurement only, so neutral.
   - Gain: none. This is the gate that shows how far we are from both targets.
2. **Port VSA sparse attention into the Turbo lineage** behind a flag.
   - Source: fasth3-opt's `vsa_sdpa`, `vsa_ring_sdpa` and `MiniMaxH3VSAConfig`. The Turbo
     (t288/t400) lineage has no VSA.
   - A/B dense vs VSA 0.9 at 10 s, seed 0, then seeds 0-4.
   - Quality: not neutral by construction. The adapter was distilled with dense attention, so this
     needs the full quality gate.
   - Gain: estimated -35 to -50% of denoise per step at 10 s. At 15 s it measured 2.0x (3.03 vs
     6.01 s/step). This is the biggest lever.
   - Depends on 1.
3. **Shorten the H3 VAE decode output path.**
   - First pull main's H3 decode work into the Turbo branch: `test_rgb_to_yuv_wide`, device stitch,
     unpatchify gather, convtranspose polyphase.
   - Then read back on the device as uint8/YUV and overlap the readback.
   - Then fill the conv3d blocking-table fallbacks.
   - Quality: bit-identical or quality-neutral (check PSNR against the current decode).
   - Gain: estimated -0.4 to -0.6 s at 5 s, about double that at 10 s.
4. **Upscale 768p to 1080p on the device**, replacing the host bicubic upscale.
   - Quality: neutral against host bicubic (PSNR at or above 40 dB, plus a visual check).
   - Gain: about -6 s at 10 s 1080p. Needed for the 1080p target.
   - Can use the 10 s latents from task 1.
5. **Settle AdaLN numerics on the host, then A/B on Turbo.**
   - Host only: compare the fp32 reference, the bf16-stored table, and an emulated device-bf16
     projection, per layer and step.
   - Also evaluate adopting upstream #58676 (tile-row AdaLN) instead of the 38 GB table cache.
   - Then run a Turbo v1.0 4-step off/on A/B, both arms in one job, seeds 0-4.
   - Quality: unknown; that is what this task settles.
   - Gain: about -0.3 s, plus 26 GB of DRAM.

Not ranked:

- **FAST_H3_FP8** (PR #59880, bf8 block matmuls): -4.5 to -6% denoise at 5 s and -10% at 15 s,
  but clip PSNR is 20-24.5 dB against the default. Not quality-neutral. Revisit after VSA, since VSA
  shrinks attention's share and raises the linears' share.
- **Ref2VA / 4-step adapter:**
  - Status: researched, not integrated.
  - Available: lightx2v `minimax_h3_ref2v_turbo_4step_v0.1` (rank 128, 544p, shifts 12/3) and a
    newer `ref2v_turbo_8step_v1.0_768p`. Main has `packing_ref2va.py` and a ref2va pipeline test.
  - Risks: Ref2VA sequences are 1.2-3.0x longer, so VSA (task 2) comes first. A low-alpha adapter
    may lose its delta in the bf16 merge, as v1.2 did (#396). The taps=3 reference encoder had an
    L1 overflow.
  - The brief says to integrate it once FastH3 is fast enough, so it waits for tasks 1-4.

## 3. #194 draft PR status

PR tenstorrent/tt-metal#60209 (branch ttp/ltx23-main-pr, head 2981ef5d2a9):

- State: open draft, mergeable, review required. No reviews or comments.
- Checks: 18 passed, 110 skipped. Last updated 2026-10-10 06:01 PDT.
- pr-watch: "ok (5 PRs, 0 changed)".
- Main has 5 commits the PR branch lacks (the PR has 8 of its own), but none of the PR's files changed on main, so it
  needs no rebase now.
- Evidence (#343, blx01 at the clamp): main 8.41 s vs PR 8.16 s e2e (LTX 2.3 8+3); PCC 0.9983-0.9988,
  PSNR 38.0-39.6 dB.
- What remains: only the user's explicit yes to take it out of draft. We never mark it ready.
