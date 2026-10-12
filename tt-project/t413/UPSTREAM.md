# t413: tt-metal main commits worth pulling into FastH3 Turbo

Scan date: 2026-10-11 PDT. Read-only scan; nothing built or run on a device.

- Turbo lineage: `ttp/t288-adaln-ab` (9acec520340), latest child `ttp/t408-turbo-10s-6s-baseline` (bff7d82040c).
- Merge base with main: `c2a4d40104d` (2026-09-29). origin/main head: `3ba039aee20` (2026-10-11). 616 main commits since the base.
- Conflict counts: hunks from `git merge-tree <c>^ <turbo> <c>` (git 2.34 has no `--write-tree`), i.e. the commit picked alone onto Turbo.
- Expected gains are upstream's own numbers unless marked "est." No H3 per-op step breakdown exists in our notes, so the per-step estimates are rough.
- Turbo baseline (t407, 768p fl2va 5 s, 900 MHz clamp): denoise 1.46 s/step, VAE decode 1.01 s, total 7.96 s.

## Already on Turbo (skip)

| PR / commit | Note |
| --- | --- |
| #56922 (8e1dc77c837 = ad2792e70b0) vocoder/audio decoder rewrite | on Turbo |
| #58674 4a6c6e8b012, #59060 c792f807557, #56839 | on Turbo |
| #59492 2da2dd39d46 | patch-equivalent commit on Turbo |
| H3 VAE device stitch, unpatchify, polyphase decode | H3 VAE and audio decoder files match main. The t407 plan's "pull main's H3 decode work" step is already done. Remaining diffs: yuv_d2h.py (row #12 below) and conv3d (main's 5ceaa76cffb refactor vs Turbo's conv3d_weight_share) |

## Main table

Output effect: **bit-identical** (no numeric change), **quality-neutral** (tiny numeric change, gate with PCC/PSNR only), **needs gates** (PCC/PSNR, then VBench, then visuals on 5 seeds).

| # | Commit / PR | What it changes | Why it matters for FastH3 | Expected gain | Cherry-pick risk | Output effect |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | **fbd0af7e10f #58676** (TOP 1) | minimax-h3 AdaLN goes through the fused norm's tile-row map, uses one-hot matmul gathers instead of `ttnn.embedding`, and folds the norm weight (`MINIMAX_H3_FOLD_NORM_WEIGHT`) | Same DiT as FastH3. Removes the AdaLN gather and modulation ops from every block on every step | -4.4%/step upstream (15 s, 50 steps: 4.181 → 3.998 s/step). Est. -0.06 s/step, about -0.25 s per 4-step 5 s clip | High: 16 files, 19 hunks. Clashes with Turbo's precomputed-AdaLN path (transformer_block, transformer, pipeline, normalization) and Turbo's rmsnorm edits. Needs a manual port; keep precomputed AdaLN opt-in as before | Bit-identical to main upstream (all frames and audio). Our port: check bit-identical to the off arm, else PSNR gate |
| 2 | **27cecf3f7c1 #56023** (TOP 2) | Blackhole skips the NOC_TARG/RET_ADDR_MID register writes on non-PCIe NoC reads/writes | Every kernel's NoC traffic, ring SDPA most. #59099 c4006cc11a3 rebaselined the minimax3 ring SDPA perf test after it: 32.43% → 33.26% util | ~5.5% faster on-chip NoC transactions; ~2.5% on ring SDPA. Est. 1-2%/step | Medium: 40 files, 1 hunk. Touches the dataflow API; ltx-rt custom kernels that use the raw NoC calls need a check. Full rebuild | Bit-identical (address setup only) |
| 3 | **d5461453b44 #59325** (TOP 3, with #4-#6) | minimal_matmul: defers the output writer (outputs unchanged), fused SwiGLU on the pack thread, cheaper sigmoid for bfp8 out only | Writer deferral applies to every minimal_matmul (QKV, out-proj, FF, AGMM's matmul side). SwiGLU/sigmoid paths are likely unused by H3 (not checked) | Not quantified upstream for H3. Est. small, 0-3% of matmul time | Low: 0 hunks. Kernel rebuild | Bit-identical for the writer change; bfp8 sigmoid would change numbers only if H3 hits it |
| 4 | 7eeaab0006a #58517 | CCL program-cache-hit host dispatch 10-15% faster (~6 µs/op) | 4x8 denoise is not traced (#399), so host dispatch of every AGMM/MMRS/RS op is on the critical path when the host falls behind | Est. tens of ms per clip at most | Low: 0 hunks | Bit-identical |
| 5 | bd591f0ff37 #58343 | Caches circular-buffer dispatch configs | Host dispatch, untraced denoise | Small | Low: 0 hunks | Bit-identical |
| 6 | 952b882151e #55792 | Mesh device properties computed once | Host dispatch | Small | Low: 1 hunk | Bit-identical |
| 7 | ebb1673c5ed #55431 | LLK: unpacker waits on its own Src bank only | All compute kernels | Not quantified for H3; est. small | Low: 0 hunks. LLK submodule-level change, full rebuild | Bit-identical |
| 8 | Ring joint SDPA series: 6427f420091 #57979 → 701f5c04142 #57998 → 30cbb5c8014 #58032 → a819297d50b #58223 → 765cca59a0a #59195 | #58223 adds opt-in `SDPAProgramConfig.matmul_math_fidelity` (e.g. LoFi for QK/PV) and segmented accumulation. #59195 splits head-op rows and the sliding K range | H3 runs `ring_joint_scaled_dot_product_attention` (HiFi2, fp32 acc off). Fidelity knob is the bigger lever; open PR #58677 uses it per phase for H3 | Gemma -18 to -24% SDPA with LoFi. #59195 helps short slabs; H3 has ~4768 rows/device, so small | High: 0, 14, 1, 21, 20 hunks; must go in order | Default path bit-identical; the fidelity knob **needs gates** |
| 9 | bde0257bf3c #59600 | Defers duplicate kernel builds | Cold JIT only (first job per box), not warm e2e | Cold-start time only | Low: 1 hunk | Bit-identical |
| 10 | f2d34495788 #59688 | Prefetcher polls only when it can issue a read | Dispatch; measured on Quasar only | Tiny | Low: 1 hunk | Bit-identical |

### Correctness fixes (no speed gain; pull when touching the area)

| # | Commit / PR | What it fixes | Relevance to FastH3 | Risk | Output effect |
| --- | --- | --- | --- | --- | --- |
| 11 | 8ff9ba539e4 #58654 | conv3d split-matmul reconfig order | Turbo has the bug (it came with #56922). Shows only in LLK-assert builds; release builds unchanged | 0 hunks | Bit-identical in release |
| 12 | d6b961cb2df #59506 | yuv_d2h `record_event` on quad meshes | Turbo has its own multi-host fix (e24a2b93d79). Only needed for quad runs | 1 hunk | Bit-identical |
| 13 | ad58fe69496 #59348 | AGMM Ring entry barrier | Turbo's AGMM with persistent buffers passes `barrier_semaphore=None`, so no effect today; pull if that changes | 0 hunks | Bit-identical |
| 14 | 10c536f5c05 #58681, bd4b7057ee3 #59279 | all_gather semaphore and hang fixes | Possible source of rare hangs on 4x8 | 0 hunks | Bit-identical |
| 15 | 58597279e75 #59386 | Trace replay of dataflow buffers | Matters if denoise tracing on 4x8 is retried (#399) | 0 hunks | Bit-identical |
| 16 | 21a25c89347 #59511 | minimal_matmul ternary accessors | #58676 needed it for the H3 VAE's fused addcmul on main's binding change. Pull together with #1 if the port pulls that change | 0 hunks | Bit-identical |
| 17 | 99285ecac87 #59349 | SDPA reader `valid_Skt` with chunked paged prefill | Likely not on H3's path | — | Bit-identical |

## Skipped

- 220fbcd2b87 #57785 fabric express routing: 159 files, 15 hunks. Too risky for an unmeasured gain.
- 5ceaa76cffb conv mcast helpers: refactor only, conflicts with Turbo's conv3d_weight_share.
- f140930eb08 Welford norm: 107 files, not H3's fused rmsnorm.
- 8101f7764de MAP_SHARED weights: weight load time only.
- 0f94502b59e 2D pre-all-gather RMSNorm hang, 1c1ca93cb02 matmul fp32 partial reuse, 0efb8a61be8 fp32 dest-acc handshake: ops or paths H3 does not use.
- Sliding-halo SDPA commits: sliding-window attention; H3 uses global ring attention.
- Model-specific work (MoE, GDN, Qwen, Llama, Gemma, Blaze).

## Open PRs to watch (not on main)

#58512 (H3 fixed-offset ring SDPA softmax, one-hot AdaLN, 15 s blocking tables), #58677 (H3 bf8 weights, per-phase SDPA fidelity; needs gates), #59723 (AdaLN schedule cache), #58629 (preallocated H3 host VAE stitching), #55875 (AGMM exact table, SDPA nearest-key chunk lookup), #57941, #59443, #55876-#55878. Ours: #57745 Turbo, #59676 HyperFlow, #59880 FP8 (not quality-neutral).

## Top 3 follow-ups (one blx01 A/B job each)

Common rules: blx01 broker only; both arms in one job; job timeout = measured +50%, at most 600 s; 400 s warm deadline; `timeout --foreground -k 10` and a ≤90 s watchdog per step; a separate cold-JIT fill job first; results reported as relative only at the box's current clock; run `device-lint.sh` on the job script first. Build each branch from `ttp/t408-turbo-10s-6s-baseline` before the device job (builds are not device jobs). Workload: Turbo v1.0, 768p fl2va 5 s, seed 0, 4 steps.

1. **Port #58676 (tile-row AdaLN, one-hot gathers, norm fold).** Off arm: current Turbo. On arm: ported path behind its env flag, so both arms run in one process build. Measure denoise s/step. Gate: bit-identical to off; else PCC/PSNR, then 5 seeds.
2. **Cherry-pick #56023 (BH NoC MID-write skip).** Needs two builds; both arms in one job, each in its own process with its own `TT_METAL_HOME`. Measure denoise s/step and VAE decode. Gate: outputs bit-identical.
3. **Cherry-pick #59325 + #58517 + #58343 + #55792 (matmul writer deferral, host dispatch).** Same two-build setup as #2. Measure denoise s/step and host time per step. Gate: bit-identical.
