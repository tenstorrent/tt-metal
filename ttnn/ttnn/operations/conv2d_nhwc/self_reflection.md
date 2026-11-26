# Self-Reflection: conv2d_nhwc

## Summary
- **Blind pass: 63/63 green.** 47/47 golden (all `LOOSE_CASES`, `INPUTS = []`) + 16/16 regression. No failures, hangs or NaN/Inf. `verifier_report.json`: `supported_pass` 47, `supported_fail` 0, `xpass_drift` 0. `SUPPORTED == TARGET`, with one exclusion (`float32 × fp32_dest_acc_en=False`).
- The trajectory was clean. No phase had a `supported_fail`. Golden pass counts went 27 → 28 → 38 → 38 → 63 → 63 → 63 → 63, and every refinement R1–R7 is `[x]`. No trailing perf phase ran: no `## Perf` entry, no `perf_experiments/`, no perf-coordinator log.
- **Perf is the open debt, not correctness.** Blind `device_kernel_ns` meets 6/17 high-perf bars and 13/22 good-perf bars. The biggest misses: conv-009 at 3.2× its bar, conv-008 at 2.1×, and conv-021 / 026 / 036 (good perf) at 6.3× / 3.8× / 2.9×.
- **Most important finding: framework-level, in helper docs.** `matmul_block` is documented as "every cell supported, no caveats". In this run it (a) left packer L1-acc armed across the PreKBlockFn and after it returned, and (b) silently truncated the fp32 spill/reload to TF32 unless the caller tagged the CB. Each issue cost a high-cost debugging detour, and the helper is still unchanged.

## 1. Golden coverage (`eval/golden_tests/conv2d_nhwc/feature_spec.py`)

There are no failure clusters, so there is no evidence-backed coverage gap. One structural observation follows (advisory, low priority).

**1.1 Every non-default shape feature is exercised by exactly one golden cell, pinned to one placement/dtype.**
- **What:** `padding_mode` reflect / replicate / circular, `kernel_mode=patchify`, `stride_mode=asymmetric`, `groups_mode` grouped / depthwise and `dilation_mode=dilated` each have one cell (e.g. depthwise only as conv2d-041: BF4 TILE BLOCK_SHARDED). Meanwhile `SUPPORTED` claims the full cross with every memory_layout and dtype. A placement-specific bug in one of these features would be invisible to golden.
- **Evidence:** observed-axes counts over blind cells: `padding_mode {zeros:44, reflect:1, replicate:1, circular:1}`, `groups_mode {dense:45, grouped:1, depthwise:1}`, `dilation_mode {unit:46, dilated:1}`, `kernel_mode {patchify:1}`. `feature_spec.py` docstring: "correctness (8): one case per conv feature".
- **Recommendation:** consider 2–3 extra `LOOSE_CASES` that put a rare feature on a *different* gather path from its existing cell. One example is depthwise on INTERLEAVED ROW_MAJOR bf16: `((1,20,20,64), 64, (3,3), (1,1), (1,1,1,1), (1,1), 64)`. Another is a reflect-padded HEIGHT_SHARDED case. Do not widen `INPUTS`.
- **Confidence:** low (no failure observed; the op's own unit suite reportedly covers padding × paths: "76/76 unit", breadcrumb line 15).

## 2. SUPPORTED honesty (op file `SUPPORTED` / `EXCLUSIONS`)

`supported_fail` = 0 and `xpass_drift` = 0 in every phase. No fix, demote or promote is needed.

**2.1 `validate()` refuses facets of a SUPPORTED value that no axis models (minor).**
- **What:** `memory_layout=INTERLEAVED` is SUPPORTED, but an L1-interleaved activation raises `UnsupportedAxisValue`, and so do COL_MAJOR shard orientations. The refusal is honest (it raises rather than producing wrong output). Still, the registry over-states the INTERLEAVED and sharded values relative to what the op accepts.
- **Evidence:** `conv2d_nhwc.py:232-240`: `"INTERLEAVED activations are read from DRAM only"`, `"only ROW_MAJOR shard orientation is supported"`. Golden's `helpers._build_memory_config` always builds DRAM interleaved, so golden cannot see this.
- **Recommendation:** either add a comment by `SUPPORTED["memory_layout"]` noting that INTERLEAVED means DRAM, or ask the feature_spec owner whether a `buffer_type` facet belongs in TARGET. Golden's own docstring already pins "INTERLEAVED is DRAM", so documentation is probably enough.
- **Confidence:** med.

**2.2 The `float32 × fp32_dest_acc_en=False` exclusion is labelled "Permanent".**
- **What:** The exclusion is a TARGET cell that the op excludes forever (`conv2d_nhwc.py:137`: "Permanent: float32 activations with a 16-bit DEST accumulator are lossy"). The op prompt mandates it (verification_report "Rules" table). A permanent exclusion is conceptually INVALID, not a refinement candidate.
- **Recommendation:** consider moving it to `feature_spec.INVALID`, so `TARGET − SUPPORTED` reporting does not keep listing it as debt.
- **Confidence:** low.

## 3. Helper / reference docs

**3.1 `matmul_block`: packer L1-acc state leaks into the PreKBlockFn and past return. The header claims "no caveats".**
- **What:** With `packer_l1_acc=true`, the helper arms `llk_pack_reconfig_l1_acc(1)` at its spill and last-block packs but never disarms it before `pre_k_block()` or on exit. The tilize / untilize packs in the PreKBlockFn, and a downstream `reblock_and_untilize`, then *accumulate onto stale L1*: wrong output or Inf on every case. The kernel works around it with raw `pack_reconfig_l1_acc(0)` at three sites.
- **Evidence:** `matmul_block_helpers.hpp:19` `"Support matrix (every cell supported, no caveats)"`. In `.inl:413,466` the only toggles are `block == 0 ? 0 : 1`, and there is no disarm after the K-loop (`.inl:500-557`). The MATMUL-STATE-RESTORE CONTRACT (`.hpp:183-195`) covers unpack/math state only. The workaround is at `conv2d_nhwc_compute.cpp:84-89,194,225`. Implementer breadcrumb (line 6, cost med) and changelog R3 "Issues encountered" ("helper's packer L1-acc state leak … helper itself is unchanged"). The feature was parked from Phase 0 to R3 because of this.
- **Recommendation:** propose that the helper disarm L1-acc before calling `pre_k_block()` and before returning, re-arming at its own packs. Until that lands, add one line to the restore contract: "packer L1-acc is left ARMED when `packer_l1_acc=true`; a PreKBlockFn or post-call pack must issue `pack_reconfig_l1_acc(0)`". Remove "no caveats".
- **Confidence:** high.

**3.2 `matmul_block` `interm_buf` doc is silent on the fp32 reload truncation (absence).**
- **What:** Under fp32 DEST, the software spill/reload of a Float32 interm CB goes through `copy_tile` via SrcA and truncates the running K-sum to TF32 every K-block, unless the caller tags interm `UnpackToDestFp32`. The verifier found a 20× rel-RMS regression on conv-023 (0.0218 → 0.0011 after the fix). Finding it took a CPU simulation and a comparison against stock matmul.
- **Evidence:** `matmul_block_helpers.hpp:307` (interm_buf param) has no mention of it, and `grep UnpackToDest matmul_block_helpers.hpp` finds nothing. Verifier breadcrumb line 1 (cost high). Commit `ccf22c48f56`. The rule does exist in `numerical_stability_analysis_reference.md:132`, but none of the planner, implementer or ledger reached it.
- **Recommendation:** add to the `interm_buf` doc: "fp32 DEST + software reload: tag interm `UnpackToDestFp32` (legal: interm has only `copy_tile` readers), else K-accum truncates to TF32 per K-block. `packer_l1_acc` avoids the reload." Better still, `static_assert` or auto-require it.
- **Confidence:** high.

**3.3 `l1-footprint-discipline.md` page-format audit checks the stored width, not the read path (absence).**
- **What:** The partials CB passed the "Page format follows DEST width" audit (Float32 under fp32 DEST), but the width was lost at unpack. The planner, the implementer and the ledger all marked it correct.
- **Evidence:** `.claude/references/l1-footprint-discipline.md:202`. Verifier breadcrumb line 2: "A Float32 partials CB passes it, yet the reload path silently truncated to TF32."
- **Recommendation:** extend the bullet: "For a Float32 CB that is reloaded into DEST, also check the read path. It needs `UnpackToDestFp32` when only `copy_tile` reads it."
- **Confidence:** high.

**3.4 `numerical_stability_analysis_reference.md` says packer L1-acc "does not work with fp32_dest_acc_en=true", but this run used exactly that, losslessly.**
- **What:** R3 turned on L1-acc with fp32 DEST and fp32 partials (once the 3.1 leak was disarmed). conv-001 measured rel-RMS 0.00107, and the precision baseline was unchanged. The blanket "do not use it" advice pushes agents toward the slower reload path, which cost 3–19% on many-K-block cases after the 3.2 fix.
- **Evidence:** `.claude/references/numerical_stability_analysis_reference.md:124-126`. Changelog R3: "L1 accumulation in fp32 is lossless" (conv-001 2213 → 2083 µs from L1-acc alone).
- **Recommendation:** scope the claim, e.g. "Known issue #28800 on <arch/condition>; measured lossless on Blackhole with Float32 interm via `matmul_block`." The advice should also name the state-leak hazard from 3.1 rather than discouraging L1-acc wholesale.
- **Confidence:** med. The issue may be arch- or format-specific (this run was Blackhole only).

**3.5 `read_coalescing` catalog says coalescing is "invalid across interleaved pages" and omits the bank-strided contiguity.**
- **What:** The design read one 128 B RM stick per NoC read (about 56 GB/s), which was the dominant bound. Pages p, p+B, … of a DRAM-interleaved tensor are contiguous in bank p mod B, and bank-run reads were legal: conv-003 went from 3.26 ms to 1.26 ms.
- **Evidence:** `ttnn/ttnn/operations/examples/master.md:150` "invalid across interleaved pages". Implementer breadcrumb line 7 (cost high). Commit `304ff7c4e78`.
- **Recommendation:** append: "…across *consecutive* interleaved pages. Pages p and p+NUM_BANKS are adjacent in one bank, so bank-run reads into staging are legal for narrow-stick gathers."
- **Confidence:** high.

**3.6 Unresolved sporadic corruption (singleton, high severity, not reproduced).**
- **What:** Phase 0 saw one Inf followed by an MMIO timeout on conv-003, and one corruption on `multi_tile_3x3`. Neither recurred in more than 560 stress or golden runs on chip 1, or in any later phase or the blind pass. The static analyzer's hypothesis (BH fast-tilize uninit vs fp32-DEST ALU race) was never confirmed. Given 3.1, a stray armed L1-acc during an L1-acc experiment is another candidate the record does not rule out.
- **Evidence:** implementer breadcrumbs lines 2–5. Commit `fff05f5d500`: "inconclusive after 25 repro attempts".
- **Recommendation:** no doc change. Keep `stress_conv2d_nhwc_debug.py` in a soak job.
- **Confidence:** low.

#### Helper gaps (perf)
No perf phase ran, so there is no `### Helper bypasses` table to audit. Outside the perf phase, the compute kernel has three unrecorded raw `pack_reconfig_l1_acc(0)` calls around `matmul_block` (`conv2d_nhwc_compute.cpp:88,195,226`). They are the 3.1 workaround, listed here for cross-run tracking.

| helper | claimed | verdict | evidence | proposed fix |
|---|---|---|---|---|
| `matmul_block` (packer_l1_acc) | (none: no perf phase, unrecorded) | missing | `.inl:413,466` arm only, no disarm after K-loop or before `pre_k_block` | helper disarms L1-acc before PreKBlockFn and on exit (see 3.1) |
| `matmul_block` (interm reload, fp32 DEST) | (none) | undocumented | `.hpp:307` silent; `numerical_stability…md:132` has the rule | `interm_buf` doc line / static_assert (see 3.2) |

## 4. Agent prompts (`.claude/agents/*.md`)

**4.1 The planner's extent-selection shrink order mispriced `block_n` and shipped a 5×-off design.**
- **What:** `op_design.md` shrank `block_k`, then `block_n` down to 1, then `block_m`, on the premise that "`block_n` sets only L1-local re-gather". In this scheme A is re-gathered and re-tilized per n-block, so `block_n=1` multiplied that work by `N_band_tiles` and forced 1-wide subblocks. The implementer had to replace the order with a cost-model search, and the verifier accepted that as a measured deviation.
- **Evidence:** `op_design.md:206,211`. Commit `304ff7c4e78` ("strict k->n->m shrink order, which collapsed block_n to 1"). Implementer breadcrumb line 8 (cost high). Verification report, "Implemented deviation (accepted) … 5× off the roofline".
- **Recommendation:** add one line to `incremental-planner.md` near the interleaved block-size default (line ~167), or to `blocking-model.md`: "When an operand is re-derived per block of another axis (im2col A per n-block), that axis's block size is a traffic term. Do not shrink it before the axis that only sets L1. Prefer a cost-ranked search over feasible extents to a fixed shrink order."
- **Confidence:** med.

**4.2 The verifier said to raise the helper bug upstream, but nothing tracked it.**
- **What:** The verifier recommended "Raise the helper bug upstream" for 3.1. R3 worked around it in the kernel and recorded "helper itself is unchanged". The pipeline has no consumer for helper-bug findings except breadcrumbs.
- **Evidence:** `verification_report.md` Recommendations ("`PACKER_L1_ACC`: the helper header claims every … cell works"). Changelog R3 "Issues encountered".
- **Recommendation:** consider having `incremental-verifier.md` and `ttnn-implementer.md` emit helper-contract violations as a structured `friction` breadcrumb with `surface: helper` **and** `severity: contract-violation`, so they surface on the dashboard separately from ergonomics notes. They already emit `friction`; the missing piece is triage.
- **Confidence:** low.

**4.3 (Context, no prompt change proposed) The perf queue stopped with 11/17 high-perf bars unmet.**
- R7's changelog names the next levers (shard-aligned m-blocks, rolling window, L1-sharded output) but marks each "a scheme change, not done". The worst good-perf misses (conv-021 at 6.3×, 026 at 3.8×, 036 at 2.9×) were never targeted, because only `PERF FOCUS` cases enter the queue, by spec design (`feature_spec.py` docstring). No trailing perf phase ran to take them. This is noted for whoever sets the perf-phase trigger, not as a prompt defect.
