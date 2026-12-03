# Self-Reflection: gen_dit_minimal_matmul_addcmul_fused

## Summary
- **Final blind pass: 2178 of 2179 passed.** Golden 2129/2129, translated 37/38, regression 12/12.
  `verify_supported` counts: 2166 supported_pass, 0 supported_fail, 0 xpass_drift, 1 invalid_unexpected,
  12 no_axes. SUPPORTED equals TARGET (EXCLUSIONS empty), and all 5 refinements are ticked `[x]`. Two perf rounds ran.
- **The one failure is a harness false positive, not an op bug.** The op correctly refuses a per-batch gate.
  But the graded L1 profiler then raises `peak_total=0`, because a call refused on the host allocates nothing.
  The verifier reported this at Phase 0, and it survived all 7 later phases into blind.
- **The most important finding is a coverage blind spot.** Golden only tests non-bf16 dtypes, full gates and
  sharded residual/gate on small shapes. None of the shape-selected regime paths (R1a split lines, R1b-bank, R1e,
  R1g) sees them in golden; the shapes golden runs at those sizes are all bf16. Those paths are covered only by
  the op's own unit tests.
- **The problems are framework-level.** They are the eval harness, the golden axis model, one helper-doc
  omission, and planner/perf-coordinator process. The op itself looks sound.

## 1. Golden coverage → `eval/golden_tests/gen_dit_minimal_matmul_addcmul_fused/feature_spec.py`

No in-TARGET failure cluster exists, so these are gaps where the suite could not have seen a bug, not missed failures.

**1a. Axis-blind gap: shape-selected regime paths × non-bf16 / full gate**
- **What.** `split_cost` picks the regime (R1a fixed/split lines, R1b-bank, R1e B-tail row, R1g) from the shape's
  size, which no tagger captures.
  - Every `INPUTS` shape is at most 1024×512×256 or 32×4096×512.
  - The regime-specific residual/gate code needs much larger shapes. The op's own pins are R1e 32768×256×64,
    R1a split 512×4096×1024 and R1b-bank 256×3072×3072, all asserted on grids ≥ 8×8.
  - So in golden, the 1536 gate-dtype cells and the fp32/bfp cells never reach those paths. The only large
    shapes are bf16 `LOOSE_CASES` with a broadcast gate.
  - The riskiest of these is the R1e B-tail row, which carries the bias row and the gate row in different dtypes.
    op_requirements flagged it for exactly that: "Check the byte offsets when the gate and the bias differ in
    dtype, and for bfp formats".
- **Evidence.** `op_requirements.md:74-75` (R1 hazard note). `tests/.../test_gen_dit_minimal_matmul_addcmul_fused_regimes.py:23-104`
  (regime shapes) and `:134-145` (the mixed-dtype R1e cases exist only in the unit tests). The R1 changelog
  `changelog.md:2408` says "targeted slices only".
- **Recommendation.** Propose 2 `LOOSE_CASES`, each the smallest regime-pinned shape:
  - `_case((32768, 256), (256, 64), (1, 64), None, weight_dtype=_BFP8, gate_dtype=_FP32, bias="bias")`: R1e
    B-tail row with mixed bias/gate dtypes.
  - `_case((512, 4096), (4096, 1024), (512, 1024), None, gate_dtype=_FP32, weight_dtype=_FP32)`: R1a split
    lines with a full fp32 gate and fp32 residual (`UnpackToDestFp32`).

  Also consider an `INPUT_TAGGERS` axis such as `extent ∈ {sub_grid, grid_filling}`, from M_tiles·N_tiles
  against the core count, so that "large" becomes a tested facet.
- **Confidence:** med. The gap is structural; the regime each golden cell takes was not checked on a device.

**1b. Axis-covered gap: `addcmul_memory=sharded` × non-bf16 gate / residual**
- **What.** All 9 sharded cells in the blind run are bf16 / bf16 / bf16 with fp32 DEST. Refinement 1 added
  fp32-specific paths: reader-replicated gate rows into a `UnpackToDestFp32` CB, and `GM_RESIDUAL_TO_DEST`.
  Refinement 2 then claimed sharded support with "no kernel change". The cross product of the two is exercised
  nowhere, not in golden and not in `test_regime_sharded_addcmul` (bf16 only, `_run_regime` default
  `gate_dtype=bfloat16`).
- **Evidence.** Blind `test_results.json`: sharded axes tuples are `{(BF16,BF16,BF16,True,broadcast): 5, (…,full): 4}`.
  `changelog.md:2422` "No kernel or descriptor change was needed".
- **Recommendation.** Propose `FEATURE_CASES` entries (this is where the spec keeps sharded calls):
  - `_feature("gate_fp32_l1_width", gate_dtype=_FP32, addcmul_memory="sharded", gate_buffer="l1_width")`
  - `_feature("residual_fp32_l1_block", weight_dtype=_FP32, addcmul_memory="sharded", residual_buffer="l1_block")`
- **Confidence:** med.

**1c. Possible first-call nondeterminism with A in L1**
- **What.** A perf subagent saw the first call of a session differ from later calls by up to 0.0078, with A in
  L1. It recorded this as a "pre-existing op quirk". `test_repeated_calls_bit_identical` only checks a DRAM
  placement, and not the first call of a session.
- **Evidence.** `agent_logs/perf-part-optimizer_breadcrumbs.jsonl` ("g_a_l1_1024: the FIRST call of a session
  … differs from later calls by 0.0078 max").
- **Recommendation.** Consider a regression variant of `test_repeated_calls_bit_identical` with `act_buffer="l1"`,
  run first in its own session.
- **Confidence:** low. This is one observation, within tolerance.

## 2. SUPPORTED honesty → op file `SUPPORTED` / `EXCLUSIONS`

- **No over-claim (0 supported_fail) and no under-claim (0 xpass_drift).** SUPPORTED equals TARGET, and every
  phase's golden had 0 dishonesty categories (`golden_phase0` … `golden_perf_2`). The Phase 0 → R1 → R2 widening
  was done in sync with the evidence.

**2a. The `invalid_unexpected=1` is a harness false positive**
- **What.** `test_translated.py::test_fused_ternary_per_batch_gate_refused` expects a refusal inside
  `pytest.raises`. The op refuses as it should, at `gen_dit_minimal_matmul_addcmul_fused.py:249-250`, before any
  allocation.
  - `eval/metrics_plugin.py` then runs `l1_profiling.capture_for_item(..., emit=True)`, because the test itself
    passed.
  - `eval/l1_profiling.py:84-88` raises on `peak_total <= 0`, and `force_exception` turns the pass into a fail.
  - The verifier diagnosed this exactly at Phase 0, and it survived all 7 later phases. Per-phase golden dirs do
    not include translated tests, and the perf coordinator's own golden runs reported "2179 passed".
- **Evidence.** Blind failure message "L1 profiling returned peak_total=0; expected a positive allocation peak".
  `agent_logs/incremental-verifier_breadcrumbs.jsonl:2` ("passes with EVAL_CAPTURE_L1=0"). `verification_report.md:134-141,170-171`.
- **Recommendation.** No op change. Propose that `eval/l1_profiling.capture_for_item` treat `peak_total == 0` as
  "no graded dispatch" (record NULL, do not raise) when no program ran in the test, for example when the
  op_window/profiler saw zero dispatches. Also propose that `verify_supported` file a passing refusal on an
  INVALID cell under `invalid_skipped` / `invalid_refused`, not `invalid_unexpected`.
- **Confidence:** high.

## 3. Helper / reference docs

**3a. `copy_init` does not say that its state depends on the CB's unpack-to-DEST tag**
- **What.** The perf subagent's raw epilogue reused Z's `copy_init` for the residual R. That hangs when R's CB is
  `UnpackToDestFp32` (fp32 residual under fp32 DEST). The coordinator caught it only at graduation, through the
  precision baseline, and fixed it with `GM_RESIDUAL_TO_DEST`.
  - The doc of `copy_init` (`tt_metal/hw/inc/api/compute/tile_move_copy.h:~20-45`) never says this.
  - Its unpack init is specialised by `UnpackToDestEn` plus `cbid`, so an init for one CB is not valid for a CB
    with a different unpack-to-DEST mode or srcA format.
- **Evidence.** `changelog.md` Perf 1 "Graduation fix: the subagent's loop reused Z's srcA copy init for R, which
  hangs when the residual's CB is `UnpackToDestFp32`".
- **Recommendation.** Add one line to the `copy_init` doc: "The init is specific to `cbid`'s unpack-to-DEST mode
  (and srcA format). Re-issue it before `copy_tile` from a CB whose `UnpackToDestFp32` tag differs; reusing it
  hangs."
- **Confidence:** med.

**3b. The public `eltwise_chain` doc hides the per-tile re-init cost of mixed chains**
- **What.** A chain mixing `CopyTile`, `UnaryBcast<Row>` and `BinaryFpu<Add,Row>` re-programs every element's
  unpack and math MOP on every tile. The epilogue tile cost 392.6 cycles, of which ~95 were the actual SFPU math.
  - Refinement 4 misread the epilogue as SFPU-bound and parked a 2-slot chain on that premise.
  - The host knob `EPILOGUE_CYCLES_PER_TILE` was calibrated on this chain.
  - The rule is spelled out only in `kernel_lib/eltwise/core/chain.inl:2408-2425` ("false negatives only cost a
    per-tile init"). The public `api/chain.hpp:185-187` mentions per-tile re-emission only as a static_assert
    condition. `api/chain.hpp:505-507` clamps `block_size` to 1 for streaming CB readers, so that cost cannot be
    spread across a block.
- **Evidence.** `changelog.md` Perf 1: "The epilogue was **not SFPU-bound** (Refinement 4's note was a
  misdiagnosis) … the per-tile re-init of three heterogeneous chain elements plus two srcA format switches".
- **Recommendation.** Add a "Cost" note to `api/chain.hpp` §InitReconfigOwner: "A chain whose math-MOP elements
  differ (or whose srcA/srcB CBs differ) re-runs every element's init per tile (~100 cycles each). With streaming
  readers, `block_size` cannot amortize it. Price it before attributing epilogue time to the SFPU."
- **Confidence:** med.

#### Helper gaps (perf)
| helper | claimed | verdict | evidence | proposed fix |
|---|---|---|---|---|
| `compute_kernel_lib::eltwise_chain` (heterogeneous `CopyTile` / `UnaryBcast<Row>` / `BinaryFpu<Add,Row>`) | capability | **missing** | `eltwise/core/chain.inl:2495-2505`: math-MOP hoist requires every MOP element to be the same type and per-side CBs to be consistent, otherwise the init is replayed per block. `api/chain.hpp:505-507`: `block_size` is clamped to 1 for streaming readers. 45,400 → 39,700 ns (raw loop, library `addcmul_tile`). | Support "init per element run" grouping, or a copy-init reuse across CBs that differ only in srcA format. Document the cost meanwhile (3b). |
| `Addcmul` element / `addcmul_tile` | capability | **missing** | `api/compute/eltwise_unary/addcmul.h:40-60`: three DEST-index operands, no row-broadcast or LREG-resident operand, scalar applied per row. 34,000 → 26,200 ns. | Add a row-constant (face-row broadcast) gate variant with the scalar folded into it once (sketch below). |
| `compute_kernel_lib::matmul_block` / `_llk_math_matmul_` MOP | capability | **missing** (at the LLK MOP level, not the helper) | The row end is a separate `SETRWC`. The raw walk folds it into the last MVMUL's clear bits (`kernels/..._kwalk.hpp:129-137`). The helper column is "—": this walk was already raw (a seed bypass), so the row shows only raw-vs-raw (327,400 → 322,800 ns on FLUX). | An LLK MOP option to put `clr_row` on the last MVMUL of a reuse row. The record should say "helper not measured", not "—". |
| `compute_kernel_lib::matmul_block` (`LastBlockTarget::Interm`) | capability | **missing** | `matmul_block_helpers.hpp:285-287`: `PostComputeFn` is MATH-thread, per subblock and before pack, so it cannot unpack residual or gate. `PostKBlockFn` runs only after a whole K-block. `matmul_block_helpers.inl:490-494` pushes each row group in the last K-block with no callback. 327,200 → 314,400 ns (raw vs raw). | Add a last-K-block, per-row-group hook after that row group's push, with the helper re-arming matmul state afterwards (sketch below). |

- **Unrecorded bypasses: none.** Every raw-LLK site in the compute path carries a `RAW-LLK` justification that
  matches a row: `..._compute.cpp:168-181` (epilogue loop), `:301-315` (`EpilogueRowHook`,
  `llk_pack_reconfig_l1_acc`), `epi_sfpu.hpp:144,184`. The raw NoC code in reader and writer is seed heritage,
  not perf-phase work.
- **No ergonomics/too-hard rows, and no ~equal-ns rows.** All four rows are genuine capability gaps.

```cpp
// matmul_block: per-row-group hook inside the LAST K-block (confidence: low — one call site)
template <..., typename LastKBlockRowGroupFn = NoRowGroupHook>
void matmul_block(..., LastKBlockRowGroupFn on_final_row_group = {});  // called after row group m is packed+pushed;
                                                                        // helper re-inits matmul state afterwards
// call site
matmul_block<false, true, LastBlockTarget::Interm, OutputCBLayout::TileRowMajor>(
    act_buf, weight_buf, out_buf, partials_buf, shape, /*...*/,
    /*on_final_row_group=*/[&](uint32_t m) { addcmul_epilogue(m * sb_h, (m + 1) * sb_h); });

// addcmul with a row-constant gate held in LREGs, scalar pre-folded (confidence: low)
addcmul_row_bcast_init(/*gate_dst=*/EDG, scalar_bits);   // loads s·g into LREGs once per tile column
addcmul_tile_row_bcast(/*acc=*/EDR, /*mul=*/EDZ, /*out=*/EDR);
```

## 4. Agent prompts → `.claude/agents/*.md`

**4a. `perf-coordinator.md`: a calibrated cost constant was left stale after its subject was deleted**
- **What.** `EPILOGUE_CYCLES_PER_TILE = 180` was calibrated on the `eltwise_chain` epilogue. Perf 1 deleted that
  epilogue, made the epilogue about 1.7× cheaper, and wrote "re-calibrate before trusting the split ranking's
  epilogue term". Perf 2 did not re-calibrate it, so the split ranking still prices the old epilogue.
- **Evidence.** `changelog.md` Perf 1 "Open: `EPILOGUE_CYCLES_PER_TILE` (180) … re-calibrate".
  `gen_dit_minimal_matmul_addcmul_fused_program_descriptor.py:73` is still `= 180`.
- **Recommendation.** Add a graduation rule: "If a graduation replaces the code a host cost-model constant was
  calibrated on, re-calibrate it in the same round (one ablation) or record it as a blocking item for the next
  round."
- **Confidence:** high.

**4b. `incremental-planner.md`: an uncalibrated cost term was made binding**
- **What.** op_design made trailing-epilogue pricing mandatory ("always priced (`price_trailing_output = True`
  for every call)"). The term grows with `block_m`, while the line-stream re-delivery it trades against was
  under-priced. Tall shapes were pushed into 4-row M-blocks that re-deliver B up to 12×: Wan 480p ran 2597 µs
  with the term on and 1934 µs with it off. The implementer had to override the design.
- **Evidence.** `op_design.md:161`. `agent_logs/ttnn-implementer_breadcrumbs.jsonl:4` (friction/design).
- **Recommendation.** Add to the planner's perf-lamp rule (`incremental-planner.md:48`): "A new `split_cost`
  term is a perf lamp (knob with an ablation), not 'always', unless the term it trades against is calibrated."
- **Confidence:** med.

**4c. `perf-part-optimizer.md`: the domain sweep did not cover the compile-time variants of the replaced code**
- **What.** The epilogue subagent's sweep did not include the fp32 residual under fp32 DEST (`UnpackToDestFp32`)
  variant of the epilogue it replaced, so the hang in 3a reached graduation.
- **Evidence.** `changelog.md` Perf 1: "untested in the bench".
- **Recommendation.** Add to "Map the domain": "When your variant replaces a path, the sweep must include every
  compile-time branch that path had (DEST width, `UnpackToDestFp32` CBs, operand kinds); list them from its
  `if constexpr`/defines."
- **Confidence:** med.

**4d. `incremental-verifier.md`: the golden-run protocol does not fit the tool limits**
- **What.** A whole-directory golden run (~2200 cells) exceeds the 10-minute foreground cap. `-k` rejects axis
  ids containing `=`. The full `verifier_report.json` (1.5 MB) is rejected by the large-file hook.
- **Evidence.** `agent_logs/incremental-verifier_breadcrumbs.jsonl:1,3`.
- **Recommendation.** Prescribe chunked runs (`test_op` by id substring, loose+feature, regression+translated),
  merged before `verify_supported`, and a compact `--summary-output` for the committed artifact.
- **Confidence:** med.

**4e. No owner for verifier-reported harness defects (process)**
- **What.** Finding 2a was diagnosed and reported at Phase 0. Nothing in the queue or prompts routes
  `surface: helper/eval` friction to an owner, so it reached blind unchanged.
- **Recommendation.** Have the verifier or runner promote eval-harness friction into a run-level "framework
  issues" list on the dashboard, or block on it, rather than leaving it in breadcrumbs only.
- **Confidence:** low.
