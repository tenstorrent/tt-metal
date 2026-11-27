# Self-Reflection: g1_minimal_matmul_split

## Summary

- **Blind (post-perf op): 0 failures.** Golden: 664 passed, 250 xfail (all permanent EXCLUSIONs), 72 skipped (INVALID). Translated: 56/56. Regression: 10/10. `verify_supported`: 716 supported_pass, 0 supported_fail, 0 xpass_drift, 0 xfail_wrong_mode.
- The queue finished: all 5 refinements are `[x]`, and two perf rounds ran (single-block QKV 1037 → 945 µs). SUPPORTED equals TARGET minus the fp32 × 16-bit-DEST convention exclusion.
- **Most important finding: a helper "capability" bypass is really an undocumented-API problem.** The perf phase hand-rolled a non-blocking "writes sent since checkpoint" query in `tail_dyn.hpp`. That query already exists as `noc_nonposted_writes_checkpoint` / `noc_nonposted_writes_sent_since` in the internal NoC API.
- The findings are about the framework (helper docs, seed and planner process, the JIT cache), not op bugs. The op itself looks healthy.

## 1. Golden coverage (`eval/golden_tests/g1_minimal_matmul_split/feature_spec.py`)

There is no failure cluster, so no in-TARGET region failed. One finding comes from an absence:

**1.1 The fold split chosen by the perf phases is exercised by exactly one golden cell, and that cell is epilogue-none.**
- **What:** Refinement 5's folded R1a split (`fold_t`, 108 cores) is selected by host cost (a compute-bound shape plus ≥3 % gain), and no tagger captures that. In the blind run, `device_num_cores == 108` appears only on the LOOSE QKV-2304 cell (`activation=none, bias=False`). Refinement 5 measured the fold being chosen naturally with bias, swiglu and GELU (−6 / −8 / −5 %). Those paths are checked only by agent-authored, monkeypatch-forced regime tests.
- **Evidence:**
  - Blind `test_results.json`, output shape `1x2304x3072`: `{108.0: 1}`. No other shape uses 108 cores.
  - `changelog.md:1886`: "512 × 5120 × 3072 bfp8 B swiglu HiFi4: 148.4 vs 178.4 (−17 %)", a natural fold pick.
  - `test_..._regimes.py:478`: `test_fold_split` forces the fold via monkeypatch.
- **Recommendation:** This is an axis-blind gap (the regime is a magnitude facet, not an axis). Consider one mid-size `LOOSE_CASES` entry that lands on the fold with an epilogue, e.g. `_case((1, 512, 5120), (5120, 3072), 3, None, dtype=_BF16, weight_dtype=_BFP8, fidelity=_HIFI4, bias=True, activation="swiglu")`. Confirm first, host-side via `plan()`, that it picks a `fold*` placement. Do not add a new tagger axis: the regime is a cost-model output, not an input property.
- **Confidence:** med that this is a gap; low that this exact shape triggers the fold.

## 2. SUPPORTED honesty (op file `SUPPORTED` / `EXCLUSIONS`)

No finding. There are 0 `supported_fail` and 0 `xpass_drift`. All 250 xfails are the two EXCLUSIONs `{dtype|weight_dtype: float32, fp32_dest_acc_en: False}` (50 cells × 5 dtype pairs). `precision_convention.md:33` ("Natively rejected: fp32 + fp32_dest_acc_en=False") and the feature_spec TARGET comment both sanction this exclusion. The 14 `no_axes_found` cells are translated error-path and regression tests, and all of them pass.

## 3. Helper / reference docs

#### Helper gaps (perf)

| helper | claimed | verdict | evidence | proposed fix |
|---|---|---|---|---|
| dataflow write-completion queries (`noc_async_writes_flushed` family) | capability: "no non-blocking flushed-count query, no cmd-buffer-ready check" | **undocumented** | `noc_nonposted_writes_checkpoint()` / `noc_nonposted_writes_sent_since(noc, cp)` live at `tt_metal/hw/inc/internal/tt-1xx/blackhole/noc_nonblocking_api.h:377-386` (also on WH and Quasar) and are used by `cq_prefetch.cpp:1585`. `noc_cmd_buf_ready` is at `:200`. `tail_dyn.hpp:60,135,141,178` re-implements exactly that pair by hand (`w_mark = noc_nonposted_writes_num_issued[...]`; `(int32_t)(nonposted_sent() - w_mark) >= 0`). | Document the pair next to `noc_async_writes_flushed` (`dataflow_api.h:~1980`) as the non-blocking form, or re-export it from `api/dataflow`. Mention it in `.claude/references/data_transfer_analysis_reference.md:647`. The kernel could then drop its raw `NOC_STATUS_READ_REG`. |
| `compute_kernel_lib::matmul_block` (LLK `matmul_block` / row MOP) | capability: per-tile DEST-offset write (SETC16); row MOP fixes ct at init | **missing** (core claim). The tail sub-claim is **undocumented / not applicable to the helper.** | Helper `.inl:361` calls `ckernel::matmul_block(..., dst_index, ...)` once per subblock and k step, so the per-tile offset write sits under every flavour. The helper does have a runtime tail width, `MatmulBlockShape::last_in1_subblock_w_valid` (`.hpp:153-158`, `.inl:309-313`), so "1 × w tail needs MOP re-init" applies only to the LLK row MOP. **This is the 4th consecutive perf round** to bypass this helper for the same reason (seed `changelog.md:714`, `:1348`, `:883` "per-K-block A row stride", this run `:2221`). | Treat it as the top library request: a DEST-advance-by-address-modifier mode plus a per-delivery inner width and A row stride. In the bypass row, compare like with like: the helper ns cites 35.63 cyc (4×1 bfp8, `t2_raw_kwalk_hxw`) against raw 32.47 (1×4 bf16), but this round's own delta was raw 32.69 → 32.47. |

There are no `too-hard` rows, so no row with equal ns. I grepped the kernels for unrecorded raw calls (`TTI_`, `llk_`, `NOC_STATUS_READ_REG`, `lltt::`). Every hit is in `kwalk.hpp`, `swiglu_sfpu.hpp` or `tail_dyn.hpp`, and all three have rows (the first two in the seed's tables at `changelog.md:714` and `:883`). The record is complete.

API sketch for the `missing` row, derived from `kw::math_call` / `pass_begin` / `math_tail` (confidence: low, one caller):
```cpp
// one DEST-offset write per subblock pass; last MVMUL of each tile advances DEST by addr-mod;
// runtime valid width and per-delivery inner K with its own A row stride
compute_kernel_lib::matmul_block<..., DestAdvance::AddrMod>(in0, in1, partials, shape,
    {.inner_k = kd, .in0_row_stride = row_stride, .n_cols_valid = cols_valid});
```

**3.1 `add_bias_bcast_rows` does not say that `out_buf` must not alias `partials_buf`.**
- **What:** The design prescribed an in-place bias add (`out_buf == partials_buf`). The helper's TileRowMajor path reserves on `out_buf` before popping `partials_buf`, so on an exact-one-block CB that deadlocks. The implementer caught it and routed around it, and no failure shipped. The helper header is silent on the point.
- **Evidence:**
  - `bias_add_helpers.inl:72-73`: `partials_buf.wait_front(...); out_buf.reserve_back(...)` (pop at `:127`).
  - `op_design.md:390`: "is not used: … a reserve on a full CB on the exact-one-block ring (deadlock)".
- **Recommendation:** Add a line to the CB-flow block at `bias_add_helpers.hpp:94-97`: "out_buf must not alias partials_buf: TileRowMajor reserves the output row group before popping the partials (in-place deadlocks on a one-block CB)."
- **Confidence:** high.

**3.2 A stale JIT cache served *mixed* kernel binaries after `git checkout` and caused a hang.**
- **What:** In Perf 2, after reverting the kernels, the reader and compute came from different schedule versions (the shared header `kschedule.hpp`), and the device hung. `perf-measure` rule 1 frames a stale cache only as a measurement-accuracy issue.
- **Evidence:** `changelog.md:2209`: "the JIT cache served a MIX of stale binaries … the before-run hung on qkv_2304_gelu". `.claude/skills/perf-measure/SKILL.md:277`: "A stale JIT cache profiles the *old* binary".
- **Recommendation:** Extend rule 1: "After any checkout or revert of kernel sources (especially a header shared by several kernels), delete `built/tt-metal-cache*/kernels/<op>_*`. A partial cache hit can pair incompatible kernels and hang." Separately, consider asking the runtime owners whether the JIT cache key covers the content of included headers.
- **Confidence:** med (root cause: low).

## 4. Agent prompts

**4.1 The seed's changelog history is not separated from this run's, so `## Perf 1` / `## Perf 2` / `## Refinement 1-5` headings appear twice.**
- **What:** Lines 1-1599 of `changelog.md` are genify_matmul's history (Qwen3.8 and PDL focus shapes) under the same heading names this run used. Any consumer keyed on `## Perf <round>` or `## Refinement N` can pick the seed's entry. The seed section is still load-bearing, though: the only bypass rows for the surviving K-walk and SwiGLU raw paths live there.
- **Evidence:** `changelog.md:585` "## Perf 1 — … Qwen3.8 prefill gate_up" vs `:1917` "## Perf 1 — … single-block QKV". Seed commit `5404c4941d5`.
- **Recommendation:** In the seeding step (and the `incremental-planner.md` warm-start instructions), propose nesting the seed's history under one `## Seed history (<seed op>)` heading, with headings demoted one level, and carrying the still-live `Helper bypasses` rows forward into the new op's Phase 0 entry.
- **Confidence:** med.

**4.2 The planner prescribed a CB alias without checking the helper's reserve/pop order.**
- **What:** The planner wrote the in-place `add_bias_bcast_rows` design. The verifier copied it verbatim into Refinement 1, and the implementer then had to discard it (see 3.1).
- **Evidence:** `op_design.md:345` and `op_requirements.md` Refinement 1: "`add_bias_bcast_rows` with `out_buf == partials_buf`, real row-group credit on the exact-one-block ring". Introduced in `47af896ff58` (planner) and carried by `e6425fa540b` (verifier).
- **Recommendation:** Add to `incremental-planner.md`: "When a design aliases a helper's input and output CB, cite the helper `.inl` line showing pop-before-reserve; otherwise use distinct CBs." Add to `incremental-verifier.md`: "Re-check any CB alias the design prescribes before queuing it."
- **Confidence:** med.

**4.3 The planner marked a seed regime as built for a new shape class without checking the seed's eligibility gates.**
- **What:** R1b-bank was declared as built for chunked outputs, but the seed gated `bank_eligible` on `chunks == 1`, so those shapes silently ran the flat fallback. The implementer fixed it in Phase 0.
- **Evidence:** `ttnn-implementer_breadcrumbs.jsonl` friction entry: "the seed gated bank_eligible on out_chunks == 1 … nothing in the design flagged the gate".
- **Recommendation:** Add to `incremental-planner.md`: "For every seed regime you carry as built for a new shape class, grep its eligibility predicate for gates on the new parameter and list each gate to lift as an implementer work item."
- **Confidence:** med.

**4.4 The verifier prompt says to commit `verifier_report.json`, but a full report exceeds the pre-commit size hook.**
- **Evidence:** `incremental-verifier_breadcrumbs.jsonl`: "633 KB; … check-large-files hook rejects >500 KB". `incremental-verifier.md:22` lists it as an output.
- **Recommendation:** State that the full report stays in `<results_dir>` and only a compact summary is committed.
- **Confidence:** low (low cost; it was worked around).
