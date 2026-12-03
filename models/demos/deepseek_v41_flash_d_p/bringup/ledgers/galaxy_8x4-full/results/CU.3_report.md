# CU.3: dead code deleted, single-valued switches folded

OWNER 2026-12-03: "I don't need dead code." CU.3 deletes every Python arm that no remaining switch value reaches,
folds the single-valued switches into constants, and deletes the C++ that only those arms reached. Every removed item
has a row in `bringup/REMOVED.md` (last commit c2b9d61951b).

## Result

- Gate: `gate CU.3 --check` PASS (cross-branch 0 mismatches of 91 records at 5120, determinism 0, contract 0).
- Code: 57 files changed, about 2,370 lines removed and 840 added (most of the additions are the folded, dedented
  bodies and the REMOVED.md rows).
- CPU checks:
  - every `tt/` module and `bringup/hooks.py` import with the rebuilt ttnn;
  - every `from ...deepseek_v41_flash_d_p.X import name` in `tt/`, `tests/` and `hooks.py` resolves (AST walk);
  - every `module.attr` on a package module alias resolves (AST walk; only the `fresh_common` alias module is
    skipped, it replaces itself in sys.modules);
  - `batch_call_settings()` names 18 existing Settings;
  - pyflakes shows no new warnings;
  - the pre-commit hooks pass on every changed file.
- `ttnn.bringup.sparse_sdpa`'s binding no longer has `kv_lane_rows`; `kv_lane_map_runtime` is there.

## Deleted

| item | reachability |
|---|---|
| mhc fpu Sinkhorn arm, TP gather arm | MHC_FUSED on only |
| norm off branch (`rstd`, `impl`) | the fork rms_norm only |
| residual addcmul / unfolded fused arms, `build_residual(mode=)` | MHC_FUSED / LEAN_PY on only |
| engram_add non-fused arms | the fused add only |
| common `tp_sum(how)` all_reduce arm, `bf16_activations`, `attn_sp32`, `own_rows`, `sum_cols` | single-valued since CU.1 |
| ccl `prepared`, `fabric`, `bf16_sums`, `sum_cols`, the stock arms behind `fabric()`, the fp32 partials | CCL_IMPL=fabric_bf16 only |
| lean `set_mode`, `configure`, the legacy arms | LEAN_PY on only |
| CHEAP_CCL legacy snapshot gather (`_snap_buf`, `snapshot_gather_buf`, `cheap_snapshot`, `_snapshot_rows`) | CHEAP_CCL on only; every listed box has >= 4 chips over SP |
| `WindowTables._carry` buffers, `carry_local()` | their only role was selecting `_tail_buf`; now the flag `keeps_tail` |
| attention `_out_wo` non-sp32 tail and glue arms | ATTN_SP32 / ATTN_GLUE on only |
| indexer `candidates_of`, `bias_of` | INDEXER_GLUE on only |
| rope / compressor / kv / q_a stock and glue arms | single-valued since CU.1 |
| model.py non-fused hc steps, `norm_into_moe`, non-own-rows arms; host_alloc reserves for them; collapse `fused` flag | single-valued since CU.1 |
| packed_glued back-to-back layout: `Call.roll`, `roll_pieces`, `phases`, `phase_pieces`, phased keeps, the multi-pass loop, `_sparse`'s rows_map / passes path, `_lane_rows`, `_pass_pieces`, `LANE_ROWS`, `KV_ROWS_MAX`, `_cand_cap`, the dv-None fallbacks | chip-aligned lanes only: one pass, `off % R == 0`, every phase 0; `_index_dynamic` runs only when `self.dv` is set |
| `packed_device.chips_on`, `GluedIdsReorder._gather`, `Derive(align=0)`, `slot("phase")` | PACKED_CHIPS on only |
| Settings PACKED_CHIPS, MOE_IMPL, MOE_HEAD, MOE_BLOCK_SRC | one value each; their test readers are updated |
| sdpa fork `kv_lane_rows` (C++, binding, kernels' `SPARSE_SDPA_KV_ROWS`) | only the back-to-back layout called it; no other user |
| chunk_program derive `ALIGN_ROWS` 0 and its phase / phased-keep tables; glued_ids `ALIGN` 0 | PACKED_CHIPS on only; the factory refuses align 0 |
| tests/woa/test_woa_probe.py | decided (WA.2 step 0; the bank path ships). Its helpers moved to tests/woa/probe_common.py |
| tests/packed/test_chunk8192_ops.py | decided (PB.2; 8192 ships). It imported a fork test that CU.2 deleted |
| tests/test_sdpa_resync.py lanes_rows form; the back-to-back cases of test_glued_derive_ops / test_glued_ids_ops | the option and the layout are gone |

## Ported

`tests/perf/test_matmul_sweep.py::_sweep_gmm` now runs the attention's wo_a on its bank path, as the model calls it:
- the weight is placed by `bank.upload` on `tt/attention.woa_layout`, which is `bank.plan` with WOA_BANK_SHAPE /
  WOA_BANK_CORES on the matmul-capped grid;
- it passes `w_layout`, `one_group` and the model's `w_inflight` / `x_ahead`;
- today's knobs are `mm.gmm_knobs`' block_w / rt and `mm.woa_bank_knobs`' depth.

The module imports on the CPU and lists `test_capture`, `test_rule_boxes`, `test_sweep` and `test_sweep_card`. No
8x4 sweep was run.

## Kept, and why

- **The exact fabric_reduce_scatter (`ccl.tp_sum(exact=True)`, the fork's exact_fp32_add).** The component harness
  builds engram_add with `own_rows=False`, and TP_SUM_BLOCKS=rows (a live value) takes this path.
- **The MoE adapter.** It is untouched (OWNER: do not touch the MoE). It still reads `lean.ON`, `ccl.glue_fold()`
  and EXPERTS_PRECISION, so these stay. Its docstring still names MOE_BLOCK_SRC / MOE_IMPL / MOE_HEAD.
- **WINDOW_KV_KEEP, PREFILL_END.** The frozen `tests/bringup/contract/caches.py` reads them (DS41-461).
- **WO_A_GMM_DEPTH.** It is free-valued, not single-valued. `mm.gmm_knobs` still returns it; the bank path takes its
  depth from `mm.woa_bank_knobs`, so the value has no effect on the model. Deleting it means reshaping
  `gmm_knobs` and the GMM160 / GMM256 tables, which is left for a follow-up.
- **tt/packed.py's GluedChunk align-0 arms.** These are the host descriptor. `as_run_desc` always aligns, and
  tests build unaligned descriptors as input.
- **The non-owned history gather.** HISTORY_FORMAT=bf16 uses it.
- **The component harness paths.** These are the TP-split mhc / norm / engram_add and `keep_rows=False`; the harness
  builds them.

## Bit identity

- The shipped paths run the same ops with the same arguments.
- The removed load-time buffers (engram_add's weight, `_carry`) change addresses only.
- The derive kernel writes the same keep and candidate-keep tables in the same slots; the phase slots are no longer
  written, and nothing reads them.
- The glued ids kernel reads the same single page.
- sparse_sdpa's kernels compile identically without the removed define, and the lanes op's program hashes are
  unchanged.
- The CU.3 gate's cross-branch unit checks this at 5120. CU.3P checks the 8192 cross-branch and the packed tiers.

## Rule 20 (per-chunk values)

- No per-chunk value changes path.
- The glued ids read each mesh row's own input page, as before under align.
- The derive tables are device data from the chunk header.
- The sdpa lane map is a runtime arg (kv_lane_map_runtime).

## Core map

- No op is added.
- sparse_sdpa keeps max_grid 11 x 10: 110 cores run its matmuls.
- The derive and glued ids programs are data movement only.

## Gate

`gate CU.3 --check`: **PASS**. It took 394 s: one safe-runner process, one device open, and no runner model loads.

| metric | value | need |
|---|---|---|
| cross_branch_mismatch_5120 (bt_cu3_5120 vs mb_cl1_5120) | 0 | == 0 |
| cross_branch_repeat_mismatch_5120 | 0 | == 0 |
| cross_branch_compared_5120 | 91 | > 0 |
| determinism_max_abs_diff (common, model, code, decoder_skip, novel, on) | 0.0 | == 0 |
| contract_checks_failed (default, decoder_skip) | 0 | == 0 |

What CU.3P must still check:
- the 8192 cross-branch;
- the packed fast tier;
- strict no-rebuild;
- the packed deep sweep.

These run the paths this step changed most: packed_glued, the derive and glued ids kernels, and sparse_sdpa's lanes.

Log: /scratch/dnijemcevic/bringup/deepseek_v41_flash_d_p/runs/galaxy_8x4-full/run1/logs/CU.3.check.log
