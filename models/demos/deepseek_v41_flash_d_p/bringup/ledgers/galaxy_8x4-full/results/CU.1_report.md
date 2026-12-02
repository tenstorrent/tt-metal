# CU.1: cleanup step 1 of 2 (Python and tests)

OWNER 2026-12-02. This step removes the unused switches, values and code under `tt/`, the `bringup/hooks.py` plumbing
for them, and the tests that only tested them. It also fixes the hooks.py bfp4_mse rounding. Every removed item has
one entry in `bringup/REMOVED.md`, which names the last commit that still has it: 0907aa07265.

## How it was done

- **Phase A.** Every read of a removed switch was folded to its shipped value as a constant. This is bit-identical by
  construction, because the shipped path computes the same expressions.
- **Phase B.** The arms that became unreachable were then deleted. Phase B is complete where the table below says
  "deleted". The remaining arms are listed under "Left for a follow-up".
- **Settings.** 69 Settings were removed from `tt/settings.py`. `WINDOW_KV_KEEP`, `PREFILL_END` and `PACKED_CHIPS` stay
  with one value each, because tests read them; see "Kept, and why".
- **CPU checks.**
  - Every `tt/` module, `hooks.py` and the adapter import cleanly.
  - Every `from ...tt.X import name` in `tests/` and `hooks.py` resolves; this was checked statically with an AST walk.
  - `batch_call_settings()` names only existing Settings.
  - pyflakes shows no new warnings in the touched files.

## Items

| # | item | state |
|---|---|---|
| 1 | dead ProgramDescriptor builders: snapshot_send, glued_derive, owned_gather, page_copy, window_send, packed_glued, lane_rows | deleted |
| 2 | the 14 `tt/perf_*.py` scripts | deleted |
| 3 | ENGRAM_DEVICE family and `tt/engram_device.py` | deleted |
| 4 | WINDOW_KV_KEEP full / ring | deleted. The Setting stays with `snapshot128` only (see "Kept"). The internal `none` stays for the decoder tail's state (`build_tail`). |
| 5 | DEEP_LAYERS=tail, DEVICE_MODEL=hybrid | deleted |
| 6 | pre-fusion chain switches (22 Settings) | Settings deleted and reads folded. Deleted: the RoPE / q / output arms (rope, attention, kv, compressor, indexer). The other arms are listed below. |
| 7 | ENGRAM_HOST_IMPL / ASYNC / HOST_HIDE / ROWS / GLUED_ONECALL / HUGEPAGES | Settings deleted and reads folded. Deleted: the synchronous engram loop and the numba-only arms of fill_tp / setswitchinterval. The numba kernels in `engram_bfp8.py` stay (see "Kept"). |
| 8 | MM_TUNED160, MM_TUNED256 off, MATMUL_CONFIG, the GALAXY table | deleted |
| 9 | PACKED_HIST_OWNED / KEYS_OWNED / CWRITE_FAST / COMMON_VALUE_SLOTS off; PACKED_CHIPS off; LaneRows and the fixed-lane leftovers | Settings deleted and reads folded; LaneRows deleted. PACKED_CHIPS stays with `on` only. PACKED_LANE_BALANCE, PACKED_HOST_FAST and PACKED_GLUED_DYNAMIC are kept (see "Kept"). |
| 10 | GATHER_PLAN, GATHER_ENGINE_* losing values, GATHER_ENGINE_MERGE, SINGLE_GATHER_AT / IDLE | Settings deleted and reads folded. HISTORY_GATHER and HISTORY_GATHER_HIDE are kept (see "Kept"). |
| 11 | WOA_BANK off and its family, WQB_BANK_COPIES both, NATIVE_FUSIONS off, INDEXER_BMAX_COMPUTE off | Settings deleted. Deleted: the wo_a interleaved path and the ensure / has / drop plumbing. WQB_BANK stays, now load-time. |
| 12 | EXPERTS_IMPL=bfp8_down4 and its test entries | deleted |
| 13 | GENERIC_OP_PREPARED, CKV_BFP4_PREPARED, CORE_CAPS, DM_GRID, MHC_POST_*, ROPE_* switches; PREFILL_END=end | deleted. PREFILL_END stays with `cap` only. |

The fix: `hooks.devfmt_component` now rounds the expert weights with
`tt/experts.expert_weight_round()`. That function applies the rounding of whichever EXPERTS_IMPL value is set, so the
shipped bfp4_mse gets `_bfp4_mse_round`. Before this, only `bfp4` was rounded and the shipped bfp4_mse was not rounded
at all.

`batch_call_settings` now lists the 18 call-time switches that remain, plus DECODER_SKIP unless it is replay128. That
is 19 names on the CU.1 gate's run. `batch_call_apply` refreshes POS_DYNAMIC, PACKED_CHIPS, INDEXER_BLOCK_SELECT(_MIN,
_MIN_PACKED) and MM_TUNED256. The wo_a / wq_b copy uploads went with WOA_BANK=off and WQB_BANK_COPIES=both.

## Kept, and why

- **WINDOW_KV_KEEP (snapshot128), PREFILL_END (cap).** The frozen contract helper `tests/bringup/contract/caches.py`
  reads both through `settings.get`, and frozen contract tests are not edited. Both Settings are narrowed to their one
  value.
- **PACKED_CHIPS (on).** `tests/test_no_rebuild.py`, `tests/packed/test_packed_fast_tier.py` and
  `tests/packed/test_packed_walls.py` read it. These are CU.1P's gate tests. The Setting is narrowed to `on`.
- **HISTORY_GATHER (rows / rows_axes / tiles) and HISTORY_GATHER_HIDE.**
  - VF.1 (TODO) runs `tests/test_compress_kv_served.py`. That test reads `HISTORY_GATHER` and sets
    `HISTORY_GATHER_HIDE=off`.
  - The spec-named `tests/test_skip_hang_loop.py` flips the sparse attentions' `gather_rows` to tiles.
  - Removing either switch would break a not-yet-passed gate or a spec-named test.
  - Remove them after VF.1 passes; the test needs a change first.
- **PACKED_LANE_BALANCE, PACKED_HOST_FAST, PACKED_GLUED_DYNAMIC.**
  - The packed gates set them to `on`: VF.4 and PK8.2 commands, 36 times in tasks.yaml.
  - Their `off` is the value the 5120 single path runs with, and the single path reads them: `index_keys.py`
    (PACKED_HOST_FAST), `engram.py` ENGRAM_SINGLE_PIECES vs PACKED_HOST_FAST, and `page_copy.dyn` GLUED_PARTS.
  - Making them constant would change the single path, which this step must keep bit-identical. Both values are live,
    so they stay.
  - The same applies to PACKED_ATTN_ONECALL, PACKED_GLUED and PACKED_GLUED_ONECALL. The inventory's row 7 suggests
    turning them into asserts. That needs the single path to never read them, which was not shown here.
- **The numba kernels in `tt/engram_bfp8.py`** (pack_rows, pack_into, tile_rows, ngram_hashes, tile_rows_chips).
  - The model no longer reaches them: `_host_impl()` is C++.
  - They remain the bit-for-bit oracle of `tests/test_engram_host_cpp.py`, `tests/test_engram_hash.py` and the
    spec-named `tests/test_engram_table_modes.py`.
  - The brief asks to re-point those tests to `reference.EngramHasher` / `pack_rows_torch`. That is not done in this
    step. It is the next piece of the numba removal: re-point the tests, then delete the kernels.
- **WO_A_GMM_DEPTH.** `mm.gmm_knobs` still returns it, but the bank path takes its depth from `WOA_BANK_KNOBS`.
  The Setting is dead now; delete it together with gmm_knobs' third value.
- **GATHER_ENGINE_PLACE's row0 geometry** in `gather_engine.engine(place=)`. The Setting is gone, but the op-level
  probe `tests/perf/test_gather_engine_ab.py` (GE.1) still passes `place` explicitly.

## Left for a follow-up

These are Python arms that are unreachable on the shipped path. Their reads are folded, so they are dead, but they are
not deleted yet:

- `tt/mhc.py`: the fpu Sinkhorn arms.
- `tt/norm.py`: the off branch.
- `tt/residual.py`: the addcmul arms.
- `tt/engram_add.py`: the non-fused arms.
- `tt/ccl.py`: the fabric / stock arms, i.e. the exact `fabric_reduce_scatter` path and the stock CCL calls behind
  `fabric()` / `glue_fold()` = True.
- `tt/common.tp_sum`: the all_reduce arm; it asserts gather_add now.
- `tt/lean.py`: `set_mode` and the legacy arms.
- `tt/attention.py` / `tt/model.py`: the CHEAP_CCL legacy snapshot gather (`snapshot_gather_buf`, `_snapshot_rows`).
- `tt/indexer.py`: the non-glue `candidates_of` / `bias_of`.
- `tt/attention._out_wo`: the non-sp32 tail, the `self.glue` conditionals and the `if self.sp32` else arm.
- The OWN_ROWS=off MoE block forward (the `moe_block_v2_adapter` blk path).
- `tt/packed_glued.py` / `tt/packed_device.py` / `tt/history_gather.py`: the PACKED_CHIPS=off phases and
  multi-pass / rows_map paths. The non-owned history gather stays for HISTORY_FORMAT=bf16.
- `WindowTables._carry` buffers: still allocated, because their presence selects `TtWindowCache._tail_buf`.

## Unreachable C++ for CU.2

- `moe_block_v2` OWN_ROWS=off forward (moe_tail); fork option `down_weights_bf4` (EXPERTS_IMPL=bfp8_down4).
- `high_bw_all_gather_ttnn` `gathered_dim_start`, reached only by a non-owned packed plan (PACKED_HIST_OWNED=off). It
  stays reachable by HISTORY_FORMAT=bf16's non-owned path; check before removing.
- `grouped_matmul` interleaved path (`interleaved_descriptor`, `plan_uncached` / `solve_interleaved_plan`, the
  gmm_reader `#else` arms, GMM_PN_RT branches): reached only by WOA_BANK=off. wq_b's WQB_BANK=off fallback still uses
  the stock linear, not this path.
- `chunk_program_ttnn` `ids_reorder.cpp` and the non-glued parts (NATIVE_FUSIONS=off).
- `derive.cpp` `#elif D_CKEEP` (PACKED_CWRITE_FAST=off), ALIGN_ROWS=0 parts (PACKED_CHIPS=off).
- `block_max_bf16(factor=4, n=)` fold and the score writer's 8-key fp32 maxes (INDEXER_BMAX_COMPUTE=off).
- `fabric_reduce_scatter` exact fp32 path (CCL_IMPL=fabric).
- The `prepared=` option of the forks: ccl, ckv_bfp4 (GENERIC_OP_PREPARED / CKV_BFP4_PREPARED).
- `tt/cores` Stamps `_build` (used by tests/native/test_native_p18.py only).
- `mhc_post` fork's non-v2 programs: not removable (the inventory's row 32 note).

## Tests

**Deleted.** Each one tests only removed items, and no open gate runs it:

- tests/test_engram_device.py
- tests/perf/test_engram_device_ab.py
- tests/perf/test_engram_split_probe.py
- tests/perf/test_deep_tail.py
- tests/test_prefill_end.py
- tests/bringup/test_window_ring.py
- tests/test_mm160_offon.py
- tests/test_mm160_ladder_hits.py
- tests/woa/test_woa_offon.py
- tests/woa/test_wqb_offon.py
- tests/packed/test_common_values_ops.py
- tests/packed/test_lane_rows.py
- tests/test_lean_py.py
- tests/perf/test_engram_onecall.py
- tests/test_snapshot_send.py
- tests/test_window_write_fused.py
- tests/perf/test_attn_proj_probe.py
- test_gap_ab in tests/perf/test_gap_probe.py

**Edited, minimally.**

- tests/perf/test_matmul_sweep.py: MATMUL_CONFIG is now "tuned"; GALAXY became GALAXY160.
- tests/test_snapshot_send_geometry.py: no `send._pp`.
- tests/test_window_gather_stress.py and tests/perf/test_host_idle_map.py: no removed switch in a print.
- tests/woa/woa_roofline.py: the ATTN_SP32_PROJ assert removed.
- tests/test_experts_formats.py and tests/test_experts_bfp4_mse.py: the bfp8_down4 entries removed.

**Named by spec.yaml / overseer.yaml, for the overseer.** None was deleted.

- test_full_prefill.
- test_skip_hang_loop: still flips gather_rows, so HISTORY_GATHER is kept.
- perf/test_matmul_sweep: edited.
- perf/test_session_census, perf/test_ids_readback.
- woa/woa_ladder_report: it reads test_woa_offon's metrics. Those are gone, and its table falls back to "no plan".
- woa/test_woa_probe, test_ckv_codec.
- test_engram_table_modes: still uses the numba oracle.
- test_bfp_packer_rounding.
- test_snapshot_race_loop: its legacy / fuse / ccl modes set ATTN_FUSE / CHEAP_CCL, whose env vars are now ignored.
  Every mode runs the shipped path.
- test_snapshot_send_geometry: edited.

## Rule 20 (serving reality)

No per-chunk value is new or changed. Each removed read was a host-side switch read. Every folded value is a constant
of the shipped path. No program attribute changed on the shipped path, and no new host table was added.

## Core map

Unchanged. No op was added and no grid changed. The wo_a bank grouped_matmul runs as before on the 11 x 10 matmul cap.

## Gate

`gate CU.1 --check`: **PASS**. One model load; 362 s on the runner.

| check | value | needed |
|---|---|---|
| cross_branch_mismatch_5120 | 0 | == 0 |
| cross_branch_repeat_mismatch_5120 | 0 | == 0 |
| cross_branch_compared_5120 | 91 | > 0 |
| determinism_max_abs_diff (every variant) | 0.0 | == 0 |
| contract_checks_failed (default and decoder_skip) | 0 | == 0 |

The 5120 shipped path is bit-identical to model_bringup's CL.1 reference (bt_cu1_5120 vs mb_cl1_5120).
CU.1P runs the 8192 and packed checks.
