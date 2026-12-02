# CU.2: cleanup step 2 of 2 (C++)

OWNER 2026-12-02. This step removes the native ops, the fork copies and the fork options that only removed switch
values reach. It needed one full rebuild, plus one incremental rebuild after the formatter.

Every item has one entry in `bringup/REMOVED.md`. Each entry names the last commit that still has the item:
**38cc2102a44** (HEAD before this step). To restore any of it, run `git show 38cc2102a44:<path>`.

## Removed

| # | item | why it was unreachable | evidence |
|---|---|---|---|
| 1 | Native `ttnn.chunk_program` and `ttnn.layer_send` (ttnn/cpp/ttnn/operations/{chunk_program,layer_send}, 45 files): their nanobind include and submodule in `ttnn-nanobind/__init__.cpp`; in `operations/CMakeLists.txt`, the `add_subdirectory`, the `TTNN::Ops::{ChunkProgram,LayerSend}` link and objects | These are dead duplicates. The model calls `ttnn.bringup.chunk_program` / `layer_send`, the forks chunk_program_ttnn and layer_send_ttnn | grep of ttnn/, tt_metal/, tests/ and every CMake / cmake file found no include, link or kernel path into the native dirs; the only hit was a comment in gather_engine_ttnn's engine_common.hpp. The forks' kernel dirs are their own (`kKernelDir = ttnn/ttnn/bringup/...`). After the rebuild, `ttnn._ttnn.operations` has no `chunk_program` / `layer_send` |
| 1b | tests/native/ (10 files) | NC.3-NC.9 / P1.8 equivalence checks against the Python prepared routes (gone since P1.8) | no open gate in tasks.yaml runs them |
| 1c | `gather_hide._STAMP_KERNEL`, `Stamps._build` | Their only user was tests/native/test_native_p18.py | grep |
| 2 | Fork `high_bw_all_gather_ttnn` (`gathered_dim_start`): its registration in bringup_nanobind.cpp, its INDEX entry (moved to "Retired forks"), RETIRED_OPS; `history_gather.prefetch_gather_range`'s bfp4 records arm; tests/test_hbag_resync.py, tests/packed/test_range_gather_fork.py | The only call was `prefetch_gather_range` with packed records (src not None), i.e. a non-owned bfp4 history item | `GluedCall.owned = bool(geo.align) and owned_on()`. `PACKED_CHIPS=on` (its only value) gives `align = chip_rows > 0`, and `owned_on() = bfp4_on()`. So a bfp4 packed chunk always gathers owned groups (`owned_range`). Under HISTORY_FORMAT=bf16 a plan has no records and takes `_gather_full` (the stock op). The arm now asserts `src is None`. No other model calls the fork (repo-wide grep) |
| 4a | Native `grouped_matmul` interleaved path: `interleaved_descriptor`, `interleaved_group_count`, the C++ interleaved planner (`InterleavedPlanInputs`, `InterleavedPlan`, `column_split`, `solve_interleaved_plan`, `plan_uncached`), `check_dest_fit`, the entry's interleaved-w check, kernel gmm_reader.cpp, args `reader_ct` / `reader_rt` | Only WOA_BANK=off reached it, and CU.1 removed that switch | Both model calls (`attention._out_wo`, `_wqb_mm`) pass `w_layout`; WQB_BANK=off uses `mm.linear`. The entry now raises AssertionError "grouped_matmul: w_layout is required (the interleaved path was removed)". The bank path's code, `GroupedMatmulParams` and the key are unchanged. The Python `plan` / `supported` stay: `_out_wo`'s shape check calls them |
| 4b | Native `block_max_bf16` reduce: the `factor` argument, `BlockMaxReduceProgramFactory`, kernel block_max_bf16.cpp, `reduce_ct`, `CAST_CHUNK`. In indexer.py: the fold arm of `block_topk`, the "bm8" buffer, the 8-key arm of `bsel_epilogue` | Only INDEXER_BMAX_COMPUTE=off reached it; `bmax_compute_on()` is constant True since CU.1 | `strip_major=True` is now required (TT_FATAL otherwise). The strip program is unchanged. The score op's 8-key `block_max_out` stays, because TtCandidateIndexer uses it |
| 4c | chunk_program_ttnn kind IDS_REORDER (kernel ids_reorder.cpp and the `!glued` arms of `ids()`, its count check and its mesh range). page_copy `IdsReorder.__call__`, `_nplan`, `K_IDS`; model `reorder_ids`'s non-fused fallback | Only NATIVE_FUSIONS=off reached it; `page_copy.fused()` is constant True since CU.1 | `chunk_program_plan` refuses kind 2; the other kinds keep their numbers. The GLUED_IDS program builds the same descriptor as before (the same CB size, compile-time args, define and runtime args) |
| 4d | chunk_program_ttnn derive.cpp `#elif D_CKEEP` (the per-tile ckeep kernel) | Only PACKED_CWRITE_FAST=off reached it; `glued_derive.cwrite_fast()` is constant True | The factory refuses a ckeep section whose ckeep_fast is 0, and the kernel `#error`s |
| tests | Fork tests: grouped_matmul_ttnn/tests/unit/test_grouped_matmul.py deleted (interleaved only). In test_grouped_matmul_bank.py, the bank path is now checked against fp64 and the stock batched ttnn.matmul (rel <= stock x 1.05), replacing bit-identity with the interleaved path; a new refusal case was added. test_grouped_matmul_concat_out.py runs the bank path only. The block_select test lost its reduce cases. Model tests deleted: tests/test_grouped_matmul_wo_a.py (it ran the deleted fork test), tests/perf/test_fbm_probe.py and tests/perf/test_block_select_probe.py (probes of the removed fold) | | Not run on the 8x4 (owner: no fork regression suites) |

## Kept, and why

- **(3) moe_tail, the MoE block fork's copy and its bindings.** The shipped path still reaches it, so it was not
  deleted:
  - `models/demos/moe_block/tt/moe_block.py` `MoEBlock.__init__` calls `mb.plan_moe_tail(...)` on every block build.
    `mb` is the fork, `_fork_ops`. This happens at load, on the shipped path.
  - `moe_block_v2_adapter._own_rows` falls back to `blk(...)` (MoEBlock.__call__, then `mb.moe_tail`) whenever the
    chunk is not one call (splits, row blocks or pad rows). DECODER_SKIP=replay128's `at_chunk` keeps that possible.
  - models/demos/moe_block is outside this task's paths.
  - The OWN_ROWS=off forward in the adapter (`if not self.own_rows: blk(...)`) is the only arm that OWN_ROWS=off alone
    reaches. It is Python and was left as is: the owner rule is not to touch the MoE beyond that.
- **ckv_bfp4 / bfp_round `prepared=`.** The shipped `tt/history_gather.py:364` still passes `prepared=True`.
  bringup/results/fork_calls_block.json records it too, and the fork-case replay passes it. It is retired and ignored
  in the fork.
- **fabric_reduce_scatter `exact_fp32_add`** (CCL_IMPL=fabric). tt/ccl.py still calls it. CU.1 left those Python
  arms for a follow-up, and reachability was not shown.
- **derive.cpp ALIGN_ROWS=0 arms.** The inventory sized them as "inferred". They are small and live in the shipped
  kernel source; left for the PACKED_CHIPS cleanup.
- **flat_routed_expert `down_weights_bf4`.** This is MoE code (owner: do not touch the MoE beyond OWN_ROWS=off).
- **grouped_matmul `one_group=False`.** It is a bank-path option with a default. Only the fork's own tests reach it;
  the model passes True.

## Tests named by spec.yaml / overseer.yaml, for the overseer

None was deleted. Two now fail at an interleaved grouped_matmul call:
- `tests/perf/test_matmul_sweep.py`: its gmm sweep calls `ttnn.bringup.grouped_matmul(t, w, ...)` without
  `w_layout`. The sweep's `except` treats the AssertionError as a refused knob, so it finds no gmm candidates.
- `tests/woa/test_woa_probe.py`: `today()` raises.
- `tests/test_mm256_offon.py` (the capture step of test_matmul_sweep's GMM256 recipe) was kept for that reason. Its
  gmm replay also calls without `w_layout`.

These need `bank.plan` / `bank.upload` and `w_layout=` if they are to run again.

## Gate

`gate CU.2 --check`: **PASS**. One device open (a resident-runner restart for the new build) and one model load.

| check | value | needed |
|---|---|---|
| cross_branch_mismatch_5120 | 0 | == 0 |
| cross_branch_repeat_mismatch_5120 | 0 | == 0 |
| cross_branch_compared_5120 | 91 | > 0 |
| determinism_max_abs_diff (every variant: code, novel, on, decoder_skip) | 0.0 | == 0 |
| contract_checks_failed (default and decoder_skip) | 0 | == 0 |

The 5120 shipped path is bit-identical to model_bringup's CL.1 reference (bt_cu2_5120 vs mb_cl1_5120). CU.2P runs
the 8192 and packed checks. Those exercise the paths touched here: owned histories, glued ids, the ckeep derive and
the strip block max.

## Rule 20, core map, precision

- **Rule 20.** No per-chunk value is new or changed. The removed code was unreachable, and the shipped programs keep
  their descriptors and runtime-arg slots.
- **Core map.** Unchanged. No op was added and no grid changed. wo_a / wq_b run the bank grouped_matmul on the
  11 x 10 matmul cap as before.
- **Precision.** Unchanged (the same programs).

## Notes

- `ttnn.chunk_program` and `ttnn.layer_send` still resolve: they are the forks' ops. The forks bind under the native
  names, and ttnn/__init__.py attaches bringup ops at the top level too. The native ops are gone
  (`_ttnn.operations.chunk_program` is absent).
- Commit hooks: clang-format refuses while deletions are staged. Run `git reset -q`, then `clang-format -i` on the
  changed C++, then the hooks; they all pass.
