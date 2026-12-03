# kernel_lib audit: dnijemcevic/model_bringup vs main (for mainlining deepseek_v41_flash_d_p)

Refs used (read-only; nothing in ~/repos/tt-metal was modified):
- branch HEAD `dnijemcevic/model_bringup` = 5d11f9c5f5c
- merge-base with main = d8954a394ca (2026-11-30)
- origin/main (fetched 2026-12-02) = 6a35d55466d
- helper-library branch `origin/llk_helper_library` = 110f5ad9536 (2026-11-30)
- upstreaming PR for reduce: #57717 `malimpic/reduce-explicit-compute-interface` @ 7cbfb45d767 (open, base main, updated 2026-11-20)

## 0. Headline findings

1. **None of the 6 edited files has any DS4.1 change in it.** All six (`reduce_helpers_compute.hpp/.inl`,
   `reduce_helpers_dataflow.hpp/.inl`, `tilize_helpers.hpp/.inl`) are **byte-identical to `origin/llk_helper_library`**
   (`git diff origin/llk_helper_library dnijemcevic/model_bringup -- <file>` is empty for each). Every commit that touched them
   between the base and HEAD is a replayed llk_helper_library commit (wransom-TT, Marko Staletovic, Milan Alimpic,
   Aleksandar Stancov, Dragica Stoiljkovic). No commit with a DS4.1 task id (P.xx / FIX.xx / PB.xx) touches kernel_lib, and no
   DS4.1 ledger result mentions these helpers.
2. **The edits are source-compatible with main's callers, and the defaults are kept** (checked by reading the code, not by a
   build). New template parameters are inserted *before* `AccumulateT`/`PostReduceOp`, but no caller on main or the branch passes
   more than 8 template arguments to `reduce<>` (script parse of every `reduce<` call outside kernel_lib on origin/main: 23 calls with
   8 arguments, none with 9 or more). With default arguments the ReduceTile path computes the same values (scaler index 0,
   `wait_front(1)`). The tilize edits add only comments and two compile-time `static_assert`s.
3. **Of the four forks named as DS4.1 users, only one needs the branch's API, and it is a fifth fork.** `ring_indexer_score_dsa`
   (fork `indexer_score`), `mhc_pre_xing` / `mhc_pre_xing_pack` (fork `mhc_pre_ttnn`) and `embedding` use only API that is already
   on main. The one DS4.1 default-path user of the new API is **`ttnn.bringup.rms_norm` (fork `rms_norm_ttnn`)**, which runs because
   `NORM_IMPL=on` is the default (q_norm, kv_norm, the compressor norms, the final norm, layer 0's attn_hc norm). Its kernels name
   `ReduceAlgorithm`, `ReducePartialScaler`, `Accumulate::at_last`, `.with_reload`, `AccumulateReloadMode`, `prepare_reduce_mask` and
   `prepare_partial_reduce_scalers` without any guard, so they cannot compile against main's kernel_lib whichever path runs.
   `REBASE_OPS_20261104.md:22` says mhc_pre_ttnn, indexer_score and sdpa also need "the extended reduce_helpers_* API". That is out
   of date: a grep of those forks finds no new-API identifier except in comments and op_design.md.
4. **No textual conflict with current origin/main.** Main changed `reduce_helpers_compute.inl` once after the base (#66404, +51/-8:
   SFPU MAX/MIN + Accumulate deferred fold). A 3-way `git merge-file` (run on scratch copies) merges all 6 files cleanly. The
   changes do not interact: AccumulateViaAdd handles SUM/AVG only, #66404 handles SFPU MAX/MIN only. **Hazard:** if the files are
   copied over from the branch or the helper branch instead of merged, #66404's fix is silently reverted. origin/llk_helper_library
   (based on 338f065afb6, 2026-11-25) does not contain #66404 yet.
5. **The upstream path for the reduce features is open PR #57717, and its API differs from the branch's.** #57717 is by Milan
   Alimpic, the same author as llk_helper_library's partial-scaler merge #53958. It renames `ReduceAlgorithm::{Auto, ReduceTile,
   AccumulateViaAdd}` to `{Native, TileSum}` (Auto is gone) and adds a `scale_bits` template parameter between `within_tile` and
   `AccumulateT`. It replaces `ReducePartialScaler` with `ReducePartialMode {None, Scaler, Mask}` plus `auxiliary_tile_offset`, and
   replaces `prepare_reduce_mask` / `prepare_partial_reduce_scalers` with `prepare_reduce_auxiliary_tile<..., ReduceAuxiliaryTileType>`.
   It keeps 3 of the 5 reload modes (FoldViaAdd, CopySeedPairs with an aux-zero leftover, CopySeedSfpuAdd) and has no `reduce_mean`.
   It keeps `Accumulate::at_last`, `with_reload`, `ReduceWithinTile`, and moves `NoOp` / `NoAccumulation` to `common_types.hpp`.
   Depending on #57717 therefore means porting rms_norm_ttnn to its API; the branch's version cannot be upstreamed as it is.

## 1. File-level diff vs merge-base (exact)

| file | +/- vs d8954a394ca | on origin/main since base |
|---|---|---|
| reduce_helpers_compute.hpp | +359 / -44 | unchanged |
| reduce_helpers_compute.inl | +657 / -29 | #66404 (+51/-8), merges cleanly |
| reduce_helpers_dataflow.hpp | +68 / -0 | unchanged |
| reduce_helpers_dataflow.inl | +137 / -0 | unchanged |
| tilize_helpers.hpp | +41 / -7 | unchanged |
| tilize_helpers.inl | +45 / -0 | unchanged |
| **total** | **+1307 / -80** | |

Out of the stated scope, but also in main's kernel_lib directory: the branch **adds** 37 new files to `ttnn/cpp/ttnn/kernel_lib`
(+11,305 lines: agents/*.md, *_plan.md, ccl/, matmul_block_helpers, tilize_helpers_dataflow, local_copy_helpers_dataflow, bias_add,
sfpu_activation, perf_instrumentation, common_types, ...). Two of them are needed by DS4.1 default-path forks (see section 4).

## 2. Per-feature table

Legend for DS4.1 default: **D** = on the default path (single request, chunk 5120, settings.py defaults); **C** = needed only for the
kernel to compile on the default path (named in a discarded `if constexpr` branch or with a default value); **–** = not on the default path.
Recommendation codes: (a) depend on the helper-library/upstream PR, (b) own small PR, (c) move into the fork that uses it, (d) drop,
(e) revert to main.

| # | feature (file) | what | approx size | callers on branch (outside kernel_lib) | DS4.1 default | stock-op effect with defaults | origin (commit) | main status | rec |
|---|---|---|---|---|---|---|---|---|---|
| 1 | `ReduceAlgorithm {Auto, ReduceTile, AccumulateViaAdd}` + template slot (compute.hpp/.inl) | picks the datapath; Auto = ReduceTile | hpp ~+45, dispatch + asserts in inl ~+105 | rms_norm_ttnn compute (`REDUCE_ALGO`, `accumulate_reduce_block` 9th targ), examples/reduce_block, test_reduce_block.py | **D** (rms_norm, all builds) | slot inserted before `AccumulateT`; no caller on main passes ≥9 targs, so source-compatible; default Auto resolves to ReduceTile, the old body | d21a2dab35d, bf724a2fece, 08b513654fd (Marko, Dragica; helper lib) | absent; #57717 has `ReduceAlgorithm::{Native,TileSum}` | **(c)** now, (a) once #57717 lands |
| 2 | `detail::reduce_accumulate_via_add` (compute.inl) | pairwise `add_tiles` into one DST, then SFPU `sfpu_reduce` finalize | +444 | via #1: rms_norm_ttnn when `reduce_acc_via_add` (descriptor: `REDUCE_BULK==1 && wt_per_core>=4 && wt_chunk>=2 && ...`), examples | **D, inferred**: DS4.1 norm widths are 128–2560 columns per chip (rms_norm `tests/cases.py:356-460` DS41 cases), so most calls meet the threshold; the per-core split was not traced | not instantiated unless requested | d21a2dab35d "kernel_lib reduce: extend ReduceAlgorithm::AccumulateViaAdd — partial ..., streaming ..., cross-call Accumulate" | absent; #57717 TileSum | **(c)** (only the sub-modes rms_norm uses: BulkWaitBulkPop, aligned, Accumulate) |
| 2a | ...streaming (WaitAndPopPerTile), no-pop policies, `row_stride`, direct AVG, SCALAR | sub-modes of #2 | part of #2 | examples/reduce_block only (rms_norm static_asserts BulkWaitBulkPop for AccViaAdd; SUM; contiguous) | – | none | d21a2dab35d, bf724a2fece | #57717 equivalent | **(d)** for DS4.1 (stays in helper lib) |
| 3 | `ReduceWithinTile {Collapse, Skip}` + slot | skips the in-tile collapse for already-reduced partials | hpp ~+75 (incl. "zero tile" doc block ~41), inl ~+25 | examples/reduce_block, test_reduce_block.py only; mhc_pre_ttnn mentions it only in comment/op_design.md (stale) | – | slot inserted; default Collapse; ReduceTile static_assert checks it | 8e1850dff76, fix 17aaba91962 ("Skip had no test and no caller") | absent; #57717 has it | **(d)** for DS4.1 (helper lib keeps it via (a)) |
| 4 | `AccumulateReloadMode` (5 modes) + `dfb_unpacks_to_dest` | how a later AccViaAdd chunk folds the fp32 carry | hpp +26, inl ~+130 (reload branches) +14 | rms_norm_ttnn: `CARRY_RELOAD = DST_ACCUM_MODE ? CopySeedSfpuAdd : CopySeedPairs` (rms_norm CHANGELOG 3, fp32-carry bug fix); FoldViaAdd / CopySeedUniform / CopySeedZeroPair: examples only | **D** (CopySeedSfpuAdd at fp32 DEST, which NORM_IMPL uses; runs when a norm has >1 W chunk, inferred); other 3 modes – | none (ReduceTile ignores `reload`) | bf724a2fece "AccumulateViaAdd reload modes + reduce_mean + validation asserts" | absent; #57717 has FoldViaAdd, CopySeedPairs (different odd-tile rule), CopySeedSfpuAdd | **(c)** CopySeedSfpuAdd + CopySeedPairs; **(d)** the other 3 |
| 5 | `Accumulate` extensions: `reload`, `last`, `at_last()`, `is_last()`, `with_reload()`, 3-arg ctors (compute.hpp) | marks the final chunk, picks the reload mode | ~+40 / -10 | rms_norm_ttnn `accumulate_reduce_block` (`Accumulate::at_last(cb_acc,b).with_reload(CARRY_RELOAD)`) | **D** (compile; runtime with multi-chunk norms) | struct grows by 2 fields; ReduceTile path ignores both, so main's `reduce_rm.cpp` Accumulate use behaves the same (inferred, not built) | d21a2dab35d, bf724a2fece | absent; #57717 has the same names | **(c)** now / (a) |
| 6 | `ReducePartialScaler {none, with_partial, only_partial}` + trailing `reduce()` arg; partial scaler index in ReduceTile ROW/COL loops; `wait_front(scaler_tile_count())` | non-tile-aligned reduce dim | hpp ~+55, inl ~+30 | rms_norm_ttnn (always passes one; `none()` unless `PARTIAL_W!=0 && owns_last_w`), toy_reduce_partial, toy_variance, examples | **C** (DS4.1 widths are multiples of 32, so `PARTIAL_W==0` and the value is `none()`; inferred from the fork's DS41 cases) | default `none()`: index 0, `wait_front(1)`, same as main; a runtime ternary that folds to a constant (codegen inferred identical, not built) | 033c3e855cd (initial helper lib), PR #52822 (to main, **closed**), merged back to helper lib by #53958 / 60e10c1b213 | absent; #57717 replaces it with `ReducePartialMode` + `auxiliary_tile_offset` | **(c)** (or simplify the fork to `none()` and drop) |
| 7 | `reduce_mean<>` (compute.hpp/.inl) | SUM + a caller-supplied 1/N | +53 / +53 | examples/reduce_block, test_reduce_block.py only (the tt-train `reduce_mean` hits are a different function) | – | none | bf724a2fece | absent (also not in #57717) | **(d)** |
| 8 | `NoOp` / `NoAccumulation` moved to new `common_types.hpp`; `std::uint32_t` spelling; `compute_kernel_hw_startup` "exactly once" doc; clang-format reflow | refactor and docs | ~-30 / +40 | n/a | – | none (same types, same namespace) | 033c3e855cd | #57717 makes the same move | **(e)** (comes back through #57717) |
| 9 | new includes in compute.inl: `eltwise_binary.h`, `bcast.h` (and `eltwise_binary_sfpu.h` twice) | needed by #2 | +3 | every kernel that includes reduce_helpers_compute.hpp | – | compile time only; more headers in every stock reduce kernel | d21a2dab35d | absent | goes with #2: **(c)** (with #2 local, these stay out of kernel_lib) |
| 10 | `prepare_reduce_mask<dfb, dim>` + `fill_each_face_col0_partial` (dataflow.hpp/.inl) | 0/1 mask tile for an AccViaAdd partial reduce | +14 / +80 | rms_norm_ttnn reader (inside `if constexpr (PARTIAL_W != 0)`, a non-dependent name, so it must exist to compile), examples | **C** only | none (new functions) | d21a2dab35d, 60e10c1b213 | absent; #57717: `prepare_reduce_auxiliary_tile<..., FirstRow/FirstColumn>` | **(c)** (or drop with the fork's partial path) |
| 11 | `prepare_partial_reduce_scalers<cb,pool,dim,N>` | [full, partial] scaler pair for the ReduceTile partial path | +17 / +29 | rms_norm_ttnn reader (ReduceTile + PARTIAL_W branch), toy_reduce_partial, toy_variance | **C** only | none | 033c3e855cd, #52822/#53958 | absent (#52822 closed); #57717: `prepare_reduce_auxiliary_tile` | **(c)** (or drop with the fork's partial path) |
| 12 | `calculate_and_prepare_partial_reduce_scalers` | calculate-and-fill wrapper of #11 | +20 / +28 | **none** | – | none | 033c3e855cd | absent | **(d)** |
| 13 | tilize `has_unpack_to_dest_fp32()` + 2 `static_assert`s (Lossless needs fp32 DEST + UnpackToDestFp32; fp32 fast tilize must not use UnpackToDestFp32) (tilize.inl) | compile-time guards | +45 | applies to **every** caller; no caller uses the new function directly | DS4.1 embedding fork calls tilize with default Fast and gains nothing; not needed | **can turn a JIT compile into an error** for a stock config that breaks a rule; generated code is otherwise unchanged. Checked that main's tilize (all factories), transpose_wh(+sharded) and reshape_view codegen set 32-bit DEST + UnpackToDest for fp32 Lossless; concat_untilize_retilize, welford_groupnorm_sharded_v2, conv/quasar tilize **not traced** | 033c3e855cd ("Kernel helper library (migrations stripped)"), re-touched bf724a2fece | absent | **(e)** for this mainline; (b) as a helper-library PR if wanted |
| 14 | tilize `Fp32Mode` doc rewrite (tilize.hpp) | "You almost never want Lossless" | +41 / -7, comments only | n/a | – | none | 033c3e855cd | absent | **(e)** (or with #13 as (b)) |

Evidence lines (quoted from commit messages):
- d21a2dab35d (Marko, 2026-07-14): "kernel_lib reduce: extend ReduceAlgorithm::AccumulateViaAdd — partial (non-tile-aligned) row/col ... streaming ... cross-call Accumulate ... Accumulate::at_last / is_last() added."
- bf724a2fece (Marko, 2026-07-21): "examples/reduce_helpers: AccumulateViaAdd reload modes + reduce_mean + validation asserts ... Cherry-picked whole from mstaletovic/codex_preparations".
- 8e1850dff76 / 17aaba91962: "add ReduceWithinTile::Skip" / "Skip had no test and no caller, so none of them had ever been exercised."
- 60e10c1b213 (#53958): "Adding the changes to the PartialScaler made in PR 52822 back to llk_helper_library".
- 033c3e855cd (wransom-TT, 2026-06-09): "Squashed net state of llk_helper_library with all kernel-helper migrations ... reverted to main's content."
- rms_norm_ttnn CHANGELOG 3 (the only bring-up-side reason any of this is used): "the cross-chunk sum of squares is carried in fp32. The compute kernel's `accumulate_reduce_block` passes `AccumulateReloadMode::CopySeedSfpuAdd`" (commit 7456128c8d7, for MiMo; DS4.1 inherited it with `NORM_IMPL=on`, P.18).

## 3. Callers checked

- New-API identifiers (`AccumulateViaAdd|ReduceAlgorithm::|ReduceWithinTile|AccumulateReloadMode|ReducePartialScaler|Accumulate::at_last|.with_reload(|reduce_mean<|prepare_reduce_mask|prepare_partial_reduce_scalers|has_unpack_to_dest_fp32|dfb_unpacks_to_dest|kernel_lib/common_types.hpp`)
  in code outside kernel_lib on the branch, .md files excluded, appear only in:
  `ttnn/ttnn/bringup/rms_norm_ttnn/{kernels/rms_norm_ttnn_compute.cpp, kernels/rms_norm_ttnn_reader.cpp, rms_norm_ttnn_program_descriptor.py}`,
  `ttnn/ttnn/operations/examples/reduce_block/*`, `tests/ttnn/unit_tests/operations/examples/test_reduce_block.py`,
  `ttnn/ttnn/operations/toy_reduce_partial/*`, `ttnn/ttnn/operations/toy_variance/*`, and `mhc_pre_ttnn/kernels/mhc_pre_compute.cpp` (comment only).
  The examples and toys are helper-library content (first added by d21a2dab35d / 033c3e855cd) and are not on main.
- No stock native op under `ttnn/cpp/ttnn/operations` and no other model's fork uses the new API.
- `ttnn.bringup.rms_norm` is also used by mimo_v2_6_d_p(_2x2), glm53_flash_d_p, hy4_preview_d_p, xing40_a4b_d_p and models/demos/common, so a fork-local fix covers them too.
- DS4.1's other kernel_lib users, all on main's API: `indexer_score/compute_indexer_score.cpp:791` `reduce<MAX, REDUCE_ROW, ..., BulkWaitBulkPop>`;
  `mhc_pre_compute.cpp:990,1301,1425` `reduce<MAX/SUM, ..., WaitAndPopPerTile, INPUT_AND_OUTPUT[, Accurate]>`; `embedding/.../tilize_chunked*.cpp`
  `tilize<..., NoReconfigure>` (Fast default); sdpa writers use `prepare_reduce_scaler` (on main).

## 4. Minimal set the DS4.1 default path needs

- **From the 6 edited files, only rms_norm_ttnn needs anything.** To compile, its kernels need: the `ReduceAlgorithm` enum and
  template slot, the `ReducePartialScaler` type and trailing argument, `Accumulate::at_last` / `with_reload` / `AccumulateReloadMode`,
  `prepare_reduce_mask` and `prepare_partial_reduce_scalers`. At runtime on DS4.1 shapes (inferred, not traced per core) it runs
  `reduce_accumulate_via_add` for SUM, BulkWaitBulkPop, aligned (`none()`), either as one chunk or as cross-call Accumulate with the
  CopySeedSfpuAdd reload at fp32 DEST. Everything else is unused on DS4.1's default path: streaming, no-pop, row_stride, direct AVG,
  SCALAR, the partial mask and scaler paths, Skip, reduce_mean, FoldViaAdd / CopySeedUniform / CopySeedZeroPair, and all tilize edits.
- About 350 lines of the .inl (the BulkWaitBulkPop + Accumulate + CopySeedSfpuAdd/CopySeedPairs subset of `reduce_accumulate_via_add`)
  plus ~30 lines of types are enough. They can live in a fork-local header such as
  `ttnn/ttnn/bringup/rms_norm_ttnn/kernels/rms_norm_reduce_local.hpp`. The fork already does this: `rms_norm_local::accumulate_reduce_block`
  and `transform_in_place` were reinstated locally when the helper library retired them. The fork's partial paths can keep using
  local copies of the two dataflow helpers, or be cut for DS4.1, which only has aligned widths.
- **Out of the 6-file scope but blocking too:** rms_norm_ttnn includes the new `kernel_lib/tilize_helpers_dataflow.hpp`
  (`read_sticks_for_tilize`), and mhc_pre_ttnn includes the new `kernel_lib/matmul_block_helpers.hpp`. Both are files added by the
  helper library (033c3e855cd) that are not on main. They need the same decision: vendor them into the forks or upstream them.

## 5. Conflicts with current origin/main

- 3-way merge of each of the 6 files (base d8954a394ca, branch, origin/main 6a35d55466d) with `git merge-file` on scratch copies:
  **0 conflicts in all 6.** #66404's hunks (`sfpu_defers_accumulator`, `fold_deferred_accumulator`, `defer_acc` guards) land next to the
  branch's `scaler_idx` edits in the ROW and COL loops and coexist.
- Risk 1: if the branch's or the helper branch's file is copied instead of merged, #66404 (the SFPU MAX/MIN Accumulate fix) is reverted.
- Risk 2: #57717 rewrites the same 4 reduce files (+1247/-613 plus a new `reduce_types.hpp`). Any separate PR of the branch's reduce
  version will conflict with it heavily, and the two APIs cannot both land.

## 6. Suggested PR order

1. **DS4.1 mainline PR leaves main's kernel_lib untouched.** Revert the 6 files to origin/main (rows 8, 13 and 14 need nothing else).
   Vendor the rms_norm subset (rows 1, 2, 4, 5, plus 6, 10 and 11 or a simplification of them) into a fork-local header. Repoint
   `accumulate_reduce_block` and the reader at it. Re-run the rms_norm fork tests, including the DS41 cases, and the DS4.1 norm
   tests. Handle tilize_helpers_dataflow (rms_norm) and matmul_block_helpers (mhc_pre) the same way, or by their own upstream PRs.
2. **Helper-library features go upstream through #57717** (then #58548, the host reduce planner), owned by the helper-library team,
   not by this model PR. The tilize guards (rows 13 and 14) can be a small separate helper-library PR if they are wanted. They are
   generic but not needed by DS4.1.
3. **When #57717 merges:** port rms_norm_ttnn from the local copy to kernel_lib's TileSum API (`ReduceAlgorithm::TileSum`,
   `ReducePartialMode`, `prepare_reduce_auxiliary_tile`, `at_last` / `with_reload`, `CopySeedSfpuAdd`) and delete the local header.
   Then rebase llk_helper_library and model_bringup so the branch's kernel_lib matches main again. The rebase-bringup skill's flow
   assumes llk_helper_library and must pick up #66404 at that point.

Alternative to step 1: hold DS4.1's mainline until #57717 lands, then port rms_norm straight to it, with no fork-local copy.
That is cleaner, but the timing depends on #57717 (open since 2026-11, last updated 2026-11-20).

## 7. What was not verified

- No build or device run. "Codegen identical with defaults" and "Accumulate behaviour unchanged for main's reduce_rm.cpp" come from
  reading the code.
- Whether each DS4.1 norm call takes AccumulateViaAdd and more than one W chunk depends on the rms_norm descriptor's per-core
  split (`wt_per_core`, `wt_chunk`, `num_w_chunks`). This was inferred from the widths in the fork's DS41 test cases, not traced.
- The tilize static_asserts were checked against the tilize, transpose_wh and reshape_view factories only. concat
  untilize_retilize, welford_groupnorm_sharded_v2 and the quasar conv/tilize kernels were not traced.
