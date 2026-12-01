# topk_large_indices (fork)

- Source: `ttnn/cpp/ttnn/operations/experimental/topk_large_indices`
- Source SHA: `df92663a019f3d26e807fc780f73a6b78a5423ea`
- Python: `ttnn.bringup.*` (was `ttnn.experimental.*`)
- Forked for: deepseek_v41_flash_d_p DS41-151
- Used by: deepseek_v41_flash_d_p (tt/indexer.py, INDEX_TOPK_OP)

Mechanical fork changes (fork_op.py): namespace `ttnn::operations::bringup`, CMake target `ttnn_op_bringup_topk_large_indices`, kernel paths and includes pointing at this folder, Python prefix `ttnn.bringup.`.

## Changes

<!-- One entry per change, newest last:
### <short title>
- What: the change, and the switch or argument that turns it on (default = source behaviour).
- Why: the symptom it fixes or the feature it adds.
- Needed by: <model> <task>
- Files: <paths inside this folder>
-->

### Upstream's split LLK (#62035 / #62488 / #62411), with the fork's own LLK copy
- What: the op's code as of upstream f59dc7fe77d, 82a48165b8a, 47ca7fb46b6 and 416ff2dfd8e (not yet on this branch's
  base): fused macros at K' 1024 and 2048, the row split across MATH and PACK and across core pairs, `dram_read_noc`.
  The four top-k LLK headers those commits change are copied verbatim into `device/kernels/llk/` (`topk_xl.h` from
  tt_metal/hw/inc/api/compute/experimental, `llk_math_eltwise_unary_sfpu_topk_xl.h` from the Blackhole llk_api,
  `ckernel_sfpu_topk_xl.h` and the new `ckernel_sfpu_topk_xl_split.h` from tt-llk), clang-format off, their includes
  pointed at the copies; compute.cpp includes `llk/topk_xl.h`. No option: the fork has no other user.
- Why: DeepSeek-V4.1's candidate blocks' top-k (k 2048) 182 -> 138 us (2x2) and 279 -> 166 us (8x4) on one p150b.
- Needed by: deepseek_v41_flash_d_p DS41-151
- Files: device/ (all), topk_large_indices_nanobind.cpp, device/kernels/llk/*.h, CMakeLists.txt (kernels *.h)

### K' 512 rows past one fused segment on the split segmented body
- What: compute_body_mode takes the fused segmented body from K' 512 (rows past 32 chunks fell back to Classic);
  split_whole_rows refuses long rows only at K' 1024; the accumulator CB is made for K' 512; compute.cpp's
  reduce_split_segmented_row and split_segments take K 512; the LLK copy's `_topk_large_indices_move_segment_result_`
  is templated on K (result tiles 2 * ceil(K / 1024): K 512 tiles 0, 1 -> 2, 3). Default behaviour (no option).
- Why: DeepSeek-V4.1's index top-k (k 512 over the compressed keys): 512 x 27648 596 -> 337 us, 512 x 55296
  1190 -> 675 us, 160 x 262144 (8x4 at 1M) 2256 -> 954 us on one p150b.
- Needed by: deepseek_v41_flash_d_p DS41-151
- Files: device/topk_large_indices_program_factory.cpp, device/kernels/compute.cpp,
  device/kernels/llk/ckernel_sfpu_topk_xl.h, device/kernels/llk/llk_math_eltwise_unary_sfpu_topk_xl.h

### DeepSeek-V4.1 model cases
- What: tests/cases.py, reference.py, test_topk_large_indices.py: one random-input case per captured call (2x2,
  rung last: index top-k 512 over 27648 / 55296, candidate blocks 2048 over 6912), the values the ids point at vs
  torch's top-k position by position, ids distinct and in range, sentinels, determinism. 3 / 3 pass; one id
  corrupted by hand fails them.
- Needed by: deepseek_v41_flash_d_p DS41-151
- Files: tests/cases.py, tests/reference.py, tests/test_topk_large_indices.py

### Galaxy 8x4 sizes and the stock-op comparison (no op change)
- What: tests/unit/test_stock_identity.py runs fork and stock on the same input at DeepSeek-V4.1's 8x4 per-chip calls
  (160 rows: 28160 / 56320 keys k 512, 7040 blocks k 2048, and the 1M widths 522240 / 1044480 / 130560) and the 2x2's:
  the same values position by position (31 / 31 pass), ids differ only between tied bf16 keys (README "Ties"). The
  op needed no change at 8x4 sizes. tests/unit on one Galaxy p150b: 217 / 218 pass; the one other is upstream's
  production perf band (test_upstream_split.py prefill 0.848 ms, band 0.887-0.905: faster than the band).
- Why: P.13 asked for the 8x4 sizes and a fork-vs-stock selection check.
- Needed by: deepseek_v41_flash_d_p P.13 (galaxy 8x4)
- Files: tests/unit/test_stock_identity.py, README.md

### Upstream sync to source @ `107f838f379` (2026-11-05): full sync, is_allocated(), the split LLK race fix (#62675)
- What: the fork already carried #62035 / #62488 / #62435 / #62411 (`416ff2dfd8e`), which are now upstream; so the
  base is fork_op.py's mechanical copy of the source @ `416ff2dfd8e` (= the code the fork carried), upstream the same
  copy @ `107f838f379`, ours this fork. For the fork's LLK copies (`device/kernels/llk/`) the same 3-way merge of each
  upstream header @ `416ff2dfd8e` -> `107f838f379`. Everything merged clean, no conflicts. Taken:
  - `19da1202a49` #62567: `buffer() != nullptr` -> `is_allocated()` in validation (device/topk_large_indices_device_operation.cpp);
  - `19443882604` #62675 (bug fix, #62561) into `llk/ckernel_sfpu_topk_xl_split.h`: in the MATH / PACK row split, the
    stage-6 merge of chunk c - 1 stores into the survivor bank that MATH's next step (chunk c's stage-2 transposes, or
    chunk 2's copy after the paired head) works in; the merge now takes MATH's next token first (`take_next`), so a late
    MATH can no longer race it (upstream: 12 wrong K' 512 cases under TT-NOP delays; K' 1024 with longer delays);
  - `ab31699e992` #60881: comment only in `llk/topk_xl.h` (`copy_tile_init` -> `copy_init`).
  The fork's K' 512 segmented-body extension (templated `_topk_large_indices_move_segment_result_`, compute.cpp's
  segmented path) merged clean; it goes through the same `pack_slot` / `sfpu_step` paths the fix changes.
- Behaviour: a correctness fix of a timing race (results change only where MATH ran late, which gave wrong top-k ids);
  one more MATH token wait per merge, expected to cost little. To re-check: tests/unit (incl. test_upstream_split.py
  perf band) and the DeepSeek-V4.1 model cases (index top-k k 512, candidate blocks k 2048).
- Files: device/topk_large_indices_device_operation.cpp, device/kernels/llk/ckernel_sfpu_topk_xl_split.h, device/kernels/llk/topk_xl.h

### API port after rebase onto d8954a394ca: SFPU index tracking off at the kernel's end; programs bound to their mesh (2026-11-30)
- What: compute.cpp's body is `topk_main()`; `kernel_main()` runs it, then `PACK((ckernel::sfpu::_init_sfpu_config_reg()))`
  (SFPCONFIG(0, 0xF, 1): SFPU_CONTROL back to its reset value, index tracking off). PACK finishes last, after every
  SFPU instruction of the op. The program factory takes main's #63526 binding: `CreateProgram(*input.device())`,
  `mesh_buffer().address()` instead of `buffer()->address()` (same values). No option: the outputs are unchanged.
- Why: DS41-416. The unfused bodies (Classic, and this fork's K' 512 segmented body) enable SFPU index tracking
  (SFPU_CONTROL bit 2, `_sfpu_load_config32_(0xF, 0x0, 0x4)` in their init) and never clear it. Since the rebase the
  next program on those cores inherits it. deepseek_v41_flash_d_p's re-index layers (24 / 28 / 32 / 36) run this op
  (k 512 over 10240+ keys) last on their cores before the layer's moe_head. The head's FIRST call then routed 1-3 of
  5120 rows to other experts, differently run to run; its own repeats were identical. The model was not deterministic
  (P1.1 test_determinism max |diff| 1.95 on the final hidden).
- Measured (8x4, 40 layers, resident model): before, 4 / 4 sequences differ (2 chunks x 3 runs x 2 prompts, chunk
  5120). With any stock compute op after this op on the same cores (ttnn.add, ttnn.typecast, stock
  topk_large_indices FusedEndToEnd or FusedSegmented k 1024) or this fork at k 1024: bit-identical. This fork at
  k 512 after it: not. The fix: 4 chunks x 3 runs x 2 prompts bit-identical (states too), the K' 512 segmented body
  kept. Not the cause, tried on the way: the main LLK sync of `kernels/llk/` (3-way merge 107f838f379 -> d8954a394ca,
  clean, still nondeterministic; reverted) and program binding alone.
- Needed by: deepseek_v41_flash_d_p P1.1 (DS41-415 / DS41-416)
- Files: device/kernels/compute.cpp, device/topk_large_indices_program_factory.cpp

### Port of the entries above to model_bringup (MB.P1A)
- What: the batching branch's P1.1 changes to this fork (a4a2644508b), brought over unchanged: the fork files were
  identical on both branches (the code hunks applied cleanly).
- Why: model_bringup has the same rebase onto d8954a394ca and the same breaks (DS41-409 / DS41-411 on this branch).
- Needed by: deepseek_v41_flash_d_p MB.P1A (model_bringup Phase 1 step 1)
- Run: the MB.P1A gate (test_determinism, 40 layers, chunk 5120), which builds the fork's kernels.

### Upstream sync to source @ `d8954a394ca` (2026-12-01): full sync; main's LLK replaces the fork's LLK copy
- Base: fork_op.py's mechanical copy of the source @ `107f838f379` (the last sync; no skipped commits; its source equals
  main's merge-base `b7856ed3d30`'s), upstream the same copy @ `d8954a394ca` (= this branch's source, `git diff
  d8954a394ca HEAD -- <source>` empty). Copies made with fork_op.py's rewrite / isolate_namespaces on a `git archive`
  of each SHA under /tmp (DS41-419). git merge-file per file: device_operation.cpp, device_operation_types.hpp (#63855,
  #67012 already in by hand: merged identical), program_factory.cpp / .hpp clean, compute.cpp one conflict (below).
- Taken:
  - `de69037d3a0` #63538: a split row of at most 32 chunks joins its halves FUSED ([bf16 value | u16 stamp], row-global
    stamps: `keep_fused` through reduce_fused_row / reduce_segmented_row / reduce_split_segmented_row / sfpu_segment,
    `merge_landed_fused_survivor`), so tied keys keep the one-core order (behaviour change, see below);
  - `7871858bbf0` #66654: the row assignment uses the physical width; a new scalar valid_length rewrites only the
    common args (host);
  - `a06f7c42416` #63526, `d2ec50872cf` #63855, `eaaac823501` #67012: already in (P1.1 / af502ce8db0), identical.
- The LLK: `device/kernels/llk/` (4 headers, 6.4k lines, copies of the LLK @ `107f838f379` with one K' 512 change)
  deleted; compute.cpp includes main's `api/compute/experimental/topk_xl.h` (main's LLK @ `d8954a394ca`: #65764 TopK
  cleanup, #64252, #63389 / #63390 ADDR_MOD_6 / 7 invariants, #67131, #62675 already in). The one routine main still
  hard-wires to K 2048 (`llk_math_eltwise_unary_sfpu_topk_large_indices_move_segment_result_at_split`, static_assert
  K == 2048) is `device/kernels/topk_segment_move.h`: `fork_topk_large_indices_move_segment_result_at_split<K>` calls
  main's for K 2048 and, for K 512, main's body with result_tiles = 2 * ceil(K / 1024) (tiles 0, 1 -> 2, 3), under the
  same ADDR_MOD_7 (zero) / ADDR_MOD_0 (+2 rows) state main's K 2048 move relies on in the pack_row epilogue.
- Conflict: compute.cpp reduce_split_segmented_row's signature (upstream added `keep_fused`, the fork widened the
  static_assert to K 512): both kept. So the K' 512 split segmented body also takes #63538's fused join when a split
  row's searched width is <= 32 chunks (a scalar / tensor valid_length on a long physical row); checked below.
- Kept: the K' 512 segmented body (compute_body_mode / split_whole_rows / acc CB / compute.cpp), DS41-416's SFPU config
  reset at the kernel's end (main's kernel has none). Grep after the merge: no prim::bringup::, bringup::bringup,
  experimental::topk_large_indices.
- Behaviour: the same values position by position everywhere; the ids of TIED keys change order on split rows of at
  most 32 chunks (#63538: now the one-core order). DeepSeek-V4.1 tests/test_topk_resync.py (8x4 held mesh, the model's
  call form on 110 cores, 23 cases, rows 160 / 256): all pass torch's selection, chips equal, repeats bit-identical
  before and after; 13 of 23 bit-identical with the pre-sync fork (every row past 32 chunks: the K' 512 body and its
  move unchanged), the 10 that differ are exactly the cases with split rows of <= 32 chunks (k 512 valid_length 1536 /
  9000 / 10240 / 16384, width 16384, k 2048 7040 / 12000); rows of identical tied values now all list row 0's ids
  (split and whole rows); k 2048 bit-identical with the stock op at every case. Device a call unchanged (0.054 ->
  0.062 ms on the 3-chunk split case, others within +-0.003 ms).
- Needed by: deepseek_v41_flash_d_p P1.6c (OWNER 2026-11-30 Phase 1 step 6)
- Files: device/kernels/compute.cpp, device/kernels/topk_segment_move.h (new), device/kernels/llk/* (deleted),
  device/topk_large_indices_program_factory.cpp / .hpp, README.md

### Brought to model_bringup (2026-12-01, deepseek_v41_flash_d_p MB.P9)
- What: the batching branch's Phase 1 step 6c for this fork (8e204ab8c6c), brought to model_bringup in MB.P9's one
  batch (OWNER 2026-11-30 Phase 1 step 9): the entries above taken as is (main's LLK replaces the fork's copy).
- Why: one fork state on both branches (op maintenance only; the single-request path runs the same op code at 8192).
- Needed by: deepseek_v41_flash_d_p MB.P9 (model_bringup)
- Checked: tests/test_topk_resync.py on the held mesh; the MB.P9 gate.
