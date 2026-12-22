# Auto review: branch `fplavec/69024-remove-quasar-self-noc-workarounds`

- **Target:** all commits on the branch (one commit, `cc6794705d0`), for issue #69024.
- **BASE:** `da4e8b3b687` (merge-base with `origin/main`).
- **BASELINE:** `cc6794705d0`. The fixes described here were made on top of `cc6794705d0`.
- **Date:** 2026-12-22.

## 1. Summary per reviewer

| Reviewer | Reviews done | How it ended |
|---|---|---|
| 1 | 2 | `NO FURTHER COMMENTS` |
| 2 | 2 | `NO FURTHER COMMENTS` |
| 3 | 2 | `NO FURTHER COMMENTS` |

Totals: 9 issues raised. 4 fixed, 1 rejected, 3 out of scope, 1 closed by test runs with no code change. No unresolved issues.

## 2. All issues raised

### Reviewer 1

- **R1-F1 (medium): a second permute reader still had the workaround.** The row-major blocked permute reader called `copy_via_memmove` on Quasar and `tt_memmove` on Wormhole and Blackhole, with no comment. PR #67099 added that Quasar branch to match the tiled permute reader, which `cc6794705d0` had already changed.
  **Fixed.** The Quasar branch was removed, so Quasar calls `tt_memmove` too: [reader_permute_interleaved_rm_blocked_generic.cpp:183-184](ttnn/cpp/ttnn/operations/data_movement/permute/device/kernels/dataflow/reader_permute_interleaved_rm_blocked_generic.cpp#L183-L184).
- **R1-F2 (low): the Quasar transpose reader still copies with the RISC.** The header of [reader_unary_transpose_wh_sharded_rm.cpp:10-14](ttnn/cpp/ttnn/operations/experimental/quasar/transpose/device/kernels/dataflow/reader_unary_transpose_wh_sharded_rm.cpp#L10-L14) says that a NoC read from a core to itself never completes on Quasar. The reviewer's guess was that this is the same craq-sim defect.
  **Out of scope.** This kernel is written around a RISC copy as a whole (it also invalidates the cache range first) and does not use `local_l1_copy`. To convert it is a kernel rewrite that needs its own tests. The reviewer accepted this reason.
- **R1-F3 (low): duplicated comments in the fill_pad reader.** `cc6794705d0` restored two comment paragraphs that repeated the file header.
  **Fixed.** Both paragraphs were deleted; the code after [fill_pad_sharded_reader.cpp:50-52](ttnn/cpp/ttnn/operations/data_movement/fill_pad/device/kernels/dataflow/fill_pad_sharded_reader.cpp#L50-L52) follows directly. The sentence about the Device 2.0 API in the fill_pad writer was kept, because it existed at BASE.
- **R1-F4 (low): new comment lines said "L1" for Tensix SRAM.**
  **Fixed.** The two comment lines that the changes wrote now say "SRAM": [fill_pad_sharded_writer.cpp:92-93](ttnn/cpp/ttnn/operations/data_movement/fill_pad/device/kernels/dataflow/fill_pad_sharded_writer.cpp#L92-L93) and [writer_update_cache_interleaved_start_id.cpp:125-125](ttnn/cpp/ttnn/operations/experimental/paged_cache/device/kernels/dataflow/writer_update_cache_interleaved_start_id.cpp#L125-L125).

### Reviewer 2

- **R2-F1 (low): the commit message of `cc6794705d0` does not name the row-major blocked permute reader.** This kernel changed under R1-F1. Its Quasar change is also larger than in the other kernels: the copy is now deferred until the write barrier, and each row uses a NoC write or a RISC copy, chosen by alignment.
  **Out of scope for the code.** The review does not commit or amend. The commit message and the PR description must name this kernel. Reviewer 3 made the same note.
- **R2-F2 (low): no evidence in the diff that the changed Quasar paths were tested.**
  **Closed by test runs, no code change.** See section 4. The reviewer accepted the runs and asked that two gaps be stated in the PR description: no emulator run, and `layernorm_distributed` cannot run on Quasar.
- **R2-F3 (low): a comment in an untouched file still mentions the craq-sim `can_post` gate**, at [reader_bmm_tile_layout_in0_sender_padding_metal2.cpp:436-438](ttnn/cpp/ttnn/operations/experimental/quasar/matmul/device/kernels/dataflow/reader_bmm_tile_layout_in0_sender_padding_metal2.cpp#L436-L438).
  **Out of scope.** The comment is about a transfer whose source address equals its destination address, which is a different statement from the removed ones, and the code around the comment is a workaround for a different defect (TEN-4746). The reviewer withdrew the finding.

### Reviewer 3

- **R3-F1 (low): a comment in the paged cache writer contradicted the code.** The comment said that the Quasar branch avoids the uncached `get_read_ptr()` alias, but the same kernel now passes `get_read_ptr()` values to the NoC on Quasar a few lines earlier.
  **Fixed.** The comment now only describes the branch: [writer_update_cache_interleaved_start_id.cpp:151-152](ttnn/cpp/ttnn/operations/experimental/paged_cache/device/kernels/dataflow/writer_update_cache_interleaved_start_id.cpp#L151-L152). The reviewer's guess that the Quasar branch is not needed was tested: with the branch removed, `test_paged_update_cache_legacy_no_override` passed 3 of 3 on Quasar ttsim. The branch was kept, because its removal is not part of issue #69024 and the test ran on ttsim only.
- **R3-F2 (low): one file uses both "SRAM" and "L1".** The new comment lines from R1-F4 say "SRAM", and older lines in the same files say "L1".
  **Rejected.** The author's rule is that new comment text says "SRAM" and that existing comments stay as they are. The "L1" lines are older text from which only the Quasar clause was removed. The reviewer accepted this reason.

## 3. Unresolved issues

No unresolved issues.

Three items need a decision by the owner outside this review:

1. Name the row-major blocked permute reader in the commit message and the PR description (R2-F1).
2. Decide whether to convert the Quasar transpose reader to a NoC read (R1-F2).
3. Decide whether to remove the Quasar branch of the paged cache DRAM write (R3-F1).

## 4. Tests and experiments

All runs used the Quasar ttsim simulator in slow dispatch mode (ttsim-private build of 2026-12-14). Kernels are compiled when a test runs, so each run also compiled the kernel for Quasar. The host libraries in all runs were built from `befd0cac890` plus PR #70838; they were not rebuilt on `da4e8b3b687`.

Runs during the review, with the fixes applied:

| Test | Result |
|---|---|
| Row-major uint8 permute script, shapes (1,2,8,16), (2,3,5,16), (1,1,32,48) | 3 of 3 match torch |
| Same script with the `tt_memmove` call removed for one run | 3 of 3 mismatch, so the script reaches the copy; the call was restored |
| Same script with bfloat16 | Passes, but does not reach the copy (64 B rows match the 64 B DRAM alignment) |
| `test_universal_input_tm_permute.py -k test_permute_uint8_rm_read_alignment` | 15 passed |
| `test_paged_update_cache_legacy_no_override`, final code | 3 passed |
| `test_paged_update_cache_legacy_no_override`, Quasar DRAM-write branch removed (experiment, reverted) | 3 passed |

Runs done on 2026-12-21, before the review, with the same kernel changes as `cc6794705d0` on an older base (`befd0cac890` plus PR #70838), same simulator:

| Path | Test | Result |
|---|---|---|
| fill_pad sharded | `test_fill_pad_sharded_interior_block_core`, row-major bfloat16 | 1 passed |
| DRAM-sharded matmul, main copy | `test_dram_sharded_multishard_block`, bfloat16 | 2 passed, 12 skipped by the test's own size checks |
| DRAM-sharded matmul, Quasar copy | `test_quasar_dram_sharded_matmul_activation`, `test_quasar_dram_sharded_matmul_fp32_partials` | 5 passed |
| DRAM-sharded matmul, llama debug op | `test_matmul_dram_sharded_bank_sized` | 3 passed |
| layernorm interleaved, row-major gamma/beta | `test_layer_norm_with_weight_and_bias_row_major` | 1 passed, 1 failed |
| layernorm sharded, row-major gamma/beta | `test_layer_norm_sharded_uneven_multicore_logical_width_row_major` (one case), `test_layer_norm_sharded_with_weight_and_bias_row_major` | 5 passed, 4 failed |
| softmax, row-major mask | `test_softmax_sharded_non_tile_aligned_width`, row-major bfloat16 | 4 passed |
| permute tiled | `test_permute_4d_whyx_permutations`, bfloat16 | 16 passed |
| layernorm_distributed | `test_layer_norm_post_all_gather_bias_only_matches_torch` | 1 failed |

The 6 failures are host rejections, and they occurred in the same way when the kernel changes were set aside:

- The 5 layernorm failures are the `use_welford=True` cases. The host does not support Welford layernorm on Quasar.
- The layernorm_distributed failure is because the host supports this op on Wormhole and Blackhole only. So the edit in `reader_unary_interleaved_ln_rm_gb_post_allgather.cpp` was not run on Quasar.

Not run: the Quasar emulator, and Wormhole or Blackhole hardware.

## 5. Changed files

Changes on top of `cc6794705d0`:

| File | Lines |
|---|---|
| `ttnn/cpp/ttnn/operations/data_movement/fill_pad/device/kernels/dataflow/fill_pad_sharded_reader.cpp` | 6 deleted |
| `ttnn/cpp/ttnn/operations/data_movement/fill_pad/device/kernels/dataflow/fill_pad_sharded_writer.cpp` | 1 added, 1 deleted |
| `ttnn/cpp/ttnn/operations/data_movement/permute/device/kernels/dataflow/reader_permute_interleaved_rm_blocked_generic.cpp` | 4 deleted |
| `ttnn/cpp/ttnn/operations/experimental/paged_cache/device/kernels/dataflow/writer_update_cache_interleaved_start_id.cpp` | 2 added, 3 deleted |
