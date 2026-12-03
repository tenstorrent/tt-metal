# MN.1: DS4.1 standalone on main's kernel_lib and LLK (fix.1)

Owner 2026-12-02: DS4.1's forks and native ops use nothing the llk_helper_library branch added to kernel_lib or the
LLK; kernel_lib/* and tt_metal LLK files untouched; bit-identical.

## What moved where
| Was (branch-only API) | User | Now |
|---|---|---|
| kernel_lib reduce `ReduceAlgorithm::AccumulateViaAdd`, `Accumulate::at_last` / `with_reload`, `AccumulateReloadMode::{CopySeedSfpuAdd, CopySeedPairs}` (reduce_helpers_compute.inl `detail::reduce_accumulate_via_add`) | rms_norm_ttnn compute | `ttnn/ttnn/bringup/rms_norm_ttnn/kernels/rms_norm_reduce_local.hpp` (`rms_norm_reduce::accumulate_via_add`, ~150 lines: the BulkWaitBulkPop / REDUCE_ROW SUM / carry subset); ReduceTile = main's `reduce<>` + `Accumulate::at` |
| `ReducePartialScaler`, `prepare_reduce_mask`, `prepare_partial_reduce_scalers` | rms_norm_ttnn compute / reader | removed (partial-width branch; DS4.1 widths are multiples of 32): kernel static_assert, Python ValueError; BAND scheme unaffected |
| kernel_lib/tilize_helpers_dataflow.hpp `read_sticks_for_tilize`, `write_sticks_after_untilize` | rms_norm_ttnn reader / writer | `ttnn/ttnn/bringup/rms_norm_ttnn/kernels/rms_norm_sticks_local.hpp` (TILE granularity) |
| kernel_lib/matmul_block_helpers.hpp `compute_kernel_lib::matmul_block` | mhc_pre_ttnn compute (project_block) | direct `ckernel::matmul_block_init` / `ckernel::matmul_block` / `pack_block` (as the MoE kernels do), same calls and order |
| LLK `_llk_pack_untilize_configure_addrmod_` with #59149's PACR slots (main sets other values) | ckv_bfp4 compute (fork and native ckv_bfp4_rows) | `ckv_rows_pack::configure_addrmod()` in the kernel: ADDR_MOD_0/1/2 with the same values |

## Survey (item 4)
Every fork under ttnn/ttnn/bringup and the branch-added native ops: no other kernel / host file names a symbol main
lacks (identifiers added by the 6 edited kernel_lib files, the 37 branch-only kernel_lib files, the pack-untilize LLK
additions; no `reduce<` with more than 8 template arguments). Listed, not changed: the sdpa fork's sparse readers /
writers include the stock `operations/pool/device/kernels/experimental_device_api.hpp`, which the helper library
migrated onto kernel_lib/local_copy_helpers_dataflow.hpp; the names used (`experimental::read_with_state`, ...) exist
on main in that same header, so this is a stock header, not a branch dependency. DS4.1's other kernel_lib includes
(mcast/, eltwise/, dest_helpers, l1_helpers, untilize_helpers, tilize / reduce helpers' main API) are on main.

## Gate
`gate MN.1 --check`: PASS (331 s, 1 device open, 1 model load). cross_branch_mismatch_5120 = 0 of 91 compared vs
mb_cl1_5120, repeat mismatch 0; every determinism_max_abs_diff* = 0.0; contract_checks_failed* = 0.
