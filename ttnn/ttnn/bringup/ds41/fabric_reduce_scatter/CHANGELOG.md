# ttnn.bringup.ds41.fabric_reduce_scatter

- Origin: copied from the native op `ttnn/cpp/ttnn/operations/fabric_reduce_scatter` (NC.2; it stays, with its Python package ttnn/ttnn/bringup/fabric_reduce_scatter_ttnn, for glm53_flash_d_p). The load-time plan is `ttnn.bringup.ds41.fabric_reduce_scatter_prepare` (was the package's prepare()) @ `0ecfeeca7c5`
- Made for: deepseek_v41_flash_d_p DS.3

Mechanical copy changes (fork_op.py): C++ namespace `ttnn::operations::bringup::ds41`, CMake target `ttnn_op_bringup_ds41_fabric_reduce_scatter`, kernel paths and includes pointing at this folder, Python prefix `ttnn.bringup.ds41.`.

## Changes

### Moved into ttnn/ttnn/bringup/ds41 (DS.3)
- What: the copy (fork_op.py), bound as `ttnn.bringup.ds41.*` with the bind_function namespace `ttnn.bringup.ds41.`. Removed: The no-op keyword arguments `cache_descriptors` / `program_hash` / `prepared` and their refusals; the program_hash inspection record (`descriptor_cache_entries`, FabricReduceScatterDescriptorEntry). The binding `prepare` is named `fabric_reduce_scatter_prepare`. The C++ API moved to `ttnn::bringup::ds41::` (the source's `namespace frs = operations::fabric_reduce_scatter` would have bound the copy to the native op's device operation). Kept: `scheme`, `placement`, `topology`, `exact_fp32_add`, `output`, `scratch_tensor` (DS.2's capture did not see this op: the alias's name was `ttnn.fabric_reduce_scatter`; the next capture will).
- Why: OWNER 2026-12-03, every custom op DeepSeek-V4.1 Flash uses lives in ttnn/ttnn/bringup/ds41, cleaned of what it does not use (DS.1 B2-B5).
- Bit identity: test_cross_branch at 5120 vs bt_cc1_5120, 0 of 91 entries differ (results/DS.3_report.md).
- Needed by: deepseek_v41_flash_d_p DS.3
- Files: the whole folder; history before the move: git log of `ttnn/ttnn/bringup/fabric_reduce_scatter_ttnn`.
