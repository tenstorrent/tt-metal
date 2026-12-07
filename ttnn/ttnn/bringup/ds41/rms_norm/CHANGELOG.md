# ttnn.bringup.ds41.rms_norm

- Origin: copied from the legacy flat fork `ttnn/ttnn/bringup/rms_norm_ttnn` (it stays for glm53, hy4, mimo, xing40); C++ only, no Python package @ `0ecfeeca7c5`
- Made for: deepseek_v41_flash_d_p DS.3

Mechanical copy changes (fork_op.py): C++ namespace `ttnn::operations::bringup::ds41`, CMake target `ttnn_op_bringup_ds41_rms_norm`, kernel paths and includes pointing at this folder, Python prefix `ttnn.bringup.ds41.`.

## Changes

### Moved into ttnn/ttnn/bringup/ds41 (DS.3)
- What: the copy (fork_op.py), bound as `ttnn.bringup.ds41.*` with the bind_function namespace `ttnn.bringup.ds41.`. Removed: The Python builder (rms_norm_ttnn.py, rms_norm_ttnn_program_descriptor.py, program_config.py), the package __init__.py, the `_rms_norm_ttnn_program_descriptor` test binding, the generation documents (op_design, op_requirements, l1_ledger, self_reflection, changelog.md, verification reports), the stock-op source tests (tests/source.yaml and its baseline: they test bias / residual / sharded paths DS41 never calls), other models' cases, and the unit tests that need the Python builder or test unused options (cpp_parity, matrix, combine / dataflow knobs, debug, fp32_stats, invalid_audit, pc_in_dest, perf, precision_baseline, ragged_width, residual_output, zone_hashes, the 'test_rms_norm_ttnn' golden). The translator imports ttnn.bringup.ds41._contract. Left: the C++ arms of bias / residual / return_residual_sum / sharded inputs / program_config (woven through the 2.3k-line program factory and kernels; a later cleanup).
- Why: OWNER 2026-12-03, every custom op DeepSeek-V4.1 Flash uses lives in ttnn/ttnn/bringup/ds41, cleaned of what it does not use (DS.1 B2-B5).
- Bit identity: test_cross_branch at 5120 vs bt_cc1_5120, 0 of 91 entries differ (results/DS.3_report.md).
- Needed by: deepseek_v41_flash_d_p DS.3
- Files: the whole folder; history before the move: git log of `ttnn/ttnn/bringup/rms_norm_ttnn`.

### kernel_lib copies (MT.1)
- What: the compute kernel includes ds41/common/kernel_lib/reduce_helpers_compute.hpp and tilize_helpers.hpp (`ckl` = ds41_compute_kernel_lib, which sees main's compute_kernel_lib for the rest); the reader / writer include ds41/common/kernel_lib/mcast/kernel/mcast_args.hpp (ds41_dataflow_kernel_lib::McastArgs). The host keeps main's mcast.hpp (identical but for main's defaulted observers argument).
- Why: OWNER 2026-12-07, self-contained model PR: the ds41 ops must not depend on kernel_lib content that differs from main (ds41/common/kernel_lib/README.md). Same code, same calls in the same order: no behaviour change.
- Needed by: deepseek_v41_flash_d_p MT.1
- Files: kernels/rms_norm_ttnn_compute.cpp, kernels/rms_norm_ttnn_reader.cpp, kernels/rms_norm_ttnn_writer.cpp
