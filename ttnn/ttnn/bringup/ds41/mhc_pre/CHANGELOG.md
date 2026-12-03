# ttnn.bringup.ds41.mhc_pre

- Origin: copied from the legacy flat fork `ttnn/ttnn/bringup/mhc_pre_ttnn` (it stays for glm53 and xing40); its `mhc_pre_xing` / `mhc_pre_xing_pack` entries are this copy's `mhc_pre` / `mhc_pre_pack`; C++ only @ `0ecfeeca7c5`
- Made for: deepseek_v41_flash_d_p DS.3

Mechanical copy changes (fork_op.py): C++ namespace `ttnn::operations::bringup::ds41`, CMake target `ttnn_op_bringup_ds41_mhc_pre`, kernel paths and includes pointing at this folder, Python prefix `ttnn.bringup.ds41.`.

## Changes

### Moved into ttnn/ttnn/bringup/ds41 (DS.3)
- What: the copy (fork_op.py), bound as `ttnn.bringup.ds41.*` with the bind_function namespace `ttnn.bringup.ds41.`. Removed: The plain mhc_pre (glm53's op: mhc_pre_ttnn.{cpp,hpp}, device/mhc_pre_ttnn_device_operation.*, device/mhc_pre_ttnn_program_factory.*, kernels mhc_pre_{compute,reader,writer}.cpp, perf_instrumentation.hpp, the descriptor binding), the Python builder (mhc_pre.py, mhc_pre_program_descriptor.py, __init__.py), the generation documents, the goldens (tests/golden), the plain op's tests and cases, the Xing4.0 cases (xing_cases.py: xing40's; the DS41 entries are tests/cases.py). The arguments `deepseek` (now: DeepSeek-V4's math whenever the coefficients are computed, i.e. not coefficients_given, exactly as DS41 called it), `clamp_min` / `clamp_max` (Xing only). Left: the kernel's non-DeepSeek (Xing) arm behind MHC_XING_DEEPSEEK undefined, compiled for the coefficients_given program, which runs no coefficient math.
- Why: OWNER 2026-12-03, every custom op DeepSeek-V4.1 Flash uses lives in ttnn/ttnn/bringup/ds41, cleaned of what it does not use (DS.1 B2-B5).
- Bit identity: test_cross_branch at 5120 vs bt_cc1_5120, 0 of 91 entries differ (results/DS.3_report.md).
- Needed by: deepseek_v41_flash_d_p DS.3
- Files: the whole folder; history before the move: git log of `ttnn/ttnn/bringup/mhc_pre_ttnn`.
