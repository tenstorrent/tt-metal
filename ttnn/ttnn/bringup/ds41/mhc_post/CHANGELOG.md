# ttnn.bringup.ds41.mhc_post

- Origin: copied from the legacy flat fork `ttnn/ttnn/bringup/mhc_post_ttnn` (it stays for glm53 and xing40); C++ only @ `0ecfeeca7c5`
- Made for: deepseek_v41_flash_d_p DS.3

Mechanical copy changes (fork_op.py): C++ namespace `ttnn::operations::bringup::ds41`, CMake target `ttnn_op_bringup_ds41_mhc_post`, kernel paths and includes pointing at this folder, Python prefix `ttnn.bringup.ds41.`.

## Changes

### Moved into ttnn/ttnn/bringup/ds41 (DS.3)
- What: the copy (fork_op.py), bound as `ttnn.bringup.ds41.*` with the bind_function namespace `ttnn.bringup.ds41.`. Removed: The Python builder (mhc_post.py, mhc_post_program_descriptor.py, __init__.py), the `_mhc_post_ttnn_program_descriptor` binding, the generation documents, the goldens, other models' cases, and the unit tests that need the builder (test_mhc_post, cpp_parity, dataflow_knobs, perf, streams). Left: `comb_transposed=False`, the non-fast / v2=False arms (a later cleanup: DS41 always passes fast=True, v2=True).
- Why: OWNER 2026-12-03, every custom op DeepSeek-V4.1 Flash uses lives in ttnn/ttnn/bringup/ds41, cleaned of what it does not use (DS.1 B2-B5).
- Bit identity: test_cross_branch at 5120 vs bt_cc1_5120, 0 of 91 entries differ (results/DS.3_report.md).
- Needed by: deepseek_v41_flash_d_p DS.3
- Files: the whole folder; history before the move: git log of `ttnn/ttnn/bringup/mhc_post_ttnn`.

### tail_v2 / roots_beyond (deepseek_v41_flash_d_p MP.2)
- What: opt-in `tail_v2` (needs fast, v2, norm_weight) shortens the call's tail: (1) each column's y collapse runs in
  the mix's DEST window: the pre-block tile over DEST 0 after both halves and ymix on the fp32 X' rounded on the SFPU
  as the packer rounds (nearest, ties away: magnitude + 0x8000, low half cleared), instead of a second window that
  re-unpacked the packed bf16 X' tiles; (2) the units split in reverse grid order (the last blocks on the cores whose
  reads land last, DS41-509; the remainder's one-unit cores there too); (3) with one rooted row a root, each unit's
  partial goes into its root's cb_part page b (NoC write + barrier) and then increments the root's flag word b
  (cb_pflag); the root clears its flags at start and arms every unit owner (semaphore SEM_ARM, one increment a unit;
  a unit core waits for its count before its first partial); the root's reader pushes the partials in block order as
  their flags are set and the compute sums them in groups (8, then up to 7 a DEST window, sum_into0<G>: the same
  left-to-right fp32 order as add_tiles one at a time); otherwise the DRAM scratch path as before; (4) the root's
  compute writes the row's rstd as the units' rstd tile (lane broadcasts of the norm column) and the reader sends
  its first 1 KB straight from cb_nrs (no per-unit word layout on the units); the hc's rows_to_soa runs in a second
  window on a copy of the summed row (cb_rowc), after the rstd went out. Opt-in `roots_beyond` (needs tail_v2): the
  rows' roots may sit on the free cores of the device grid's column past max_grid (and spare cores of max_grid), one
  row a core, as many rows as there are such cores (the rest keep their unit-core root).
- Why: MP.1's probe (DS41-509): after the units' data the [256, 5120] call spent ~24 us in the root chain (DRAM
  partial reads 1.8, the 27-partial sum 7.4, the rstd layout 2.1, the root core's Sinkhorn before its own norm) and
  ~4 us a column in the mix.
- Measured (8x4, FABRIC_2D_TORUS_XY, device profiler, slowest chip, median of 6; models/demos/deepseek_v41_flash_d_p/
  tests/perf/test_mp2_mhc_post_tail_probe.py): [256, 5120] ffn 156.1 -> 137.1 us, attn (feed) 209.6 -> 198.2;
  [160, 5120] ffn 101.7 -> 94.2, attn 137.0 -> 126.0; roots_beyond off: 138.5 / 198.6 / 94.5 / 125.9.
- Bit identity: every output (X', stats, hc, y, feed_output) equal to the call without tail_v2 at 10 shapes x 3
  repeats (models/demos/deepseek_v41_flash_d_p/tests/test_mhc_post_tail.py on the model's resident mesh; no fork unit file
  yet: the optests role adds the fork's random-input case).
- Core map: matmul only on the unit cores (unchanged count, <= 110 = max_grid); roots past the cap run no matmul
  (sum, rstd, Sinkhorn); ports unchanged.
- Needed by: deepseek_v41_flash_d_p MP.2 (setting MHC_POST_TAIL).
- Files: mhc_post_ttnn.{hpp,cpp}, mhc_post_ttnn_nanobind.cpp, device/mhc_post_stats_device_operation.{hpp,cpp},
  device/mhc_post_stats_program_factory.cpp, kernels/mhc_post_stats_{compute,reader,writer}.cpp,
  models/demos/deepseek_v41_flash_d_p/tests/test_mhc_post_tail.py (the bit-identity test).
