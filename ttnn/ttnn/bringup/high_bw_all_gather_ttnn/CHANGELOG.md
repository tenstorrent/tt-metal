# high_bw_all_gather_ttnn (fork)

- Source: `ttnn/cpp/ttnn/operations/experimental/high_bw_all_gather`
- Source SHA: `6db7958e210451b1b2530ba9ef2c1ff613e16107`
- Python: `ttnn.bringup.*` (was `ttnn.experimental.*`)
- Forked for: deepseek_v41_flash_d_p PB.6L
- Used by: deepseek_v41_flash_d_p

Mechanical fork changes (fork_op.py): namespace `ttnn::operations::bringup`, CMake target `ttnn_op_bringup_high_bw_all_gather_ttnn`, kernel paths and includes pointing at this folder, Python prefix `ttnn.bringup.`.

## Changes

<!-- One entry per change, newest last:
### <short title>
- What: the change, and the switch or argument that turns it on (default = source behaviour).
- Why: the symptom it fixes or the feature it adds.
- Needed by: <model> <task>
- Files: <paths inside this folder>
-->

### Row range: gathered_dim_start
- What: option `gathered_dim_start` (default None = the stock prefix, the stock program): each rank moves its local
  range [start, start + gathered_dim_size / ranks) to the same range of its fixed output slot. The chunk walk adds
  the range's first page to every page it visits (`ChipShardGeometry::first_valid_page`, read from a 9th geometry
  common arg), behind the kernel define `HBAG_FIRST_PAGE`, absent when the option is off; the host adds the arg and
  the define only then and hashes the option's presence (its value is a runtime arg). The pages of a fabric chunk
  stay in one DRAM bank (start + p + k x banks). Validation: needs gathered_dim_size, an interleaved input, no
  prefix tensor, the range within the local rows. Also dropped the copied `ttnn::experimental::bringup` using-alias
  (it named the source's namespace and did not build).
- Why: a 1M history item takes ~2.8 ms on the gather column, longer than any compute phase it hides beside (~1.8 ms);
  in pieces of ~1 ms it hides (deepseek_v41_flash_d_p PB.6L).
- Needed by: deepseek_v41_flash_d_p PB.6L
- Files: high_bw_all_gather.hpp/.cpp, high_bw_all_gather_nanobind.cpp, device/high_bw_all_gather_device_operation.cpp,
  device/high_bw_all_gather_device_operation.hpp, device/high_bw_all_gather_device_operation_types.hpp,
  device/high_bw_all_gather_fabric_factory.cpp, device/kernels/fabric/fabric_all_gather_chunk_walk.hpp,
  device/kernels/fabric/fabric_all_gather_common.hpp, tests/unit/test_range_gather.py

### Upstream sync to source @ d8954a394ca
- What: full sync (rebase-bringup skill section 3) from the effective base 6db7958e210 (the fork's Source SHA; no
  skipped commits) to main d8954a394ca. Mechanical copies of the source at both SHAs (fork_op.py, `--name
  high_bw_all_gather_ttnn`), 3-way `git merge-file` per file. Taken: #66143 (a non-interleaved input: the link workers
  read the own shard page by page and the senders of one direction write it to the local output; no local copy cores,
  the conversion path and its blocks-converted semaphores removed; the interleaved path unchanged), #64389
  (`GetFabricConfig(*mesh_device)`), #63526 / #67012 (already in the fork by hand since the rebase: header moves).
  `tests/source.yaml` upstream_sha moved. Main's source equals the branch HEAD's (no carried source fix, DS41-421).
- Conflicts: one file, device/high_bw_all_gather_fabric_factory.cpp (3 hunks): upstream dropped the reader's and the
  copy writer's `local_copy_core` / `blocks_converted_semaphore` lambda parameters next to the fork's
  `range_defines`; resolved as upstream's lambdas plus the fork's `range_defines` (`.defines` on reader, sender and
  copy writer). Kept: `gathered_dim_start` (HBAG_FIRST_PAGE, geometry [+8]) unchanged. Grep: no new
  `prim::bringup::` beyond the fork's own prim namespace, no `bringup::bringup`, no `ttnn::experimental::bringup` alias.
  No `max_grid` to drop (the fork never had one; the Phase 1 plan's "drop max_grid" is moot).
- Behaviour: the model's calls (interleaved ROW_MAJOR records) unchanged, bit-identical: tests/unit/test_range_gather.py
  and the model's tests/test_hbag_resync.py (1M item, 16,256 rows a chip, pieces, whole grid and gather column, 3
  repeats) exact vs torch; default == stock prefix. A non-interleaved input without a start now takes upstream's
  link-worker own-shard write (faster per #66143; a start is still refused there).
- Needed by: deepseek_v41_flash_d_p P1.5d
- Files: device/high_bw_all_gather_device_operation.cpp, device/high_bw_all_gather_fabric_factory.{cpp,hpp},
  device/kernels/fabric/*, high_bw_all_gather_nanobind.cpp, tests/source.yaml, README.md
