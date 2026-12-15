# ttnn.bringup.ds41.high_bw_all_gather

- Origin: forked from stock TTNN `ttnn/cpp/ttnn/operations/experimental/high_bw_all_gather` @ `31ede48ef96f78f0daca0da7d6bae30504e9d0ae`
- Entered as: a fork of the stock op
- Python: `ttnn.bringup.ds41.*` (was `ttnn.experimental.*`)
- Made for: deepseek_v41_flash_d_p NB.1

Mechanical copy changes (fork_op.py): C++ namespace `ttnn::operations::bringup::ds41`, CMake target `ttnn_op_bringup_ds41_high_bw_all_gather`, kernel paths and includes pointing at this folder, Python prefix `ttnn.bringup.ds41.`.

## Changes

### Cleaned to deepseek_v41_flash_d_p's calls
- What: the Python / C++ entry point takes only the arguments the model passes (cluster_axis, subdevice_id,
  sub_core_grids, num_links, input_batch_index, gathered_dim_size, the two caller semaphores). The trace-safe metadata
  tensors (input_batch_index_tensor, batch_slot_*, gathered_prefix_tensor, gathered_slab_global) and
  full_mesh_outer_axis are passed to the device operation at their stock defaults. The device operation, factory
  and kernels are the stock op's: with the defaults they build the same program as stock. The source header's
  `ttnn::experimental` using-alias was deleted (it does not build in a fork, DS41-338).
- Why: the fork is made for one model (the skill's cleaning rule).
- Needed by: deepseek_v41_flash_d_p NB.1
- Files: high_bw_all_gather.hpp, high_bw_all_gather.cpp, high_bw_all_gather_nanobind.cpp

### send_noc: the senders' and local-copy writers' NoC
- What: option `send_noc` (0 or 1, default 1 = stock). 1: senders and local-copy writers on NoC1, readers on NoC0,
  link workers placed by NoC1 hops to their Ethernet core (stock). 0: senders and local-copy writers on NoC0, readers
  on NoC1, link workers placed by NoC0 hops. The reader always takes the other NoC, because the two kernels of a core
  must not share one dedicated NoC. The option is in HighBwAllGatherParams and the program hash. With 1, the program
  is the stock one: same kernels, args and CBs.
- Why: OWNER 2026-12-03 (NB.1). The model's gather-hide regions run this op on grid column 11. From a column of ports,
  NoC1 sends funnel up column 11 and along the Ethernet row, while NoC0 sends fan out along their rows. P.73 / PB.6L
  measured column-11 gathers 1.6-2.4x slower than serial (DS41-286, DS41-337).
- Needed by: deepseek_v41_flash_d_p NB.1 (setting HBAG_SEND_NOC)
- Files: device/high_bw_all_gather_device_operation_types.hpp, device/high_bw_all_gather_device_operation.{hpp,cpp},
  device/high_bw_all_gather_fabric_factory.cpp (placement NoC, kernel NoCs), high_bw_all_gather.{hpp,cpp},
  high_bw_all_gather_nanobind.cpp

### output_rank_stride: rank r's slot at r x stride in the output
- What: option `output_rank_stride` (default None = the input's length along dim, the stock layout). Rank r's pages
  start at r x output_rank_stride along dim; the output's length along dim must hold num_devices x stride (it may be
  longer; rows outside the ranks' prefixes keep their bytes). The stride is a runtime value: a ninth word of the chip
  shard geometry block of the common args (output pages per (outer slice, rank)), patched on every call like the
  other geometry words, not hashed, so one cached program serves every stride. Kernels: `output_page_index` uses the
  new `output_pages_per_rank` instead of `pages_per_outer_slice` (the same value without the option). Not with the
  trace-safe gathered prefix metadata (refused).
- Why: OWNER 2026-12-03 (deepseek_v41_flash_d_p PF.2, PK.1 fix 6). The model's gathered compressed history puts owner
  q at q R, R = the slot's slab rows (16384 at 1M on the 8x4): a power-of-two stride whose 32 short owner bands at
  short history alias onto the same DRAM banks, and sparse_sdpa's 320 B row reads from them cost +100-130 us a layer
  (0.70 vs 0.57 ms at 51,200). Owner slots of R + 256 rows remove it (tests/perf/test_pf2_sdpa_capacity.py).
- Needed by: deepseek_v41_flash_d_p PF.2 (setting SDPA_HIST_READ, tt/history_gather._gather_full)
- Files: device/high_bw_all_gather_device_operation_types.hpp (param), device/high_bw_all_gather_device_operation.{hpp,cpp}
  (plumbing, validate_output_rank_stride on cache miss and hit), device/high_bw_all_gather_fabric_factory.cpp
  (output_pages_per_rank, geometry word 8), device/kernels/fabric/fabric_all_gather_chunk_walk.hpp and
  fabric_all_gather_common.hpp (the word, output_page_index), high_bw_all_gather.{hpp,cpp},
  high_bw_all_gather_nanobind.cpp
- Tested: models/demos/deepseek_v41_flash_d_p/tests/test_hbag_rank_stride.py (8x4, mesh only: records over the whole
  mesh and bf16 rows over SP, strides R + 256 and R in an owners x (R + 256) output, with and without a prefix, full
  grid and gather sub-device, byte for byte incl. the untouched rows).

### Synced to main @ 05a10441d31: main's files + the fork's deltas (FK.1)
- What: main's high_bw_all_gather at `05a10441d31` through fork_op.py's mechanical rewrite, then a 3-way merge
  (`git merge-file`, base = main @ `d8954a394ca`, the merge base of the fork's origin `31ede48ef96`) of the fork's
  deltas. Taken from main: #68624 `gathered_active_below` (geometry word 8, every kernel returns before its fence on
  an inactive chunk; metadata path only, default 0), #67595 (programs bound to the op's device, not the default
  MetalContext), #66944 (each rank places the link workers of its own chips, the ranks swap the results; single host:
  the same placement). The fork's deltas re-applied on top: `send_noc` (GatherPlan's `placement_noc`, read by main's
  placement lambda), `output_rank_stride` (moved from geometry word 8 to word 9, after main's word 8). The Python / C++ entry point
  is main's again (the trace-safe metadata tensors, `full_mesh_outer_axis`, `gathered_active_below`) plus `send_noc`
  and `output_rank_stride` at the end: the "cleaned to DS41's calls" removal is undone, so the API diff vs main is
  additions only.
- Why: OWNER 2026-12-14 (agent rule 24): every fork of a main op is latest main + a thin diff, mainlinable op by op.
- Kept copy-only (not for upstream): the source header's `ttnn::experimental` using-alias deleted (DS41-338).
- Bytes and time: results/FK.1_report.md (tests/perf/test_fk1_probe.py, test_hbag_rank_stride.py, test_hbag_send_noc.py).
- Needed by: deepseek_v41_flash_d_p FK.1
- Files: high_bw_all_gather.{hpp,cpp}, high_bw_all_gather_nanobind.cpp, device/high_bw_all_gather_device_operation{.hpp,.cpp,_types.hpp},
  device/high_bw_all_gather_fabric_factory.cpp, device/kernels/fabric/fabric_all_gather_{common.hpp,chunk_walk.hpp,reader.cpp,sender.cpp,copy_writer.cpp}
