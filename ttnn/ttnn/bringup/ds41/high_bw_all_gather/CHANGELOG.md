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
