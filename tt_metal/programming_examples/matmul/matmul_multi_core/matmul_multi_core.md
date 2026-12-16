# Matmul (Multi Node)

This example extends [the single-node matmul](../matmul_single_core/matmul_single_core.md) to all the Tensix nodes
of a device. Every node runs the same three kernels (SPMD) on its own share of the output tiles.

The full example program is at [matmul_multi_core.cpp](matmul_multi_core.cpp).

To build and execute, you may use the following commands:
```bash
    ./build_metal.sh --build-programming-examples
    ./build/programming_examples/metal_example_matmul_multi_core
```

## Splitting the work

`split_work_to_cores` divides the `Mt * Nt` output tiles over the compute grid. If they do not divide evenly, the
nodes of the first group get one more tile than those of the second group.

```cpp
const CoreCoord core_grid = mesh_device->compute_with_storage_grid_size();
auto [num_cores, all_cores, core_group_1, core_group_2, work_per_core1, work_per_core2] =
    split_work_to_cores(core_grid, Mt * Nt);
```

## Program

The work unit targets all the nodes that got work; every kernel and dataflow buffer is instantiated on each of them:

```cpp
.work_units = {WorkUnitSpec{
    .name = "all_cores",
    .kernels = {KernelSpecName{"reader"}, KernelSpecName{"writer"}, KernelSpecName{"compute"}},
    .target_nodes = all_cores,
}},
```

`Kt` and `Nt` are the same everywhere, so they are compile-time arguments. Each node's share,
`num_output_tiles` tiles starting at `start_tile_id`, is a runtime argument with a value per node:

```cpp
KernelRunArgs reader_args{.kernel = KernelSpecName{"reader"}};
uint32_t work_offset = 0;
for (const auto& [ranges, work_per_core] : work_groups) {
    for (const auto& range : ranges.ranges()) {
        for (const auto& core : range) {
            AddRuntimeArgsForNode(reader_args.runtime_arg_values, core,
                                  {{"start_tile_id", work_offset}, {"num_output_tiles", work_per_core}});
            // ... writer, compute
            work_offset += work_per_core;
        }
    }
}
```

## Kernels

- The reader computes, for each of its output tiles, the output row and column (`id / Nt`, `id % Nt`) and streams
  the matching row of A and column of B tiles.
- The compute kernel is the single-node one with a flat loop over `num_output_tiles`.
- The writer stores the tiles at pages `start_tile_id ... start_tile_id + num_output_tiles - 1` of C.

## Check

As in the single-node example, the result is compared with a host reference using the PCC (> 0.97).
