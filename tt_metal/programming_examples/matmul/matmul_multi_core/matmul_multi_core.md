# Matmul (Multi Core -  Basic)

We'll build a program that will perform matmul operations on two tensors with equal-size inner dimension on as many cores as possible on the accelerator chip. This example builds on top of the previous single core example.

In terms of API usage, there isn\'t much change. We will discuss the specific changes to:

-   Using different kernels with their different runtime arguments.
-   Programming in terms of looping over all cores we will use.

All important ways we use the API different are in the new `matmul_multi_core` function.

The full example program is in [matmul_multi_core.cpp](matmul_multi_core.cpp)

To build and execute, you may use the following commands:
Then run the following:
```bash
    ./build_metal.sh --build-programming-examples
    ./build/programming_examples/metal_example_matmul_multi_core
```
## Mesh setup and accessing cores

We first must get information on the layout of the entire chip. This means the grid of cores and its x/y dimensions in number of cores.

``` cpp
constexpr int device_id = 0;
auto mesh_device = distributed::MeshDevice::create_unit_mesh(device_id);
distributed::MeshCommandQueue& cq = mesh_device->mesh_command_queue(0);
distributed::MeshWorkload workload;
distributed::MeshCoordinateRange device_range = distributed::MeshCoordinateRange(mesh_device->shape());
Program program = CreateProgram(*mesh_device);

auto compute_with_storage_grid_size = mesh_device->compute_with_storage_grid_size();
uint32_t num_cores_x = compute_with_storage_grid_size.x;
uint32_t num_cores_y = compute_with_storage_grid_size.y;
```

## Splitting the work across cores

We need to split the work across multiple cores. This means figuring out how many tiles each core will use to compute the matmul.

We use a helper function that the Metal team developed to do this. Given the number of tiles of the multiplication and the entire grid upon which we want to execute, we receive back:

-   The total number of cores, which is the product of the dimensions
-   The `CoreRangeSet` of all cores
-   The first `CoreRangeSet` of cores which will perform a certain count of tile operations, A
-   The second `CoreRangeSet` of cores which will perform another coun of tile operations, B, if applicable
-   A as `uint32_t`
-   B as `uint32_t`, if applicable

``` cpp
auto [num_cores, all_cores, core_group_1, core_group_2, work_per_core1, work_per_core2] =
    split_work_to_cores(compute_with_storage_grid_size, num_output_tiles_total);
```

The reason why we may have two separate sets of cores and tile counts is because depending on the grid size, it may not be possible to evenly distribute tiles over the full set of cores. We may need another separate set of cores to perform the `spill-over` number of computations.

This means we will need to be careful when it comes programming each set of cores. We also need to account for the case where we can evenly distribute work, meaning the second set will be empty.

## Using different kernels for reader/writer

We use more complex reader/writer kernels to feed our compute engine.

These kernels will use banking and interleaving techniques to ensure consistent and performant dataflow operations. We must ensure that cores only receive and perform computations on their specific set of tiles, and nothing more or less.

``` cpp
auto reader_id = tt_metal::CreateKernel(
    program,
    "tt_metal/programming_examples/matmul/matmul_multi_core/kernels/dataflow/reader_mm_output_tiles_partitioned.cpp",
    all_cores,
    tt_metal::DataMovementConfig{.processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default, .compile_args = reader_compile_time_args});

auto writer_id = tt_metal::CreateKernel(
    program,
    "tt_metal/programming_examples/matmul/matmul_multi_core/kernels/dataflow/writer_unary_interleaved_start_id.cpp",
    all_cores,
    tt_metal::DataMovementConfig{.processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default, .compile_args = writer_compile_time_args});
```

## Compute kernel

A single compute kernel, `mm.cpp`, is created on all cores with no compile-time arguments. The number of output tiles each core produces differs between the two core groups, so it is passed as a runtime argument instead (see below).

``` cpp
auto compute_kernel_id = tt_metal::CreateKernel(
    program,
    "tt_metal/programming_examples/matmul/matmul_multi_core/kernels/compute/mm.cpp",
    all_cores,
    tt_metal::ComputeConfig{.math_fidelity = math_fidelity, .compile_args = {}});
```

## Kernel runtime args

Here, we introduce the concept of looping over all cores to apply an API.

In this case, we must set runtime args for the reader, writer and compute kernels. We iterate over both core groups, give every core in a group that group's tile count, and advance a running offset so each core works on its own range of output tiles.

``` cpp
uint32_t work_offset = 0;
auto work_groups = {std::make_pair(core_group_1, work_per_core1), std::make_pair(core_group_2, work_per_core2)};

for (const auto& [ranges, work_per_core] : work_groups) {
    for (const auto& range : ranges.ranges()) {
        for (const auto& core : range) {
            tt_metal::SetRuntimeArgs(
                program,
                reader_id,
                core,
                {src0_dram_buffer->address(),
                 src1_dram_buffer->address(),
                 Mt,
                 Kt,
                 Nt,
                 work_offset,
                 work_per_core});

            tt_metal::SetRuntimeArgs(
                program, writer_id, core, {dst_dram_buffer->address(), work_per_core, work_offset});

            tt_metal::SetRuntimeArgs(
                program,
                compute_kernel_id,
                core,
                {work_per_core,
                 Kt});
            work_offset += work_per_core;
        }
    }
}
```

## Conclusion

Those are all the major changes that we made in order to upgrade our single core matmul example into one that will use as many cores as possible. To see a more complicated example using data reuse among these cores, please refer to the `Matmul multi-core data reuse` example.
