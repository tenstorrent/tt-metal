// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// This programming example adds two vectors using all the Tensix nodes (cores) of a device. Each node runs the same
// three kernels on its own slice of the vectors (SPMD): the host splits the work and gives each node its slice through
// per-node runtime arguments.

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <fmt/base.h>
#include <fmt/format.h>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/memory/tensor/host_tensor.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

using namespace tt::tt_metal;

#ifndef OVERRIDE_KERNEL_PREFIX
#define OVERRIDE_KERNEL_PREFIX ""
#endif

namespace {

constexpr uint32_t tile_elements = tt::constants::TILE_WIDTH * tt::constants::TILE_HEIGHT;
// A tile on Tenstorrent is 32x32 elements; with BFP16 we need 2 bytes per element, making the tile size
// 32x32x2 = 2048 bytes.
constexpr uint32_t tile_size_bytes = sizeof(bfloat16) * tile_elements;

// Spec of a DRAM tensor of n_tiles BFP16 tiles. The tensor is a column of tiles (n_tiles * 32 rows, 32 columns), so in
// row-major order the elements of tile i are the contiguous range [i * 1024, (i + 1) * 1024). Each tile is one page.
TensorSpec MakeTileTensorSpec(uint32_t n_tiles) {
    return TensorSpec(
        Shape{n_tiles * tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH},
        TensorLayout(
            DataType::BFLOAT16,
            PageConfig(Layout::TILE),
            MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM}));
}

// Dataflow buffers are Tenstorrent's way of communicating between the data movement and the compute kernels. Kernels
// queue tiles into the dataflow buffer and take them out when they are ready. A dataflow buffer is backed by SRAM; one
// instance of it is allocated on every node that runs its kernels.
DataflowBufferSpec MakeDataflowBufferBFP16(const char* name, uint32_t n_tiles) {
    return DataflowBufferSpec{
        .unique_id = DFBSpecName{name},
        .entry_size = tile_size_bytes,
        .num_entries = n_tiles,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };
}

std::string next_arg(int& i, int argc, char** argv) {
    if (i + 1 >= argc) {
        std::cerr << "Expected argument after " << argv[i] << std::endl;
        exit(1);
    }
    return argv[++i];
}

void help(std::string_view program_name) {
    fmt::print("Usage: {} [options]\n", program_name);
    fmt::print("This program demonstrates how to add two vectors using tt-Metalium.\n\n");
    fmt::print("Options:\n");
    fmt::print("  --device, -d <device_id>  Specify the device to run the program on. Default is 0.\n");
    fmt::print("  --seed, -s <seed>         Specify the seed for the random number generator. Default is random.\n");
    exit(0);
}

}  // namespace

int main(int argc, char** argv) {
    int seed = 0x1234567;
    int device_id = 0;

    // Quick and dirty argument parsing.
    for (int i = 1; i < argc; i++) {
        std::string_view arg = argv[i];
        if (arg == "--device" || arg == "-d") {
            device_id = std::stoi(next_arg(i, argc, argv));
        } else if (arg == "--seed" || arg == "-s") {
            seed = std::stoi(next_arg(i, argc, argv));
        } else if (arg == "--help" || arg == "-h") {
            help(argv[0]);
            return 0;
        } else {
            std::cout << "Unknown argument: " << arg << std::endl;
            help(argv[0]);
        }
    }
    // n_tiles is the number of tiles of data to add.
    const uint32_t n_tiles = 640;

    std::shared_ptr<distributed::MeshDevice> mesh_device = distributed::MeshDevice::create_unit_mesh(device_id);
    distributed::MeshCommandQueue& cq = mesh_device->mesh_command_queue(0);

    // Create 3 tensors in DRAM. These hold the input and output data: a and b are the inputs, c is the output.
    const TensorSpec tensor_spec = MakeTileTensorSpec(n_tiles);
    MeshTensor a = MeshTensor::allocate_on_device(*mesh_device, tensor_spec);
    MeshTensor b = MeshTensor::allocate_on_device(*mesh_device, tensor_spec);
    MeshTensor c = MeshTensor::allocate_on_device(*mesh_device, tensor_spec);

    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(0, 10.0f);
    std::vector<bfloat16> a_data(tile_elements * n_tiles);
    std::vector<bfloat16> b_data(tile_elements * n_tiles);
    for (uint32_t i = 0; i < tile_elements * n_tiles; i++) {
        a_data[i] = bfloat16(dist(rng));
        b_data[i] = bfloat16(dist(rng));
    }

    // Calculate the work distribution across the nodes of the compute grid. The work is split into 2 groups of nodes:
    // primary and secondary. The primary group processes one more tile per node than the secondary group, in case the
    // number of tiles is not evenly divisible by the number of available nodes. This function guarantees that the work
    // is exactly split across the nodes. No more, no less.
    const CoreCoord core_grid = mesh_device->compute_with_storage_grid_size();
    constexpr bool row_major = true;  // Distribute the work in row-major order (across the grid of nodes). For this
                                      // application, it doesn't matter much, but it may for kernels with more complex
                                      // data access patterns.
    auto
        [num_cores,                   // number of nodes utilized
         all_cores,                   // set of all nodes used
         core_group_1,                // Primary node group
         core_group_2,                // Secondary node group
         num_tiles_per_core_group_1,  // Number of tiles each node in the primary group processes
         num_tiles_per_core_group_2   // Number of tiles each node in the secondary group processes
    ] = split_work_to_cores(core_grid, n_tiles, row_major);

    // A Tensix node is made up of 5 processors: 2 data movement processors and 3 compute processors. The 2 data
    // movement processors act independently of each other. The 3 compute processors act together (hence 1 kernel for
    // compute): they move data from SRAM into the FPU (tensor engine) / SFPU (SIMD engine), operate on the data, and
    // move it back to SRAM. The data movement processors move data from the NoC, or in our case the DRAM, into SRAM.
    //
    // The vector add example consists of 3 kernels. `interleaved_tile_read_multi_core` reads tiles from the input
    // tensors a and b into 2 dataflow buffers. `add_multi_core` takes tiles from those dataflow buffers, adds them
    // together, and pushes the result into a third dataflow buffer. `tile_write_multi_core` takes tiles from the third
    // dataflow buffer and writes them to the output tensor c.
    //
    // Each kernel's slice of work is given by its runtime arguments n_tiles and start_tile_id, set per node below.
    KernelSpec reader{
        .unique_id = KernelSpecName{"reader"},
        .source = OVERRIDE_KERNEL_PREFIX "vecadd_multi_core/kernels/interleaved_tile_read_multi_core.cpp",
        .dfb_bindings = {ProducerOf(DFBSpecName{"in0"}, "in0"), ProducerOf(DFBSpecName{"in1"}, "in1")},
        .tensor_bindings =
            {
                {.tensor_parameter_name = TensorParamName{"a"}, .accessor_name = "a"},
                {.tensor_parameter_name = TensorParamName{"b"}, .accessor_name = "b"},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"n_tiles", "start_tile_id"}},
        .hw_config = CreateReaderDataMovementConfig(),
    };
    KernelSpec writer{
        .unique_id = KernelSpecName{"writer"},
        .source = OVERRIDE_KERNEL_PREFIX "vecadd_multi_core/kernels/tile_write_multi_core.cpp",
        .dfb_bindings = {ConsumerOf(DFBSpecName{"out"}, "out")},
        .tensor_bindings = {{.tensor_parameter_name = TensorParamName{"c"}, .accessor_name = "c"}},
        .runtime_arg_schema = {.runtime_arg_names = {"n_tiles", "start_tile_id"}},
        .hw_config = CreateWriterDataMovementConfig(),
    };
    KernelSpec compute{
        .unique_id = KernelSpecName{"compute"},
        .source = OVERRIDE_KERNEL_PREFIX "vecadd_multi_core/kernels/add_multi_core.cpp",
        .dfb_bindings =
            {
                ConsumerOf(DFBSpecName{"in0"}, "in0"),
                ConsumerOf(DFBSpecName{"in1"}, "in1"),
                ProducerOf(DFBSpecName{"out"}, "out"),
            },
        .runtime_arg_schema = {.runtime_arg_names = {"n_tiles"}},
        .hw_config = ComputeHardwareConfig{},
    };

    // All kernels run on every node that has work. The dataflow buffers are allocated on the same nodes.
    const uint32_t dfb_num_tiles = 4;
    ProgramSpec spec{
        .name = "vecadd_multi_core",
        .kernels = {reader, writer, compute},
        .dataflow_buffers =
            {
                MakeDataflowBufferBFP16("in0", dfb_num_tiles),
                MakeDataflowBufferBFP16("in1", dfb_num_tiles),
                MakeDataflowBufferBFP16("out", dfb_num_tiles),
            },
        .tensor_parameters =
            {
                TensorParameter{.unique_id = TensorParamName{"a"}, .spec = tensor_spec},
                TensorParameter{.unique_id = TensorParamName{"b"}, .spec = tensor_spec},
                TensorParameter{.unique_id = TensorParamName{"c"}, .spec = tensor_spec},
            },
        .work_units = {WorkUnitSpec{
            .name = "all_cores",
            .kernels = {KernelSpecName{"reader"}, KernelSpecName{"writer"}, KernelSpecName{"compute"}},
            .target_nodes = all_cores,
        }},
    };
    Program program(*mesh_device, spec);

    // Set the runtime arguments for each node in the work groups. Give them a different starting point and amount of
    // work to achieve SPMD.
    KernelRunArgs reader_args{.kernel = KernelSpecName{"reader"}};
    KernelRunArgs writer_args{.kernel = KernelSpecName{"writer"}};
    KernelRunArgs compute_args{.kernel = KernelSpecName{"compute"}};
    std::map<CoreCoord, uint32_t> core_tile_idx;
    auto work_groups = {
        std::make_pair(core_group_1, num_tiles_per_core_group_1),
        std::make_pair(core_group_2, num_tiles_per_core_group_2)};
    uint32_t start_tile_id = 0;
    for (const auto& [group, work_per_core] : work_groups) {
        for (const auto& range : group.ranges()) {
            for (const auto& core : range) {
                AddRuntimeArgsForNode(
                    reader_args.runtime_arg_values,
                    core,
                    {{"n_tiles", work_per_core}, {"start_tile_id", start_tile_id}});
                AddRuntimeArgsForNode(
                    writer_args.runtime_arg_values,
                    core,
                    {{"n_tiles", work_per_core}, {"start_tile_id", start_tile_id}});
                AddRuntimeArgsForNode(compute_args.runtime_arg_values, core, {{"n_tiles", work_per_core}});
                core_tile_idx[core] = start_tile_id;  // Save the mapping so we can print the results later.

                start_tile_id += work_per_core;
            }
        }
    }
    ProgramRunArgs run_args;
    run_args.kernel_run_args = {reader_args, writer_args, compute_args};
    run_args.tensor_args = {
        {TensorParamName{"a"}, TensorArgument{a}},
        {TensorParamName{"b"}, TensorArgument{b}},
        {TensorParamName{"c"}, TensorArgument{c}},
    };
    program.set_program_run_args(run_args);

    // Upload the inputs and enqueue the program.
    cq.enqueue_write_tensor(HostTensor::from_vector(a_data, tensor_spec), a);
    cq.enqueue_write_tensor(HostTensor::from_vector(b_data, tensor_spec), b);
    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
    distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/false);

    // Read the output tensor. The read waits for the program, as the command queue executes in order.
    std::vector<bfloat16> c_data = cq.enqueue_read_tensor(c).to_vector<bfloat16>();
    std::cout << "Kernel execution finished" << std::endl;

    // Print partial results so we can see the output is correct (plus or minus some error due to BFP16 precision).
    // Print some results from the nodes in the first column to illustrate the computation.
    std::cout << "Partial results: (note we are running under BFP16. It's going "
                 "to be less accurate)\n";
    for (uint32_t core_y = 0; core_y < core_grid.y; core_y++) {
        CoreCoord core(0, core_y);
        if (!core_tile_idx.contains(core)) {
            continue;  // This node did not participate in the computation.
        }
        fmt::print("Core {}:\n", core.str());

        auto start_idx = core_tile_idx.at(core) * tile_elements;
        for (uint32_t i = 0; i < 10; i++) {
            fmt::print(
                "Index {}: {} + {} = {}\n",
                start_idx + i,
                static_cast<float>(a_data[start_idx + i]),
                static_cast<float>(b_data[start_idx + i]),
                static_cast<float>(c_data[start_idx + i]));
        }
        fmt::print("\n");
    }

    // Check if the results match the expected values.
    bool pass = true;
    for (size_t i = 0; i < c_data.size(); i++) {
        float expected = static_cast<float>(a_data[i]) + static_cast<float>(b_data[i]);
        if (std::abs(static_cast<float>(c_data[i]) - expected) > 0.3f) {  // Allow some tolerance due to BFP16 precision
            fmt::print(
                "Mismatch at index {}: {} + {} = {}, expected {}\n",
                i,
                static_cast<float>(a_data[i]),
                static_cast<float>(b_data[i]),
                static_cast<float>(c_data[i]),
                expected);
            pass = false;
        }
    }
    if (pass) {
        fmt::print("All results match expected values within tolerance.\n");
    } else {
        fmt::print(stderr, "Some results did not match expected values.\n");
    }

    // Finally, we close the device.
    mesh_device->close();
    return pass ? 0 : 1;
}
