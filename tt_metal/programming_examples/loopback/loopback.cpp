// SPDX-FileCopyrightText: © 2023-2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include <exception>
#include <memory>
#include <random>
#include <utility>
#include <vector>

#include <fmt/base.h>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/memory/tensor/host_tensor.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

// This example demonstrates a simple data copy from DRAM into L1 (SRAM) and to another place in DRAM.
// The general flow is as follows:
// 1. Initialize the device
// 2. Create the input and output tensors in DRAM and fill the input with data
// 3. Describe the program: a data movement kernel (fancy word for a specialized subroutine) on node {0, 0} that
//    performs the copy, staging each tile in an L1 scratchpad
// 4. Execute the program
// 5. Read the data back from the output tensor
// 6. Validate the data
// 7. Clean up the device. Exit

using namespace tt::tt_metal;

#ifndef OVERRIDE_KERNEL_PREFIX
#define OVERRIDE_KERNEL_PREFIX ""
#endif

int main() {
    bool pass = true;

    try {
        // Create a 1x1 mesh on device 0 (same API scales to multi-device meshes)
        constexpr int device_id = 0;
        std::shared_ptr<distributed::MeshDevice> mesh_device = distributed::MeshDevice::create_unit_mesh(device_id);

        // Submit work via the mesh command queue: uploads/downloads and program execution.
        distributed::MeshCommandQueue& cq = mesh_device->mesh_command_queue(0);

        // Data on Tensix is stored in tiles. A tile is a 2D array of (usually) 32x32 values. And the Tensix uses
        // BFloat16 as the most well supported data type. Thus the tile size is 32x32x2 = 2048 bytes.
        constexpr uint32_t num_tiles = 50;
        constexpr uint32_t elements_per_tile = tt::constants::TILE_WIDTH * tt::constants::TILE_HEIGHT;
        constexpr uint32_t tile_size_bytes = sizeof(bfloat16) * elements_per_tile;

        // Input and output tensors: 50 tiles in DRAM, in TILE layout (one tile per page), interleaved across the DRAM
        // banks page by page.
        const TensorSpec tensor_spec(
            Shape{tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH * num_tiles},
            TensorLayout(
                DataType::BFLOAT16,
                PageConfig(Layout::TILE),
                MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM}));
        MeshTensor input_tensor = MeshTensor::allocate_on_device(*mesh_device, tensor_spec);
        MeshTensor output_tensor = MeshTensor::allocate_on_device(*mesh_device, tensor_spec);

        // This example program will only use 1 Tensix node. So we pick {0, 0} (the most top-left node).
        constexpr NodeCoord node = {0, 0};

        // The data movement kernel copies data from DRAM to DRAM through a one-tile scratchpad in L1 (see
        // `loopback_dram_copy.cpp` for the actual implementation).
        // The tensor bindings give the kernel access to the tensors passed at run time, the scratchpad binding gives it
        // access to its L1 staging area. The number of tiles to copy is a runtime argument: its value is set per run
        // (ProgramRunArgs) and read in the kernel as get_arg(args::num_tiles).
        KernelSpec copy_kernel{
            .unique_id = KernelSpecName{"dram_copy"},
            .source = OVERRIDE_KERNEL_PREFIX "loopback/kernels/loopback_dram_copy.cpp",
            .scratchpad_bindings =
                {{.scratchpad_spec_name = ScratchpadSpecName{"staging"}, .accessor_name = "staging"}},
            .tensor_bindings =
                {
                    {.tensor_parameter_name = TensorParamName{"input"}, .accessor_name = "input"},
                    {.tensor_parameter_name = TensorParamName{"output"}, .accessor_name = "output"},
                },
            .runtime_arg_schema = {.runtime_arg_names = {"num_tiles"}},
            .hw_config = CreateWriterDataMovementConfig(),  // data movement core 0 (RISCV_0) on NoC 1
        };

        ProgramSpec spec{
            .name = "loopback",
            .kernels = {copy_kernel},
            .scratchpads = {ScratchpadSpec{
                .unique_id = ScratchpadSpecName{"staging"}, .size_per_node = tile_size_bytes}},
            .tensor_parameters =
                {
                    TensorParameter{.unique_id = TensorParamName{"input"}, .spec = tensor_spec},
                    TensorParameter{.unique_id = TensorParamName{"output"}, .spec = tensor_spec},
                },
            .work_units = {WorkUnitSpec{
                .name = "main", .kernels = {KernelSpecName{"dram_copy"}}, .target_nodes = node}},
        };
        Program program(*mesh_device, spec);

        // Set the per-run arguments: the tensors to operate on and the kernel's runtime arguments (per node).
        ProgramRunArgs run_args;
        run_args.kernel_run_args = {KernelRunArgs{
            .kernel = KernelSpecName{"dram_copy"},
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"num_tiles", num_tiles}}),
        }};
        run_args.tensor_args = {
            {TensorParamName{"input"}, TensorArgument{input_tensor}},
            {TensorParamName{"output"}, TensorArgument{output_tensor}},
        };
        program.set_program_run_args(run_args);

        // Initialize the input tensor with random data.
        std::vector<bfloat16> input_vec(elements_per_tile * num_tiles);
        std::mt19937 rng(std::random_device{}());
        std::uniform_real_distribution<float> distribution(0.0f, 100.0f);
        for (auto& val : input_vec) {
            val = bfloat16(distribution(rng));
        }

        // Upload the data from host to the device. The write is queued and the function returns before it completes.
        // This is useful for performance reasons, as it allows the host to continue while the upload is in progress.
        cq.enqueue_write_tensor(HostTensor::from_vector(input_vec, tensor_spec), input_tensor);

        // Add the program to a workload for the whole mesh, enqueue it (non-blocking) and wait for completion.
        distributed::MeshWorkload workload;
        workload.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
        distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/false);
        distributed::Finish(cq);
        // NOTE: The above is equivalent to a blocking enqueue of the workload.

        // Read the result back (blocking by default).
        std::vector<bfloat16> result_vec = cq.enqueue_read_tensor(output_tensor).to_vector<bfloat16>();

        // Compare the result with the input. The result should be the same as the input.
        if (result_vec.size() != input_vec.size()) {
            fmt::print(
                stderr,
                "Result vector size {} does not match input vector size {}\n",
                result_vec.size(),
                input_vec.size());
            pass = false;
        }
        for (size_t i = 0; pass && i < input_vec.size(); i++) {
            if (input_vec[i] != result_vec[i]) {
                pass = false;
            }
        }

        // Close the device
        if (!mesh_device->close()) {
            pass = false;
        }

    } catch (const std::exception& e) {
        fmt::print(stderr, "Test failed with exception! what: {}\n", e.what());
        throw;
    }

    if (pass) {
        fmt::print("Test Passed\n");
        return 0;
    }
    fmt::print(stderr, "Test Failed\n");
    return 1;
}
