// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cmath>
#include <cstddef>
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

using namespace tt::tt_metal;

#ifndef OVERRIDE_KERNEL_PREFIX
#define OVERRIDE_KERNEL_PREFIX ""
#endif

int main() {
    bool pass = true;

    try {
        // Create a 1x1 mesh on device 0. The same API scales to multi-device meshes.
        constexpr int device_id = 0;
        std::shared_ptr<distributed::MeshDevice> mesh_device = distributed::MeshDevice::create_unit_mesh(device_id);

        // Submit work via a mesh command queue: data uploads/downloads and program execution.
        distributed::MeshCommandQueue& cq = mesh_device->mesh_command_queue(0);

        // This example program will only use 1 Tensix node. So we pick {0, 0}.
        constexpr NodeCoord node = {0, 0};

        // Define some constants that will be used throughout the program.
        // * Processing 64 tiles
        // * Each tile is 32x32 elements
        // * Each element is a bfloat16 (2 bytes)
        constexpr uint32_t n_tiles = 64;
        constexpr uint32_t elements_per_tile = tt::constants::TILE_WIDTH * tt::constants::TILE_HEIGHT;
        constexpr uint32_t tile_size_bytes = sizeof(bfloat16) * elements_per_tile;

        // Create 3 DRAM tensors: two inputs (a, b) and one output (c). In TILE layout, each page of a tensor is one
        // tile, which is the unit the kernels move around.
        const TensorSpec tensor_spec(
            Shape{tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH * n_tiles},
            TensorLayout(
                DataType::BFLOAT16,
                PageConfig(Layout::TILE),
                MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM}));
        MeshTensor a = MeshTensor::allocate_on_device(*mesh_device, tensor_spec);
        MeshTensor b = MeshTensor::allocate_on_device(*mesh_device, tensor_spec);
        MeshTensor c = MeshTensor::allocate_on_device(*mesh_device, tensor_spec);

        // Initialize the input data. a is a random vector of bfloat16 values ...
        std::mt19937 rng(std::random_device{}());
        std::uniform_real_distribution<float> distribution(0.0f, 1.0f);
        std::vector<bfloat16> a_data(elements_per_tile * n_tiles);
        for (auto& val : a_data) {
            val = bfloat16(distribution(rng));
        }

        // ... and b is a vector of bfloat16 values initialized to -1.0f.
        constexpr float val_to_add = -1.0f;
        std::vector<bfloat16> b_data(elements_per_tile * n_tiles, bfloat16(val_to_add));

        // Upload host data into the tensors.
        cq.enqueue_write_tensor(HostTensor::from_vector(a_data, tensor_spec), a);
        cq.enqueue_write_tensor(HostTensor::from_vector(b_data, tensor_spec), b);

        // Create 3 dataflow buffers (DFBs). Think of them as pipes moving data from one kernel to another. in0 and in1
        // move data from the reader kernel to the compute kernel; out moves data from the compute kernel to the writer
        // kernel. Each DFB has 2 entries of one tile each. Thus when one tile is pushed and being used by the receiving
        // end, the sending end can get the next piece of data ready to be pushed, overlapping the operations, which
        // leads to better performance. However there is a trade off: the more entries in a DFB, the more memory is
        // used, and DFBs are backed by L1 (SRAM), which is a precious resource.
        constexpr uint32_t tiles_per_dfb = 2;
        auto make_dfb = [&](const char* name) {
            // We send one tile at a time, so one entry is one tile. The data format tells the compute engines how
            // to interpret the entries.
            return DataflowBufferSpec{
                .unique_id = DFBSpecName{name},
                .entry_size = tile_size_bytes,
                .num_entries = tiles_per_dfb,
                .data_format_metadata = tt::DataFormat::Float16_b,
            };
        };

        // Describe the reader, writer and compute kernels. The kernels do the following:
        // * Reader: reads data from the DRAM tensors and pushes it into the input DFBs.
        // * Compute: waits for data to be available in the input DFBs, pops it, adds the two inputs together and pushes
        //   the result into the output DFB.
        // * Writer: waits for data to be available in the output DFB, pops it and writes it back into DRAM.
        // These kernels work together to form a pipeline. The number of tiles to process is a compile-time argument:
        // it is baked into the kernel binaries and read in the kernels as get_arg(args::n_tiles).
        const KernelSpec::CompileTimeArgs n_tiles_arg = {{"n_tiles", n_tiles}};
        KernelSpec reader{
            .unique_id = KernelSpecName{"reader"},
            .source = OVERRIDE_KERNEL_PREFIX "eltwise_binary/kernels/dataflow/read_tiles.cpp",
            .dfb_bindings = {ProducerOf(DFBSpecName{"in0"}, "in0"), ProducerOf(DFBSpecName{"in1"}, "in1")},
            .tensor_bindings =
                {
                    {.tensor_parameter_name = TensorParamName{"a"}, .accessor_name = "a"},
                    {.tensor_parameter_name = TensorParamName{"b"}, .accessor_name = "b"},
                },
            .compile_time_args = n_tiles_arg,
            .hw_config = CreateReaderDataMovementConfig(),
        };
        KernelSpec writer{
            .unique_id = KernelSpecName{"writer"},
            .source = OVERRIDE_KERNEL_PREFIX "eltwise_binary/kernels/dataflow/write_tile.cpp",
            .dfb_bindings = {ConsumerOf(DFBSpecName{"out"}, "out")},
            .tensor_bindings = {{.tensor_parameter_name = TensorParamName{"c"}, .accessor_name = "c"}},
            .compile_time_args = n_tiles_arg,
            .hw_config = CreateWriterDataMovementConfig(),
        };
        KernelSpec compute{
            .unique_id = KernelSpecName{"compute"},
            .source = OVERRIDE_KERNEL_PREFIX "eltwise_binary/kernels/compute/tiles_add.cpp",
            .dfb_bindings =
                {
                    ConsumerOf(DFBSpecName{"in0"}, "in0"),
                    ConsumerOf(DFBSpecName{"in1"}, "in1"),
                    ProducerOf(DFBSpecName{"out"}, "out"),
                },
            .compile_time_args = n_tiles_arg,
            // There are different math fidelity modes (for the matrix engine) that trade off performance for
            // accuracy. HiFi4 is the most accurate mode. The other modes are HiFi3, HiFi2 and LoFi. The difference
            // between them is the number of bits used during computation.
            .hw_config = ComputeHardwareConfig{.fpu_math_fidelity = MathFidelity::HiFi4},
        };

        auto tensor_parameter = [&](const char* name) {
            return TensorParameter{.unique_id = TensorParamName{name}, .spec = tensor_spec};
        };
        ProgramSpec spec{
            .name = "eltwise_binary",
            .kernels = {reader, writer, compute},
            .dataflow_buffers = {make_dfb("in0"), make_dfb("in1"), make_dfb("out")},
            .tensor_parameters = {tensor_parameter("a"), tensor_parameter("b"), tensor_parameter("c")},
            .work_units = {WorkUnitSpec{
                .name = "main",
                .kernels = {KernelSpecName{"reader"}, KernelSpecName{"writer"}, KernelSpecName{"compute"}},
                .target_nodes = node,
            }},
        };
        Program program(*mesh_device, spec);

        // The tensors the program operates on are passed per run.
        ProgramRunArgs run_args;
        run_args.tensor_args = {
            {TensorParamName{"a"}, TensorArgument{a}},
            {TensorParamName{"b"}, TensorArgument{b}},
            {TensorParamName{"c"}, TensorArgument{c}},
        };
        program.set_program_run_args(run_args);

        // We have set up the program. Now we queue it for execution. blocking=false lets the call return once the
        // program is queued; we must make sure it finished before we read the output. distributed::Finish(cq) waits
        // until all operations in the command queue are finished. This is equivalent to calling
        // EnqueueMeshWorkload(cq, workload, true), telling Metalium to wait until the program is finished.
        distributed::MeshWorkload workload;
        workload.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
        distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/false);
        distributed::Finish(cq);

        // Read the output tensor and validate.
        std::vector<bfloat16> result_vec = cq.enqueue_read_tensor(c).to_vector<bfloat16>();

        constexpr float eps = 1e-2f;  // loose tolerance because of the nature of bfloat16
        if (result_vec.size() != a_data.size()) {
            fmt::print(stderr, "Result vector size mismatch\n");
            pass = false;
        }
        for (size_t i = 0; pass && i < result_vec.size(); ++i) {
            const float expected = static_cast<float>(a_data[i]) + val_to_add;
            const float actual = static_cast<float>(result_vec[i]);

            if (std::abs(expected - actual) > eps) {
                pass = false;
                fmt::print(stderr, "Result mismatch at index {}: expected {}, got {}\n", i, expected, actual);
            }
        }

        // Finally, we close the device.
        pass &= mesh_device->close();
    } catch (const std::exception& e) {
        fmt::print(stderr, "Test failed with exception!\n");
        fmt::print(stderr, "{}\n", e.what());

        throw;
    }

    if (pass) {
        fmt::print("Test Passed\n");
        return 0;
    }
    fmt::print(stderr, "Test Failed\n");
    return 1;
}
