// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cmath>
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

/*
 * 1. Host creates one vector of data.
 * 2. Device eltwise performs a unary SFPU operation on the data.
 * 3. Read result back and compare to golden.
 * */
#ifndef OVERRIDE_KERNEL_PREFIX
#define OVERRIDE_KERNEL_PREFIX ""
#endif

int main() {
    bool pass = true;

    try {
        // Create a 1x1 mesh on device 0 and get its command queue.
        constexpr int device_id = 0;
        std::shared_ptr<distributed::MeshDevice> mesh_device = distributed::MeshDevice::create_unit_mesh(device_id);
        distributed::MeshCommandQueue& cq = mesh_device->mesh_command_queue(0);

        // Use a single Tensix node.
        constexpr NodeCoord node = {0, 0};

        constexpr uint32_t n_tiles = 64;
        constexpr uint32_t elements_per_tile = tt::constants::TILE_WIDTH * tt::constants::TILE_HEIGHT;
        constexpr uint32_t tile_size_bytes = sizeof(bfloat16) * elements_per_tile;

        // Input and output tensors in DRAM, one tile per page.
        const TensorSpec tensor_spec(
            Shape{tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH * n_tiles},
            TensorLayout(
                DataType::BFLOAT16,
                PageConfig(Layout::TILE),
                MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM}));
        MeshTensor src_tensor = MeshTensor::allocate_on_device(*mesh_device, tensor_spec);
        MeshTensor dst_tensor = MeshTensor::allocate_on_device(*mesh_device, tensor_spec);

        // Two dataflow buffers, each double-buffered (2 tiles): "in" from the reader to the compute kernel, "out" from
        // the compute kernel to the writer.
        constexpr uint32_t num_dfb_tiles = 2;
        auto make_dfb = [&](const char* name) {
            return DataflowBufferSpec{
                .unique_id = DFBSpecName{name},
                .entry_size = tile_size_bytes,
                .num_entries = num_dfb_tiles,
                .data_format_metadata = tt::DataFormat::Float16_b,
            };
        };

        // Reader -> compute (exp on the SFPU) -> writer. The tile count is a compile-time argument of all three.
        const KernelSpec::CompileTimeArgs n_tiles_arg = {{"n_tiles", n_tiles}};
        KernelSpec reader{
            .unique_id = KernelSpecName{"reader"},
            .source = OVERRIDE_KERNEL_PREFIX "eltwise_sfpu/kernels/dataflow/read_tile.cpp",
            .dfb_bindings = {ProducerOf(DFBSpecName{"in"}, "in")},
            .tensor_bindings = {{.tensor_parameter_name = TensorParamName{"src"}, .accessor_name = "src"}},
            .compile_time_args = n_tiles_arg,
            .hw_config = CreateReaderDataMovementConfig(),
        };
        KernelSpec writer{
            .unique_id = KernelSpecName{"writer"},
            .source = OVERRIDE_KERNEL_PREFIX "eltwise_sfpu/kernels/dataflow/write_tile.cpp",
            .dfb_bindings = {ConsumerOf(DFBSpecName{"out"}, "out")},
            .tensor_bindings = {{.tensor_parameter_name = TensorParamName{"dst"}, .accessor_name = "dst"}},
            .compile_time_args = n_tiles_arg,
            .hw_config = CreateWriterDataMovementConfig(),
        };
        KernelSpec compute{
            .unique_id = KernelSpecName{"compute"},
            .source = OVERRIDE_KERNEL_PREFIX "eltwise_sfpu/kernels/compute/eltwise_sfpu.cpp",
            .dfb_bindings = {ConsumerOf(DFBSpecName{"in"}, "in"), ProducerOf(DFBSpecName{"out"}, "out")},
            .compile_time_args = n_tiles_arg,
            // Precision::Precise asks the SFPU for the accurate (non-approximated) versions of its functions.
            .hw_config =
                ComputeHardwareConfig{
                    .fpu_math_fidelity = MathFidelity::HiFi4, .sfpu_precision_mode = Precision::Precise},
        };

        ProgramSpec spec{
            .name = "eltwise_sfpu",
            .kernels = {reader, writer, compute},
            .dataflow_buffers = {make_dfb("in"), make_dfb("out")},
            .tensor_parameters =
                {
                    TensorParameter{.unique_id = TensorParamName{"src"}, .spec = tensor_spec},
                    TensorParameter{.unique_id = TensorParamName{"dst"}, .spec = tensor_spec},
                },
            .work_units = {WorkUnitSpec{
                .name = "main",
                .kernels = {KernelSpecName{"reader"}, KernelSpecName{"writer"}, KernelSpecName{"compute"}},
                .target_nodes = node,
            }},
        };
        Program program(*mesh_device, spec);

        ProgramRunArgs run_args;
        run_args.tensor_args = {
            {TensorParamName{"src"}, TensorArgument{src_tensor}},
            {TensorParamName{"dst"}, TensorArgument{dst_tensor}},
        };
        program.set_program_run_args(run_args);

        // Random input data in [0, 1).
        std::mt19937 rng(std::random_device{}());
        std::uniform_real_distribution<float> dist(0.f, 1.0f);
        std::vector<bfloat16> src_vec(n_tiles * elements_per_tile);
        for (bfloat16& v : src_vec) {
            v = bfloat16(dist(rng));
        }
        cq.enqueue_write_tensor(HostTensor::from_vector(src_vec, tensor_spec), src_tensor);

        // Run the program and wait for it to finish.
        distributed::MeshWorkload workload;
        workload.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
        distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/false);
        distributed::Finish(cq);

        std::vector<bfloat16> result_vec = cq.enqueue_read_tensor(dst_tensor).to_vector<bfloat16>();

        // Compare with exp() computed on the host. The tolerance is loose because of bfloat16.
        constexpr float eps = 5e-2f;
        for (size_t i = 0; i < result_vec.size(); ++i) {
            float expected = static_cast<float>(bfloat16(std::exp(static_cast<float>(src_vec[i]))));
            float result = static_cast<float>(result_vec[i]);
            if (std::abs(expected - result) > eps) {
                pass = false;
                fmt::print(stderr, "Result mismatch at index {}: {} != {}\n", i, expected, result);
            }
        }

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
