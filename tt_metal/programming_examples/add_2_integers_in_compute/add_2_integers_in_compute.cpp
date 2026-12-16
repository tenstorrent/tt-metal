// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cmath>
#include <cstdint>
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
    // A unit mesh is a 1x1 MeshDevice: a single physical device.
    std::shared_ptr<distributed::MeshDevice> mesh_device = distributed::MeshDevice::create_unit_mesh(0);
    distributed::MeshCommandQueue& cq = mesh_device->mesh_command_queue(0);

    // We will only be using one Tensix node (core) for this particular example: (0, 0).
    constexpr NodeCoord node = {0, 0};

    // Most data on Tensix is stored in tiles. A tile is a 2D array of (usually) 32x32 values. And the Tensix uses
    // BFloat16 as the most well supported data type. Thus the tile size is 32x32x2 = 2048 bytes.
    constexpr uint32_t n_elements_per_tile = tt::constants::TILE_HEIGHT * tt::constants::TILE_WIDTH;
    constexpr uint32_t single_tile_size = sizeof(bfloat16) * n_elements_per_tile;

    // Our inputs and output are one-tile tensors in DRAM. TILE layout makes each 32x32 tile one page; the host-side
    // conversion from row-major data to tiles happens when the data is written (see HostTensor::from_vector).
    const TensorSpec tile_spec(
        Shape{tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH},
        TensorLayout(
            DataType::BFLOAT16,
            PageConfig(Layout::TILE),
            MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM}));
    MeshTensor src0_tensor = MeshTensor::allocate_on_device(*mesh_device, tile_spec);
    MeshTensor src1_tensor = MeshTensor::allocate_on_device(*mesh_device, tile_spec);
    MeshTensor dst_tensor = MeshTensor::allocate_on_device(*mesh_device, tile_spec);

    // Dataflow buffers (DFBs) are FIFOs in the node's SRAM that connect a producer kernel with a consumer kernel.
    // Think of them as pipes moving tiles from one kernel to the next: "in0" and "in1" carry tiles from the reader
    // to the compute kernel, "out" carries tiles from the compute kernel to the writer. Each entry holds one tile.
    // DFBs used by compute kernels also declare the data format of their entries.
    constexpr uint32_t num_entries = 1;
    auto make_dfb = [&](const char* name) {
        return DataflowBufferSpec{
            .unique_id = DFBSpecName{name},
            .entry_size = single_tile_size,
            .num_entries = num_entries,
            .data_format_metadata = tt::DataFormat::Float16_b,
        };
    };

    // The reader, compute and writer kernels form a pipeline:
    // * Reader: reads the input tiles from DRAM and pushes them into the "in0"/"in1" DFBs.
    // * Compute: waits for the input tiles, adds them together and pushes the result into the "out" DFB.
    // * Writer: waits for the result tile and writes it back to DRAM.
    // Each binding names a program resource and gives it an accessor name, which the kernel source uses
    // (dfb::in0, tensor::src0, ...). ProducerOf/ConsumerOf say which end of the DFB the kernel is.
    KernelSpec reader{
        .unique_id = KernelSpecName{"reader"},
        .source = OVERRIDE_KERNEL_PREFIX "add_2_integers_in_compute/kernels/dataflow/reader_binary_1_tile.cpp",
        .dfb_bindings = {ProducerOf(DFBSpecName{"in0"}, "in0"), ProducerOf(DFBSpecName{"in1"}, "in1")},
        .tensor_bindings =
            {
                {.tensor_parameter_name = TensorParamName{"src0"}, .accessor_name = "src0"},
                {.tensor_parameter_name = TensorParamName{"src1"}, .accessor_name = "src1"},
            },
        .hw_config = CreateReaderDataMovementConfig(),
    };
    KernelSpec writer{
        .unique_id = KernelSpecName{"writer"},
        .source = OVERRIDE_KERNEL_PREFIX "add_2_integers_in_compute/kernels/dataflow/writer_1_tile.cpp",
        .dfb_bindings = {ConsumerOf(DFBSpecName{"out"}, "out")},
        .tensor_bindings = {{.tensor_parameter_name = TensorParamName{"dst"}, .accessor_name = "dst"}},
        .hw_config = CreateWriterDataMovementConfig(),
    };
    // This kernel performs the actual addition of the two input tiles.
    KernelSpec compute{
        .unique_id = KernelSpecName{"compute"},
        .source = OVERRIDE_KERNEL_PREFIX "add_2_integers_in_compute/kernels/compute/add_2_tiles.cpp",
        .dfb_bindings =
            {
                ConsumerOf(DFBSpecName{"in0"}, "in0"),
                ConsumerOf(DFBSpecName{"in1"}, "in1"),
                ProducerOf(DFBSpecName{"out"}, "out"),
            },
        .hw_config = ComputeHardwareConfig{.fpu_math_fidelity = MathFidelity::HiFi4},
    };

    auto tensor_parameter = [&](const char* name) {
        return TensorParameter{.unique_id = TensorParamName{name}, .spec = tile_spec};
    };
    ProgramSpec spec{
        .name = "add_2_integers_in_compute",
        .kernels = {reader, writer, compute},
        .dataflow_buffers = {make_dfb("in0"), make_dfb("in1"), make_dfb("out")},
        .tensor_parameters = {tensor_parameter("src0"), tensor_parameter("src1"), tensor_parameter("dst")},
        .work_units = {WorkUnitSpec{
            .name = "main",
            .kernels = {KernelSpecName{"reader"}, KernelSpecName{"writer"}, KernelSpecName{"compute"}},
            .target_nodes = node,
        }},
    };
    Program program(*mesh_device, spec);

    // The tensors to operate on are passed with each run of the program.
    ProgramRunArgs run_args;
    run_args.tensor_args = {
        {TensorParamName{"src0"}, TensorArgument{src0_tensor}},
        {TensorParamName{"src1"}, TensorArgument{src1_tensor}},
        {TensorParamName{"dst"}, TensorArgument{dst_tensor}},
    };
    program.set_program_run_args(run_args);

    // Create the input data: src0 is random in [0, 14), src1 is random in [0, 8).
    std::vector<bfloat16> src0_vec(n_elements_per_tile);
    std::vector<bfloat16> src1_vec(n_elements_per_tile);
    std::mt19937 rng(std::random_device{}());
    std::uniform_real_distribution<float> dist1(0.0f, 14.0f);
    std::uniform_real_distribution<float> dist2(0.0f, 8.0f);
    for (size_t i = 0; i < n_elements_per_tile; ++i) {
        src0_vec[i] = bfloat16(dist1(rng));
        src1_vec[i] = bfloat16(dist2(rng));
    }

    // Upload the data from host to the device. The writes are queued; the command queue executes in order, so the
    // data is on the device before the program runs.
    cq.enqueue_write_tensor(HostTensor::from_vector(src0_vec, tile_spec), src0_tensor);
    cq.enqueue_write_tensor(HostTensor::from_vector(src1_vec, tile_spec), src1_tensor);

    // Run the program on the whole (1x1) mesh and wait for it to finish.
    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
    distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/false);
    distributed::Finish(cq);

    // Read the result back. to_vector() converts the tiles back into row-major order.
    std::vector<bfloat16> result_vec = cq.enqueue_read_tensor(dst_tensor).to_vector<bfloat16>();

    // Compare the results with the expected values.
    bool success = true;
    for (size_t i = 0; i < n_elements_per_tile; ++i) {
        float expected = static_cast<float>(src0_vec[i]) + static_cast<float>(src1_vec[i]);
        if (std::abs(expected - static_cast<float>(result_vec[i])) > 3e-1f) {
            fmt::print(
                stderr, "Mismatch at index {}: expected {}, got {}\n", i, expected, static_cast<float>(result_vec[i]));
            success = false;
        }
    }
    if (!success) {
        fmt::print("Error: Result does not match expected value!\n");
    } else {
        fmt::print("Success: Result matches expected value!\n");
    }
    mesh_device->close();
    return success ? 0 : 1;
}
