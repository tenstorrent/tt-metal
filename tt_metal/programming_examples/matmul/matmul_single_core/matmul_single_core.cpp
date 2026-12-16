// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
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

#include <matmul_common.hpp>

using namespace tt::constants;
using namespace tt::tt_metal;

#ifndef OVERRIDE_KERNEL_PREFIX
#define OVERRIDE_KERNEL_PREFIX ""
#endif

// Matrix multiplication on a single Tensix node: output = a * b, with a of size MxK and b of size KxN.
// The inputs are row-major host vectors; the result is returned row-major in output.
void matmul_single_core(
    const std::vector<bfloat16>& a,
    const std::vector<bfloat16>& b,
    std::vector<bfloat16>& output,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
    distributed::MeshCommandQueue& cq = mesh_device->mesh_command_queue(0);
    constexpr NodeCoord node = {0, 0};

    // The matrices in tiles: the device works on 32x32 tiles.
    const uint32_t Mt = M / TILE_HEIGHT;
    const uint32_t Kt = K / TILE_WIDTH;
    const uint32_t Nt = N / TILE_WIDTH;
    constexpr uint32_t single_tile_size = sizeof(bfloat16) * TILE_HEIGHT * TILE_WIDTH;

    // The matrices live in DRAM as tensors in TILE layout.
    const TensorSpec a_spec = matmul_common::matrix_spec(M, K);
    const TensorSpec b_spec = matmul_common::matrix_spec(K, N);
    const TensorSpec c_spec = matmul_common::matrix_spec(M, N);
    MeshTensor a_tensor = MeshTensor::allocate_on_device(*mesh_device, a_spec);
    MeshTensor b_tensor = MeshTensor::allocate_on_device(*mesh_device, b_spec);
    MeshTensor c_tensor = MeshTensor::allocate_on_device(*mesh_device, c_spec);

    // Two input dataflow buffers (reader -> compute) and one output dataflow buffer (compute -> writer), each holding
    // 2 tiles so that data movement and compute can overlap.
    constexpr uint32_t num_dfb_tiles = 2;
    auto make_dfb = [&](const char* name) {
        return DataflowBufferSpec{
            .unique_id = DFBSpecName{name},
            .entry_size = single_tile_size,
            .num_entries = num_dfb_tiles,
            .data_format_metadata = tt::DataFormat::Float16_b,
        };
    };

    // The matrix dimensions (in tiles) are compile-time arguments of all three kernels.
    const KernelSpec::CompileTimeArgs dims = {{"Mt", Mt}, {"Kt", Kt}, {"Nt", Nt}};
    KernelSpec reader{
        .unique_id = KernelSpecName{"reader"},
        .source = OVERRIDE_KERNEL_PREFIX "matmul/matmul_single_core/kernels/dataflow/reader_single_core_mm.cpp",
        .dfb_bindings = {ProducerOf(DFBSpecName{"in0"}, "in0"), ProducerOf(DFBSpecName{"in1"}, "in1")},
        .tensor_bindings =
            {
                {.tensor_parameter_name = TensorParamName{"a"}, .accessor_name = "a"},
                {.tensor_parameter_name = TensorParamName{"b"}, .accessor_name = "b"},
            },
        .compile_time_args = dims,
        .hw_config = CreateReaderDataMovementConfig(),
    };
    KernelSpec writer{
        .unique_id = KernelSpecName{"writer"},
        .source = OVERRIDE_KERNEL_PREFIX "matmul/matmul_single_core/kernels/dataflow/writer_single_core_mm.cpp",
        .dfb_bindings = {ConsumerOf(DFBSpecName{"out"}, "out")},
        .tensor_bindings = {{.tensor_parameter_name = TensorParamName{"c"}, .accessor_name = "c"}},
        .compile_time_args = dims,
        .hw_config = CreateWriterDataMovementConfig(),
    };
    KernelSpec compute{
        .unique_id = KernelSpecName{"compute"},
        .source = OVERRIDE_KERNEL_PREFIX "matmul/matmul_single_core/kernels/compute/mm.cpp",
        .dfb_bindings =
            {
                ConsumerOf(DFBSpecName{"in0"}, "in0"),
                ConsumerOf(DFBSpecName{"in1"}, "in1"),
                ProducerOf(DFBSpecName{"out"}, "out"),
            },
        .compile_time_args = dims,
        .hw_config = ComputeHardwareConfig{.fpu_math_fidelity = MathFidelity::HiFi4},
    };

    ProgramSpec spec{
        .name = "matmul_single_core",
        .kernels = {reader, writer, compute},
        .dataflow_buffers = {make_dfb("in0"), make_dfb("in1"), make_dfb("out")},
        .tensor_parameters =
            {
                TensorParameter{.unique_id = TensorParamName{"a"}, .spec = a_spec},
                TensorParameter{.unique_id = TensorParamName{"b"}, .spec = b_spec},
                TensorParameter{.unique_id = TensorParamName{"c"}, .spec = c_spec},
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
        {TensorParamName{"a"}, TensorArgument{a_tensor}},
        {TensorParamName{"b"}, TensorArgument{b_tensor}},
        {TensorParamName{"c"}, TensorArgument{c_tensor}},
    };
    program.set_program_run_args(run_args);

    // Upload the inputs, run the program and read the result back.
    // The Tenstorrent hardware operates on data in 32x32 tiles rather than in row-major format. Since the tensors are
    // in TILE layout, the conversion happens on the host as part of the transfer: HostTensor::from_vector tilizes the
    // row-major data (each 32x32 tile is stored contiguously, which matches the access pattern of the matrix engine),
    // and to_vector() untilizes the result back into row-major order.
    cq.enqueue_write_tensor(HostTensor::from_vector(a, a_spec), a_tensor);
    cq.enqueue_write_tensor(HostTensor::from_vector(b, b_spec), b_tensor);
    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
    distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/false);
    output = cq.enqueue_read_tensor(c_tensor).to_vector<bfloat16>();
}

int main() {
    bool pass = true;

    try {
        constexpr int device_id = 0;
        std::shared_ptr<distributed::MeshDevice> mesh_device = distributed::MeshDevice::create_unit_mesh(device_id);

        constexpr uint32_t M = 640;  // user-defined
        constexpr uint32_t N = 640;  // user-defined
        constexpr uint32_t K = 640;  // user-defined

        static_assert(M % TILE_HEIGHT == 0, "M must be divisible by TILE_HEIGHT");
        static_assert(N % TILE_WIDTH == 0, "N must be divisible by TILE_WIDTH");
        static_assert(K % TILE_WIDTH == 0, "K must be divisible by TILE_WIDTH");

        std::mt19937 rng(std::random_device{}());
        std::uniform_real_distribution<float> dist(0.f, 1.0f);
        std::vector<bfloat16> src0_vec(M * K);
        std::vector<bfloat16> src1_vec(K * N);
        for (bfloat16& v : src0_vec) {
            v = bfloat16(dist(rng));
        }
        for (bfloat16& v : src1_vec) {
            v = bfloat16(dist(rng));
        }

        // Golden matmul running on the CPU: the reference implementation for verification.
        std::vector<bfloat16> golden_vec(M * N, 0);
        matmul_common::golden_matmul(src0_vec, src1_vec, golden_vec, M, N, K);

        std::vector<bfloat16> result_vec;
        matmul_single_core(src0_vec, src1_vec, result_vec, M, N, K, mesh_device);

        fmt::print("Output vector of size {}\n", result_vec.size());

        float pearson = matmul_common::check_bfloat16_vector_pcc(golden_vec, result_vec);
        fmt::print("Metalium vs Golden -- PCC = {}\n", pearson);
        if (pearson <= 0.97) {
            fmt::print(stderr, "PCC not high enough. Result PCC: {}, Expected PCC: 0.97\n", pearson);
            pass = false;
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
