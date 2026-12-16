// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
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
#include <tt-metalium/utils/work_split.hpp>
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

/**
 * @brief Multi-core matrix multiplication using SPMD (Single Program, Multiple Data) parallelization.
 *
 * Performs C = A * B matrix multiplication by distributing output tiles across multiple Tensix nodes (cores).
 * Each node runs the same kernels but works on different portions of the output matrix,
 * making this a simple and efficient parallelization scheme.
 *
 * The program uses three kernels running in parallel on every node:
 * - Reader: Loads input matrix tiles from DRAM into dataflow buffers
 * - Compute: Performs tile-wise matrix multiplication (A_tile * B_tile = C_tile)
 * - Writer: Stores computed output tiles back to DRAM
 *
 * Work distribution is handled automatically - if output tiles don't divide evenly
 * across nodes, some nodes get one extra tile to balance the workload.
 *
 * @param a Input matrix A in row-major format (bfloat16 elements)
 * @param b Input matrix B in row-major format (bfloat16 elements)
 * @param output Output matrix C to store A*B result (bfloat16 elements, row-major)
 * @param M Number of rows in matrix A and output matrix C
 * @param N Number of columns in matrix B and output matrix C
 * @param K Number of columns in matrix A and rows in matrix B
 * @param mesh_device Target mesh device (1x1 or larger) for computation
 *
 * @note Matrix dimensions must be divisible by tile size (32x32) for this implementation
 * @note Uses dataflow buffers with 2 tiles for double-buffering to overlap compute and data movement
 */
void matmul_multi_core(
    const std::vector<bfloat16>& a,
    const std::vector<bfloat16>& b,
    std::vector<bfloat16>& output,
    uint32_t M,
    uint32_t N,
    uint32_t K,
    const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
    distributed::MeshCommandQueue& cq = mesh_device->mesh_command_queue(0);

    const uint32_t Mt = M / TILE_HEIGHT;  // Number of tiles in M dimension
    const uint32_t Kt = K / TILE_WIDTH;   // Number of tiles in K dimension
    const uint32_t Nt = N / TILE_WIDTH;   // Number of tiles in N dimension
    constexpr uint32_t single_tile_size = sizeof(bfloat16) * TILE_HEIGHT * TILE_WIDTH;  // 2 * 32 * 32 = 2048 bytes

    // Split the output tiles across the nodes of the compute grid.
    const CoreCoord core_grid = mesh_device->compute_with_storage_grid_size();
    const uint32_t num_output_tiles_total = Mt * Nt;
    auto [num_cores, all_cores, core_group_1, core_group_2, work_per_core1, work_per_core2] =
        split_work_to_cores(core_grid, num_output_tiles_total);

    // The matrices live in DRAM as tensors in TILE layout.
    const TensorSpec a_spec = matmul_common::matrix_spec(M, K);
    const TensorSpec b_spec = matmul_common::matrix_spec(K, N);
    const TensorSpec c_spec = matmul_common::matrix_spec(M, N);
    MeshTensor a_tensor = MeshTensor::allocate_on_device(*mesh_device, a_spec);
    MeshTensor b_tensor = MeshTensor::allocate_on_device(*mesh_device, b_spec);
    MeshTensor c_tensor = MeshTensor::allocate_on_device(*mesh_device, c_spec);

    // Dataflow buffers connecting the kernels. One instance of each is allocated on every node that runs the kernels.
    constexpr uint32_t num_dfb_tiles = 2;
    auto make_dfb = [&](const char* name) {
        return DataflowBufferSpec{
            .unique_id = DFBSpecName{name},
            .entry_size = single_tile_size,
            .num_entries = num_dfb_tiles,
            .data_format_metadata = tt::DataFormat::Float16_b,
        };
    };

    // Kt and Nt are the same on every node: compile-time arguments. Each node's share of the output tiles
    // (num_output_tiles starting at start_tile_id) is a per-node runtime argument.
    KernelSpec reader{
        .unique_id = KernelSpecName{"reader"},
        .source =
            OVERRIDE_KERNEL_PREFIX "matmul/matmul_multi_core/kernels/dataflow/reader_mm_output_tiles_partitioned.cpp",
        .dfb_bindings = {ProducerOf(DFBSpecName{"in0"}, "in0"), ProducerOf(DFBSpecName{"in1"}, "in1")},
        .tensor_bindings =
            {
                {.tensor_parameter_name = TensorParamName{"a"}, .accessor_name = "a"},
                {.tensor_parameter_name = TensorParamName{"b"}, .accessor_name = "b"},
            },
        .compile_time_args = {{"Kt", Kt}, {"Nt", Nt}},
        .runtime_arg_schema = {.runtime_arg_names = {"start_tile_id", "num_output_tiles"}},
        .hw_config = CreateReaderDataMovementConfig(),
    };
    KernelSpec writer{
        .unique_id = KernelSpecName{"writer"},
        .source =
            OVERRIDE_KERNEL_PREFIX "matmul/matmul_multi_core/kernels/dataflow/writer_unary_interleaved_start_id.cpp",
        .dfb_bindings = {ConsumerOf(DFBSpecName{"out"}, "out")},
        .tensor_bindings = {{.tensor_parameter_name = TensorParamName{"c"}, .accessor_name = "c"}},
        .runtime_arg_schema = {.runtime_arg_names = {"start_tile_id", "num_output_tiles"}},
        .hw_config = CreateWriterDataMovementConfig(),
    };
    KernelSpec compute{
        .unique_id = KernelSpecName{"compute"},
        .source = OVERRIDE_KERNEL_PREFIX "matmul/matmul_multi_core/kernels/compute/mm.cpp",
        .dfb_bindings =
            {
                ConsumerOf(DFBSpecName{"in0"}, "in0"),
                ConsumerOf(DFBSpecName{"in1"}, "in1"),
                ProducerOf(DFBSpecName{"out"}, "out"),
            },
        .compile_time_args = {{"Kt", Kt}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_output_tiles"}},
        .hw_config = ComputeHardwareConfig{.fpu_math_fidelity = MathFidelity::HiFi4},  // High fidelity math
    };

    ProgramSpec spec{
        .name = "matmul_multi_core",
        .kernels = {reader, writer, compute},
        .dataflow_buffers = {make_dfb("in0"), make_dfb("in1"), make_dfb("out")},
        .tensor_parameters =
            {
                TensorParameter{.unique_id = TensorParamName{"a"}, .spec = a_spec},
                TensorParameter{.unique_id = TensorParamName{"b"}, .spec = b_spec},
                TensorParameter{.unique_id = TensorParamName{"c"}, .spec = c_spec},
            },
        .work_units = {WorkUnitSpec{
            .name = "all_cores",
            .kernels = {KernelSpecName{"reader"}, KernelSpecName{"writer"}, KernelSpecName{"compute"}},
            .target_nodes = all_cores,
        }},
    };
    Program program(*mesh_device, spec);

    // Give every node its share of the output tiles.
    KernelRunArgs reader_args{.kernel = KernelSpecName{"reader"}};
    KernelRunArgs writer_args{.kernel = KernelSpecName{"writer"}};
    KernelRunArgs compute_args{.kernel = KernelSpecName{"compute"}};
    uint32_t work_offset = 0;
    auto work_groups = {std::make_pair(core_group_1, work_per_core1), std::make_pair(core_group_2, work_per_core2)};
    for (const auto& [ranges, work_per_core] : work_groups) {
        for (const auto& range : ranges.ranges()) {
            for (const auto& core : range) {
                AddRuntimeArgsForNode(
                    reader_args.runtime_arg_values,
                    core,
                    {{"start_tile_id", work_offset}, {"num_output_tiles", work_per_core}});
                AddRuntimeArgsForNode(
                    writer_args.runtime_arg_values,
                    core,
                    {{"start_tile_id", work_offset}, {"num_output_tiles", work_per_core}});
                AddRuntimeArgsForNode(compute_args.runtime_arg_values, core, {{"num_output_tiles", work_per_core}});
                work_offset += work_per_core;  // Update offset for next node
            }
        }
    }
    ProgramRunArgs run_args;
    run_args.kernel_run_args = {reader_args, writer_args, compute_args};
    run_args.tensor_args = {
        {TensorParamName{"a"}, TensorArgument{a_tensor}},
        {TensorParamName{"b"}, TensorArgument{b_tensor}},
        {TensorParamName{"c"}, TensorArgument{c_tensor}},
    };
    program.set_program_run_args(run_args);

    // Launch program & read the output back into the host vector
    // 1. Upload input data to the DRAM tensors (tilized on the way: the tensors are in TILE layout)
    // 2. Execute the program (all kernels run in parallel across nodes)
    // 3. Read back the result from DRAM to host memory (untilized back into row-major order)
    // The read blocks by default, so when it returns, the output vector is fully populated.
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

        // Create source data with specified matrix dimensions
        constexpr uint32_t M = 640;  // Number of rows in matrix A (user-defined)
        constexpr uint32_t N = 640;  // Number of columns in matrix B (user-defined)
        constexpr uint32_t K = 640;  // Inner dimension for multiplication (user-defined)

        // Ensure that the matrix dimensions are compatible with the tile size
        static_assert(M % TILE_HEIGHT == 0, "M must be divisible by TILE_HEIGHT");
        static_assert(N % TILE_WIDTH == 0, "N must be divisible by TILE_WIDTH");
        static_assert(K % TILE_WIDTH == 0, "K must be divisible by TILE_WIDTH");

        // Create random input vectors for matrices A and B
        std::mt19937 rng(std::random_device{}());
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::vector<bfloat16> src0_vec(M * K, 0);  // Matrix A (MxK)
        std::vector<bfloat16> src1_vec(K * N, 0);  // Matrix B (KxN)
        for (bfloat16& v : src0_vec) {
            v = bfloat16(dist(rng));
        }
        for (bfloat16& v : src1_vec) {
            v = bfloat16(dist(rng));
        }

        // Golden Matmul running on CPU (Float) - reference implementation for verification
        std::vector<bfloat16> golden_vec(M * N, 0);
        matmul_common::golden_matmul(src0_vec, src1_vec, golden_vec, M, N, K);

        // Calling the MatMul host program. Read the result into a host vector.
        std::vector<bfloat16> result_vec;
        matmul_multi_core(src0_vec, src1_vec, result_vec, M, N, K, mesh_device);

        fmt::print("Output vector of size {}\n", result_vec.size());

        // Calculate the Pearson correlation coefficient (PCC) between the golden vector and the result vector.
        // A PCC close to 1 indicates that the two vectors are very similar.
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
