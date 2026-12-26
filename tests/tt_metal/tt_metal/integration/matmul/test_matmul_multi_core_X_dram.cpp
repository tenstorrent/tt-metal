// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <chrono>
#include <fmt/base.h>
#include <gtest/gtest.h>
#include <sys/types.h>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/data_formats/tilize_utils.hpp>
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <tt_stl/assert.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include "mesh_dispatch_fixture.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include <tt-logger/tt-logger.hpp>
#include "matmul_test_utils.hpp"
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt_stl/span.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include "tt_metal/test_utils/deprecated/tensor.hpp"
#include <tt-umd/types/arch.hpp>

namespace tt::tt_metal {

using std::vector;
using namespace tt;

namespace unit_tests_common::matmul::test_matmul_multi_core_X_dram {

using namespace matmul_multi_core;

const KernelSpecName READER{"reader"};
const KernelSpecName WRITER{"writer"};

bool matmul_multi_core_single_dram(
    tt_metal::MeshDispatchFixture* fixture, const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
    bool pass = true;
    const auto arch = mesh_device->arch();
    CoreCoord compute_with_storage_grid_size = mesh_device->compute_with_storage_grid_size();
    int num_cores_r = compute_with_storage_grid_size.y;
    int num_cores_c = compute_with_storage_grid_size.x;
    log_info(LogTest, "Num cores r = {}, Num cores c = {}", num_cores_r, num_cores_c);
    // Per core: 8x4 output tiles, so two 4x2 output subblocks each way. K is at least N, so the identity weights
    // give every core a non-zero result.
    uint32_t M = 8 * num_cores_r;
    uint32_t N = 4 * num_cores_c;
    uint32_t K = std::max<uint32_t>(16, N);
    int out_subblock_h = 4;
    int out_subblock_w = 2;
    int in0_block_w = 2;
    int per_core_M = M / num_cores_r;
    int per_core_N = N / num_cores_c;
    uint32_t single_tile_size = SINGLE_TILE_SIZE;
    log_info(LogTest, "M = {}, N = {}, K = {}", M, N, K);
    log_info(LogTest, "Activation = {}x{}", M * 32, K * 32);
    log_info(LogTest, "Weights = {}x{}", K * 32, N * 32);
    log_info(
        LogTest,
        "Activation block = {}x{}, #blocks = {}, #sub-blocks = {}",
        out_subblock_h,
        in0_block_w,
        K / in0_block_w,
        M / out_subblock_h);
    log_info(
        LogTest,
        "Weights block = {}x{}, #blocks = {}, #sub-blocks = {}",
        out_subblock_w,
        in0_block_w,
        K / in0_block_w,
        N / out_subblock_w);
    SHAPE shape = {1, 1, M * 32, K * 32};
    tt::deprecated::Tensor<bfloat16> tensor = tt::deprecated::initialize_tensor<bfloat16>(
        shape, tt::deprecated::Initialize::RANDOM, 0, 100, std::chrono::system_clock::now().time_since_epoch().count());
    auto identity = create_identity_matrix(K * 32, N * 32, std::min(K, N) * 32);  // bflaot16 identity
    auto golden = tt_metal::select_columns(tensor.get_values(), M, K, N);

    const PerCoreMatmul mm{
        .per_core_M = per_core_M,
        .per_core_N = per_core_N,
        .K = (int)K,
        .in0_block_w = in0_block_w,
        .out_subblock_h = out_subblock_h,
        .out_subblock_w = out_subblock_w};

    CoreCoord start_core = {0, 0};
    CoreCoord end_core = {(std::size_t)num_cores_c - 1, (std::size_t)num_cores_r - 1};
    const CoreRange all_cores(start_core, end_core);

    KernelSpec reader_spec{
        .unique_id = READER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_matmul_with_bias_blocked_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ProducerOf(IN0_DFB, "in0"), ProducerOf(IN1_DFB, "in1")},
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"src0_addr",
                  "src0_dram_bank_id",
                  "src1_addr",
                  "src1_dram_bank_id",
                  "num_blocks",
                  "in0_block_tile_cnt",
                  "in1_block_tile_cnt",
                  "in0_block_size_bytes",
                  "in1_block_size_bytes"}},
        .hw_config = make_dm_config(arch, tt_metal::DataMovementProcessor::RISCV_1, tt_metal::NOC::RISCV_1_default),
    };

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unswizzle_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(OUT_DFB, "in")},
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"dst_addr",
                  "dst_bank_id",
                  "inner_r",
                  "inner_c",
                  "num_sub_blocks_m",
                  "num_sub_blocks_n",
                  "stride_r",
                  "stride_subblock_r",
                  "stride_subblock_c"}},
        .hw_config = make_dm_config(arch, tt_metal::DataMovementProcessor::RISCV_0, tt_metal::NOC::RISCV_0_default),
    };

    WorkUnitSpec wu{.name = "main", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = all_cores};
    ProgramSpec spec{
        .name = "matmul_multi_core_single_dram",
        .kernels = {reader_spec, writer_spec, make_compute_spec(mm)},
        .dataflow_buffers = make_dfb_specs(arch, mm),
        .work_units = {wu},
    };
    Program program(*mesh_device, spec);

    ////////////////////////////////////////////////////////////////////////////
    //                      Execute Application
    ////////////////////////////////////////////////////////////////////////////
    log_debug(LogTest, "Slicing input tensors and copying them to dram along with sending runtime args to device");

    // Every core has its own activation, weights and output buffer. The kernels treat each one as a single block of
    // memory in one DRAM bank, so the page size equals the buffer size and the bank id is 0.
    uint32_t dram_buffer_size_act =
        single_tile_size * per_core_M * K;  // num_tiles of FP16_B, hard-coded in the reader/writer kernels
    uint32_t dram_buffer_size_weights =
        single_tile_size * K * per_core_N;  // num_tiles of FP16_B, hard-coded in the reader/writer kernels
    uint32_t dram_buffer_size_out =
        single_tile_size * per_core_M * per_core_N;  // num_tiles of FP16_B, hard-coded in the reader/writer kernels
    auto make_single_bank_buffer = [&](uint32_t size) {
        return distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = size},
            {.page_size = size, .buffer_type = tt_metal::BufferType::DRAM},
            mesh_device.get());
    };
    const uint32_t dram_bank_id = 0;
    std::vector<std::shared_ptr<distributed::MeshBuffer>> src0_dram_buffers;
    std::vector<std::shared_ptr<distributed::MeshBuffer>> src1_dram_buffers;
    std::vector<std::shared_ptr<distributed::MeshBuffer>> dst_dram_buffers;

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    for (int i = 0; i < num_cores_r; i++) {
        std::vector<bfloat16> activation_slice =
            tt_metal::get_row_slice(tensor.get_values(), num_cores_r, i, M * 32, K * 32);
        for (int j = 0; j < num_cores_c; j++) {
            std::vector<bfloat16> weights_slice = tt_metal::get_col_slice(identity, num_cores_c, j, K * 32, N * 32);
            CoreCoord core = {(std::size_t)j, (std::size_t)i};

            src0_dram_buffers.push_back(make_single_bank_buffer(dram_buffer_size_act));
            src1_dram_buffers.push_back(make_single_bank_buffer(dram_buffer_size_weights));
            dst_dram_buffers.push_back(make_single_bank_buffer(dram_buffer_size_out));
            uint32_t dram_buffer_src0_addr = src0_dram_buffers.back()->address();
            uint32_t dram_buffer_src1_addr = src1_dram_buffers.back()->address();
            uint32_t dram_buffer_dst_addr = dst_dram_buffers.back()->address();

            auto activations_tilized = tilize_swizzled(activation_slice, per_core_M * 32, K * 32);
            auto activations_tile_layout =
                convert_layout_tile_swizzled_to_tile_nfaces(ttsl::make_const_span(activations_tilized));
            auto activations = pack_bfloat16_vec_into_uint32_vec(activations_tile_layout);
            auto activations_tile_transposed = tt_metal::transpose_tiles(activations, per_core_M, K, in0_block_w);
            fixture->WriteBuffer(mesh_device, src0_dram_buffers.back(), activations_tile_transposed);

            auto identity_tilized = tilize_swizzled(weights_slice, K * 32, per_core_N * 32);
            auto weights_tile_layout =
                convert_layout_tile_swizzled_to_tile_nfaces(ttsl::make_const_span(identity_tilized));
            auto weights = pack_bfloat16_vec_into_uint32_vec(weights_tile_layout);
            fixture->WriteBuffer(mesh_device, src1_dram_buffers.back(), weights);

            set_args_for_node(
                reader_run_args,
                core,
                {{"src0_addr", dram_buffer_src0_addr},
                 {"src0_dram_bank_id", dram_bank_id},
                 {"src1_addr", dram_buffer_src1_addr},
                 {"src1_dram_bank_id", dram_bank_id},
                 {"num_blocks", (std::uint32_t)(K / in0_block_w)},
                 {"in0_block_tile_cnt", (std::uint32_t)per_core_M * in0_block_w},
                 {"in1_block_tile_cnt", (std::uint32_t)per_core_N * in0_block_w},
                 {"in0_block_size_bytes", (std::uint32_t)per_core_M * in0_block_w * single_tile_size},
                 {"in1_block_size_bytes", (std::uint32_t)per_core_N * in0_block_w * single_tile_size}});

            set_args_for_node(
                writer_run_args,
                core,
                {{"dst_addr", dram_buffer_dst_addr},
                 {"dst_bank_id", dram_bank_id},
                 {"inner_r", (std::uint32_t)out_subblock_h},                        // num tiles per sub block m
                 {"inner_c", (std::uint32_t)out_subblock_w},                        // num tiles per sub block n
                 {"num_sub_blocks_m", (std::uint32_t)per_core_M / out_subblock_h},  // num sub blocks m
                 {"num_sub_blocks_n", (std::uint32_t)per_core_N / out_subblock_w},  // num sub blocks n
                 // bytes offset to next row within sub-block
                 {"stride_r", (std::uint32_t)out_subblock_w * single_tile_size * (per_core_N / out_subblock_w)},
                 // bytes offset to next row of sub-blocks
                 {"stride_subblock_r",
                  (std::uint32_t)out_subblock_h * out_subblock_w * single_tile_size * (per_core_N / out_subblock_w)},
                 {"stride_subblock_c", (std::uint32_t)out_subblock_w * single_tile_size}});
        }
    }

    ProgramRunArgs params;
    params.kernel_run_args = {reader_run_args, writer_run_args, KernelRunArgs{.kernel = COMPUTE}};
    program.set_program_run_args(params);

    log_debug(LogTest, "Copying inputs to dram and runtime args to cores complete");

    log_debug(LogTest, "Running Matmul {} core test", num_cores_c * num_cores_r);

    distributed::MeshWorkload workload;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    workload.add_program(device_range, std::move(program));
    fixture->RunProgram(mesh_device, workload);
    log_debug(LogTest, "Matmul test done");
    log_debug(LogTest, "Gathering data back from dram and checking against golden");
    for (int i = 0; i < num_cores_r; i++) {
        auto golden_row = tt_metal::get_row_slice(golden, num_cores_r, i, M * 32, N * 32);
        for (int j = 0; j < num_cores_c; j++) {
            auto per_core_golden = tt_metal::get_col_slice(golden_row, num_cores_c, j, per_core_M * 32, N * 32);
            std::vector<uint32_t> result_vec;
            int core_index = (i * num_cores_c) + j;
            fixture->ReadBuffer(mesh_device, dst_dram_buffers.at(core_index), result_vec);
            auto result_bfp16 = unpack_uint32_vec_into_bfloat16_vec(result_vec);
            auto result_flat_layout = convert_layout_tile_nfaces_to_tile_swizzled(ttsl::make_const_span(result_bfp16));
            auto result_untilized = untilize_swizzled(result_flat_layout, per_core_M * 32, per_core_N * 32);
            pass &= (per_core_golden == result_untilized);
        }
    }
    log_debug(LogTest, "Golden check complete");
    return pass;
}

bool matmul_multi_core_multi_dram(
    tt_metal::MeshDispatchFixture* fixture, const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
    bool pass = true;
    const auto arch = mesh_device->arch();
    int num_cores_r = mesh_device->compute_with_storage_grid_size().y;
    int num_cores_c = mesh_device->compute_with_storage_grid_size().x;
    // Per core: 8x4 output tiles, so two 4x2 output subblocks each way. K is at least N, so the identity weights
    // give every core a non-zero result.
    uint32_t M = 8 * num_cores_r;
    uint32_t N = 4 * num_cores_c;
    uint32_t K = std::max<uint32_t>(16, N);
    int out_subblock_h = 4;
    int out_subblock_w = 2;
    int in0_block_w = 2;
    int per_core_M = M / num_cores_r;
    int per_core_N = N / num_cores_c;
    log_info(LogTest, "num_cores_r={}, num_cores_c={}", num_cores_r, num_cores_c);
    log_info(LogTest, "M = {}, N = {}, K = {}", M, N, K);
    log_info(LogTest, "Activation = {}x{}", M * 32, K * 32);
    log_info(LogTest, "Weights = {}x{}", K * 32, N * 32);
    log_info(
        LogTest,
        "Activation block = {}x{}, #blocks = {}, #sub-blocks = {}",
        per_core_M,
        in0_block_w,
        K / in0_block_w,
        per_core_M / out_subblock_h);
    log_info(
        LogTest,
        "Weights block = {}x{}, #blocks = {}, #sub-blocks = {}",
        in0_block_w,
        per_core_N,
        K / in0_block_w,
        per_core_N / out_subblock_w);
    SHAPE shape = {1, 1, M * 32, K * 32};
    tt::deprecated::Tensor<bfloat16> tensor =
        tt::deprecated::initialize_tensor<bfloat16>(shape, tt::deprecated::Initialize::RANDOM, 0, 100, 10 /* seed */);
    auto identity = create_identity_matrix(K * 32, N * 32, std::min(K, N) * 32);  // bfloat16 identity

    const PerCoreMatmul mm{
        .per_core_M = per_core_M,
        .per_core_N = per_core_N,
        .K = (int)K,
        .in0_block_w = in0_block_w,
        .out_subblock_h = out_subblock_h,
        .out_subblock_w = out_subblock_w};

    CoreCoord start_core = {0, 0};
    CoreCoord end_core = {(std::size_t)num_cores_c - 1, (std::size_t)num_cores_r - 1};
    const CoreRange all_cores(start_core, end_core);

    // Activation, weights and output tensors: one tile per page, interleaved over all DRAM banks.
    auto activation_tensor = make_tile_tensor(mesh_device, M * K);
    auto weight_tensor = make_tile_tensor(mesh_device, K * N);
    auto out_tensor = make_tile_tensor(mesh_device, M * N);

    const NamedArgs reader_arg_template = tile_layout_reader_args(mm, N, 0, 0);
    const NamedArgs writer_arg_template = tile_layout_writer_args(mm, N, 0, 0);

    KernelSpec reader_spec{
        .unique_id = READER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_matmul_tile_layout.cpp",
        .num_threads = 1,
        .dfb_bindings = {ProducerOf(IN0_DFB, "in0"), ProducerOf(IN1_DFB, "in1")},
        .tensor_bindings =
            {{.tensor_parameter_name = IN0_TENSOR, .accessor_name = "in0_tensor"},
             {.tensor_parameter_name = IN1_TENSOR, .accessor_name = "in1_tensor"}},
        .runtime_arg_schema = {.runtime_arg_names = arg_names(reader_arg_template)},
        .hw_config = make_dm_config(arch, tt_metal::DataMovementProcessor::RISCV_1, tt_metal::NOC::RISCV_1_default),
    };

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_matmul_tile_layout.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(OUT_DFB, "in")},
        .tensor_bindings = {{.tensor_parameter_name = OUT_TENSOR, .accessor_name = "out_tensor"}},
        .runtime_arg_schema = {.runtime_arg_names = arg_names(writer_arg_template)},
        .hw_config = make_dm_config(arch, tt_metal::DataMovementProcessor::RISCV_0, tt_metal::NOC::RISCV_0_default),
    };

    WorkUnitSpec wu{.name = "main", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = all_cores};
    ProgramSpec spec{
        .name = "matmul_multi_core_multi_dram",
        .kernels = {reader_spec, writer_spec, make_compute_spec(mm)},
        .dataflow_buffers = make_dfb_specs(arch, mm),
        .tensor_parameters =
            {{.unique_id = IN0_TENSOR, .spec = activation_tensor.tensor.tensor_spec()},
             {.unique_id = IN1_TENSOR, .spec = weight_tensor.tensor.tensor_spec()},
             {.unique_id = OUT_TENSOR, .spec = out_tensor.tensor.tensor_spec()}},
        .work_units = {wu},
    };
    Program program(*mesh_device, spec);

    ////////////////////////////////////////////////////////////////////////////
    //                      Execute Application
    ////////////////////////////////////////////////////////////////////////////
    log_debug(LogTest, "Scattering inputs (activation & weights) to dram channels using tiled layout");
    auto activations_tilized = tilize_swizzled(tensor.get_values(), M * 32, K * 32);
    auto activations_tile_layout =
        convert_layout_tile_swizzled_to_tile_nfaces(ttsl::make_const_span(activations_tilized));
    auto activations = pack_bfloat16_vec_into_uint32_vec(activations_tile_layout);
    pass &= move_tiles_to_dram(mesh_device, activations, M, K, activation_tensor.io);

    auto identity_tilized = tilize_swizzled(identity, K * 32, N * 32);
    auto weights_tile_layout = convert_layout_tile_swizzled_to_tile_nfaces(ttsl::make_const_span(identity_tilized));
    auto weights = pack_bfloat16_vec_into_uint32_vec(weights_tile_layout);
    pass &= move_tiles_to_dram(mesh_device, weights, K, N, weight_tensor.io);
    log_debug(LogTest, "Copying inputs to dram complete");

    log_debug(LogTest, "Writing kernel runtime args to device");
    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    for (int core_idx_y = 0; core_idx_y < num_cores_r; core_idx_y++) {
        for (int core_idx_x = 0; core_idx_x < num_cores_c; core_idx_x++) {
            CoreCoord core = {(std::size_t)core_idx_x, (std::size_t)core_idx_y};
            set_args_for_node(reader_run_args, core, tile_layout_reader_args(mm, N, core_idx_x, core_idx_y));
            set_args_for_node(writer_run_args, core, tile_layout_writer_args(mm, N, core_idx_x, core_idx_y));
        }
    }
    ProgramRunArgs params;
    params.kernel_run_args = {reader_run_args, writer_run_args, KernelRunArgs{.kernel = COMPUTE}};
    params.tensor_args = {
        {IN0_TENSOR, ProgramRunArgs::TensorArgument{activation_tensor.tensor}},
        {IN1_TENSOR, ProgramRunArgs::TensorArgument{weight_tensor.tensor}},
        {OUT_TENSOR, ProgramRunArgs::TensorArgument{out_tensor.tensor}}};
    program.set_program_run_args(params);
    log_debug(LogTest, "Writing kernel runtime args to device complete");

    log_debug(LogTest, "Running Matmul {} core test", num_cores_r * num_cores_c);
    distributed::MeshWorkload workload;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    workload.add_program(device_range, std::move(program));
    fixture->RunProgram(mesh_device, workload);

    log_debug(LogTest, "Matmul test done");
    log_debug(LogTest, "Gathering data back from dram and checking against golden");

    vector<uint32_t> result;
    fixture->ReadBuffer(mesh_device, out_tensor.io, result);
    auto golden = tt_metal::select_columns(tensor.get_values(), M, K, N);
    pass &= tile_layout_output_matches_golden(result, golden, M, N);
    log_debug(LogTest, "Golden check complete");
    return pass;
}

}  // namespace unit_tests_common::matmul::test_matmul_multi_core_X_dram

TEST_F(MeshDispatchFixture, TensixMatmulMultiCoreSingleDRAM) {
    if (!this->IsSlowDispatch()) {
        GTEST_SKIP() << "This test is only supported in slow dispatch mode";
    }
    if (this->arch_ == tt::ARCH::WORMHOLE_B0) {
        GTEST_SKIP() << "This test is disabled in WH B0";
    }

    for (const auto& device : devices_) {
        ASSERT_TRUE(
            unit_tests_common::matmul::test_matmul_multi_core_X_dram::matmul_multi_core_single_dram(this, device));
    }
}

TEST_F(MeshDispatchFixture, TensixMatmulMultiCoreMultiDRAM) {
    if (this->arch_ == tt::ARCH::BLACKHOLE) {
        GTEST_SKIP() << "This test is disabled on Blackhole";
    }
    for (const auto& device : devices_) {
        ASSERT_TRUE(
            unit_tests_common::matmul::test_matmul_multi_core_X_dram::matmul_multi_core_multi_dram(this, device));
    }
}

}  // namespace tt::tt_metal
