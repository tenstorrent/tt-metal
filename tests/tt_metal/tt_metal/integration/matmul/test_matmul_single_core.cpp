// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <chrono>
#include <fmt/base.h>
#include <gtest/gtest.h>
#include <cstdlib>
#include <sys/types.h>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/data_formats/tilize_utils.hpp>
#include <algorithm>
#include <cstdint>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <tt_stl/assert.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include "mesh_dispatch_fixture.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include "hostdevcommon/kernel_structs.h"
#include <tt-logger/tt-logger.hpp>
#include "matmul_test_utils.hpp"
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt_stl/span.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include "tt_metal/test_utils/comparison.hpp"
#include "tt_metal/test_utils/deprecated/tensor.hpp"

namespace tt::tt_metal {

using std::vector;
using namespace tt;

namespace unit_tests_common::matmul::test_matmul_single_core {

using matmul_test::make_dm_config;

bool matmul_single_core(
    tt_metal::MeshDispatchFixture* fixture,
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    int M,
    int N,
    int K,
    int out_subblock_h,
    int out_subblock_w) {
    bool pass = true;

    const auto arch = mesh_device->arch();
    const NodeCoord node{0, 0};
    int in0_block_w = 2;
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

    uint32_t single_tile_size = 2 * 1024;
    TT_FATAL(
        M * in0_block_w * single_tile_size * 2 <= 130 * 1024,
        "Parameter mismatch {} {} {}",
        M,
        in0_block_w,
        single_tile_size);
    TT_FATAL(
        N * in0_block_w * single_tile_size * 2 <= 130 * 1024,
        "Parameter mismatch {} {} {}",
        N,
        in0_block_w,
        single_tile_size);
    TT_FATAL(M * N * single_tile_size <= 540 * 1024, "Parameter mismatch {} {} {}", M, N, single_tile_size);
    uint32_t dram_buffer_size_act =
        single_tile_size * M * K;  // num_tiles of FP16_B, hard-coded in the reader/writer kernels
    uint32_t dram_buffer_size_weights =
        single_tile_size * K * N;  // num_tiles of FP16_B, hard-coded in the reader/writer kernels
    uint32_t dram_buffer_size_out =
        single_tile_size * M * N;  // num_tiles of FP16_B, hard-coded in the reader/writer kernels

    distributed::DeviceLocalBufferConfig act_buffer_config = {
        .page_size = dram_buffer_size_act, .buffer_type = tt_metal::BufferType::DRAM, .bottom_up = false};
    distributed::ReplicatedBufferConfig act_replicated_buffer_config = {.size = dram_buffer_size_act};

    distributed::DeviceLocalBufferConfig weights_buffer_config = {
        .page_size = dram_buffer_size_weights, .buffer_type = tt_metal::BufferType::DRAM, .bottom_up = false};
    distributed::ReplicatedBufferConfig weights_replicated_buffer_config = {.size = dram_buffer_size_weights};

    distributed::DeviceLocalBufferConfig out_buffer_config = {
        .page_size = dram_buffer_size_out, .buffer_type = tt_metal::BufferType::DRAM, .bottom_up = false};
    distributed::ReplicatedBufferConfig out_replicated_buffer_config = {.size = dram_buffer_size_out};

    auto src0_dram_buffer =
        distributed::MeshBuffer::create(act_replicated_buffer_config, act_buffer_config, mesh_device.get());
    auto src1_dram_buffer =
        distributed::MeshBuffer::create(weights_replicated_buffer_config, weights_buffer_config, mesh_device.get());
    auto dst_dram_buffer =
        distributed::MeshBuffer::create(out_replicated_buffer_config, out_buffer_config, mesh_device.get());

    const DFBSpecName IN0_DFB{"in0_dfb"};
    const DFBSpecName IN1_DFB{"in1_dfb"};
    const DFBSpecName OUT_DFB{"out_dfb"};
    const DFBSpecName INTERM_DFB{"interm_dfb"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    constexpr auto PRODUCER = DFBEndpointType::PRODUCER;
    constexpr auto CONSUMER = DFBEndpointType::CONSUMER;
    constexpr auto STRIDED = DFBAccessPattern::STRIDED;

    uint32_t cb0_tiles = M * in0_block_w * 2;
    DataflowBufferSpec in0_dfb_spec{
        .unique_id = IN0_DFB,
        .entry_size = single_tile_size,
        .num_entries = cb0_tiles,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };

    uint32_t cb1_tiles = N * in0_block_w * 2;
    DataflowBufferSpec in1_dfb_spec{
        .unique_id = IN1_DFB,
        .entry_size = single_tile_size,
        .num_entries = cb1_tiles,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };

    // The output buffer and the partial-result (interm) buffer are the same size. On Wormhole/Blackhole they share
    // one L1 allocation (DFB aliasing), as the single two-index CircularBuffer of the Gen 1 test did. On Quasar they
    // are separate allocations: the interm buffer is an intra-Tensix (packer -> unpacker) DFB there.
    uint32_t num_output_tiles = M * N;
    DataflowBufferSpec out_dfb_spec{
        .unique_id = OUT_DFB,
        .entry_size = single_tile_size,
        .num_entries = num_output_tiles,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };
    DataflowBufferSpec interm_dfb_spec{
        .unique_id = INTERM_DFB,
        .entry_size = single_tile_size,
        .num_entries = num_output_tiles,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };
    if (arch != tt::ARCH::QUASAR) {
        out_dfb_spec.advanced_options.alias_with = {INTERM_DFB};
        interm_dfb_spec.advanced_options.alias_with = {OUT_DFB};
    }

    KernelSpec reader_spec{
        .unique_id = READER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_matmul_with_bias_blocked_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings =
            {{.dfb_spec_name = IN0_DFB, .accessor_name = "in0", .endpoint_type = PRODUCER, .access_pattern = STRIDED},
             {.dfb_spec_name = IN1_DFB, .accessor_name = "in1", .endpoint_type = PRODUCER, .access_pattern = STRIDED}},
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
        .hw_config = make_dm_config(arch, DataMovementProcessor::RISCV_1, NOC::RISCV_1_default),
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
        .hw_config = make_dm_config(arch, DataMovementProcessor::RISCV_0, NOC::RISCV_0_default),
    };

    int num_blocks = (K / in0_block_w);

    int in0_num_subblocks = (M / out_subblock_h);
    int in0_block_num_tiles = out_subblock_h * in0_block_w * in0_num_subblocks;
    int in0_subblock_num_tiles = out_subblock_h * in0_block_w;

    int in1_num_subblocks = (N / out_subblock_w);
    int in1_block_num_tiles = out_subblock_w * in0_block_w * in1_num_subblocks;
    int in1_per_core_w = out_subblock_w * in1_num_subblocks;

    int out_subblock_num_tiles = out_subblock_h * out_subblock_w;

    // The kernel holds a whole output sub-block in DEST. Half of Quasar's DEST (the double-buffered default) holds 8
    // Float16_b tiles, so a larger sub-block needs the whole DEST there.
    ComputeHardwareConfig compute_hw_config{};
    if (arch == tt::ARCH::QUASAR && out_subblock_num_tiles > 8) {
        compute_hw_config.double_buffer_dest = false;
    }

    // The compute kernel both fills and drains the interm buffer (a self-loop): it is bound as producer and as
    // consumer, under distinct accessor names.
    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = "tests/tt_metal/tt_metal/test_kernels/compute/matmul_large_block_zm_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings =
            {{.dfb_spec_name = IN0_DFB, .accessor_name = "in0", .endpoint_type = CONSUMER, .access_pattern = STRIDED},
             {.dfb_spec_name = IN1_DFB, .accessor_name = "in1", .endpoint_type = CONSUMER, .access_pattern = STRIDED},
             {.dfb_spec_name = OUT_DFB, .accessor_name = "out", .endpoint_type = PRODUCER, .access_pattern = STRIDED},
             {.dfb_spec_name = INTERM_DFB,
              .accessor_name = "interm",
              .endpoint_type = PRODUCER,
              .access_pattern = STRIDED},
             {.dfb_spec_name = INTERM_DFB,
              .accessor_name = "interm_in",
              .endpoint_type = CONSUMER,
              .access_pattern = STRIDED}},
        .compile_time_args =
            {{"in0_block_w", uint(in0_block_w)},
             {"in0_num_subblocks", uint(in0_num_subblocks)},
             {"in0_block_num_tiles", uint(in0_block_num_tiles)},
             {"in0_subblock_num_tiles", uint(in0_subblock_num_tiles)},

             {"in1_num_subblocks", uint(in1_num_subblocks)},
             {"in1_block_num_tiles", uint(in1_block_num_tiles)},
             {"in1_per_core_w", uint(in1_per_core_w)},

             {"num_blocks", uint(num_blocks)},

             {"out_subblock_h", uint(out_subblock_h)},
             {"out_subblock_w", uint(out_subblock_w)},
             {"out_subblock_num_tiles", uint(out_subblock_num_tiles)}},
        .hw_config = compute_hw_config,
    };

    WorkUnitSpec wu{.name = "main", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = node};

    ProgramSpec spec{
        .name = "matmul_single_core",
        .kernels = {reader_spec, writer_spec, compute_spec},
        .dataflow_buffers = {in0_dfb_spec, in1_dfb_spec, out_dfb_spec, interm_dfb_spec},
        .work_units = {wu},
    };

    distributed::MeshWorkload workload;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    workload.add_program(device_range, Program(*mesh_device, spec));
    auto& program_ = workload.get_programs().at(device_range);

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = READER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"src0_addr", src0_dram_buffer->address()},
                 {"src0_dram_bank_id", 0u},
                 {"src1_addr", src1_dram_buffer->address()},
                 {"src1_dram_bank_id", 0u},
                 {"num_blocks", (std::uint32_t)(K / in0_block_w)},
                 {"in0_block_tile_cnt", (std::uint32_t)(M * in0_block_w)},
                 {"in1_block_tile_cnt", (std::uint32_t)(N * in0_block_w)},
                 {"in0_block_size_bytes", (std::uint32_t)(M * in0_block_w * single_tile_size)},
                 {"in1_block_size_bytes", (std::uint32_t)(N * in0_block_w * single_tile_size)}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"dst_addr", dst_dram_buffer->address()},
                 {"dst_bank_id", 0u},
                 {"inner_r", (std::uint32_t)out_subblock_h},               // num tiles per sub block m
                 {"inner_c", (std::uint32_t)out_subblock_w},               // num tiles per sub block n
                 {"num_sub_blocks_m", (std::uint32_t)M / out_subblock_h},  // num sub blocks m
                 {"num_sub_blocks_n", (std::uint32_t)N / out_subblock_w},  // num sub blocks n
                 // bytes offset to next row within sub-block
                 {"stride_r", (std::uint32_t)out_subblock_w * single_tile_size * (N / out_subblock_w)},
                 // bytes offset to next row of sub-blocks
                 {"stride_subblock_r",
                  (std::uint32_t)out_subblock_h * out_subblock_w * single_tile_size * (N / out_subblock_w)},
                 // bytes offset to next sub-block
                 {"stride_subblock_c", (std::uint32_t)out_subblock_w * single_tile_size}}),
        },
        ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
    };
    program_.set_program_run_args(params);

    SHAPE shape = {1, 1, (std::uint32_t)(M * 32), (std::uint32_t)(K * 32)};
    tt::deprecated::Tensor<bfloat16> tensor = tt::deprecated::initialize_tensor<bfloat16>(
        shape, tt::deprecated::Initialize::RANDOM, 0, 100, std::chrono::system_clock::now().time_since_epoch().count());
    auto activations_tilized = tilize_swizzled(tensor.get_values(), M * 32, K * 32);
    auto activations_tile_layout =
        convert_layout_tile_swizzled_to_tile_nfaces(ttsl::make_const_span(activations_tilized));
    auto activations = pack_bfloat16_vec_into_uint32_vec(activations_tile_layout);
    auto activations_tile_transposed = tt_metal::transpose_tiles(activations, M, K, in0_block_w);
    fixture->WriteBuffer(mesh_device, src0_dram_buffer, activations_tile_transposed);

    auto identity = create_identity_matrix(K * 32, N * 32, std::min(K, N) * 32);  // bflaot16 32x32 identity
    auto identity_tilized = tilize_swizzled(identity, K * 32, N * 32);
    auto weights_tile_layout = convert_layout_tile_swizzled_to_tile_nfaces(ttsl::make_const_span(identity_tilized));
    auto weights = pack_bfloat16_vec_into_uint32_vec(weights_tile_layout);
    fixture->WriteBuffer(mesh_device, src1_dram_buffer, weights);

    log_debug(LogTest, "Launching kernels");
    fixture->RunProgram(mesh_device, workload);
    log_debug(LogTest, "Kernels done");

    std::vector<uint32_t> result_vec;
    fixture->ReadBuffer(mesh_device, dst_dram_buffer, result_vec);

    auto result_bfp16 = unpack_uint32_vec_into_bfloat16_vec(result_vec);
    auto result_flat_layout = convert_layout_tile_nfaces_to_tile_swizzled(ttsl::make_const_span(result_bfp16));
    auto result_untilized = untilize_swizzled(result_flat_layout, M * 32, N * 32);
    auto golden = tt_metal::select_columns(tensor.get_values(), M, K, std::min(K, N));
    pass &= test_utils::is_close_vectors<bfloat16>(golden, result_untilized, [&](const bfloat16& a, const bfloat16& b) {
        return tt::test_utils::is_close<bfloat16>(a, b, 0.015f);
    });

    return pass;
}
}  // namespace unit_tests_common::matmul::test_matmul_single_core

TEST_F(MeshDispatchFixture, TensixMatmulSingleCoreSmall) {
    uint32_t M = 4;
    uint32_t K = 4;
    uint32_t N = 4;
    int out_subblock_h = 4;
    int out_subblock_w = 4;

    for (const auto& device : devices_) {
        ASSERT_TRUE(unit_tests_common::matmul::test_matmul_single_core::matmul_single_core(
            this, device, M, N, K, out_subblock_h, out_subblock_w));
    }
}

TEST_F(MeshDispatchFixture, TensixMatmulSingleCore) {
    if (!this->IsSlowDispatch()) {
        GTEST_SKIP() << "Fast dispatch buffer memory issue, skipping for now";
    }
    uint32_t M = 16;
    uint32_t K = 16 * 12;
    uint32_t N = 16;
    int out_subblock_h = 4;
    int out_subblock_w = 2;
    for (const auto& device : devices_) {
        ASSERT_TRUE(unit_tests_common::matmul::test_matmul_single_core::matmul_single_core(
            this, device, M, N, K, out_subblock_h, out_subblock_w));
    }
}

}  // namespace tt::tt_metal
