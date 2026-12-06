// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt_stl/reflection.hpp>
#include "common/device_fixture.hpp"

#include <chrono>
#include <cerrno>
#include <fmt/base.h>
#include <cstdlib>
#include <sys/types.h>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/data_formats/tilize_utils.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <tt_stl/assert.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include "hostdevcommon/kernel_structs.h"
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt_stl/span.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "impl/program/program_impl.hpp"
#include "tt_metal/test_utils/deprecated/tensor.hpp"

//////////////////////////////////////////////////////////////////////////////////////////
// This test is similar to test_matmul_large_block.
// The only difference is that it uses generic_binary_reader_kernel instead of reader_matmul_blocked kernel.
//////////////////////////////////////////////////////////////////////////////////////////
using std::vector;
using namespace tt;
using namespace tt::tt_metal;

// Named (not anonymous) so helper names cannot collide with other tests in the unity build.
namespace test_generic_binary_reader_matmul_large_block_ns {

// Transpose 2D matrix of tiles so that its column major of tiles instead of row major.
// this is usually used for activation so that blocks data is contiguous in memory
// until we have a more generalized read kernel that can read tiles from different
// location in memory to make up a block in the activations CB
std::vector<std::uint32_t> transpose_tiles(
    std::vector<std::uint32_t> data, int row_tiles, int col_tiles, int in0_block_w) {
    std::vector<std::uint32_t> result;
    int tile_size = 512;
    for (int c = 0; c < col_tiles; c += in0_block_w) {
        for (int r = 0; r < row_tiles; r++) {
            for (int k = 0; k < in0_block_w; k++) {
                int offset = (tile_size * col_tiles * r) + (c * tile_size) + (k * tile_size);
                for (int i = 0; i < tile_size; i++) {
                    result.push_back(data.at(offset + i));
                }
            }
        }
    }
    return result;
}

// Wormhole/Blackhole pick the processor/noc through config_1xx; Quasar ignores it and runs the DFBs with explicit
// sync (the kernels do their own reserve/push/wait/pop).
DataMovementHardwareConfig make_dm_config(tt::ARCH arch, DataMovementProcessor processor, NOC noc) {
    if (arch == tt::ARCH::QUASAR) {
        return DataMovementHardwareConfig{
            .config_2xx =
                DataMovementHardwareConfig::DataMovement2XXConfig{
                    .disable_dfb_implicit_sync_for_all = true,
                },
        };
    }
    return DataMovementHardwareConfig{
        .config_1xx =
            DataMovementHardwareConfig::DataMovement1XXConfig{
                .processor = processor,
                .noc = noc,
            },
    };
}

[[maybe_unused]] void print_faces(std::vector<bfloat16> data, const std::string& name) {
    std::cout << name << ": " << std::endl;

    int tile_index = 0;
    int face_index = 0;
    for (int i = 0; i < data.size(); i++) {
        if (i % 256 == 0) {
            std::cout << "Tile " << tile_index / 4 << std::endl;
            std::cout << "Face = " << face_index << std::endl;
            face_index++;
            tile_index++;
            if (face_index == 4) {
                face_index = 0;
            }
        }
        std::cout << static_cast<float>(data.at(i)) << ", ";
        if ((i + 1) % 16 == 0) {
            std::cout << std::endl;
        }
    }
    std::cout << std::endl;
}

TEST_F(UnitMeshFixture, GenericBinaryReaderMatmulLargeBlock) {
    bool pass = true;

    try {
        const auto arch = this->device().arch();
        CoreCoord core = {0, 0};
        const NodeCoord node = core;
        uint32_t M = 2;
        uint32_t K = 18;
        uint32_t N = K;
        int out_subblock_h = 2;
        int out_subblock_w = 3;
        int in0_block_w = 1;

        uint32_t single_tile_size = 2 * 1024;
        TT_FATAL(M * in0_block_w * single_tile_size * 2 <= 100 * 1024, "Error");
        TT_FATAL(N * in0_block_w * single_tile_size * 2 <= 100 * 1024, "Error");
        TT_FATAL(M * N * single_tile_size <= 600 * 1024, "Error");
        uint32_t dram_buffer_size_act =
            single_tile_size * M * K;  // num_tiles of FP16_B, hard-coded in the reader/writer kernels
        uint32_t dram_buffer_size_weights =
            single_tile_size * K * N;  // num_tiles of FP16_B, hard-coded in the reader/writer kernels
        uint32_t dram_buffer_size_out =
            single_tile_size * M * N;  // num_tiles of FP16_B, hard-coded in the reader/writer kernels

        // The kernels treat each buffer as one page, so each page size must equal its buffer size.
        auto src0_dram_buffer = distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = dram_buffer_size_act},
            {.page_size = dram_buffer_size_act, .buffer_type = BufferType::DRAM},
            &this->device());
        auto src1_dram_buffer = distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = dram_buffer_size_weights},
            {.page_size = dram_buffer_size_weights, .buffer_type = BufferType::DRAM},
            &this->device());
        auto dst_dram_buffer = distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = dram_buffer_size_out},
            {.page_size = dram_buffer_size_out, .buffer_type = BufferType::DRAM},
            &this->device());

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

        // The output buffer and the partial-result (interm) buffer are the same size. On Wormhole/Blackhole they
        // share one L1 allocation (DFB aliasing), as the single two-index CircularBuffer of the Gen 1 test did. On
        // Quasar they are separate allocations: the interm buffer is an intra-Tensix (packer -> unpacker) DFB there,
        // and sharing its memory with the packer -> writer output DFB is not needed for what the test checks.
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

        // create source addresses
        uint32_t face_width = 16;
        uint32_t face_height = 16;
        uint32_t num_faces = 4;
        uint32_t dram_read_size_bytes = face_width * sizeof(bfloat16);
        uint32_t num_addresses_per_tile = face_height * num_faces;
        uint32_t num_addresses = M * K * num_addresses_per_tile;
        uint32_t src0_num_tiles_per_block = M * in0_block_w;
        uint32_t src1_num_tiles_per_block = N * in0_block_w;
        // Activation is already in tilized layout in DRAM
        // Same source and destination address
        std::vector<uint32_t> source_addresses;
        source_addresses.reserve(num_addresses);
        for (uint32_t i = 0; i < num_addresses; i++) {
            source_addresses.push_back(i * dram_read_size_bytes);
        }
        int num_blocks = K / in0_block_w;
        uint32_t src0_num_reads_per_block = src0_num_tiles_per_block * num_addresses_per_tile;
        uint32_t src1_num_bytes_per_block = src1_num_tiles_per_block * single_tile_size;
        TT_FATAL(source_addresses.size() == num_blocks * src0_num_reads_per_block, "Error");

        auto source_addresses_in_l1 = distributed::MeshBuffer::create(
            distributed::ReplicatedBufferConfig{.size = source_addresses.size() * sizeof(uint32_t)},
            {.page_size = source_addresses.size() * sizeof(uint32_t), .buffer_type = BufferType::L1},
            &this->device());
        auto source_addresses_in_l1_addr = source_addresses_in_l1->address();

        KernelSpec reader_spec{
            .unique_id = READER,
            .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/generic_binary_reader_blocked.cpp",
            .num_threads = 1,
            .dfb_bindings =
                {{.dfb_spec_name = IN0_DFB,
                  .accessor_name = "in0",
                  .endpoint_type = PRODUCER,
                  .access_pattern = STRIDED},
                 {.dfb_spec_name = IN1_DFB,
                  .accessor_name = "in1",
                  .endpoint_type = PRODUCER,
                  .access_pattern = STRIDED}},
            .runtime_arg_schema =
                {.runtime_arg_names =
                     {"src0_addr",
                      "src0_bank_id",
                      "src1_addr",
                      "src1_bank_id",
                      "address_map_l1_addr",
                      "num_blocks",
                      "src0_num_reads_per_block",
                      "src0_dram_read_size_bytes",
                      "src1_num_bytes_per_block",
                      "src0_num_tiles_per_block",
                      "src1_num_tiles_per_block"}},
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

        int in0_num_subblocks = (M / out_subblock_h);
        int in0_block_num_tiles = out_subblock_h * in0_block_w * in0_num_subblocks;
        int in0_subblock_num_tiles = out_subblock_h * in0_block_w;

        int in1_num_subblocks = (N / out_subblock_w);
        int in1_block_num_tiles = out_subblock_w * in0_block_w * in1_num_subblocks;
        int in1_per_core_w = out_subblock_w * in1_num_subblocks;

        int out_subblock_num_tiles = out_subblock_h * out_subblock_w;

        // The compute kernel both fills and drains the interm buffer (a self-loop): it is bound as producer and as
        // consumer, under distinct accessor names.
        KernelSpec compute_spec{
            .unique_id = COMPUTE,
            .source = "tests/tt_metal/tt_metal/test_kernels/compute/matmul_large_block_zm_2_0.cpp",
            .num_threads = 1,
            .dfb_bindings =
                {{.dfb_spec_name = IN0_DFB,
                  .accessor_name = "in0",
                  .endpoint_type = CONSUMER,
                  .access_pattern = STRIDED},
                 {.dfb_spec_name = IN1_DFB,
                  .accessor_name = "in1",
                  .endpoint_type = CONSUMER,
                  .access_pattern = STRIDED},
                 {.dfb_spec_name = OUT_DFB,
                  .accessor_name = "out",
                  .endpoint_type = PRODUCER,
                  .access_pattern = STRIDED},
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
            .hw_config = ComputeHardwareConfig{},
        };

        WorkUnitSpec wu{.name = "main", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = node};
        ProgramSpec spec{
            .name = "generic_binary_reader_matmul_large_block",
            .kernels = {reader_spec, writer_spec, compute_spec},
            .dataflow_buffers = {in0_dfb_spec, in1_dfb_spec, out_dfb_spec, interm_dfb_spec},
            .work_units = {wu},
        };
        tt_metal::Program program = Program(this->device(), spec);

        ////////////////////////////////////////////////////////////////////////////
        //                      Compile Application
        ////////////////////////////////////////////////////////////////////////////

        ////////////////////////////////////////////////////////////////////////////
        //                      Execute Application
        ////////////////////////////////////////////////////////////////////////////
        SHAPE shape = {1, 1, M * 32, K * 32};
        tt::deprecated::Tensor<bfloat16> tensor = tt::deprecated::initialize_tensor<bfloat16>(
            shape,
            tt::deprecated::Initialize::RANDOM,
            0,
            100,
            std::chrono::system_clock::now().time_since_epoch().count());
        auto activations_tilized = tilize_swizzled(tensor.get_values(), M * 32, K * 32);
        auto activations_tile_layout =
            convert_layout_tile_swizzled_to_tile_nfaces(ttsl::make_const_span(activations_tilized));
        auto activations = pack_bfloat16_vec_into_uint32_vec(activations_tile_layout);
        auto activations_tile_transposed = transpose_tiles(activations, M, K, in0_block_w);
        slow_dispatch::WriteToBuffer(*src0_dram_buffer, activations_tile_transposed);

        auto identity = create_identity_matrix(K * 32, N * 32, std::min(K, N) * 32);  // bflaot16 32x32 identity
        auto identity_tilized = tilize_swizzled(identity, K * 32, N * 32);
        auto weights_tile_layout =
            convert_layout_tile_swizzled_to_tile_nfaces(ttsl::make_const_span(identity_tilized));
        auto weights = pack_bfloat16_vec_into_uint32_vec(weights_tile_layout);
        slow_dispatch::WriteToBuffer(*src1_dram_buffer, weights);
        slow_dispatch::WriteToL1(this->device(), core, source_addresses_in_l1_addr, source_addresses);

        ProgramRunArgs params;
        params.kernel_run_args = {
            ProgramRunArgs::KernelRunArgs{
                .kernel = READER,
                .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                    node,
                    {{"src0_addr", (uint32_t)src0_dram_buffer->address()},
                     {"src0_bank_id", (uint32_t)0},
                     {"src1_addr", (uint32_t)src1_dram_buffer->address()},
                     {"src1_bank_id", (uint32_t)0},
                     {"address_map_l1_addr", (uint32_t)source_addresses_in_l1_addr},
                     {"num_blocks", (uint32_t)num_blocks},
                     {"src0_num_reads_per_block", src0_num_reads_per_block},
                     {"src0_dram_read_size_bytes", dram_read_size_bytes},
                     {"src1_num_bytes_per_block", src1_num_bytes_per_block},
                     {"src0_num_tiles_per_block", src0_num_tiles_per_block},
                     {"src1_num_tiles_per_block", src1_num_tiles_per_block}}),
            },
            ProgramRunArgs::KernelRunArgs{
                .kernel = WRITER,
                .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                    node,
                    {{"dst_addr", (std::uint32_t)dst_dram_buffer->address()},
                     {"dst_bank_id", (std::uint32_t)0},
                     // num tiles per sub block m
                     {"inner_r", (std::uint32_t)out_subblock_h},
                     // num tiles per sub block n
                     {"inner_c", (std::uint32_t)out_subblock_w},
                     // num sub blocks m
                     {"num_sub_blocks_m", (std::uint32_t)M / out_subblock_h},
                     // num sub blocks n
                     {"num_sub_blocks_n", (std::uint32_t)N / out_subblock_w},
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
        program.set_program_run_args(params);

        LaunchProgram(this->device(), std::move(program));

        std::vector<uint32_t> result_vec;
        slow_dispatch::ReadFromBuffer(*dst_dram_buffer, result_vec);

        ////////////////////////////////////////////////////////////////////////////
        //                      Validation & Teardown
        ////////////////////////////////////////////////////////////////////////////
        auto result_bfp16 = unpack_uint32_vec_into_bfloat16_vec(result_vec);
        auto result_flat_layout = convert_layout_tile_nfaces_to_tile_swizzled(ttsl::make_const_span(result_bfp16));
        auto result_untilized = untilize_swizzled(result_flat_layout, M * 32, N * 32);

        // print_vec_of_bfloat16(result_bfp16, 16, "Result bfp16");
        // print_faces(unpack_uint32_vec_into_bfloat16_vec(activations_tile_transposed), "Activations tile transpose");
        // print_faces(unpack_uint32_vec_into_bfloat16_vec(weights), "Weights tile transposed");
        // print_faces(result_bfp16, "Result bfp16");
        // print_vec_of_uint32_as_packed_bfloat16(weights, 16, "weights tile transposed");
        // print_vec_of_bfloat16(result_untilized, M*N, "Result");
        // print_vec_of_bfloat16(tensor.get_values(), 16, "Golden");

        pass &= (tensor.get_values() == result_untilized);

    } catch (const std::exception& e) {
        pass = false;
        // Capture the exception error message
        log_error(LogTest, "{}", e.what());
        // Capture system call errors that may have returned from driver/kernel
        log_error(LogTest, "System error message: {}", std::strerror(errno));
    }

    ASSERT_TRUE(pass);
}

}  // namespace test_generic_binary_reader_matmul_large_block_ns
