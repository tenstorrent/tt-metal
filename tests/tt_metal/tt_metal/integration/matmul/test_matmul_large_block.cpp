// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt_stl/reflection.hpp>
#include <chrono>
#include <fmt/base.h>
#include <gtest/gtest.h>
#include <sys/types.h>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/data_formats/tilize_utils.hpp>
#include <algorithm>
#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <variant>
#include <vector>

#include <tt_stl/assert.hpp>
#include <tt-metalium/workload/specification/compute_modes.hpp>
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
#include "tt_metal/test_utils/env_vars.hpp"
#include <tt-umd/types/arch.hpp>

namespace tt::tt_metal {
class IDevice;
}  // namespace tt::tt_metal

namespace tt::tt_metal {

using std::vector;
using namespace tt;
using namespace tt::test_utils;

namespace unit_tests_common::matmul::test_matmul_large_block {

void set_math_fid_masks(uint16_t& math_fid_mask, MathFidelity math_fidelity = MathFidelity::HiFi4) {
    switch (math_fidelity) {
        case MathFidelity::HiFi4:
        case MathFidelity::HiFi3: {
            break;
        }
        case MathFidelity::HiFi2:
        case MathFidelity::LoFi: {
            // Quasar's multiplier precision is higher,
            // so math fidelity masking of the golden is not needed.
            if (MetalContext::instance().get_cluster().arch() != ARCH::QUASAR) {
                math_fid_mask = 0xFFFE;
            }
            break;
        }
        default: {
            TT_THROW("Unsupported MathFidelity={}", math_fidelity);
            break;
        }
    }
}

using matmul_test::make_dm_config;

// Declares the DFBs of the fused matmul and binds them to the compute kernel. in0, in1 and out are bound to the
// reader / writer by the caller. Which intermediate buffers exist depends on the mode; the compute kernel both fills
// and drains each of them (a self-loop), so each is bound to it as producer under its name and as consumer under
// its name with an "_in" suffix.
std::vector<DataflowBufferSpec> create_DFBs_for_fused_matmul(
    tt::ARCH arch,
    KernelSpec& compute_spec,
    const DFBSpecName& in0_dfb,
    const DFBSpecName& in1_dfb,
    const DFBSpecName& out_dfb,
    bool activations_rm,
    bool output_rm,
    uint32_t M,
    uint32_t N,
    uint32_t in0_block_w) {
    uint32_t num_bytes_for_df = 2;

    const DFBSpecName TILIZED_IN0_DFB{"tilize_mode_tilized_in0_dfb"};
    const DFBSpecName PARTIALS_DFB{"matmul_partials_dfb"};
    const DFBSpecName FINAL_PARTIALS_DFB{"untilize_mode_final_matmul_partials_dfb"};
    const DFBSpecName REBLOCK_DFB{"untilize_mode_reblock_dfb"};

    uint32_t single_tile_size = num_bytes_for_df * 1024;

    uint32_t num_output_tiles = M * N;

    std::vector<DataflowBufferSpec> dfb_specs;
    // Reserve so that the references returned by make_dfb stay valid (at most 7 buffers are made below).
    dfb_specs.reserve(7);
    auto make_dfb = [&](const DFBSpecName& name, uint32_t num_tiles) -> DataflowBufferSpec& {
        return dfb_specs.emplace_back(DataflowBufferSpec{
            .unique_id = name,
            .entry_size = single_tile_size,
            .num_entries = num_tiles,
            .data_format_metadata = tt::DataFormat::Float16_b,
        });
    };
    auto bind = [&](const DFBSpecName& name, const std::string& accessor, DFBEndpointType endpoint) {
        compute_spec.dfb_bindings.push_back(
            {.dfb_spec_name = name,
             .accessor_name = accessor,
             .endpoint_type = endpoint,
             .access_pattern = DFBAccessPattern::STRIDED});
    };
    auto bind_self_loop = [&](const DFBSpecName& name, const std::string& accessor) {
        bind(name, accessor, DFBEndpointType::PRODUCER);
        bind(name, accessor + "_in", DFBEndpointType::CONSUMER);
    };

    // Invariants
    uint32_t cb0_tiles = M * in0_block_w * 2;
    make_dfb(in0_dfb, cb0_tiles);
    bind(in0_dfb, "in0", DFBEndpointType::CONSUMER);

    uint32_t cb1_tiles = N * in0_block_w * 2;
    make_dfb(in1_dfb, cb1_tiles);
    bind(in1_dfb, "in1", DFBEndpointType::CONSUMER);

    // Used for placing tilized activations
    if (activations_rm) {
        make_dfb(TILIZED_IN0_DFB, output_rm ? num_output_tiles : cb0_tiles);
        bind_self_loop(TILIZED_IN0_DFB, "tilized_in0");
    }

    auto& partials_spec = make_dfb(PARTIALS_DFB, num_output_tiles);
    bind_self_loop(PARTIALS_DFB, "partials");

    auto& out_spec = make_dfb(out_dfb, num_output_tiles);
    bind(out_dfb, "out", DFBEndpointType::PRODUCER);

    if (not output_rm) {
        // Partials share same L1 address space as output on Wormhole/Blackhole (DFB aliasing), as the single
        // two-index CircularBuffer of the Gen 1 test did. On Quasar they are separate allocations: the partials
        // buffer is an intra-Tensix (packer -> unpacker) DFB there.
        if (arch != tt::ARCH::QUASAR) {
            partials_spec.advanced_options.alias_with = {out_dfb};
            out_spec.advanced_options.alias_with = {PARTIALS_DFB};
        }
    } else {
        // Need a new buffer to push output block to since other
        // intermediate read pointer changes in enable reload
        // block
        make_dfb(FINAL_PARTIALS_DFB, num_output_tiles);
        bind_self_loop(FINAL_PARTIALS_DFB, "final_partials");

        // Supposed to be a small buffer only responsible for reorganizing
        // the output blocks to fill the whole "per core output block width"
        uint32_t reblock_cb_tiles = N;  // Only space for one row
        make_dfb(REBLOCK_DFB, reblock_cb_tiles);
        bind_self_loop(REBLOCK_DFB, "reblock");
    }

    return dfb_specs;
}

bool matmul_large_block(
    tt_metal::MeshDispatchFixture* fixture,
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    bool activations_rm,
    bool output_rm,
    MathFidelity math_fidelity = MathFidelity::HiFi4) {
    bool pass = true;

    const auto arch = mesh_device->arch();
    const NodeCoord node{0, 0};
    uint32_t M = 4;
    uint32_t K = 2;
    uint32_t N = K;
    int out_subblock_h = 2;
    int out_subblock_w = 1;
    int in0_block_w = K;

    uint32_t single_tile_size = 2 * 1024;
    TT_FATAL(
        M * in0_block_w * single_tile_size * 2 <= 150 * 1024,
        "Parameter mismatch {} {} {}",
        M,
        in0_block_w,
        single_tile_size);
    TT_FATAL(
        N * in0_block_w * single_tile_size * 2 <= 100 * 1024,
        "Parameter mismatch {} {} {}",
        N,
        in0_block_w,
        single_tile_size);
    TT_FATAL(M * N * single_tile_size <= 600 * 1024, "Parameter mismatch {} {} {}", M, N, single_tile_size);
    uint32_t dram_buffer_size_act =
        single_tile_size * M * K;  // num_tiles of FP16_B, hard-coded in the reader/writer kernels
    uint32_t dram_buffer_size_weights =
        single_tile_size * K * N;  // num_tiles of FP16_B, hard-coded in the reader/writer kernels
    uint32_t dram_buffer_size_out =
        single_tile_size * M * N;  // num_tiles of FP16_B, hard-coded in the reader/writer kernels

    distributed::DeviceLocalBufferConfig local_config_act{
        .page_size = dram_buffer_size_act, .buffer_type = tt_metal::BufferType::DRAM, .bottom_up = false};
    const distributed::ReplicatedBufferConfig buffer_config_act{.size = dram_buffer_size_act};

    distributed::DeviceLocalBufferConfig local_config_weights{
        .page_size = dram_buffer_size_weights, .buffer_type = tt_metal::BufferType::DRAM, .bottom_up = false};
    const distributed::ReplicatedBufferConfig buffer_config_weights{.size = dram_buffer_size_weights};

    distributed::DeviceLocalBufferConfig local_config_dst{
        .page_size = dram_buffer_size_out, .buffer_type = tt_metal::BufferType::DRAM, .bottom_up = false};
    const distributed::ReplicatedBufferConfig buffer_config_dst{.size = dram_buffer_size_out};

    auto src0_dram_buffer = distributed::MeshBuffer::create(buffer_config_act, local_config_act, mesh_device.get());
    auto src1_dram_buffer =
        distributed::MeshBuffer::create(buffer_config_weights, local_config_weights, mesh_device.get());
    auto dst_dram_buffer = distributed::MeshBuffer::create(buffer_config_dst, local_config_dst, mesh_device.get());

    const DFBSpecName IN0_DFB{"in0_dfb"};
    const DFBSpecName IN1_DFB{"in1_dfb"};
    const DFBSpecName OUT_DFB{"out_dfb"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};

    KernelSpec reader_spec{
        .unique_id = READER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_matmul_with_bias_blocked_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings =
            {{.dfb_spec_name = IN0_DFB,
              .accessor_name = "in0",
              .endpoint_type = DFBEndpointType::PRODUCER,
              .access_pattern = DFBAccessPattern::STRIDED},
             {.dfb_spec_name = IN1_DFB,
              .accessor_name = "in1",
              .endpoint_type = DFBEndpointType::PRODUCER,
              .access_pattern = DFBAccessPattern::STRIDED}},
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
    auto reader_rt_args = MakeRuntimeArgsForSingleNode(
        node,
        {{"src0_addr", (std::uint32_t)src0_dram_buffer->address()},
         {"src0_dram_bank_id", (std::uint32_t)0},
         {"src1_addr", (std::uint32_t)src1_dram_buffer->address()},
         {"src1_dram_bank_id", (std::uint32_t)0},
         {"num_blocks", (std::uint32_t)(K / in0_block_w)},
         {"in0_block_tile_cnt", M * in0_block_w},                         // input 0 block num tiles
         {"in1_block_tile_cnt", N * in0_block_w},                         // input 1 block num tiles
         {"in0_block_size_bytes", M * in0_block_w * single_tile_size},    // input 0 block bytes
         {"in1_block_size_bytes", N * in0_block_w * single_tile_size}});  // input 1 block bytes

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(OUT_DFB, "in")},
        .hw_config = make_dm_config(arch, DataMovementProcessor::RISCV_0, NOC::RISCV_0_default),
    };
    KernelRunArgs::RuntimeArgValues writer_rt_args;
    if (output_rm) {
        writer_spec.source = "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary_2_0.cpp";
        writer_spec.runtime_arg_schema = {.runtime_arg_names = {"dst_addr", "bank_id", "num_tiles"}};
        writer_rt_args = MakeRuntimeArgsForSingleNode(
            node, {{"dst_addr", dst_dram_buffer->address()}, {"bank_id", 0u}, {"num_tiles", uint(M * N)}});
    } else {
        writer_spec.source = "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unswizzle_2_0.cpp";
        writer_spec.runtime_arg_schema = {
            .runtime_arg_names = {
                "dst_addr",
                "dst_bank_id",
                "inner_r",
                "inner_c",
                "num_sub_blocks_m",
                "num_sub_blocks_n",
                "stride_r",
                "stride_subblock_r",
                "stride_subblock_c"}};
        writer_rt_args = MakeRuntimeArgsForSingleNode(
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
             {"stride_subblock_c", (std::uint32_t)out_subblock_w * single_tile_size}});
    }

    int num_blocks = (K / in0_block_w);

    int in0_num_subblocks = (M / out_subblock_h);
    int in0_block_num_tiles = out_subblock_h * in0_block_w * in0_num_subblocks;
    int in0_subblock_num_tiles = out_subblock_h * in0_block_w;

    int in1_num_subblocks = (N / out_subblock_w);
    int in1_block_num_tiles = out_subblock_w * in0_block_w * in1_num_subblocks;
    int in1_per_core_w = out_subblock_w * in1_num_subblocks;

    int out_subblock_num_tiles = out_subblock_h * out_subblock_w;

    int in0_subblock_h = (in0_block_num_tiles / in0_num_subblocks) / in0_block_w;

    TT_FATAL(
        in0_subblock_h * in0_block_w * in0_num_subblocks == in0_block_num_tiles,
        "Parameter mismatch {} {} {} {}",
        in0_subblock_h,
        in0_block_w,
        in0_num_subblocks,
        in0_block_num_tiles);
    TT_FATAL(in0_block_w == K, "Parameter mismatch {} {}", in0_block_w, K);

    // The tilize / untilize modes select which intermediate buffers the kernel has, so they are compile defines.
    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = "tests/tt_metal/tt_metal/test_kernels/compute/matmul_large_block.cpp",
        .num_threads = 1,
        .compiler_options =
            {.defines = {{"TILIZE_IN", activations_rm ? "1" : "0"}, {"UNTILIZE_OUT", output_rm ? "1" : "0"}}},
        .compile_time_args =
            {{"in0_block_w", uint(in0_block_w)},
             {"in0_num_subblocks", uint(in0_num_subblocks)},
             {"in0_block_num_tiles", uint(in0_block_num_tiles)},
             {"in0_subblock_num_tiles", uint(in0_subblock_num_tiles)},
             {"in0_subblock_h", uint(in0_subblock_h)},

             {"in1_num_subblocks", uint(in1_num_subblocks)},
             {"in1_block_num_tiles", uint(in1_block_num_tiles)},
             {"in1_per_core_w", uint(in1_per_core_w)},

             {"num_blocks", uint(num_blocks)},

             {"out_subblock_h", uint(out_subblock_h)},
             {"out_subblock_w", uint(out_subblock_w)},
             {"out_subblock_num_tiles", uint(out_subblock_num_tiles)}},
        .hw_config = ComputeHardwareConfig{.fpu_math_fidelity = math_fidelity},
    };

    auto dfb_specs = create_DFBs_for_fused_matmul(
        arch, compute_spec, IN0_DFB, IN1_DFB, OUT_DFB, activations_rm, output_rm, M, N, in0_block_w);

    WorkUnitSpec wu{.name = "main", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = node};

    ProgramSpec spec{
        .name = "matmul_large_block",
        .kernels = {reader_spec, writer_spec, compute_spec},
        .dataflow_buffers = dfb_specs,
        .work_units = {wu},
    };

    distributed::MeshWorkload workload;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    workload.add_program(device_range, Program(*mesh_device, spec));
    auto& program_ = workload.get_programs().at(device_range);

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{.kernel = READER, .runtime_arg_values = reader_rt_args},
        ProgramRunArgs::KernelRunArgs{.kernel = WRITER, .runtime_arg_values = writer_rt_args},
        ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
    };
    program_.set_program_run_args(params);

    ////////////////////////////////////////////////////////////////////////////
    //                      Execute Application
    ////////////////////////////////////////////////////////////////////////////
    SHAPE shape = {1, 1, M * 32, K * 32};
    tt::deprecated::Tensor<bfloat16> tensor = tt::deprecated::initialize_tensor<bfloat16>(
        shape, tt::deprecated::Initialize::RANDOM, 0, 100, std::chrono::system_clock::now().time_since_epoch().count());

    vector<uint32_t> activations;
    if (activations_rm) {
        activations = pack_bfloat16_vec_into_uint32_vec(tensor.get_values());
    } else {
        auto activations_tilized = tilize_swizzled(tensor.get_values(), M * 32, K * 32);
        auto activations_tile_layout =
            convert_layout_tile_swizzled_to_tile_nfaces(ttsl::make_const_span(activations_tilized));
        activations = pack_bfloat16_vec_into_uint32_vec(activations_tile_layout);
    }
    fixture->WriteBuffer(mesh_device, src0_dram_buffer, activations);

    auto identity = create_identity_matrix(K * 32, N * 32, std::min(K, N) * 32);  // bflaot16 32x32 identity
    auto identity_tilized = tilize_swizzled<bfloat16>(identity, K * 32, N * 32);
    auto weights_tile_layout = convert_layout_tile_swizzled_to_tile_nfaces(ttsl::make_const_span(identity_tilized));
    auto weights = pack_bfloat16_vec_into_uint32_vec(weights_tile_layout);
    fixture->WriteBuffer(mesh_device, src1_dram_buffer, weights);

    fixture->RunProgram(mesh_device, workload);
    std::vector<uint32_t> result_vec;
    fixture->ReadBuffer(mesh_device, dst_dram_buffer, result_vec);

    ////////////////////////////////////////////////////////////////////////////
    //                      Validation & Teardown
    ////////////////////////////////////////////////////////////////////////////
    auto result_bfp16 = unpack_uint32_vec_into_bfloat16_vec(result_vec);
    auto golden = tensor.get_values();
    uint16_t math_fid_mask = 0xFFFF;
    set_math_fid_masks(math_fid_mask, math_fidelity);
    // If we're testing LoFi/HiFi2 we generate matching golden (trunc LSB).
    // Note that this will work only for multiplying with identity matrix
    for (auto& val : golden) {
        val = std::bit_cast<bfloat16>(static_cast<uint16_t>(std::bit_cast<uint16_t>(val) & math_fid_mask));
    }

    if (output_rm) {
        pass &= (golden == result_bfp16);
        if (not pass) {
            tt_metal::print_faces(result_bfp16, "Result");
        }
    } else {
        auto result_flat_layout = convert_layout_tile_nfaces_to_tile_swizzled(ttsl::make_const_span(result_bfp16));
        auto result_untilized = untilize_swizzled(result_flat_layout, M * 32, N * 32);
        pass &= (golden == result_untilized);
        if (not pass) {
            tt_metal::print_faces(result_untilized, "Result");
        }
    }

    if (not pass) {
        tt_metal::print_faces(tensor.get_values(), "Golden");
    }
    return pass;
}

}  // namespace unit_tests_common::matmul::test_matmul_large_block

TEST_F(MeshDispatchFixture, TensixMatmulLargeBlock) {
    for (uint8_t i = uint8_t(MathFidelity::LoFi); i <= uint8_t(MathFidelity::HiFi4); i++) {
        if (i == 1) {
            continue;
        };
        log_info(tt::LogTest, "Math Fidelity = {}", i);
        for (const auto& device : devices_) {
            ASSERT_TRUE(unit_tests_common::matmul::test_matmul_large_block::matmul_large_block(
                this, device, false, false, MathFidelity(i)));
            log_info(LogTest, "Tilized input, Tilized output Passed");
            ASSERT_TRUE(unit_tests_common::matmul::test_matmul_large_block::matmul_large_block(
                this, device, true, false, MathFidelity(i)));
            log_info(LogTest, "Row major input, Tilized output Passed");
            ASSERT_TRUE(unit_tests_common::matmul::test_matmul_large_block::matmul_large_block(
                this, device, false, true, MathFidelity(i)));
            log_info(LogTest, "Tilized input, Row major output Passed");
            ASSERT_TRUE(unit_tests_common::matmul::test_matmul_large_block::matmul_large_block(
                this, device, true, true, MathFidelity(i)));
            log_info(LogTest, "Row major input, Row major output Passed");
        }
    }
}

}  // namespace tt::tt_metal
