// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt_stl/reflection.hpp>
#include <chrono>
#include <fmt/base.h>
#include <gtest/gtest.h>
#include <cstddef>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/data_formats/tilize_utils.hpp>
#include <algorithm>
#include <bit>
#include <cstdint>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <utility>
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
namespace unit_tests_common::matmul::test_matmul_X_tile {

using matmul_test::make_dm_config;

struct MatmulTileStimuli {
    vector<bfloat16> t;  // Raw tensor values
    vector<uint32_t> a;  // Activations
    vector<uint32_t> w;  // Weights
};

struct MatmulTileConfig {
    uint32_t M, K, N;
    // Whether or not to add matmul result with bias:
    bool with_bias = false;
    // Whether or not to use *_init_short LLK API calls:
    bool test_init_short = false;
    // Whether or not to use *_with_dt LLK API init calls:
    bool with_dt = true;
    // Whether or not we want the result to be stored in DST in FP32:
    bool fp32_dest_acc_en = false;
    // Whether or not to sync full/half DST between MATH and PACK:
    bool dst_full_sync_en = false;
    std::string reader_kernel;
    std::string compute_kernel;
    vector<uint32_t> compute_kernel_args;
    MathFidelity math_fidelity = MathFidelity::HiFi4;
};

void create_test_stimuli(MatmulTileStimuli& stimuli, uint32_t M, uint32_t K, uint32_t N) {
    SHAPE shape = {1, 1, M * 32, K * 32};
    tt::deprecated::Tensor<bfloat16> tensor = tt::deprecated::initialize_tensor<bfloat16>(
        shape, tt::deprecated::Initialize::RANDOM, 0, 100, std::chrono::system_clock::now().time_since_epoch().count());
    stimuli.t = tensor.get_values();

    auto activations_tilized = tilize_swizzled(tensor.get_values(), M * 32, K * 32);
    auto activations_tile_layout =
        convert_layout_tile_swizzled_to_tile_nfaces(ttsl::make_const_span(activations_tilized));
    auto activations = pack_bfloat16_vec_into_uint32_vec(activations_tile_layout);
    auto activations_tile_transposed = tt::tt_metal::transpose_tiles(activations, M, K, 1);
    stimuli.a = activations_tile_transposed;

    auto identity = create_identity_matrix(K * 32, N * 32, std::min(K, N) * 32);
    auto identity_tilized = tilize_swizzled(identity, K * 32, N * 32);
    auto weights_tile_layout = convert_layout_tile_swizzled_to_tile_nfaces(ttsl::make_const_span(identity_tilized));
    auto weights = pack_bfloat16_vec_into_uint32_vec(weights_tile_layout);
    stimuli.w = weights;
}

// This function creates bit masks to model math fidelity phases. This will mask the result only.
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

// Shared state for the matmul_tile and matmul_tile_block program builders. Captures the
// derived sizing and the DRAM buffers used by both arch paths so we can build them
// once in setup_matmul_tile_context() and verify them once in verify_matmul_tile_output().
struct MatmulTileContext {
    // Derived sizing
    uint32_t M, K, N;
    uint32_t num_tiles;
    uint32_t single_tile_size_bfp16b;
    uint32_t single_tile_size_out0;
    uint32_t num_input_tiles;
    size_t dram_buffer_size_bfp16b;
    size_t dram_buffer_size_out0;

    // DRAM buffers
    std::shared_ptr<distributed::MeshBuffer> src0_dram_buffer;
    std::shared_ptr<distributed::MeshBuffer> src1_dram_buffer;
    std::shared_ptr<distributed::MeshBuffer> dst_dram_buffer;
};

static MatmulTileContext setup_matmul_tile_context(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device, const MatmulTileConfig& cfg) {
    MatmulTileContext ctx;
    ctx.M = cfg.M;
    ctx.K = cfg.K;
    ctx.N = cfg.N;
    // num_tile == M == N == K in the case of multi_tile, conveniently they were all the same!!
    // for single_tile case, num_tile = 1
    ctx.num_tiles = ctx.M * ctx.K;
    constexpr uint32_t single_tile_size_fp32 = 4 * 32 * 32;  // Single 32x32 tile size for Float32
    ctx.single_tile_size_bfp16b = 2 * 32 * 32;               // Single 32x32 tile size for Float16_b / Uint16
    ctx.single_tile_size_out0 = cfg.fp32_dest_acc_en ? single_tile_size_fp32 : ctx.single_tile_size_bfp16b;
    ctx.dram_buffer_size_bfp16b = ctx.num_tiles * ctx.single_tile_size_bfp16b;
    ctx.dram_buffer_size_out0 = ctx.num_tiles * ctx.single_tile_size_out0;
    ctx.num_input_tiles = 2 * ctx.M;

    distributed::DeviceLocalBufferConfig input_buffer_config = {
        .page_size = ctx.dram_buffer_size_bfp16b, .buffer_type = tt_metal::BufferType::DRAM, .bottom_up = false};
    distributed::ReplicatedBufferConfig input_replicated_buffer_config = {.size = ctx.dram_buffer_size_bfp16b};

    distributed::DeviceLocalBufferConfig output_buffer_config = {
        .page_size = ctx.dram_buffer_size_out0, .buffer_type = tt_metal::BufferType::DRAM, .bottom_up = false};
    distributed::ReplicatedBufferConfig output_replicated_buffer_config = {.size = ctx.dram_buffer_size_out0};

    ctx.src0_dram_buffer =
        distributed::MeshBuffer::create(input_replicated_buffer_config, input_buffer_config, mesh_device.get());
    ctx.src1_dram_buffer =
        distributed::MeshBuffer::create(input_replicated_buffer_config, input_buffer_config, mesh_device.get());
    ctx.dst_dram_buffer =
        distributed::MeshBuffer::create(output_replicated_buffer_config, output_buffer_config, mesh_device.get());

    return ctx;
}

// Checks the output of the with-bias program: the matmul result (the activations, since the weights are the
// identity) plus bias_row added to every row. The result went through one more rounding step than the golden (the
// add), so the two are compared with a tolerance instead of bit for bit.
static void verify_matmul_tile_output_with_bias(
    const MatmulTileConfig& cfg,
    const vector<bfloat16>& activations,
    const vector<bfloat16>& bias_row,
    const std::vector<uint32_t>& result_vec,
    const MatmulTileContext& ctx) {
    const uint32_t rows = ctx.M * 32;
    const uint32_t cols = ctx.N * 32;
    ASSERT_EQ(activations.size(), static_cast<size_t>(rows) * cols);
    ASSERT_EQ(bias_row.size(), cols);

    uint16_t math_fid_mask = 0xFFFF;
    set_math_fid_masks(math_fid_mask, cfg.math_fidelity);
    std::vector<bfloat16> golden(activations.size());
    for (uint32_t r = 0; r < rows; r++) {
        for (uint32_t c = 0; c < cols; c++) {
            const auto matmul_result = std::bit_cast<bfloat16>(
                static_cast<uint16_t>(std::bit_cast<uint16_t>(activations[r * cols + c]) & math_fid_mask));
            golden[r * cols + c] = bfloat16(static_cast<float>(matmul_result) + static_cast<float>(bias_row[c]));
        }
    }
    const std::vector<bfloat16> golden_tilized = tilize_swizzled(golden, rows, cols);
    const std::vector<bfloat16> golden_nfaces =
        convert_layout_tile_swizzled_to_tile_nfaces(ttsl::make_const_span(golden_tilized));

    std::vector<float> result(golden_nfaces.size());
    if (cfg.fp32_dest_acc_en) {
        ASSERT_EQ(result_vec.size(), golden_nfaces.size());
        for (size_t i = 0; i < result.size(); i++) {
            result[i] = std::bit_cast<float>(result_vec[i]);
        }
    } else {
        const std::vector<bfloat16> result_bf16 = unpack_uint32_vec_into_bfloat16_vec(result_vec);
        ASSERT_EQ(result_bf16.size(), golden_nfaces.size());
        for (size_t i = 0; i < result.size(); i++) {
            result[i] = static_cast<float>(result_bf16[i]);
        }
    }

    size_t num_mismatches = 0;
    for (size_t i = 0; i < result.size(); i++) {
        const float expected = static_cast<float>(golden_nfaces[i]);
        const float tolerance = std::max(0.02f * std::abs(expected), 0.01f);
        if (std::abs(result[i] - expected) > tolerance) {
            if (num_mismatches < 8) {
                ADD_FAILURE() << "Element " << i << ": got " << result[i] << ", expected " << expected;
            }
            num_mismatches++;
        }
    }
    EXPECT_EQ(num_mismatches, 0u) << "of " << result.size() << " elements";
}

static void verify_matmul_tile_output(
    tt_metal::MeshDispatchFixture* fixture,
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const MatmulTileConfig& cfg,
    vector<bfloat16> tensor_vals,
    const MatmulTileContext& ctx,
    const vector<bfloat16>& bias_row = {}) {
    // This is tilized result, will not be modified
    std::vector<uint32_t> result_vec;
    fixture->ReadBuffer(mesh_device, ctx.dst_dram_buffer, result_vec);

    std::vector<bfloat16> golden = std::move(tensor_vals);
    if (!bias_row.empty()) {
        verify_matmul_tile_output_with_bias(cfg, golden, bias_row, result_vec, ctx);
        ctx.src0_dram_buffer->deallocate();
        ctx.src1_dram_buffer->deallocate();
        ctx.dst_dram_buffer->deallocate();
        return;
    }
    std::vector<bfloat16> golden_tilized = tilize_swizzled(golden, ctx.M * 32, ctx.N * 32);
    std::vector<bfloat16> golden_tilized_single =
        convert_layout_tile_swizzled_to_tile_nfaces(ttsl::make_const_span(golden_tilized));

    std::vector<uint32_t> golden_packed(golden_tilized_single.size());
    uint16_t math_fid_mask = 0xFFFF;
    set_math_fid_masks(math_fid_mask, cfg.math_fidelity);
    for (auto i = 0; i < golden_tilized.size(); i++) {
        golden_tilized_single[i] = std::bit_cast<bfloat16>(
            static_cast<uint16_t>(std::bit_cast<uint16_t>(golden_tilized_single[i]) & math_fid_mask));
        if (cfg.fp32_dest_acc_en) {
            golden_packed[i] = std::bit_cast<uint32_t>(static_cast<float>(golden_tilized_single[i]));
        }
    }
    if (!cfg.fp32_dest_acc_en) {
        golden_packed = pack_bfloat16_vec_into_uint32_vec(golden_tilized_single);
    }

    EXPECT_EQ(golden_packed.size(), result_vec.size());
    EXPECT_EQ(golden_packed, result_vec);

    ctx.src0_dram_buffer->deallocate();
    ctx.src1_dram_buffer->deallocate();
    ctx.dst_dram_buffer->deallocate();

    log_info(
        tt::LogTest,
        "Math Fidelity = {}, FP32_DestAcc = {}, DstSyncFull = {}",
        cfg.math_fidelity,
        cfg.fp32_dest_acc_en,
        cfg.dst_full_sync_en);
}

static void matmul_tile_block(
    tt_metal::MeshDispatchFixture* fixture,
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const MatmulTileConfig& cfg,
    vector<uint32_t>& activations,
    vector<uint32_t>& weights,
    vector<bfloat16> tensor_vals) {
    auto ctx = setup_matmul_tile_context(mesh_device, cfg);

    const NodeCoord node{0, 0};

    const DFBSpecName SRC0_DFB{"src0_dfb"};
    const DFBSpecName SRC1_DFB{"src1_dfb"};
    const DFBSpecName DST_DFB{"dst_dfb"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};

    DataflowBufferSpec src0_dfb_spec{
        .unique_id = SRC0_DFB,
        .entry_size = ctx.single_tile_size_bfp16b,
        .num_entries = ctx.num_input_tiles,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };
    DataflowBufferSpec src1_dfb_spec{
        .unique_id = SRC1_DFB,
        .entry_size = ctx.single_tile_size_bfp16b,
        .num_entries = ctx.num_input_tiles,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };
    DataflowBufferSpec dst_dfb_spec{
        .unique_id = DST_DFB,
        .entry_size = ctx.single_tile_size_out0,
        .num_entries = ctx.num_tiles,
        .data_format_metadata = cfg.fp32_dest_acc_en ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b,
    };

    KernelSpec reader_spec{
        .unique_id = READER,
        .source = cfg.reader_kernel,
        .num_threads = 1,
        .dfb_bindings =
            {{
                 .dfb_spec_name = SRC0_DFB,
                 .accessor_name = "in0",
                 .endpoint_type = DFBEndpointType::PRODUCER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             },
             {
                 .dfb_spec_name = SRC1_DFB,
                 .accessor_name = "in1",
                 .endpoint_type = DFBEndpointType::PRODUCER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             }},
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
        .hw_config = make_dm_config(mesh_device->arch(), DataMovementProcessor::RISCV_1, NOC::RISCV_1_default),
    };

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source =

            "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(DST_DFB, "in")},
        .runtime_arg_schema = {.runtime_arg_names = {"dst_addr", "bank_id", "num_tiles"}},
        .hw_config = make_dm_config(mesh_device->arch(), DataMovementProcessor::RISCV_0, NOC::RISCV_0_default),
    };

    // matmul_block.cpp uses named CTAs. Map cfg.compute_kernel_args (positional) to the
    // canonical {block_tile_dim, dst_tile_rows, dst_tile_cols, block_cnt, in0_block_tile_cnt,
    // in1_block_tile_cnt, out_block_tile_cnt} ordering.
    TT_FATAL(
        cfg.compute_kernel_args.size() == 7,
        "matmul_block expects 7 compile-time args but got {}",
        cfg.compute_kernel_args.size());
    KernelSpec::CompileTimeArgs compute_cta_bindings{
        {"block_tile_dim", cfg.compute_kernel_args[0]},
        {"dst_tile_rows", cfg.compute_kernel_args[1]},
        {"dst_tile_cols", cfg.compute_kernel_args[2]},
        {"block_cnt", cfg.compute_kernel_args[3]},
        {"in0_block_tile_cnt", cfg.compute_kernel_args[4]},
        {"in1_block_tile_cnt", cfg.compute_kernel_args[5]},
        {"out_block_tile_cnt", cfg.compute_kernel_args[6]},
    };

    KernelSpec::CompilerOptions::Defines compute_defines = {
        {"WITH_DT", cfg.with_dt ? "1" : "0"},
        {"TEST_INIT_SHORT", cfg.test_init_short ? "1" : "0"},
    };

    ComputeHardwareConfig compute_hw_config;
    compute_hw_config = ComputeHardwareConfig{
        .fpu_math_fidelity = cfg.math_fidelity,
        .enable_32_bit_dest = cfg.fp32_dest_acc_en,
        .double_buffer_dest = !cfg.dst_full_sync_en,
    };
    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = cfg.compute_kernel,
        .num_threads = 1,
        .compiler_options = {.defines = compute_defines},
        .dfb_bindings =
            {{
                 .dfb_spec_name = SRC0_DFB,
                 .accessor_name = "in0",
                 .endpoint_type = DFBEndpointType::CONSUMER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             },
             {
                 .dfb_spec_name = SRC1_DFB,
                 .accessor_name = "in1",
                 .endpoint_type = DFBEndpointType::CONSUMER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             },
             {
                 .dfb_spec_name = DST_DFB,
                 .accessor_name = "out",
                 .endpoint_type = DFBEndpointType::PRODUCER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             }},
        .compile_time_args = compute_cta_bindings,
        .hw_config = compute_hw_config,
    };

    WorkUnitSpec wu{
        .name = "main",
        .kernels = {READER, WRITER, COMPUTE},
        .target_nodes = node,
    };

    ProgramSpec spec{
        .name = "matmul_X_tile",
        .kernels = {reader_spec, writer_spec, compute_spec},
        .dataflow_buffers = {src0_dfb_spec, src1_dfb_spec, dst_dfb_spec},
        .work_units = {wu},
    };

    Program program(*mesh_device, spec);

    distributed::MeshWorkload workload;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    workload.add_program(device_range, std::move(program));
    auto& program_run = workload.get_programs().at(device_range);

    fixture->WriteBuffer(mesh_device, ctx.src0_dram_buffer, activations);
    fixture->WriteBuffer(mesh_device, ctx.src1_dram_buffer, weights);

    // matmul_block tests always have M, N, K >= 2 (the single-tile case goes through matmul_tile).
    const uint32_t num_blocks = ctx.K;
    const uint32_t in0_block_tile_cnt = ctx.M;
    const uint32_t in1_block_tile_cnt = ctx.N;
    const uint32_t in0_block_size_bytes = static_cast<uint32_t>(ctx.M * ctx.single_tile_size_bfp16b);
    const uint32_t in1_block_size_bytes = static_cast<uint32_t>(ctx.N * ctx.single_tile_size_bfp16b);

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = READER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"src0_addr", ctx.src0_dram_buffer->address()},
                 {"src0_dram_bank_id", 0u},
                 {"src1_addr", ctx.src1_dram_buffer->address()},
                 {"src1_dram_bank_id", 0u},
                 {"num_blocks", num_blocks},
                 {"in0_block_tile_cnt", in0_block_tile_cnt},
                 {"in1_block_tile_cnt", in1_block_tile_cnt},
                 {"in0_block_size_bytes", in0_block_size_bytes},
                 {"in1_block_size_bytes", in1_block_size_bytes}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node, {{"dst_addr", ctx.dst_dram_buffer->address()}, {"bank_id", 0u}, {"num_tiles", ctx.num_tiles}}),
        },
        ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
    };
    program_run.set_program_run_args(params);

    fixture->RunProgram(mesh_device, workload);

    verify_matmul_tile_output(fixture, mesh_device, cfg, std::move(tensor_vals), ctx);
}

// Used by the single-tile test (matmul_dfb_named_args.cpp) and the multi-tile test (matmul_with_bias.cpp).
// The multi-tile program additionally has a bias input buffer and an intermediate buffer that holds the matmul
// result while the bias is added.
static void matmul_tile(
    tt_metal::MeshDispatchFixture* fixture,
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const MatmulTileConfig& cfg,
    vector<uint32_t>& activations,
    vector<uint32_t>& weights,
    vector<bfloat16> tensor_vals) {
    auto ctx = setup_matmul_tile_context(mesh_device, cfg);

    const auto arch = mesh_device->arch();
    const NodeCoord node{0, 0};
    const bool multi_tile = ctx.M > 1 || ctx.N > 1 || ctx.K > 1;
    const auto out_data_format = cfg.fp32_dest_acc_en ? tt::DataFormat::Float32 : tt::DataFormat::Float16_b;

    const DFBSpecName SRC0_DFB{"src0_dfb"};
    const DFBSpecName SRC1_DFB{"src1_dfb"};
    const DFBSpecName SRC2_DFB{"src2_dfb"};
    const DFBSpecName DST_DFB{"dst_dfb"};
    const DFBSpecName INTERM_DFB{"interm_dfb"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    constexpr auto PRODUCER = DFBEndpointType::PRODUCER;
    constexpr auto CONSUMER = DFBEndpointType::CONSUMER;
    constexpr auto STRIDED = DFBAccessPattern::STRIDED;

    DataflowBufferSpec src0_dfb_spec{
        .unique_id = SRC0_DFB,
        .entry_size = ctx.single_tile_size_bfp16b,
        .num_entries = ctx.num_input_tiles,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };
    DataflowBufferSpec src1_dfb_spec{
        .unique_id = SRC1_DFB,
        .entry_size = ctx.single_tile_size_bfp16b,
        .num_entries = ctx.num_input_tiles,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };
    // Bias input (multi-tile only).
    DataflowBufferSpec src2_dfb_spec{
        .unique_id = SRC2_DFB,
        .entry_size = ctx.single_tile_size_bfp16b,
        .num_entries = ctx.num_input_tiles,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };
    // The single-tile program has room for two output tiles; the multi-tile one holds the whole output.
    const uint32_t num_output_tiles = multi_tile ? ctx.num_tiles : 2;
    DataflowBufferSpec dst_dfb_spec{
        .unique_id = DST_DFB,
        .entry_size = ctx.single_tile_size_out0,
        .num_entries = num_output_tiles,
        .data_format_metadata = out_data_format,
    };
    // Multi-tile only: the intermediate buffer is the same size as the output buffer. On Wormhole/Blackhole the two
    // share one L1 allocation (DFB aliasing), as the single two-index CircularBuffer of the Gen 1 test did. On Quasar
    // they are separate allocations: the intermediate buffer is an intra-Tensix (packer -> unpacker) DFB there.
    DataflowBufferSpec interm_dfb_spec{
        .unique_id = INTERM_DFB,
        .entry_size = ctx.single_tile_size_out0,
        .num_entries = num_output_tiles,
        .data_format_metadata = out_data_format,
    };
    if (multi_tile && arch != tt::ARCH::QUASAR) {
        dst_dfb_spec.advanced_options.alias_with = {INTERM_DFB};
        interm_dfb_spec.advanced_options.alias_with = {DST_DFB};
    }

    KernelSpec reader_spec{
        .unique_id = READER,
        .source = cfg.reader_kernel,
        .num_threads = 1,
        .dfb_bindings =
            {{.dfb_spec_name = SRC0_DFB, .accessor_name = "in0", .endpoint_type = PRODUCER, .access_pattern = STRIDED},
             {.dfb_spec_name = SRC1_DFB, .accessor_name = "in1", .endpoint_type = PRODUCER, .access_pattern = STRIDED}},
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
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(DST_DFB, "in")},
        .runtime_arg_schema = {.runtime_arg_names = {"dst_addr", "bank_id", "num_tiles"}},
        .hw_config = make_dm_config(arch, DataMovementProcessor::RISCV_0, NOC::RISCV_0_default),
    };

    TT_FATAL(
        cfg.compute_kernel_args.size() == 7,
        "Unexpected number of compile-time args: {}",
        cfg.compute_kernel_args.size());
    KernelSpec::CompileTimeArgs compute_cta_bindings{
        {"block_tile_dim", cfg.compute_kernel_args[0]},
        {"dst_tile_rows", cfg.compute_kernel_args[1]},
        {"dst_tile_cols", cfg.compute_kernel_args[2]},
        {"block_cnt", cfg.compute_kernel_args[3]},
        {"in0_block_tile_cnt", cfg.compute_kernel_args[4]},
        {"in1_block_tile_cnt", cfg.compute_kernel_args[5]},
        {"out_block_tile_cnt", cfg.compute_kernel_args[6]},
    };

    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = cfg.compute_kernel,
        .num_threads = 1,
        .compiler_options =
            {.defines = {{"WITH_DT", cfg.with_dt ? "1" : "0"}, {"TEST_INIT_SHORT", cfg.test_init_short ? "1" : "0"}}},
        .dfb_bindings =
            {{.dfb_spec_name = SRC0_DFB, .accessor_name = "in0", .endpoint_type = CONSUMER, .access_pattern = STRIDED},
             {.dfb_spec_name = SRC1_DFB, .accessor_name = "in1", .endpoint_type = CONSUMER, .access_pattern = STRIDED},
             {.dfb_spec_name = DST_DFB, .accessor_name = "out", .endpoint_type = PRODUCER, .access_pattern = STRIDED}},
        .compile_time_args = compute_cta_bindings,
        .hw_config =
            ComputeHardwareConfig{
                .fpu_math_fidelity = cfg.math_fidelity,
                .enable_32_bit_dest = cfg.fp32_dest_acc_en,
                .double_buffer_dest = !cfg.dst_full_sync_en,
            },
    };

    std::vector<DataflowBufferSpec> dfb_specs = {src0_dfb_spec, src1_dfb_spec, dst_dfb_spec};
    if (multi_tile) {
        dfb_specs.push_back(src2_dfb_spec);
        dfb_specs.push_back(interm_dfb_spec);

        reader_spec.dfb_bindings.push_back(
            {.dfb_spec_name = SRC2_DFB, .accessor_name = "in2", .endpoint_type = PRODUCER, .access_pattern = STRIDED});
        for (const char* name :
             {"with_bias", "src2_addr", "src2_dram_bank_id", "in2_block_tile_cnt", "in2_block_size_bytes"}) {
            reader_spec.runtime_arg_schema.runtime_arg_names.push_back(name);
        }

        // The compute kernel both fills and drains the intermediate buffer (a self-loop): it is bound as producer
        // and as consumer, under distinct accessor names.
        compute_spec.dfb_bindings.push_back(
            {.dfb_spec_name = SRC2_DFB, .accessor_name = "in2", .endpoint_type = CONSUMER, .access_pattern = STRIDED});
        compute_spec.dfb_bindings.push_back(
            {.dfb_spec_name = INTERM_DFB,
             .accessor_name = "interm",
             .endpoint_type = PRODUCER,
             .access_pattern = STRIDED});
        compute_spec.dfb_bindings.push_back(
            {.dfb_spec_name = INTERM_DFB,
             .accessor_name = "interm_in",
             .endpoint_type = CONSUMER,
             .access_pattern = STRIDED});
        compute_spec.compile_time_args.insert({"with_bias", static_cast<uint32_t>(cfg.with_bias)});
        if (cfg.fp32_dest_acc_en) {
            // The compute kernel consumes the Float32 intermediate buffer, which needs an explicit unpack mode.
            // UnpackToSrc is what the Gen 1 test got by default.
            std::get<ComputeHardwareConfig>(compute_spec.hw_config).unpack_modes = {
                {INTERM_DFB, UnpackMode::UnpackToSrc}};
        }
    }

    WorkUnitSpec wu{
        .name = "main",
        .kernels = {READER, WRITER, COMPUTE},
        .target_nodes = node,
    };

    ProgramSpec spec{
        .name = "matmul_X_tile",
        .kernels = {reader_spec, writer_spec, compute_spec},
        .dataflow_buffers = dfb_specs,
        .work_units = {wu},
    };

    distributed::MeshWorkload workload;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    workload.add_program(device_range, Program(*mesh_device, spec));
    auto& program_run = workload.get_programs().at(device_range);

    fixture->WriteBuffer(mesh_device, ctx.src0_dram_buffer, activations);
    fixture->WriteBuffer(mesh_device, ctx.src1_dram_buffer, weights);

    // For the single-tile case K == M == N == 1, so these are all 1 tile.
    auto reader_args = MakeRuntimeArgsForSingleNode(
        node,
        {{"src0_addr", ctx.src0_dram_buffer->address()},
         {"src0_dram_bank_id", 0u},
         {"src1_addr", ctx.src1_dram_buffer->address()},
         {"src1_dram_bank_id", 0u},
         {"num_blocks", (std::uint32_t)ctx.K},
         {"in0_block_tile_cnt", (std::uint32_t)ctx.M},
         {"in1_block_tile_cnt", (std::uint32_t)ctx.N},
         {"in0_block_size_bytes", (std::uint32_t)(ctx.M * ctx.single_tile_size_bfp16b)},
         {"in1_block_size_bytes", (std::uint32_t)(ctx.N * ctx.single_tile_size_bfp16b)}});

    std::shared_ptr<distributed::MeshBuffer> src2_dram_buffer;
    vector<bfloat16> bias_row;
    if (multi_tile) {
        uint32_t src2_addr = 0;
        uint32_t in2_block_tile_cnt = 0;
        uint32_t in2_block_size_bytes = 0;
        if (cfg.with_bias) {
            distributed::DeviceLocalBufferConfig bias_buffer_config = {
                .page_size = ctx.single_tile_size_bfp16b * ctx.N,
                .buffer_type = tt_metal::BufferType::DRAM,
                .bottom_up = false};
            distributed::ReplicatedBufferConfig bias_replicated_buffer_config = {
                .size = ctx.single_tile_size_bfp16b * ctx.N};
            src2_dram_buffer =
                distributed::MeshBuffer::create(bias_replicated_buffer_config, bias_buffer_config, mesh_device.get());

            // One row of N tiles. The compute kernel broadcasts the first row of each bias tile down the whole
            // output tile, so only row 0 holds the bias; the other rows hold a value that fails the check if it is
            // ever added.
            const uint32_t bias_cols = ctx.N * 32;
            bias_row.resize(bias_cols);
            for (uint32_t c = 0; c < bias_cols; c++) {
                bias_row[c] = bfloat16(static_cast<float>(1 + (c * 7) % 97));
            }
            std::vector<bfloat16> bias_tensor(32 * bias_cols, bfloat16(-1000.0f));
            std::copy(bias_row.begin(), bias_row.end(), bias_tensor.begin());
            const auto bias_tilized = tilize_swizzled(bias_tensor, 32, bias_cols);
            const auto bias_nfaces = convert_layout_tile_swizzled_to_tile_nfaces(ttsl::make_const_span(bias_tilized));
            vector<uint32_t> bias = pack_bfloat16_vec_into_uint32_vec(bias_nfaces);
            fixture->WriteBuffer(mesh_device, src2_dram_buffer, bias);

            src2_addr = src2_dram_buffer->address();
            in2_block_tile_cnt = ctx.N;
            in2_block_size_bytes = ctx.N * ctx.single_tile_size_bfp16b;
        }
        AddRuntimeArgsForNode(
            reader_args,
            node,
            {{"with_bias", static_cast<uint32_t>(cfg.with_bias)},
             {"src2_addr", src2_addr},
             {"src2_dram_bank_id", 0u},
             {"in2_block_tile_cnt", in2_block_tile_cnt},
             {"in2_block_size_bytes", in2_block_size_bytes}});
    }

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = READER,
            .runtime_arg_values = reader_args,
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"dst_addr", ctx.dst_dram_buffer->address()},
                 {"bank_id", 0u},
                 {"num_tiles", ctx.num_tiles}}),  // this is M * N in the multi_tile case !!
        },
        ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
    };
    program_run.set_program_run_args(params);

    fixture->RunProgram(mesh_device, workload);

    if (src2_dram_buffer) {
        src2_dram_buffer->deallocate();
    }

    verify_matmul_tile_output(fixture, mesh_device, cfg, std::move(tensor_vals), ctx, bias_row);
}

/* matmul_config.compute_kernel_args = {
    // block_tile_dim, within block, how many tiles are on the K dim
    // dst_tile_rows
    // dst_tile_cols
    // block_cnt, across blocks, how many tiles are on the K dim
    // in0_block_tile_cnt, M * block_tile_dim
    // in1_block_tile_cnt, N * block_tile_dim
    // out_block_tile_cnt
}
*/

TEST_F(MeshDispatchFixture, TensixMatmulSingleTile) {
    for (uint8_t i = uint8_t(MathFidelity::LoFi); i <= uint8_t(MathFidelity::HiFi4); i++) {
        if (i == 1) {
            continue;
        }
        for (bool fp32_dest_acc_en : {true, false}) {
            for (bool dst_full_sync_en : {true, false}) {
                MatmulTileConfig matmul_config = {
                    .M = 1,
                    .K = 1,
                    .N = 1,
                    .fp32_dest_acc_en = fp32_dest_acc_en,
                    .dst_full_sync_en = dst_full_sync_en,
                    .reader_kernel =
                        "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_matmul_with_bias_blocked_2_0.cpp",
                    .compute_kernel = "tests/tt_metal/tt_metal/test_kernels/compute/matmul_dfb_named_args.cpp",
                    .compute_kernel_args = {1, 1, 1, 1, 1, 1, 1},
                    .math_fidelity = MathFidelity(i)};
                MatmulTileStimuli stimuli;
                create_test_stimuli(stimuli, 1, 1, 1);

                for (const auto& device : devices_) {
                    matmul_tile(this, device, matmul_config, stimuli.a, stimuli.w, stimuli.t);
                }
            }
        }
    }
}

TEST_F(MeshDispatchFixture, TensixMatmulMultiTile) {
    for (uint8_t i = uint8_t(MathFidelity::LoFi); i <= uint8_t(MathFidelity::HiFi4); i++) {
        if (i == 1) {
            continue;
        }
        for (bool fp32_dest_acc_en : {true, false}) {
            for (bool dst_full_sync_en : {true, false}) {
                uint32_t M = fp32_dest_acc_en ? 2 : 4;
                uint32_t N = fp32_dest_acc_en ? 2 : 4;
                uint32_t K = fp32_dest_acc_en ? 2 : 4;
                MatmulTileConfig matmul_config = {
                    .M = M,
                    .K = K,
                    .N = N,
                    .fp32_dest_acc_en = fp32_dest_acc_en,
                    .dst_full_sync_en = dst_full_sync_en,
                    .reader_kernel =
                        "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_matmul_with_bias_blocked.cpp",
                    .compute_kernel = "tests/tt_metal/tt_metal/test_kernels/compute/matmul_with_bias.cpp",
                    .compute_kernel_args = {1, M, N, K, M, N, (M * N)},
                    .math_fidelity = MathFidelity(i)};
                MatmulTileStimuli stimuli;
                create_test_stimuli(stimuli, M, K, N);

                for (const auto& device : devices_) {
                    matmul_tile(this, device, matmul_config, stimuli.a, stimuli.w, stimuli.t);
                    log_info(LogTest, "Multi tile with no bias passed");
                    matmul_config.with_bias = true;
                    matmul_tile(this, device, matmul_config, stimuli.a, stimuli.w, stimuli.t);
                    log_info(LogTest, "Multi tile with bias passed");
                }
            }
        }
    }
}

TEST_F(MeshDispatchFixture, TensixMatmulBlock) {
    for (uint8_t i = uint8_t(MathFidelity::LoFi); i <= uint8_t(MathFidelity::HiFi4); i++) {
        if (i == 1) {
            continue;
        }
        for (bool fp32_dest_acc_en : {true, false}) {
            for (bool dst_full_sync_en : {true, false}) {
                uint32_t M = fp32_dest_acc_en ? 2 : 4;
                uint32_t N = fp32_dest_acc_en ? 2 : 4;
                uint32_t K = fp32_dest_acc_en ? 2 : 4;
                MatmulTileConfig matmul_config = {
                    .M = M,
                    .K = K,
                    .N = N,
                    .test_init_short = false,
                    .with_dt = false,
                    .fp32_dest_acc_en = fp32_dest_acc_en,
                    .dst_full_sync_en = dst_full_sync_en,
                    .reader_kernel =
                        "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_matmul_with_bias_blocked_2_0.cpp",
                    .compute_kernel = "tests/tt_metal/tt_metal/test_kernels/compute/matmul_block.cpp",
                    .compute_kernel_args = {1, M, N, K, M, N, (M * N)},
                    .math_fidelity = MathFidelity(i)};
                MatmulTileStimuli stimuli;
                create_test_stimuli(stimuli, M, K, N);

                for (const auto& device : devices_) {
                    matmul_tile_block(this, device, matmul_config, stimuli.a, stimuli.w, stimuli.t);
                }
            }
        }
    }
}

TEST_F(MeshDispatchFixture, TensixMatmulBlockInitShort) {
    for (uint8_t i = uint8_t(MathFidelity::LoFi); i <= uint8_t(MathFidelity::HiFi4); i++) {
        if (i == 1) {
            continue;
        }
        for (bool fp32_dest_acc_en : {true, false}) {
            for (bool dst_full_sync_en : {true, false}) {
                uint32_t M = fp32_dest_acc_en ? 2 : 4;
                uint32_t N = fp32_dest_acc_en ? 2 : 4;
                uint32_t K = fp32_dest_acc_en ? 2 : 4;
                MatmulTileConfig matmul_config = {
                    .M = M,
                    .K = K,
                    .N = N,
                    .test_init_short = true,
                    .with_dt = false,
                    .fp32_dest_acc_en = fp32_dest_acc_en,
                    .dst_full_sync_en = dst_full_sync_en,
                    .reader_kernel =
                        "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_matmul_with_bias_blocked_2_0.cpp",
                    .compute_kernel = "tests/tt_metal/tt_metal/test_kernels/compute/matmul_block.cpp",
                    .compute_kernel_args = {1, M, N, K, M, N, (M * N)},
                    .math_fidelity = MathFidelity(i)};
                MatmulTileStimuli stimuli;
                create_test_stimuli(stimuli, M, K, N);

                for (const auto& device : devices_) {
                    matmul_tile_block(this, device, matmul_config, stimuli.a, stimuli.w, stimuli.t);
                }
            }
        }
    }
}

TEST_F(MeshDispatchFixture, TensixMatmulBlockInitShortWithDt) {
    for (uint8_t i = uint8_t(MathFidelity::LoFi); i <= uint8_t(MathFidelity::HiFi4); i++) {
        if (i == 1) {
            continue;
        }
        for (bool fp32_dest_acc_en : {true, false}) {
            for (bool dst_full_sync_en : {true, false}) {
                uint32_t M = fp32_dest_acc_en ? 2 : 4;
                uint32_t N = fp32_dest_acc_en ? 2 : 4;
                uint32_t K = fp32_dest_acc_en ? 2 : 4;
                MatmulTileConfig matmul_config = {
                    .M = M,
                    .K = K,
                    .N = N,
                    .test_init_short = true,
                    .with_dt = true,
                    .fp32_dest_acc_en = fp32_dest_acc_en,
                    .dst_full_sync_en = dst_full_sync_en,
                    .reader_kernel =
                        "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_matmul_with_bias_blocked_2_0.cpp",
                    .compute_kernel = "tests/tt_metal/tt_metal/test_kernels/compute/matmul_block.cpp",
                    .compute_kernel_args = {1, M, N, K, M, N, (M * N)},
                    .math_fidelity = MathFidelity(i)};
                MatmulTileStimuli stimuli;
                create_test_stimuli(stimuli, M, K, N);

                for (const auto& device : devices_) {
                    matmul_tile_block(this, device, matmul_config, stimuli.a, stimuli.w, stimuli.t);
                }
            }
        }
    }
}

}  // namespace unit_tests_common::matmul::test_matmul_X_tile

}  // namespace tt::tt_metal
