// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt_stl/reflection.hpp>
#include <algorithm>
#include <chrono>
#include <fmt/base.h>
#include <gtest/gtest.h>
#include <cstdint>
#include <bit>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include <tt_stl/assert.hpp>
#include <tt-metalium/workload/specification/compute_modes.hpp>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include "llk_device_fixture.hpp"
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt_stl/span.hpp>
#include "test_golden_impls.hpp"
#include <tt-metalium/data_formats/data_format.hpp>
#include "tt_metal/test_utils/env_vars.hpp"
#include <tt-umd/types/arch.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include "tt_metal/test_utils/comparison.hpp"
#include "tt_metal/test_utils/df/float32.hpp"
#include "tt_metal/test_utils/packing.hpp"
#include "tt_metal/test_utils/stimulus.hpp"
#include "single_core_compute_runners.hpp"

namespace tt::tt_metal {

using std::map;
using namespace tt;
using namespace tt::test_utils;
using namespace tt::test_utils::df;

namespace unit_tests::compute::broadcast {

enum ApiConvention : std::uint8_t {
    DEFAULT = 0,
    SHORT_INIT = 1,  // call <op>_bcast_<dim>_init instead of bcast_init<OP, DIM>
    SHORT_CALL = 2,  // call <op>_tiles_bcast_<dim> instead of <op>_tiles_bcast
    SHORT_BOTH = 3   // both SHORT_INIT and SHORT_CALL
};

enum EltwiseOp : std::uint8_t { ADD = 0, SUB = 1, MUL = 2 };

enum BroadcastDim : std::uint8_t { ROW = 0, COL = 1, SCALAR = 2 };

enum TileShape : std::uint8_t { FULL_TILE = 0, TINY_TILE_16x32 = 1 };

const map<EltwiseOp, std::string> eltwise_op_to_type = {
    {EltwiseOp::ADD, "EltwiseBinaryType::ELWADD"},
    {EltwiseOp::SUB, "EltwiseBinaryType::ELWSUB"},
    {EltwiseOp::MUL, "EltwiseBinaryType::ELWMUL"}};

const map<EltwiseOp, std::string> eltwise_op_to_api_prefix = {
    {EltwiseOp::ADD, "add"}, {EltwiseOp::SUB, "sub"}, {EltwiseOp::MUL, "mul"}};

const map<BroadcastDim, std::string> broadcast_dim_to_type = {
    {BroadcastDim::ROW, "BroadcastType::ROW"},
    {BroadcastDim::COL, "BroadcastType::COL"},
    {BroadcastDim::SCALAR, "BroadcastType::SCALAR"},
};

const map<BroadcastDim, std::string> broadcast_dim_to_api_suffix = {
    {BroadcastDim::ROW, "rows"},
    {BroadcastDim::COL, "cols"},
    {BroadcastDim::SCALAR, "scalar"},
};

const map<TileShape, tt_metal::Tile> tile_shape_to_tile = {
    {TileShape::FULL_TILE, tt_metal::Tile({constants::TILE_HEIGHT, constants::TILE_WIDTH})},
    {TileShape::TINY_TILE_16x32, tt_metal::Tile({constants::TILE_HEIGHT / 2, constants::TILE_WIDTH})},
};

// Per-element bfloat16 tolerance shared by both runners below.
constexpr float k_broadcast_rtol = 0.0155;

// Quasar drives dataflow through the Gen2 config and takes its DFB sync explicitly; Gen1 arches pin
// the processor/NOC pair per direction. Identical for every runner in this file, hence the helpers.
DataMovementHardwareConfig make_reader_hw_config(const distributed::MeshDevice& mesh_device) {
    if (mesh_device.arch() == tt::ARCH::QUASAR) {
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
                .processor = tt_metal::DataMovementProcessor::RISCV_1,
                .noc = tt_metal::NOC::RISCV_1_default,
            },
    };
}

DataMovementHardwareConfig make_writer_hw_config(const distributed::MeshDevice& mesh_device) {
    if (mesh_device.arch() == tt::ARCH::QUASAR) {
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
                .processor = tt_metal::DataMovementProcessor::RISCV_0,
                .noc = tt_metal::NOC::RISCV_0_default,
            },
    };
}

ComputeHardwareConfig make_compute_hw_config(const distributed::MeshDevice& mesh_device, MathFidelity math_fidelity) {
    if (mesh_device.arch() == tt::ARCH::QUASAR) {
        return ComputeHardwareConfig{.fpu_math_fidelity = math_fidelity};
    }
    return ComputeHardwareConfig{.fpu_math_fidelity = math_fidelity};
}

struct BroadcastConfig {
    ApiConvention api_convention;
    EltwiseOp eltwise_op;
    BroadcastDim broadcast_dim;
    TileShape tile_shape = TileShape::FULL_TILE;
    MathFidelity math_fidelity = MathFidelity::HiFi4;
    std::uint32_t bcast_row_idx = 0;
    // Tiles processed under one init; the compute kernel reads tile i of both inputs at index i.
    std::uint32_t num_tiles = 1;
    // Float32 runs the operands through the 32-bit Dest and the SrcA/SrcB unpack path.
    tt::DataFormat data_format = tt::DataFormat::Float16_b;
};

void mask_src_b_for_broadcast(
    std::vector<bfloat16>& tile, const std::vector<std::uint32_t>& shape, BroadcastDim dim, std::uint32_t row_idx = 0) {
    int num_rows = shape.at(0);
    int num_cols = shape.at(1);

    for (int i = 0; i < num_rows; i++) {
        for (int j = 0; j < num_cols; j++) {
            if ((dim == BroadcastDim::ROW && i != row_idx) ||
                (dim == BroadcastDim::SCALAR && (i != row_idx || j != 0))) {
                tile[(i * num_cols) + j] = 0.0f;
            }
        }
    }
}

std::vector<bfloat16> gold_broadcast(
    std::vector<bfloat16>& src_a,
    std::vector<bfloat16>& src_b,
    const std::vector<std::uint32_t>& shape,
    EltwiseOp op,
    BroadcastDim dim,
    std::uint32_t row_idx = 0,
    MathFidelity math_fidelity = MathFidelity::HiFi4) {
    int num_rows = shape.at(0);
    int num_cols = shape.at(1);

    std::uint16_t srca_fid_mask = 0xFFFF;
    std::uint16_t srcb_fid_mask = 0xFFFF;

    std::vector<bfloat16> golden(num_cols * num_rows);

    switch (math_fidelity) {
        case MathFidelity::HiFi4:
        case MathFidelity::HiFi3: {
            break;
        }
        case MathFidelity::HiFi2: {
            srcb_fid_mask = 0xFFFE;
            break;
        }
        case MathFidelity::LoFi: {
            srca_fid_mask = 0xFFF8;
            srcb_fid_mask = 0xFFFE;
            break;
        }
        default: {
            TT_THROW("Unsupported MathFidelity={}", math_fidelity);
            break;
        }
    }

    for (int i = 0; i < num_rows; i++) {
        for (int j = 0; j < num_cols; j++) {
            bfloat16 broadcast_value{};
            switch (dim) {
                case BroadcastDim::ROW: {
                    broadcast_value = src_b[(row_idx * num_cols) + j];
                    break;
                }
                case BroadcastDim::COL: {
                    broadcast_value = src_b[i * num_cols];
                    break;
                }
                case BroadcastDim::SCALAR: {
                    broadcast_value = src_b[0];
                    break;
                }
                default: {
                    TT_THROW("Unsupported BroadcastDim={}", dim);
                    break;
                }
            }

            switch (op) {
                case EltwiseOp::ADD: {
                    golden[(i * num_cols) + j] =
                        static_cast<float>(src_a[(i * num_cols) + j]) + static_cast<float>(broadcast_value);
                    break;
                }
                case EltwiseOp::SUB: {
                    golden[(i * num_cols) + j] =
                        static_cast<float>(src_a[(i * num_cols) + j]) - static_cast<float>(broadcast_value);
                    break;
                }
                case EltwiseOp::MUL: {
                    golden[(i * num_cols) + j] =
                        static_cast<float>(std::bit_cast<bfloat16>(static_cast<std::uint16_t>(
                            std::bit_cast<std::uint16_t>(src_a[(i * num_cols) + j]) & srca_fid_mask))) *
                        static_cast<float>(std::bit_cast<bfloat16>(
                            static_cast<std::uint16_t>(std::bit_cast<std::uint16_t>(broadcast_value) & srcb_fid_mask)));
                    break;
                }
                default: {
                    TT_THROW("Unsupported EltwiseOp={}", op);
                    break;
                }
            }
        }
    }

    return golden;
}

auto CreateDramBufferForPageSize(
    distributed::MeshDevice& mesh_device, std::uint32_t page_size_bytes, std::uint32_t num_pages) {
    distributed::DeviceLocalBufferConfig dram_config{
        .page_size = page_size_bytes, .buffer_type = tt_metal::BufferType::DRAM, .bottom_up = false};
    distributed::ReplicatedBufferConfig buffer_config{.size = page_size_bytes * num_pages};
    return distributed::MeshBuffer::create(buffer_config, dram_config, &mesh_device);
}

void run_single_core_broadcast(distributed::MeshDevice& mesh_device, const BroadcastConfig& test_config) {
    auto& cq = mesh_device.mesh_command_queue(0);
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    distributed::MeshWorkload workload;

    const NodeCoord node{0, 0};

    tt_metal::Tile tile_dims = tile_shape_to_tile.at(test_config.tile_shape);
    std::uint32_t tile_width = tile_dims.get_tile_shape()[1];
    std::uint32_t tile_height = tile_dims.get_tile_shape()[0];
    if (test_config.tile_shape != TileShape::FULL_TILE) {
        log_info(tt::LogTest, "Tile shape is {{{}, {}}}", tile_height, tile_width);
    }

    const bool is_fp32 = test_config.data_format == tt::DataFormat::Float32;
    std::uint32_t single_tile_size = tile_width * tile_height * (is_fp32 ? sizeof(float) : sizeof(bfloat16));
    const std::uint32_t num_tiles = test_config.num_tiles;
    const std::uint32_t buffer_size = single_tile_size * num_tiles;

    // One page per buffer: the reader and writer walk bank 0 linearly (see run_sub_bcast_col_custom).
    auto src_a_dram_buffer = CreateDramBufferForPageSize(mesh_device, buffer_size, 1);
    std::uint32_t dram_buffer_src_a_addr = src_a_dram_buffer->address();

    auto src_b_dram_buffer = CreateDramBufferForPageSize(mesh_device, buffer_size, 1);
    std::uint32_t dram_buffer_src_b_addr = src_b_dram_buffer->address();

    auto dst_dram_buffer = CreateDramBufferForPageSize(mesh_device, buffer_size, 1);
    std::uint32_t dram_buffer_dst_addr = dst_dram_buffer->address();

    const bool is_quasar = mesh_device.arch() == ARCH::QUASAR;

    std::map<std::string, std::string> defines = {
        {"BCAST_LLKOP", eltwise_op_to_type.at(test_config.eltwise_op)},
        {"BCAST_DIM", broadcast_dim_to_type.at(test_config.broadcast_dim)},
        {"BCAST_OP", eltwise_op_to_api_prefix.at(test_config.eltwise_op) + "_tiles_bcast"},
        {"BCAST_ROW_IDX", std::to_string(test_config.bcast_row_idx)},
        {"BCAST_NUM_TILES", std::to_string(num_tiles)}};

    // Add a helper define to indicate if this is a row broadcast
    if (test_config.broadcast_dim == BroadcastDim::ROW) {
        defines["BCAST_IS_ROW"] = "1";
    }

    log_info(
        tt::LogTest,
        "Testing BCAST_LLKOP={} BCAST_DIM={} ROW_IDX={}",
        defines["BCAST_LLKOP"],
        defines["BCAST_DIM"],
        test_config.bcast_row_idx);

    if (test_config.api_convention == ApiConvention::SHORT_INIT ||
        test_config.api_convention == ApiConvention::SHORT_BOTH) {
        defines["BCAST_OP_INIT"] = eltwise_op_to_api_prefix.at(test_config.eltwise_op) + "_bcast_" +
                                   broadcast_dim_to_api_suffix.at(test_config.broadcast_dim) + "_init";

        log_info(tt::LogTest, "Init function is {}", defines["BCAST_OP_INIT"]);
    } else {
        log_info(tt::LogTest, "Init function is bcast_init");
    }

    if (test_config.api_convention == ApiConvention::SHORT_CALL ||
        test_config.api_convention == ApiConvention::SHORT_BOTH) {
        defines["BCAST_SPECIFIC"] = "1";
        defines["BCAST_OP"] = defines["BCAST_OP"] + "_" + broadcast_dim_to_api_suffix.at(test_config.broadcast_dim);
    }

    log_info(tt::LogTest, "Compute function is {}", defines["BCAST_OP"]);

    KernelSpec::CompilerOptions::Defines defines_vec;
    for (auto& kv : defines) {
        defines_vec.emplace(kv.first, kv.second);
    }

    const DFBSpecName INP0_DFB{"inp0_dfb"};
    const DFBSpecName INP1_DFB{"inp1_dfb"};
    const DFBSpecName OUT_DFB{"out_dfb"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};

    auto make_dfb = [&](const DFBSpecName& name) {
        return DataflowBufferSpec{
            .unique_id = name,
            .entry_size = single_tile_size,
            .num_entries = num_tiles,
            .data_format_metadata = test_config.data_format,
            .tile_format_metadata = tile_dims,
        };
    };

    DataflowBufferSpec inp0_dfb_spec = make_dfb(INP0_DFB);
    DataflowBufferSpec inp1_dfb_spec = make_dfb(INP1_DFB);
    DataflowBufferSpec out_dfb_spec = make_dfb(OUT_DFB);

    DataMovementHardwareConfig reader_hw_config = make_reader_hw_config(mesh_device);
    KernelSpec reader_spec{
        .unique_id = READER,
        .source =

            "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_binary_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings =
            {{
                 .dfb_spec_name = INP0_DFB,
                 .accessor_name = "in0",
                 .endpoint_type = DFBEndpointType::PRODUCER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             },
             {
                 .dfb_spec_name = INP1_DFB,
                 .accessor_name = "in1",
                 .endpoint_type = DFBEndpointType::PRODUCER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             }},
        .runtime_arg_schema =
            {.runtime_arg_names = {"src0_addr", "src0_bank_id", "src1_addr", "src1_bank_id", "num_tiles"}},
        .hw_config = reader_hw_config,
    };

    DataMovementHardwareConfig writer_hw_config = make_writer_hw_config(mesh_device);
    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source =

            "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(OUT_DFB, "in")},
        .runtime_arg_schema = {.runtime_arg_names = {"dst_addr", "bank_id", "num_tiles"}},
        .hw_config = writer_hw_config,
    };

    ComputeHardwareConfig compute_hw_config = make_compute_hw_config(mesh_device, test_config.math_fidelity);
    if (is_fp32) {
        compute_hw_config.enable_32_bit_dest = true;
        compute_hw_config.unpack_modes = {
            {INP0_DFB, tt::tt_metal::UnpackMode::UnpackToSrc},
            {INP1_DFB, tt::tt_metal::UnpackMode::UnpackToSrc},
        };
    }

    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source =

            "tests/tt_metal/tt_metal/test_kernels/compute/broadcast_2_0.cpp",
        .num_threads = 1,
        .compiler_options = {.defines = defines_vec},
        .dfb_bindings =
            {{
                 .dfb_spec_name = INP0_DFB,
                 .accessor_name = "in0",
                 .endpoint_type = DFBEndpointType::CONSUMER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             },
             {
                 .dfb_spec_name = INP1_DFB,
                 .accessor_name = "in1",
                 .endpoint_type = DFBEndpointType::CONSUMER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             },
             {
                 .dfb_spec_name = OUT_DFB,
                 .accessor_name = "out",
                 .endpoint_type = DFBEndpointType::PRODUCER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             }},
        .hw_config = compute_hw_config,
    };

    WorkUnitSpec wu{
        .name = "main",
        .kernels = {READER, WRITER, COMPUTE},
        .target_nodes = node,
    };

    ProgramSpec spec{
        .name = "single_core_broadcast",
        .kernels = {reader_spec, writer_spec, compute_spec},
        .dataflow_buffers = {inp0_dfb_spec, inp1_dfb_spec, out_dfb_spec},
        .work_units = {wu},
    };

    Program built_program(mesh_device, spec);
    workload.add_program(device_range, std::move(built_program));
    auto& program_run = workload.get_programs().at(device_range);

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = READER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"src0_addr", static_cast<std::uint32_t>(dram_buffer_src_a_addr)},
                 {"src0_bank_id", 0u},
                 {"src1_addr", static_cast<std::uint32_t>(dram_buffer_src_b_addr)},
                 {"src1_bank_id", 0u},
                 {"num_tiles", num_tiles}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"dst_addr", static_cast<std::uint32_t>(dram_buffer_dst_addr)},
                 {"bank_id", 0u},
                 {"num_tiles", num_tiles}}),
        },
        ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
    };
    program_run.set_program_run_args(params);

    const std::uint32_t tile_elems = tile_height * tile_width;
    if (is_fp32) {
        // The operands are generated in face order, so no tilize is needed: element (r, c) of a tile sits at
        // face (r / 16) * (tile_width / 16) + c / 16, row r % 16, column c % 16 of that face.
        const std::uint32_t faces_per_row = tile_width / 16;
        auto tiled_index = [&](std::uint32_t tile, std::uint32_t r, std::uint32_t c) {
            const std::uint32_t face = ((r / 16) * faces_per_row) + (c / 16);
            return (tile * tile_elems) + (face * 256) + ((r % 16) * 16) + (c % 16);
        };
        auto packed_a =
            generate_packed_uniform_random_vector<std::uint32_t, float>(-1.0f, 1.0f, tile_elems * num_tiles, 0);
        auto packed_b =
            generate_packed_uniform_random_vector<std::uint32_t, float>(-1.0f, 1.0f, tile_elems * num_tiles, 1);
        std::vector<float> golden_fp32(tile_elems * num_tiles);
        for (std::uint32_t t = 0; t < num_tiles; t++) {
            for (std::uint32_t r = 0; r < tile_height; r++) {
                for (std::uint32_t c = 0; c < tile_width; c++) {
                    TT_FATAL(
                        test_config.eltwise_op == EltwiseOp::MUL && test_config.broadcast_dim == BroadcastDim::ROW,
                        "The Float32 golden covers the row broadcast multiply only");
                    golden_fp32[tiled_index(t, r, c)] =
                        std::bit_cast<float>(packed_a[tiled_index(t, r, c)]) *
                        std::bit_cast<float>(packed_b[tiled_index(t, test_config.bcast_row_idx, c)]);
                }
            }
        }
        distributed::WriteShard(cq, src_a_dram_buffer, packed_a, zero_coord);
        distributed::WriteShard(cq, src_b_dram_buffer, packed_b, zero_coord);
        distributed::EnqueueMeshWorkload(cq, workload, is_quasar);
        distributed::Finish(cq);

        std::vector<std::uint32_t> result_fp32;
        distributed::ReadShard(cq, result_fp32, dst_dram_buffer, zero_coord);
        ASSERT_EQ(result_fp32.size(), golden_fp32.size());
        // The FPU multiplies the Tf32 source registers (10 explicit mantissa bits), so each operand loses below 2^-10
        // of its value and the product below 2^-9, at every fidelity. HiFi3 also drops the phase that multiplies the
        // two low 3-bit mantissa fields, below 2^-14 more; HiFi4 keeps it. A result held in a 16-bit Dest (7 explicit
        // mantissa bits) misses these bounds, so the bfloat16 k_broadcast_rtol and the default atol are not used here.
        const float fp32_rtol = 0x1p-9f + (test_config.math_fidelity == MathFidelity::HiFi3 ? 0x1p-14f : 0.0f);
        constexpr float k_fp32_atol = 1e-10f;
        std::uint32_t mismatches = 0;
        for (std::size_t i = 0; i < golden_fp32.size(); i++) {
            if (!is_close(std::bit_cast<float>(result_fp32[i]), golden_fp32[i], fp32_rtol, k_fp32_atol)) {
                mismatches++;
            }
        }
        EXPECT_EQ(mismatches, 0u) << "Float32 row broadcast multiply: " << mismatches << " of " << golden_fp32.size()
                                  << " elements differ from the host golden";
        return;
    }

    // The tiles form a column, so tile t is the contiguous row-major slice [t * tile_elems, (t + 1) * tile_elems).
    std::vector<bfloat16> input0 = generate_uniform_random_vector<bfloat16>(
        -1.0f, 1.0f, tile_elems * num_tiles, std::chrono::system_clock::now().time_since_epoch().count());

    std::vector<bfloat16> input1 = generate_uniform_random_vector<bfloat16>(
        -1.0f, 1.0f, tile_elems * num_tiles, std::chrono::system_clock::now().time_since_epoch().count());

    std::vector<bfloat16> golden;
    golden.reserve(tile_elems * num_tiles);
    for (std::uint32_t t = 0; t < num_tiles; t++) {
        std::vector<bfloat16> tile0(input0.begin() + (t * tile_elems), input0.begin() + ((t + 1) * tile_elems));
        std::vector<bfloat16> tile1(input1.begin() + (t * tile_elems), input1.begin() + ((t + 1) * tile_elems));
        mask_src_b_for_broadcast(
            tile1, {tile_height, tile_width}, test_config.broadcast_dim, test_config.bcast_row_idx);
        std::copy(tile1.begin(), tile1.end(), input1.begin() + (t * tile_elems));
        std::vector<bfloat16> tile_golden = gold_broadcast(
            tile0,
            tile1,
            {tile_height, tile_width},
            test_config.eltwise_op,
            test_config.broadcast_dim,
            test_config.bcast_row_idx,
            test_config.math_fidelity);
        golden.insert(golden.end(), tile_golden.begin(), tile_golden.end());
    }

    auto packed_input0 = pack_vector<std::uint32_t, bfloat16>(input0);
    auto packed_input1 = pack_vector<std::uint32_t, bfloat16>(input1);
    auto packed_golden = pack_vector<std::uint32_t, bfloat16>(golden);
    ::unit_tests::compute::GoldenConfig config = {
        .num_tiles_r_dim = static_cast<int>(num_tiles),
        .num_tiles_c_dim = 1,
        .num_faces = tile_width / 16 * tile_height / 16,
        .tiny_tile = test_config.tile_shape != TileShape::FULL_TILE};
    auto tilized_input0 = ::unit_tests::compute::gold_standard_tilize(packed_input0, config);
    auto tilized_input1 = ::unit_tests::compute::gold_standard_tilize(packed_input1, config);

    distributed::WriteShard(cq, src_a_dram_buffer, tilized_input0, zero_coord);
    distributed::WriteShard(cq, src_b_dram_buffer, tilized_input1, zero_coord);

    distributed::EnqueueMeshWorkload(cq, workload, is_quasar);
    distributed::Finish(cq);

    std::vector<std::uint32_t> dest_buffer_data;
    distributed::ReadShard(cq, dest_buffer_data, dst_dram_buffer, zero_coord);
    auto dest_buffer_data_untilized = ::unit_tests::compute::gold_standard_untilize(dest_buffer_data, config);

    bool result = is_close_packed_vectors<bfloat16, std::uint32_t>(
        dest_buffer_data_untilized, packed_golden, [&](const bfloat16& a, const bfloat16& b) {
            return is_close(a, b, k_broadcast_rtol);
        });
    ASSERT_TRUE(result);
}

// --------------------------------------------------------------------------
// SDPA blocked bcast-col SUB with SrcB reuse (sub_tiles_bcast_cols_custom)
// --------------------------------------------------------------------------
// Distinct data flow from the stock broadcast path above, which is why it gets its own config and
// runner rather than another BroadcastConfig axis: each row of a block is ct_dim column tiles that
// all reuse ONE srcB tile, the op writes ct_dim dest slots itself, and srcB is never re-read from
// L1. Calling the stock one-tile broadcast ct_dim times would instead need ct_dim copies of srcB.
//
// A block is an rt_dim x ct_dim tile grid that fills one acquired dest section, so srcA is a
// (num_blocks * rt_dim) x ct_dim grid of tiles and srcB is rt_dim tiles (row r of every block reuses srcB tile r).
// rt_dim > 1 is the case that mirrors sub_exp_block_bcast_cols(): nonzero srcA / srcB tile indices
// and a nonzero dest base, all within one tile_regs_acquire().

struct SubBcastColCustomConfig {
    std::uint32_t ct_dim = 1;
    std::uint32_t rt_dim = 1;
    std::uint32_t num_blocks = 1;
    TileShape tile_shape = TileShape::FULL_TILE;
    MathFidelity math_fidelity = MathFidelity::LoFi;  // SUB is LoFi-only on Quasar (fidelity phases are MUL-only)
};

void run_sub_bcast_col_custom(distributed::MeshDevice& mesh_device, const SubBcastColCustomConfig& test_config) {
    auto& cq = mesh_device.mesh_command_queue(0);
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    distributed::MeshWorkload workload;

    const NodeCoord node{0, 0};

    tt_metal::Tile tile_dims = tile_shape_to_tile.at(test_config.tile_shape);
    const std::uint32_t tile_width = tile_dims.get_tile_shape()[1];
    const std::uint32_t tile_height = tile_dims.get_tile_shape()[0];
    const std::uint32_t single_tile_size = tile_width * tile_height * sizeof(bfloat16);
    const std::uint32_t tiles_per_block = test_config.rt_dim * test_config.ct_dim;
    const std::uint32_t total_tiles = tiles_per_block * test_config.num_blocks;
    // Tile rows of the srcA / output grid, across all blocks. Tile columns are ct_dim.
    const std::uint32_t total_tile_rows = test_config.rt_dim * test_config.num_blocks;

    log_info(
        tt::LogTest,
        "Testing sub_bcast_cols_custom ct_dim={} rt_dim={} num_blocks={} tile={{{}, {}}}",
        test_config.ct_dim,
        test_config.rt_dim,
        test_config.num_blocks,
        tile_height,
        tile_width);

    // srcA and the output are total_tile_rows x ct_dim grids; srcB is rt_dim tiles, each reused by
    // its row in every block.
    //
    // One page per buffer rather than one per tile, because the reader and writer kernels walk a
    // single DRAM bank linearly (bank_id 0, the address advancing by one tile per transfer). A
    // page-per-tile buffer is interleaved, so page k lands in bank k % num_banks -- two banks on
    // Quasar -- and a linear walk of bank 0 would read page 2k for tile k and run off the end of
    // that bank's share of the buffer once k passes half the tile count. Giving the allocator one
    // page puts the whole buffer in one bank, which is what these kernels address.
    auto src_a_dram_buffer = CreateDramBufferForPageSize(mesh_device, single_tile_size * total_tiles, 1);
    std::uint32_t dram_buffer_src_a_addr = src_a_dram_buffer->address();

    auto src_b_dram_buffer = CreateDramBufferForPageSize(mesh_device, single_tile_size * test_config.rt_dim, 1);
    std::uint32_t dram_buffer_src_b_addr = src_b_dram_buffer->address();

    auto dst_dram_buffer = CreateDramBufferForPageSize(mesh_device, single_tile_size * total_tiles, 1);
    std::uint32_t dram_buffer_dst_addr = dst_dram_buffer->address();

    const bool is_quasar = mesh_device.arch() == ARCH::QUASAR;

    KernelSpec::CompilerOptions::Defines defines_vec;
    defines_vec.emplace("CT_DIM", std::to_string(test_config.ct_dim));
    defines_vec.emplace("RT_DIM", std::to_string(test_config.rt_dim));
    defines_vec.emplace("NUM_BLOCKS", std::to_string(test_config.num_blocks));

    const DFBSpecName INP0_DFB{"inp0_dfb"};
    const DFBSpecName INP1_DFB{"inp1_dfb"};
    const DFBSpecName OUT_DFB{"out_dfb"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};

    auto make_dfb = [&](const DFBSpecName& name, std::uint32_t num_entries) {
        return DataflowBufferSpec{
            .unique_id = name,
            .entry_size = single_tile_size,
            .num_entries = num_entries,
            .data_format_metadata = tt::DataFormat::Float16_b,
            .tile_format_metadata = tile_dims,
        };
    };

    // in0/out hold one whole block: the compute kernel indexes every row of the block off the read
    // pointer inside a single dest acquire, so all rt_dim * ct_dim tiles must be resident. in1 holds
    // the rt_dim reused tiles.
    DataflowBufferSpec inp0_dfb_spec = make_dfb(INP0_DFB, tiles_per_block);
    DataflowBufferSpec inp1_dfb_spec = make_dfb(INP1_DFB, test_config.rt_dim);
    DataflowBufferSpec out_dfb_spec = make_dfb(OUT_DFB, tiles_per_block);

    DataMovementHardwareConfig reader_hw_config = make_reader_hw_config(mesh_device);
    KernelSpec reader_spec{
        .unique_id = READER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_binary_bcast_col_reuse.cpp",
        .num_threads = 1,
        .dfb_bindings =
            {{
                 .dfb_spec_name = INP0_DFB,
                 .accessor_name = "in0",
                 .endpoint_type = DFBEndpointType::PRODUCER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             },
             {
                 .dfb_spec_name = INP1_DFB,
                 .accessor_name = "in1",
                 .endpoint_type = DFBEndpointType::PRODUCER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             }},
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"src0_addr", "src0_bank_id", "src1_addr", "src1_bank_id", "num_tiles", "num_bcast_tiles"}},
        .hw_config = reader_hw_config,
    };

    DataMovementHardwareConfig writer_hw_config = make_writer_hw_config(mesh_device);
    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(OUT_DFB, "in")},
        .runtime_arg_schema = {.runtime_arg_names = {"dst_addr", "bank_id", "num_tiles"}},
        .hw_config = writer_hw_config,
    };

    ComputeHardwareConfig compute_hw_config = make_compute_hw_config(mesh_device, test_config.math_fidelity);

    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = "tests/tt_metal/tt_metal/test_kernels/compute/sub_bcast_col_custom.cpp",
        .num_threads = 1,
        .compiler_options = {.defines = defines_vec},
        .dfb_bindings =
            {{
                 .dfb_spec_name = INP0_DFB,
                 .accessor_name = "in0",
                 .endpoint_type = DFBEndpointType::CONSUMER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             },
             {
                 .dfb_spec_name = INP1_DFB,
                 .accessor_name = "in1",
                 .endpoint_type = DFBEndpointType::CONSUMER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             },
             {
                 .dfb_spec_name = OUT_DFB,
                 .accessor_name = "out",
                 .endpoint_type = DFBEndpointType::PRODUCER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             }},
        .hw_config = compute_hw_config,
    };

    WorkUnitSpec wu{
        .name = "main",
        .kernels = {READER, WRITER, COMPUTE},
        .target_nodes = node,
    };

    ProgramSpec spec{
        .name = "single_core_sub_bcast_col_custom",
        .kernels = {reader_spec, writer_spec, compute_spec},
        .dataflow_buffers = {inp0_dfb_spec, inp1_dfb_spec, out_dfb_spec},
        .work_units = {wu},
    };

    Program built_program(mesh_device, spec);
    workload.add_program(device_range, std::move(built_program));
    auto& program_run = workload.get_programs().at(device_range);

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = READER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"src0_addr", static_cast<std::uint32_t>(dram_buffer_src_a_addr)},
                 {"src0_bank_id", 0u},
                 {"src1_addr", static_cast<std::uint32_t>(dram_buffer_src_b_addr)},
                 {"src1_bank_id", 0u},
                 // srcA tile count, then the srcB (bcast) tile count: one per row of a block.
                 {"num_tiles", static_cast<std::uint32_t>(total_tiles)},
                 {"num_bcast_tiles", static_cast<std::uint32_t>(test_config.rt_dim)}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"dst_addr", static_cast<std::uint32_t>(dram_buffer_dst_addr)},
                 {"bank_id", 0u},
                 {"num_tiles", static_cast<std::uint32_t>(total_tiles)}}),
        },
        ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
    };
    program_run.set_program_run_args(params);

    const std::uint32_t tile_elems = tile_height * tile_width;
    // Row-major host geometry of the srcA / output tile grid, and of the srcB tile column.
    const std::uint32_t grid_width = tile_width * test_config.ct_dim;
    const std::uint32_t grid_height = tile_height * total_tile_rows;
    const std::uint32_t bcast_height = tile_height * test_config.rt_dim;

    std::vector<bfloat16> input0 = generate_uniform_random_vector<bfloat16>(
        -1.0f, 1.0f, tile_elems * total_tiles, std::chrono::system_clock::now().time_since_epoch().count());

    std::vector<bfloat16> input1 = generate_uniform_random_vector<bfloat16>(
        -1.0f, 1.0f, tile_elems * test_config.rt_dim, std::chrono::system_clock::now().time_since_epoch().count());

    // No mask_src_b_for_broadcast call: it is a no-op for COL (see its body): The FPU reads
    // column 0 of each srcB row and ignores the rest, which is what gold_broadcast models.
    // Tile srcB unmasked so host and device see identical bytes.

    // Replicate srcB across the grid so gold_broadcast's COL case (src_b[i * num_cols]) resolves to
    // column 0 of the right srcB row: the same tile subtracted from every srcA column tile of its
    // row, and (r % bcast_height) makes every block reuse the same rt_dim srcB tiles.
    std::vector<bfloat16> input1_grid(tile_elems * total_tiles);
    for (std::uint32_t r = 0; r < grid_height; r++) {
        for (std::uint32_t c = 0; c < grid_width; c++) {
            input1_grid[(r * grid_width) + c] = input1[((r % bcast_height) * tile_width) + (c % tile_width)];
        }
    }

    std::vector<bfloat16> golden = gold_broadcast(
        input0,
        input1_grid,
        {grid_height, grid_width},
        EltwiseOp::SUB,
        BroadcastDim::COL,
        0,
        test_config.math_fidelity);

    auto packed_input0 = pack_vector<std::uint32_t, bfloat16>(input0);
    auto packed_input1 = pack_vector<std::uint32_t, bfloat16>(input1);
    auto packed_golden = pack_vector<std::uint32_t, bfloat16>(golden);

    const int num_faces = static_cast<int>(tile_width / 16 * tile_height / 16);
    const bool tiny_tile = test_config.tile_shape != TileShape::FULL_TILE;
    // gold_standard_tilize/untilize walk a tile grid row-major, which is exactly the DRAM page order
    // the reader streams into in0: block b owns tile rows [b * rt_dim, (b + 1) * rt_dim).
    ::unit_tests::compute::GoldenConfig grid_config = {
        .num_tiles_r_dim = static_cast<int>(total_tile_rows),
        .num_tiles_c_dim = static_cast<int>(test_config.ct_dim),
        .num_faces = num_faces,
        .tiny_tile = tiny_tile};
    // srcB is a single column of rt_dim tiles.
    ::unit_tests::compute::GoldenConfig bcast_config = {
        .num_tiles_r_dim = static_cast<int>(test_config.rt_dim),
        .num_tiles_c_dim = 1,
        .num_faces = num_faces,
        .tiny_tile = tiny_tile};

    auto tilized_input0 = ::unit_tests::compute::gold_standard_tilize(packed_input0, grid_config);
    auto tilized_input1 = ::unit_tests::compute::gold_standard_tilize(packed_input1, bcast_config);

    distributed::WriteShard(cq, src_a_dram_buffer, tilized_input0, zero_coord);
    distributed::WriteShard(cq, src_b_dram_buffer, tilized_input1, zero_coord);

    distributed::EnqueueMeshWorkload(cq, workload, is_quasar);
    distributed::Finish(cq);

    std::vector<std::uint32_t> dest_buffer_data;
    distributed::ReadShard(cq, dest_buffer_data, dst_dram_buffer, zero_coord);
    auto dest_buffer_data_untilized = ::unit_tests::compute::gold_standard_untilize(dest_buffer_data, grid_config);

    bool result = is_close_packed_vectors<bfloat16, std::uint32_t>(
        dest_buffer_data_untilized, packed_golden, [&](const bfloat16& a, const bfloat16& b) {
            return is_close(a, b, k_broadcast_rtol);
        });
    ASSERT_TRUE(result);
}
}  // namespace unit_tests::compute::broadcast

class BroadcastParameterizedDeviceFixture
    : public LLKMeshDeviceFixture,
      public testing::WithParamInterface<unit_tests::compute::broadcast::BroadcastConfig> {};

TEST_P(BroadcastParameterizedDeviceFixture, TensixComputeSingleTileBroadcast) {
    if (this->arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar uses TensixComputeBinaryBroadcastQuasarDfb";
    }
    unit_tests::compute::broadcast::BroadcastConfig test_config = GetParam();
    test_config.math_fidelity = MathFidelity::HiFi2;
    unit_tests::compute::broadcast::run_single_core_broadcast(*this->devices_.at(0), test_config);
}

using namespace unit_tests::compute::broadcast;

INSTANTIATE_TEST_SUITE_P(
    ComputeSingleTileBroadcast,
    BroadcastParameterizedDeviceFixture,
    ::testing::Values(
        (BroadcastConfig){ApiConvention::DEFAULT, EltwiseOp::ADD, BroadcastDim::ROW},
        (BroadcastConfig){ApiConvention::DEFAULT, EltwiseOp::ADD, BroadcastDim::COL},
        (BroadcastConfig){ApiConvention::DEFAULT, EltwiseOp::ADD, BroadcastDim::SCALAR},
        (BroadcastConfig){ApiConvention::DEFAULT, EltwiseOp::SUB, BroadcastDim::ROW},
        (BroadcastConfig){ApiConvention::DEFAULT, EltwiseOp::SUB, BroadcastDim::COL},
        (BroadcastConfig){ApiConvention::DEFAULT, EltwiseOp::SUB, BroadcastDim::SCALAR},
        (BroadcastConfig){ApiConvention::DEFAULT, EltwiseOp::MUL, BroadcastDim::ROW},
        (BroadcastConfig){ApiConvention::DEFAULT, EltwiseOp::MUL, BroadcastDim::COL},
        (BroadcastConfig){ApiConvention::DEFAULT, EltwiseOp::MUL, BroadcastDim::SCALAR},
        (BroadcastConfig){ApiConvention::SHORT_INIT, EltwiseOp::ADD, BroadcastDim::ROW},
        (BroadcastConfig){ApiConvention::SHORT_INIT, EltwiseOp::ADD, BroadcastDim::COL},
        (BroadcastConfig){ApiConvention::SHORT_INIT, EltwiseOp::ADD, BroadcastDim::SCALAR},
        (BroadcastConfig){ApiConvention::SHORT_INIT, EltwiseOp::SUB, BroadcastDim::ROW},
        (BroadcastConfig){ApiConvention::SHORT_INIT, EltwiseOp::SUB, BroadcastDim::COL},
        (BroadcastConfig){ApiConvention::SHORT_INIT, EltwiseOp::SUB, BroadcastDim::SCALAR},
        (BroadcastConfig){ApiConvention::SHORT_INIT, EltwiseOp::MUL, BroadcastDim::ROW},
        (BroadcastConfig){ApiConvention::SHORT_INIT, EltwiseOp::MUL, BroadcastDim::COL},
        (BroadcastConfig){ApiConvention::SHORT_INIT, EltwiseOp::MUL, BroadcastDim::SCALAR},
        (BroadcastConfig){ApiConvention::SHORT_CALL, EltwiseOp::ADD, BroadcastDim::ROW},
        (BroadcastConfig){ApiConvention::SHORT_CALL, EltwiseOp::ADD, BroadcastDim::COL},
        (BroadcastConfig){ApiConvention::SHORT_CALL, EltwiseOp::ADD, BroadcastDim::SCALAR},
        (BroadcastConfig){ApiConvention::SHORT_CALL, EltwiseOp::SUB, BroadcastDim::ROW},
        (BroadcastConfig){ApiConvention::SHORT_CALL, EltwiseOp::SUB, BroadcastDim::COL},
        (BroadcastConfig){ApiConvention::SHORT_CALL, EltwiseOp::SUB, BroadcastDim::SCALAR},
        (BroadcastConfig){ApiConvention::SHORT_CALL, EltwiseOp::MUL, BroadcastDim::ROW},
        (BroadcastConfig){ApiConvention::SHORT_CALL, EltwiseOp::MUL, BroadcastDim::COL},
        (BroadcastConfig){ApiConvention::SHORT_CALL, EltwiseOp::MUL, BroadcastDim::SCALAR},
        (BroadcastConfig){ApiConvention::SHORT_BOTH, EltwiseOp::ADD, BroadcastDim::ROW},
        (BroadcastConfig){ApiConvention::SHORT_BOTH, EltwiseOp::ADD, BroadcastDim::COL},
        (BroadcastConfig){ApiConvention::SHORT_BOTH, EltwiseOp::ADD, BroadcastDim::SCALAR},
        (BroadcastConfig){ApiConvention::SHORT_BOTH, EltwiseOp::SUB, BroadcastDim::ROW},
        (BroadcastConfig){ApiConvention::SHORT_BOTH, EltwiseOp::SUB, BroadcastDim::COL},
        (BroadcastConfig){ApiConvention::SHORT_BOTH, EltwiseOp::SUB, BroadcastDim::SCALAR},
        (BroadcastConfig){ApiConvention::SHORT_BOTH, EltwiseOp::MUL, BroadcastDim::ROW},
        (BroadcastConfig){ApiConvention::SHORT_BOTH, EltwiseOp::MUL, BroadcastDim::COL},
        (BroadcastConfig){ApiConvention::SHORT_BOTH, EltwiseOp::MUL, BroadcastDim::SCALAR},
        (BroadcastConfig){ApiConvention::DEFAULT, EltwiseOp::ADD, BroadcastDim::COL, TileShape::TINY_TILE_16x32},
        (BroadcastConfig){ApiConvention::DEFAULT, EltwiseOp::SUB, BroadcastDim::COL, TileShape::TINY_TILE_16x32},
        (BroadcastConfig){ApiConvention::DEFAULT, EltwiseOp::MUL, BroadcastDim::COL, TileShape::TINY_TILE_16x32},
        (BroadcastConfig){ApiConvention::SHORT_INIT, EltwiseOp::ADD, BroadcastDim::COL, TileShape::TINY_TILE_16x32},
        (BroadcastConfig){ApiConvention::SHORT_INIT, EltwiseOp::SUB, BroadcastDim::COL, TileShape::TINY_TILE_16x32},
        (BroadcastConfig){ApiConvention::SHORT_INIT, EltwiseOp::MUL, BroadcastDim::COL, TileShape::TINY_TILE_16x32},
        (BroadcastConfig){ApiConvention::SHORT_BOTH, EltwiseOp::ADD, BroadcastDim::COL, TileShape::TINY_TILE_16x32},
        (BroadcastConfig){ApiConvention::SHORT_BOTH, EltwiseOp::SUB, BroadcastDim::COL, TileShape::TINY_TILE_16x32},
        (BroadcastConfig){ApiConvention::SHORT_BOTH, EltwiseOp::MUL, BroadcastDim::COL, TileShape::TINY_TILE_16x32},
        (BroadcastConfig){ApiConvention::DEFAULT,
                          EltwiseOp::ADD,
                          BroadcastDim::ROW,
                          TileShape::FULL_TILE,
                          MathFidelity::HiFi4,
                          15},  // Row 15 (middle)
        (BroadcastConfig){ApiConvention::DEFAULT,
                          EltwiseOp::SUB,
                          BroadcastDim::ROW,
                          TileShape::FULL_TILE,
                          MathFidelity::HiFi4,
                          15},  // Row 15 (middle)
        (BroadcastConfig){ApiConvention::DEFAULT,
                          EltwiseOp::ADD,
                          BroadcastDim::ROW,
                          TileShape::FULL_TILE,
                          MathFidelity::HiFi4,
                          31},  // Row 31 (last)
        (BroadcastConfig){ApiConvention::SHORT_CALL,
                          EltwiseOp::MUL,
                          BroadcastDim::ROW,
                          TileShape::FULL_TILE,
                          MathFidelity::HiFi4,
                          31},  // Row 31 with MUL
        (BroadcastConfig){ApiConvention::SHORT_BOTH,
                          EltwiseOp::ADD,
                          BroadcastDim::ROW,
                          TileShape::FULL_TILE,
                          MathFidelity::HiFi4,
                          20}));  // Row 20

TEST_F(LLKQuasarMeshDeviceSingleCardFixture, TensixComputeBinaryBroadcastQuasarDfb) {
    for (std::uint8_t op = std::uint8_t(EltwiseOp::ADD); op <= std::uint8_t(EltwiseOp::MUL); op++) {
        for (std::uint8_t dim = std::uint8_t(BroadcastDim::ROW); dim <= std::uint8_t(BroadcastDim::SCALAR); dim++) {
            for (std::uint8_t math_fid = std::uint8_t(MathFidelity::LoFi);
                 math_fid <= std::uint8_t(MathFidelity::HiFi4);
                 math_fid++) {
                // MathFidelity : {0, 2, 3, 4};
                if (math_fid == 1) {
                    continue;
                }
                if (!(EltwiseOp(op) == EltwiseOp::ADD && BroadcastDim(dim) == BroadcastDim::ROW &&
                      MathFidelity(math_fid) == MathFidelity::LoFi)) {
                    // TODO (#38092): Remove when we can run back to back tests on Quasar
                    continue;
                }
                unit_tests::compute::broadcast::BroadcastConfig cfg = {
                    .api_convention = ApiConvention::DEFAULT,
                    .eltwise_op = EltwiseOp(op),
                    .broadcast_dim = BroadcastDim(dim),
                    .tile_shape = TileShape::FULL_TILE,
                    .math_fidelity = MathFidelity(math_fid),
                    .bcast_row_idx = 0,
                };
                log_info(
                    tt::LogTest,
                    "Quasar binary broadcast DFB op={} dim={} math_fid={}",
                    eltwise_op_to_type.at(EltwiseOp(op)),
                    broadcast_dim_to_type.at(BroadcastDim(dim)),
                    math_fid);
                unit_tests::compute::broadcast::run_single_core_broadcast(this->device(), cfg);
            }
        }
    }
}

// Production Compute API path: mul_bcast_rows_init / mul_tiles_bcast_rows (SHORT_BOTH) on a full 32x32 tile, built
// through the Metal JIT with the fidelity of the compute config. One configuration per test: back to back tests are
// not supported on Quasar (#38092).
static void run_quasar_mul_bcast_rows(
    distributed::MeshDevice& device, MathFidelity math_fidelity, tt::DataFormat data_format) {
    unit_tests::compute::broadcast::BroadcastConfig cfg = {
        .api_convention = ApiConvention::SHORT_BOTH,
        .eltwise_op = EltwiseOp::MUL,
        .broadcast_dim = BroadcastDim::ROW,
        .tile_shape = TileShape::FULL_TILE,
        .math_fidelity = math_fidelity,
        .bcast_row_idx = 0,
        .data_format = data_format,
    };
    unit_tests::compute::broadcast::run_single_core_broadcast(device, cfg);
}

TEST_F(LLKQuasarMeshDeviceSingleCardFixture, TensixComputeMulBcastRowsQuasarHiFi3Float16b) {
    run_quasar_mul_bcast_rows(this->device(), MathFidelity::HiFi3, tt::DataFormat::Float16_b);
}

TEST_F(LLKQuasarMeshDeviceSingleCardFixture, TensixComputeMulBcastRowsQuasarHiFi4Float16b) {
    run_quasar_mul_bcast_rows(this->device(), MathFidelity::HiFi4, tt::DataFormat::Float16_b);
}

TEST_F(LLKQuasarMeshDeviceSingleCardFixture, TensixComputeMulBcastRowsQuasarHiFi3Float32) {
    run_quasar_mul_bcast_rows(this->device(), MathFidelity::HiFi3, tt::DataFormat::Float32);
}

TEST_F(LLKQuasarMeshDeviceSingleCardFixture, TensixComputeMulBcastRowsQuasarHiFi4Float32) {
    run_quasar_mul_bcast_rows(this->device(), MathFidelity::HiFi4, tt::DataFormat::Float32);
}

// 16x32 tiles unpack one face per L1 hardware tile, so llk_unpack_AB must use the operand's tile shape in both
// init and the per-tile call. Two tiles under one init give both operands a nonzero tile index on the second
// tile, which a whole-tile L1 stride would map to the wrong face.
TEST_F(LLKQuasarMeshDeviceSingleCardFixture, TensixComputeBinaryBroadcastQuasarDfbTinyTile) {
    for (std::uint8_t op = std::uint8_t(EltwiseOp::ADD); op <= std::uint8_t(EltwiseOp::MUL); op++) {
        for (std::uint8_t dim = std::uint8_t(BroadcastDim::ROW); dim <= std::uint8_t(BroadcastDim::SCALAR); dim++) {
            // Fidelity phases are MUL-only on Quasar.
            const MathFidelity math_fidelity =
                EltwiseOp(op) == EltwiseOp::MUL ? MathFidelity::HiFi4 : MathFidelity::LoFi;
            unit_tests::compute::broadcast::BroadcastConfig cfg = {
                .api_convention = ApiConvention::DEFAULT,
                .eltwise_op = EltwiseOp(op),
                .broadcast_dim = BroadcastDim(dim),
                .tile_shape = TileShape::TINY_TILE_16x32,
                .math_fidelity = math_fidelity,
                .num_tiles = 2,
            };
            SCOPED_TRACE(eltwise_op_to_type.at(EltwiseOp(op)) + " " + broadcast_dim_to_type.at(BroadcastDim(dim)));
            unit_tests::compute::broadcast::run_single_core_broadcast(this->device(), cfg);
        }
    }
}

// Blocked bcast-col SUB with SrcB reuse. All cases run back-to-back in one TEST_F.
// Cases are ordered so the first red one localizes the bug:
//   - ct_dim=1 carries no reuse at all, so a failure there means the srcB face traversal (the
//     +8/-8/+24 addr-mod walk) is wrong.
//   - ct_dim>1 adds the reuse itself: a failure there means the srcB hold is wrong i.e. the
//     per-tile SETRWC(CLR_A) is releasing srcB, or the L1 srcB tile pointer is advancing.
//   - num_blocks>1 additionally exercises dest-section switching and the per-block srcB re-unpack,
//     whose 1:1 pairing with the math thread's single CLR_B is what keeps blocks from deadlocking.
//   - rt_dim>1 is the only shape that exercises nonzero srcA/srcB tile indices and a nonzero dest
//     base, so a failure there (with the rt_dim=1 cases green) points at the API wrappers' index
//     arithmetic rather than the face walk.
//   - the tiny-tile (16x32) cases come last and mostly repeat a full-tile shape, so a red tiny-tile
//     case with its full-tile twin green isolates the shape-driven parts (face-row count, dest slot
//     stride, per-face unpack, buffer-descriptor z_dim).
TEST_F(LLKQuasarMeshDeviceSingleCardFixture, ComputeSubBcastColCustom) {
    using unit_tests::compute::broadcast::SubBcastColCustomConfig;

    const std::vector<SubBcastColCustomConfig> cases = {
        // Full 32x32 tiles, one row per block: every call uses tile_index_a/b = 0 and dst_index = 0.
        // ct_dim=8 fills half-dest, 7 covers a non-power-of-two block width.
        {.ct_dim = 1, .num_blocks = 1},
        {.ct_dim = 4, .num_blocks = 1},
        {.ct_dim = 7, .num_blocks = 1},
        {.ct_dim = 8, .num_blocks = 2},
        // One multi-row block, mirroring sub_exp_block_bcast_cols(): row r reads srcA tile r * ct_dim
        // and srcB tile r and writes dest slots [r * ct_dim, (r + 1) * ct_dim), all inside one
        // acquire. rt_dim * ct_dim is capped by the same half-dest budget as ct_dim above.
        {.ct_dim = 4, .rt_dim = 2, .num_blocks = 1},
        // Tiny 16x32 tiles: one face-row, so the srcB walk runs its four-op face-row block once and
        // dest slots are 32 rows apart instead of 64. The full-tile shapes above are mirrored one for
        // one, because the tile shape changes the per-tile unpack (one UNPACR per face on Quasar), the
        // dest slot stride and the pack granularity all at once. The one shape with no full-tile twin
        // is ct_dim=16: a 32-row slot means twice as many tiles fit in a dest section, so this is the
        // only case that reaches the tiny-tile dest budget (and the only one where dst_index + ct_dim
        // lands exactly on the shape-derived max_dest_tiles bound).
        {.ct_dim = 1, .num_blocks = 1, .tile_shape = TileShape::TINY_TILE_16x32},
        {.ct_dim = 4, .num_blocks = 1, .tile_shape = TileShape::TINY_TILE_16x32},
        {.ct_dim = 7, .num_blocks = 1, .tile_shape = TileShape::TINY_TILE_16x32},
        {.ct_dim = 16, .num_blocks = 2, .tile_shape = TileShape::TINY_TILE_16x32},
        {.ct_dim = 4, .rt_dim = 2, .num_blocks = 1, .tile_shape = TileShape::TINY_TILE_16x32},
    };

    for (const auto& cfg : cases) {
        SCOPED_TRACE(
            "ct_dim=" + std::to_string(cfg.ct_dim) + " rt_dim=" + std::to_string(cfg.rt_dim) + " num_blocks=" +
            std::to_string(cfg.num_blocks) + " tiny_tile=" + std::to_string(cfg.tile_shape != TileShape::FULL_TILE));
        unit_tests::compute::broadcast::run_sub_bcast_col_custom(this->device(), cfg);
        if (HasFatalFailure()) {
            // Later cases are not diagnostic once an earlier one is red.
            break;
        }
    }
}

// ============================================================================
// Id-free (2.0) binary broadcast MUL (rows / cols / scalar), validated against the gold_broadcast host golden
// (not a legacy kernel). c_0 = A (full tile), c_1 = B (masked bcast tile), MUL-broadcast -> c_16. Both inputs
// are tilized host-side (the device reads tiled operands); the golden broadcast is computed row-major then
// tilized. Single Float16_b tile, is_close(rtol 0.0155). Runs on Blackhole (BH-only API).
// ============================================================================
namespace {
// Map the test-side BroadcastDim to the kernel-side ckernel BroadcastType numeric value (COL=1, ROW=2,
// SCALAR=3) passed as get_compile_time_arg_val(1) to the fused bcast_mul_2_0.cpp kernel.
std::uint32_t bcast_type_arg(BroadcastDim dim) {
    switch (dim) {
        case BroadcastDim::ROW: return 2;
        case BroadcastDim::COL: return 1;
        case BroadcastDim::SCALAR: return 3;
    }
    return 0;
}

void expect_bcast_mul_matches_golden(distributed::MeshDevice& md, BroadcastDim dim) {
    const std::string kernel = "tests/tt_metal/tt_metal/test_kernels/compute/bcast_mul_2_0.cpp";
    ::unit_tests::compute::GoldenConfig config{
        .num_tiles_r_dim = 1, .num_tiles_c_dim = 1, .face_r_dim = 16, .face_c_dim = 16, .num_faces = 4};
    auto in0_packed = create_random_vector_of_bfloat16(
        tt::tile_size(tt::DataFormat::Float16_b), /*rand_max_float=*/2, /*seed=*/42, /*offset=*/-1.0f);
    auto in1_packed = create_random_vector_of_bfloat16(
        tt::tile_size(tt::DataFormat::Float16_b), /*rand_max_float=*/2, /*seed=*/7, /*offset=*/-1.0f);

    auto in0_bf16 = unpack_vector<bfloat16, std::uint32_t>(in0_packed);
    auto in1_bf16 = unpack_vector<bfloat16, std::uint32_t>(in1_packed);
    // Zero the non-broadcast positions of B so device and golden read the same broadcast operand.
    mask_src_b_for_broadcast(in1_bf16, {32, 32}, dim, /*row_idx=*/0);
    auto golden_rm = gold_broadcast(in0_bf16, in1_bf16, {32, 32}, EltwiseOp::MUL, dim, /*row_idx=*/0);

    auto c0_input = ::unit_tests::compute::gold_standard_tilize(in0_packed, config);
    auto c1_input = ::unit_tests::compute::gold_standard_tilize(pack_vector<std::uint32_t, bfloat16>(in1_bf16), config);
    auto golden_tiled =
        ::unit_tests::compute::gold_standard_tilize(pack_vector<std::uint32_t, bfloat16>(golden_rm), config);

    auto result = unit_tests::llk::single_core::run_binary(
        md,
        c0_input,
        c1_input,
        /*num_tiles=*/1,
        kernel,
        /*compute_defines=*/{},
        /*cb_depth_tiles=*/1,
        /*out_tiles=*/0,
        /*extra_compile_args=*/{bcast_type_arg(dim)});

    EXPECT_EQ(golden_tiled.size(), result.size());
    bool close = is_close_packed_vectors<bfloat16, std::uint32_t>(
        result, golden_tiled, [](const bfloat16& a, const bfloat16& b) { return is_close(a, b, k_broadcast_rtol); });
    EXPECT_TRUE(close);
}
}  // namespace

TEST_F(LLKBlackholeSingleCardFixture, TensixBcastMulRowsIdFreeGolden) {
    expect_bcast_mul_matches_golden(this->device(), BroadcastDim::ROW);
}

TEST_F(LLKBlackholeSingleCardFixture, TensixBcastMulColsIdFreeGolden) {
    expect_bcast_mul_matches_golden(this->device(), BroadcastDim::COL);
}

TEST_F(LLKBlackholeSingleCardFixture, TensixBcastMulScalarIdFreeGolden) {
    expect_bcast_mul_matches_golden(this->device(), BroadcastDim::SCALAR);
}

}  // namespace tt::tt_metal
