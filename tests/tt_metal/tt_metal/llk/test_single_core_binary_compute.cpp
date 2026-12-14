// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt_stl/reflection.hpp>
#include <fmt/base.h>
#include <gtest/gtest.h>
#include <cstddef>
#include <cstdint>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <algorithm>
#include <bit>
#include <cmath>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt_stl/assert.hpp>
#include <tt-metalium/workload/specification/compute_modes.hpp>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include "llk_device_fixture.hpp"
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt_stl/span.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include "tt_metal/test_utils/comparison.hpp"
#include "tt_metal/test_utils/df/float32.hpp"
#include "tt_metal/test_utils/env_vars.hpp"
#include "tt_metal/test_utils/packing.hpp"
#include "tt_metal/test_utils/stimulus.hpp"
#include <tt-umd/types/arch.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include "single_core_compute_runners.hpp"

namespace tt::tt_metal {

using std::map;
using std::vector;
using namespace tt;
using namespace tt::test_utils;
using namespace tt::test_utils::df;

namespace unit_tests::compute::binary {
const map<std::string, std::string> binary_op_name_to_op_type = {
    {"add", "EltwiseBinaryType::ELWADD"},
    {"sub", "EltwiseBinaryType::ELWSUB"},
    {"mul", "EltwiseBinaryType::ELWMUL"},
    {"add_with_dest_reuse", "EltwiseBinaryType::ELWADD"},
    {"sub_with_dest_reuse", "EltwiseBinaryType::ELWSUB"},
    {"mul_with_dest_reuse", "EltwiseBinaryType::ELWMUL"},
};
const map<std::string, std::string> binary_op_name_to_op_kernel = {
    {"add", "add_tiles"},
    {"sub", "sub_tiles"},
    {"mul", "mul_tiles"},
};

enum class BinaryDestReuseType {
    SrcA,
    SrcB,
};

struct SingleCoreBinaryConfig {
    size_t num_tiles = 0;
    size_t block_size = 1;
    size_t tile_byte_size = 0;
    size_t input_dram_byte_address = 0;
    tt::DataFormat l1_input_data_format = tt::DataFormat::Invalid;
    tt::DataFormat l1_output_data_format = tt::DataFormat::Invalid;
    CoreCoord core;
    std::string binary_op;
    bool acc_to_dest = false;
    MathFidelity math_fidelity = MathFidelity::HiFi4;
    BinaryDestReuseType dest_reuse_type = BinaryDestReuseType::SrcA;
    bool col_broadcast = false;
    bool row_broadcast = false;
    bool precede_dest_reuse_with_col_broadcast = false;
    bool enable_32_bit_dest = false;
    tt::tt_metal::Tile tile = tt::tt_metal::Tile({32, 32});
};

void set_math_fid_masks(
    std::uint16_t& srca_fid_mask, std::uint16_t& srcb_fid_mask, MathFidelity math_fidelity = MathFidelity::HiFi4) {
    switch (math_fidelity) {
        case MathFidelity::HiFi4:
        case MathFidelity::HiFi3: {
            break;
        }
        case MathFidelity::HiFi2: {
            srcb_fid_mask = 0xFFFE;
            ;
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
}

struct BinaryStimulus {
    std::vector<std::uint32_t> packed_input0;
    std::vector<std::uint32_t> packed_input1;
    std::vector<std::uint32_t> packed_input2;
    std::vector<std::uint32_t> packed_golden;
    bool is_fp32 = false;
};

template <typename T>
static std::vector<T> apply_col_broadcast_to_tiled_input(const std::vector<T>& input, size_t block_size = 1) {
    constexpr size_t face_width = 16;
    constexpr size_t face_size = face_width * face_width;
    constexpr size_t faces_per_tile = 4;
    constexpr size_t tile_size = faces_per_tile * face_size;
    TT_FATAL(input.size() % tile_size == 0, "COL broadcast requires complete 32x32 tiles");

    std::vector<T> broadcast_input(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        const size_t tile_index = i / tile_size;
        const size_t tile_base = (tile_index / block_size) * block_size * tile_size;
        const size_t index_in_tile = i % tile_size;
        const size_t face = index_in_tile / face_size;
        const size_t row_in_face = (index_in_tile % face_size) / face_width;
        const size_t left_face = face & ~size_t{1};
        broadcast_input[i] = input[tile_base + left_face * face_size + row_in_face * face_width];
    }
    return broadcast_input;
}

template <typename T>
static std::vector<T> apply_row_broadcast_to_tiled_input(const std::vector<T>& input, const tt::tt_metal::Tile& tile) {
    const auto [face_height, face_width] = tile.get_face_shape();
    const size_t face_size = face_height * face_width;
    const size_t faces_per_row = tile.get_width() / face_width;
    const size_t tile_size = tile.get_tile_hw();
    TT_FATAL(
        input.size() % tile_size == 0 && faces_per_row > 0,
        "ROW broadcast requires complete tiles with at least one face");

    std::vector<T> broadcast_input(input.size());
    for (size_t i = 0; i < input.size(); ++i) {
        const size_t tile_base = (i / tile_size) * tile_size;
        const size_t index_in_tile = i % tile_size;
        const size_t face = index_in_tile / face_size;
        const size_t col_in_face = index_in_tile % face_width;
        const size_t top_face = face % faces_per_row;
        broadcast_input[i] = input[tile_base + top_face * face_size + col_in_face];
    }
    return broadcast_input;
}

static BinaryStimulus generate_binary_stimulus(const SingleCoreBinaryConfig& test_config, bool is_quasar) {
    const size_t byte_size = test_config.num_tiles * test_config.tile_byte_size;
    BinaryStimulus s;
    // Use fixed seeds so test results are deterministic and reproducible.
    // Using wall-clock seeds caused intermittent tolerance failures depending on
    // which random inputs were drawn (see https://github.com/tenstorrent/tt-metal/issues/46284).
    s.is_fp32 = test_config.l1_input_data_format == tt::DataFormat::Float32;
    if (s.is_fp32) {
        const size_t num_elements = byte_size / sizeof(float);
        s.packed_input0 = generate_packed_uniform_random_vector<std::uint32_t, float>(-1.0f, 1.0f, num_elements, 0);
        s.packed_input1 = generate_packed_uniform_random_vector<std::uint32_t, float>(-1.0f, 1.0f, num_elements, 1);
        s.packed_input2 = generate_packed_uniform_random_vector<std::uint32_t, float>(-1.0f, 1.0f, num_elements, 2);

        TT_FATAL(
            test_config.l1_output_data_format == tt::DataFormat::Float32, "Float32 stimulus requires Float32 output");
        std::vector<float> input0(s.packed_input0.size());
        std::vector<float> input1(s.packed_input1.size());
        std::vector<float> input2(s.packed_input2.size());
        std::transform(s.packed_input0.begin(), s.packed_input0.end(), input0.begin(), [](std::uint32_t value) {
            return std::bit_cast<float>(value);
        });
        std::transform(s.packed_input1.begin(), s.packed_input1.end(), input1.begin(), [](std::uint32_t value) {
            return std::bit_cast<float>(value);
        });
        std::transform(s.packed_input2.begin(), s.packed_input2.end(), input2.begin(), [](std::uint32_t value) {
            return std::bit_cast<float>(value);
        });

        std::vector<float> golden(input0.size());
        if (test_config.precede_dest_reuse_with_col_broadcast) {
            const auto broadcast_input1 = apply_col_broadcast_to_tiled_input(input1, test_config.num_tiles);
            for (size_t i = 0; i < golden.size(); ++i) {
                constexpr size_t tile_size = 32 * 32;
                golden[i] = input2[i % tile_size] * (input0[i] - broadcast_input1[i]);
            }
        } else {
            TT_FATAL(
                (test_config.col_broadcast || test_config.row_broadcast) &&
                    test_config.binary_op == "mul_with_dest_reuse" &&
                    test_config.dest_reuse_type == BinaryDestReuseType::SrcA,
                "Float32 stimulus without a predecessor is only supported for broadcast DEST_TO_SRCA multiply");
            const auto broadcast_input0 = test_config.col_broadcast
                                              ? apply_col_broadcast_to_tiled_input(input0)
                                              : apply_row_broadcast_to_tiled_input(input0, test_config.tile);
            for (size_t i = 0; i < golden.size(); ++i) {
                golden[i] = input2[i] * broadcast_input0[i];
            }
        }
        s.packed_golden = pack_vector<std::uint32_t, float>(golden);
        return s;
    }

    s.packed_input0 =
        generate_packed_uniform_random_vector<std::uint32_t, bfloat16>(-1.0f, 1.0f, byte_size / sizeof(bfloat16), 0);
    s.packed_input1 =
        generate_packed_uniform_random_vector<std::uint32_t, bfloat16>(-1.0f, 1.0f, byte_size / sizeof(bfloat16), 1);
    s.packed_input2 =
        generate_packed_uniform_random_vector<std::uint32_t, bfloat16>(-1.0f, 1.0f, byte_size / sizeof(bfloat16), 2);

    auto input0 = unpack_vector<bfloat16, std::uint32_t>(s.packed_input0);
    auto input1 = unpack_vector<bfloat16, std::uint32_t>(s.packed_input1);
    auto input2 = unpack_vector<bfloat16, std::uint32_t>(s.packed_input2);
    std::uint16_t srca_fid_mask = 0xFFFF;
    std::uint16_t srcb_fid_mask = 0xFFFF;
    if (!is_quasar) {
        set_math_fid_masks(srca_fid_mask, srcb_fid_mask, test_config.math_fidelity);
    }

    if (test_config.precede_dest_reuse_with_col_broadcast) {
        TT_FATAL(
            test_config.binary_op == "mul_with_dest_reuse" && test_config.dest_reuse_type == BinaryDestReuseType::SrcB,
            "COL-broadcast predecessor is only supported before multiply with DEST_TO_SRCB");
        const auto broadcast_input1 = apply_col_broadcast_to_tiled_input(input1, test_config.num_tiles);
        std::vector<bfloat16> golden(input0.size());
        for (size_t i = 0; i < golden.size(); ++i) {
            constexpr size_t tile_size = 32 * 32;
            const bfloat16 srca = std::bit_cast<bfloat16>(
                static_cast<std::uint16_t>(std::bit_cast<std::uint16_t>(input2[i % tile_size]) & srca_fid_mask));
            const bfloat16 srcb = std::bit_cast<bfloat16>(static_cast<std::uint16_t>(
                std::bit_cast<std::uint16_t>(
                    bfloat16(static_cast<float>(input0[i]) - static_cast<float>(broadcast_input1[i]))) &
                srcb_fid_mask));
            golden[i] = static_cast<float>(srca) * static_cast<float>(srcb);
        }
        s.packed_golden = pack_vector<std::uint32_t, bfloat16>(golden);
        return s;
    }

    auto golden_input0 = input0;
    if (test_config.col_broadcast) {
        golden_input0 = apply_col_broadcast_to_tiled_input(input0);
    } else if (test_config.row_broadcast) {
        golden_input0 = apply_row_broadcast_to_tiled_input(input0, test_config.tile);
    }
    std::vector<float> temp_golden(golden_input0.size());
    std::transform(
        golden_input0.begin(),
        golden_input0.end(),
        input1.begin(),
        temp_golden.begin(),
        [&](const bfloat16& lhs, const bfloat16& rhs) {
            if (test_config.binary_op == "add") {
                return (static_cast<float>(lhs) + static_cast<float>(rhs));
            }
            if (test_config.binary_op == "sub") {
                return (static_cast<float>(lhs) - static_cast<float>(rhs));
            }
            if (test_config.binary_op == "mul") {
                return (
                    static_cast<float>(std::bit_cast<bfloat16>(
                        static_cast<std::uint16_t>(std::bit_cast<std::uint16_t>(lhs) & srca_fid_mask))) *
                    static_cast<float>(std::bit_cast<bfloat16>(
                        static_cast<std::uint16_t>(std::bit_cast<std::uint16_t>(rhs) & srcb_fid_mask))));
            }
            if (test_config.binary_op.find("with_dest_reuse") != std::string::npos) {
                return static_cast<float>(lhs);
            }
            TT_THROW("Unsupported binary_op={}", test_config.binary_op);
        });

    std::vector<bfloat16> golden(golden_input0.size());
    std::transform(
        input2.begin(), input2.end(), temp_golden.begin(), golden.begin(), [&](const bfloat16& lhs, const float& rhs) {
            if (test_config.acc_to_dest || test_config.binary_op == "add_with_dest_reuse") {
                return (static_cast<float>(lhs) + rhs);
            }
            if (test_config.binary_op == "sub_with_dest_reuse") {
                return test_config.dest_reuse_type == BinaryDestReuseType::SrcA ? static_cast<float>(lhs) - rhs
                                                                                : rhs - static_cast<float>(lhs);
            }
            if (test_config.binary_op == "mul_with_dest_reuse") {
                const bfloat16 dest_value = lhs;
                const bfloat16 input_value = bfloat16(rhs);
                const bfloat16 srca =
                    test_config.dest_reuse_type == BinaryDestReuseType::SrcA ? dest_value : input_value;
                const bfloat16 srcb =
                    test_config.dest_reuse_type == BinaryDestReuseType::SrcA ? input_value : dest_value;
                return static_cast<float>(std::bit_cast<bfloat16>(
                           static_cast<std::uint16_t>(std::bit_cast<std::uint16_t>(srca) & srca_fid_mask))) *
                       static_cast<float>(std::bit_cast<bfloat16>(
                           static_cast<std::uint16_t>(std::bit_cast<std::uint16_t>(srcb) & srcb_fid_mask)));
            }
            return rhs;
        });
    s.packed_golden = pack_vector<std::uint32_t, bfloat16>(golden);
    return s;
}

// Four DRAM buffers: 3 inputs + 1 output.
struct BinaryBuffers {
    std::shared_ptr<distributed::MeshBuffer> input0;
    std::shared_ptr<distributed::MeshBuffer> input1;
    std::shared_ptr<distributed::MeshBuffer> input2;
    std::shared_ptr<distributed::MeshBuffer> output;
};

static BinaryBuffers create_and_populate_binary_buffers(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    distributed::MeshCommandQueue& cq,
    const distributed::MeshCoordinate& zero_coord,
    size_t byte_size,
    BinaryStimulus& stimulus) {
    distributed::DeviceLocalBufferConfig dram_config{
        .page_size = byte_size, .buffer_type = tt::tt_metal::BufferType::DRAM, .bottom_up = false};
    distributed::ReplicatedBufferConfig buffer_config{.size = byte_size};

    BinaryBuffers buffers;
    buffers.input0 = distributed::MeshBuffer::create(buffer_config, dram_config, mesh_device.get());
    buffers.input1 = distributed::MeshBuffer::create(buffer_config, dram_config, mesh_device.get());
    buffers.input2 = distributed::MeshBuffer::create(buffer_config, dram_config, mesh_device.get());
    buffers.output = distributed::MeshBuffer::create(buffer_config, dram_config, mesh_device.get());

    distributed::WriteShard(cq, buffers.input0, stimulus.packed_input0, zero_coord, false);
    distributed::WriteShard(cq, buffers.input1, stimulus.packed_input1, zero_coord, false);
    distributed::WriteShard(cq, buffers.input2, stimulus.packed_input2, zero_coord, false);

    return buffers;
}

static bool read_and_validate_binary_result(
    distributed::MeshCommandQueue& cq,
    const std::shared_ptr<distributed::MeshBuffer>& output_dram_buffer,
    const distributed::MeshCoordinate& zero_coord,
    const BinaryStimulus& stimulus,
    std::vector<std::uint32_t>* packed_result = nullptr) {
    std::vector<std::uint32_t> dest_buffer_data;
    distributed::ReadShard(cq, dest_buffer_data, output_dram_buffer, zero_coord, false);
    if (packed_result != nullptr) {
        *packed_result = dest_buffer_data;
    }

    if (stimulus.is_fp32) {
        return is_close_vectors<std::uint32_t>(
            dest_buffer_data, stimulus.packed_golden, [](std::uint32_t actual, std::uint32_t expected) {
                return is_close(std::bit_cast<float>(actual), std::bit_cast<float>(expected), 0.0155f);
            });
    }
    return is_close_packed_vectors<bfloat16, std::uint32_t>(
        dest_buffer_data, stimulus.packed_golden, [&](const bfloat16& a, const bfloat16& b) {
            return is_close(a, b, 0.0155f);
        });
}

static std::map<std::string, std::string> build_binary_defines(const SingleCoreBinaryConfig& test_config) {
    std::map<std::string, std::string> defines = {
        {"ELTWISE_OP_TYPE", binary_op_name_to_op_type.at(test_config.binary_op)}};
    if (test_config.binary_op.find("_with_dest_reuse") != std::string::npos) {
        defines["ELTWISE_DEST_REUSE_TYPE"] = test_config.dest_reuse_type == BinaryDestReuseType::SrcA
                                                 ? "EltwiseBinaryReuseDestType::DEST_TO_SRCA"
                                                 : "EltwiseBinaryReuseDestType::DEST_TO_SRCB";
        if (test_config.col_broadcast) {
            defines["ELTWISE_BROADCAST_TYPE"] = "BroadcastType::COL";
        } else if (test_config.row_broadcast) {
            defines["ELTWISE_BROADCAST_TYPE"] = "BroadcastType::ROW";
        }
        if (test_config.precede_dest_reuse_with_col_broadcast) {
            defines["PRECEDE_DEST_REUSE_WITH_COL_BROADCAST"] = "1";
        }
    } else {
        defines["ELTWISE_OP"] = binary_op_name_to_op_kernel.at(test_config.binary_op);
        if (test_config.acc_to_dest) {
            defines["LOAD_BUF2_DATA"] = "1";
            defines["ACC_TO_DEST"] = "1";
        }
        // The op function keeps the "_tiles" token (e.g. add_tiles), but the short init drops it
        // (add_tiles -> add_init), so derive the init name from the op kernel with "_tiles" stripped.
        const std::string& op_kernel = defines["ELTWISE_OP"];
        defines["ELTWISE_OP_INIT"] = op_kernel.substr(0, op_kernel.find("_tiles")) + "_init";
        if (test_config.binary_op == "mul") {
            defines["MUL_TILES_WITH_DST_ACCUM"] = "1";
        }
    }
    return defines;
}

/// @brief Does Dramx2 --> Reader --> DFB --> Binary Compute --> DFB --> Writer --> Dram
/// @param mesh_device - The mesh device on which to run the test
/// @param test_config - Configuration of the test -- see SingleCoreBinaryConfig
/// @return true if the test passed, false otherwise
bool single_core_binary(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const SingleCoreBinaryConfig& test_config,
    std::uint32_t num_runs = 1) {
    TT_FATAL(
        num_runs > 0 && test_config.block_size > 0 && test_config.num_tiles % test_config.block_size == 0,
        "num_runs and block_size must be positive, and num_tiles must be divisible by block_size");
    TT_FATAL(!(test_config.col_broadcast && test_config.row_broadcast), "Only one broadcast type may be selected");
    const bool is_quasar = MetalContext::instance().get_cluster().arch() == ARCH::QUASAR;
    const size_t byte_size = test_config.num_tiles * test_config.tile_byte_size;
    auto& cq = mesh_device->mesh_command_queue(0);
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    const NodeCoord node{
        static_cast<std::uint32_t>(test_config.core.x), static_cast<std::uint32_t>(test_config.core.y)};

    // Math-fidelity masks model WH/BH LLK behavior; Quasar HW does not apply them.
    auto stimulus = generate_binary_stimulus(test_config, is_quasar);
    auto buffers = create_and_populate_binary_buffers(mesh_device, cq, zero_coord, byte_size, stimulus);
    auto& input0_dram_buffer = buffers.input0;
    auto& input1_dram_buffer = buffers.input1;
    auto& input2_dram_buffer = buffers.input2;
    auto& output_dram_buffer = buffers.output;

    auto defines_map = build_binary_defines(test_config);
    KernelSpec::CompilerOptions::Defines defines;
    for (auto& kv : defines_map) {
        defines.emplace(kv.first, kv.second);
    }

    const DFBSpecName INP0_DFB{"inp0_dfb"};
    const DFBSpecName INP1_DFB{"inp1_dfb"};
    const DFBSpecName INP2_DFB{"inp2_dfb"};
    const DFBSpecName OUT_DFB{"out_dfb"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};

    auto make_input_dfb = [&](const DFBSpecName& name, std::uint32_t num_entries) {
        return DataflowBufferSpec{
            .unique_id = name,
            .entry_size = static_cast<std::uint32_t>(test_config.tile_byte_size),
            .num_entries = num_entries,
            .data_format_metadata = test_config.l1_input_data_format,
            .tile_format_metadata = test_config.tile,
        };
    };

    const std::uint32_t num_tiles_u = static_cast<std::uint32_t>(test_config.num_tiles);
    const std::uint32_t retained_operand_tiles = test_config.precede_dest_reuse_with_col_broadcast ? 1 : num_tiles_u;
    DataflowBufferSpec inp0_dfb_spec = make_input_dfb(INP0_DFB, num_tiles_u);
    DataflowBufferSpec inp1_dfb_spec = make_input_dfb(INP1_DFB, retained_operand_tiles);
    DataflowBufferSpec inp2_dfb_spec = make_input_dfb(INP2_DFB, retained_operand_tiles);
    DataflowBufferSpec out_dfb_spec{
        .unique_id = OUT_DFB,
        .entry_size = static_cast<std::uint32_t>(test_config.tile_byte_size),
        .num_entries = static_cast<std::uint32_t>(test_config.num_tiles),
        .data_format_metadata = test_config.l1_output_data_format,
        .tile_format_metadata = test_config.tile,
    };

    DataMovementHardwareConfig reader_hw_config;
    if (mesh_device->arch() == tt::ARCH::QUASAR) {
        reader_hw_config = DataMovementHardwareConfig{
            .config_2xx =
                DataMovementHardwareConfig::DataMovement2XXConfig{
                    .disable_dfb_implicit_sync_for_all = true,
                },
        };
    } else {
        reader_hw_config = DataMovementHardwareConfig{
            .config_1xx =
                DataMovementHardwareConfig::DataMovement1XXConfig{
                    .processor = tt_metal::DataMovementProcessor::RISCV_1,
                    .noc = tt_metal::NOC::RISCV_1_default,
                },
        };
    }
    KernelSpec reader_spec{
        .unique_id = READER,
        .source =

            "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_binary_2_0.cpp",
        .num_threads = 1,
        .compiler_options = {.defines = defines},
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
             },
             {
                 .dfb_spec_name = INP2_DFB,
                 .accessor_name = "in2",
                 .endpoint_type = DFBEndpointType::PRODUCER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             }},
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"src0_addr", "src0_bank_id", "src1_addr", "src1_bank_id", "num_tiles", "src2_addr", "src2_bank_id"}},
        .hw_config = reader_hw_config,
    };

    DataMovementHardwareConfig writer_hw_config;
    if (mesh_device->arch() == tt::ARCH::QUASAR) {
        writer_hw_config = DataMovementHardwareConfig{
            .config_2xx =
                DataMovementHardwareConfig::DataMovement2XXConfig{
                    .disable_dfb_implicit_sync_for_all = true,
                },
        };
    } else {
        writer_hw_config = DataMovementHardwareConfig{
            .config_1xx =
                DataMovementHardwareConfig::DataMovement1XXConfig{
                    .processor = tt_metal::DataMovementProcessor::RISCV_0,
                    .noc = tt_metal::NOC::RISCV_0_default,
                },
        };
    }
    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source =

            "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(OUT_DFB, "in")},
        .runtime_arg_schema = {.runtime_arg_names = {"dst_addr", "bank_id", "num_tiles"}},
        .hw_config = writer_hw_config,
    };

    ComputeHardwareConfig compute_hw_config;
    ComputeHardwareConfig::ComputeUnpackModes unpack_modes{};
    if (test_config.l1_input_data_format == tt::DataFormat::Float32) {
        unpack_modes = {
            {INP0_DFB, tt::tt_metal::UnpackMode::UnpackToSrc},
            {INP1_DFB, tt::tt_metal::UnpackMode::UnpackToSrc},
            {INP2_DFB, tt::tt_metal::UnpackMode::UnpackToSrc},
        };
    }
    compute_hw_config = ComputeHardwareConfig{
        .fpu_math_fidelity = test_config.math_fidelity,
        .enable_32_bit_dest = test_config.enable_32_bit_dest,
        .unpack_modes = unpack_modes,
    };
    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source =

            "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_binary_2_0.cpp",
        .num_threads = 1,
        .compiler_options = {.defines = defines},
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
                 .dfb_spec_name = INP2_DFB,
                 .accessor_name = "in2",
                 .endpoint_type = DFBEndpointType::CONSUMER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             },
             {
                 .dfb_spec_name = OUT_DFB,
                 .accessor_name = "out",
                 .endpoint_type = DFBEndpointType::PRODUCER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             }},
        .runtime_arg_schema = {.runtime_arg_names = {"per_core_block_cnt", "per_core_block_size", "acc_to_dst"}},
        .hw_config = compute_hw_config,
    };

    WorkUnitSpec wu{
        .name = "main",
        .kernels = {READER, WRITER, COMPUTE},
        .target_nodes = node,
    };

    ProgramSpec spec{
        .name = "single_core_binary",
        .kernels = {reader_spec, writer_spec, compute_spec},
        .dataflow_buffers = {inp0_dfb_spec, inp1_dfb_spec, inp2_dfb_spec, out_dfb_spec},
        .work_units = {wu},
    };

    auto device_range = distributed::MeshCoordinateRange(mesh_device->shape());
    distributed::MeshWorkload workload;
    workload.add_program(device_range, Program(*mesh_device, spec));
    Program& program = workload.get_programs().at(device_range);

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = READER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"src0_addr", input0_dram_buffer->address()},
                 {"src0_bank_id", 0u},
                 {"src1_addr", input1_dram_buffer->address()},
                 {"src1_bank_id", 0u},
                 {"num_tiles", num_tiles_u},
                 {"src2_addr", input2_dram_buffer->address()},
                 {"src2_bank_id", 0u}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node, {{"dst_addr", output_dram_buffer->address()}, {"bank_id", 0u}, {"num_tiles", num_tiles_u}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = COMPUTE,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"per_core_block_cnt", static_cast<std::uint32_t>(test_config.num_tiles / test_config.block_size)},
                 {"per_core_block_size", static_cast<std::uint32_t>(test_config.block_size)},
                 {"acc_to_dst", 0u}}),
        },
    };
    program.set_program_run_args(params);

    std::vector<std::uint32_t> first_result;
    for (std::uint32_t run = 0; run < num_runs; ++run) {
        distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/true);

        std::vector<std::uint32_t> packed_result;
        if (!read_and_validate_binary_result(cq, output_dram_buffer, zero_coord, stimulus, &packed_result)) {
            return false;
        }
        if (run == 0) {
            first_result = std::move(packed_result);
        } else if (packed_result != first_result) {
            return false;
        }
    }
    return true;
}

// ============================================================================
// Four-Neo binary destination reuse (Quasar only).
//
// One compute kernel runs as four threads, one per Neo of the Tensix, and every DFB is strided, so Neo n computes
// tiles n, n + 4, n + 8, ... of a Float16 / Float16_b stream. A Float16 multiply at HiFi2 or above has more than one
// fidelity phase, so the Quasar eltwise binary init stores per-Neo state ("issue phase 0") that its execute reads; with
// a plain kernel global, which the four Neos would share, one Neo's init would change another Neo's schedule. The odd
// Neo of the mixed variants runs another binary init and op in the same tile loop. The kernel is
// test_kernels/compute/eltwise_binary_reuse_four_neo.cpp.
// ============================================================================
enum class FourNeoOddMode {
    None,    // every Neo multiplies with destination reuse
    Add,     // the odd Neo runs an Elwadd (LoFi) on its tiles of in0 and in1: in0 + in1
    MulAcc,  // the odd Neo runs an Elwmul with acc_to_dest at the test fidelity: in0 * in1 + in2
};

struct FourNeoConfig {
    MathFidelity math_fidelity = MathFidelity::HiFi4;
    tt::DataFormat data_format = tt::DataFormat::Float16;
    BinaryDestReuseType dest_reuse_type = BinaryDestReuseType::SrcA;
    bool enable_32_bit_dest = false;
    FourNeoOddMode odd_mode = FourNeoOddMode::None;
    std::uint32_t odd_neo = 1;
    std::uint32_t tiles_per_neo = 8;
    std::uint32_t block_size = 4;  // tiles a Neo initialises for, then executes, per block; divides tiles_per_neo
};

constexpr std::uint32_t kNumNeos = 4;

// IEEE binary16 <-> float, round to nearest even (inputs stay far from the subnormal and overflow ranges).
static std::uint16_t float_to_half_bits(float value) {
    const std::uint32_t f = std::bit_cast<std::uint32_t>(value);
    const std::uint32_t sign = (f >> 16) & 0x8000u;
    const std::int32_t exp = static_cast<std::int32_t>((f >> 23) & 0xFFu) - 127 + 15;
    std::uint32_t mant = f & 0x7FFFFFu;
    if (exp <= 0) {
        // Subnormal halves and zero: the stimulus never goes there, flush to zero.
        return static_cast<std::uint16_t>(sign);
    }
    std::uint32_t half = (static_cast<std::uint32_t>(exp) << 10) | (mant >> 13);
    const std::uint32_t rest = mant & 0x1FFFu;
    if (rest > 0x1000u || (rest == 0x1000u && (half & 1u))) {
        half++;
    }
    return static_cast<std::uint16_t>(sign | half);
}

static float half_bits_to_float(std::uint16_t h) {
    const std::uint32_t sign = (h & 0x8000u) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1Fu;
    const std::uint32_t mant = h & 0x3FFu;
    if (exp == 0) {
        return std::bit_cast<float>(sign) +
               (mant == 0 ? 0.0f : (sign ? -1.0f : 1.0f) * std::ldexp(static_cast<float>(mant), -24));
    }
    return std::bit_cast<float>(sign | ((exp - 15 + 127) << 23) | (mant << 13));
}

static std::uint16_t float_to_format_bits(float value, tt::DataFormat format) {
    return format == tt::DataFormat::Float16 ? float_to_half_bits(value)
                                             : std::bit_cast<std::uint16_t>(bfloat16(value));
}

static float format_bits_to_float(std::uint16_t bits, tt::DataFormat format) {
    return format == tt::DataFormat::Float16 ? half_bits_to_float(bits)
                                             : static_cast<float>(std::bit_cast<bfloat16>(bits));
}

static std::vector<std::uint32_t> pack_u16_pairs(const std::vector<std::uint16_t>& v) {
    std::vector<std::uint32_t> packed(v.size() / 2);
    for (size_t i = 0; i < packed.size(); ++i) {
        packed[i] = static_cast<std::uint32_t>(v[2 * i]) | (static_cast<std::uint32_t>(v[2 * i + 1]) << 16);
    }
    return packed;
}

static std::vector<std::uint16_t> unpack_u16_pairs(const std::vector<std::uint32_t>& v) {
    std::vector<std::uint16_t> out(v.size() * 2);
    for (size_t i = 0; i < v.size(); ++i) {
        out[2 * i] = static_cast<std::uint16_t>(v[i] & 0xFFFFu);
        out[2 * i + 1] = static_cast<std::uint16_t>(v[i] >> 16);
    }
    return out;
}

/// @brief Does Dramx3 --> Reader --> DFBs --> four-thread Binary Compute --> DFB --> Writer --> Dram on one Tensix and
/// checks every Neo's tiles against a host golden.
/// @return true if every tile of every Neo matched
bool four_neo_binary_dest_reuse(const std::shared_ptr<distributed::MeshDevice>& mesh_device, const FourNeoConfig& cfg) {
    TT_FATAL(
        cfg.tiles_per_neo > 0 && cfg.tiles_per_neo % cfg.block_size == 0,
        "block_size must divide a positive tiles_per_neo");
    const std::uint32_t num_tiles = kNumNeos * cfg.tiles_per_neo;
    constexpr size_t tile_byte_size = 2 * 32 * 32;
    constexpr size_t tile_elements = 32 * 32;
    const size_t byte_size = num_tiles * tile_byte_size;
    const size_t num_elements = num_tiles * tile_elements;
    auto& cq = mesh_device->mesh_command_queue(0);
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    const NodeCoord node{0, 0};

    // Stimulus: uniform in [-1, 1], rounded to the format; the golden reads the rounded values.
    auto make_input = [&](std::uint32_t seed) {
        const auto values = generate_uniform_random_vector<float>(-1.0f, 1.0f, num_elements, seed);
        std::vector<std::uint16_t> bits(num_elements);
        std::transform(values.begin(), values.end(), bits.begin(), [&](float x) {
            return float_to_format_bits(x, cfg.data_format);
        });
        return bits;
    };
    const auto in0_bits = make_input(0);
    const auto in1_bits = make_input(1);
    const auto in2_bits = make_input(2);

    BinaryStimulus stimulus;
    stimulus.packed_input0 = pack_u16_pairs(in0_bits);
    stimulus.packed_input1 = pack_u16_pairs(in1_bits);
    stimulus.packed_input2 = pack_u16_pairs(in2_bits);
    auto buffers = create_and_populate_binary_buffers(mesh_device, cq, zero_coord, byte_size, stimulus);

    std::map<std::string, std::string> defines_map = {
        {"ELTWISE_DEST_REUSE_TYPE",
         cfg.dest_reuse_type == BinaryDestReuseType::SrcA ? "EltwiseBinaryReuseDestType::DEST_TO_SRCA"
                                                          : "EltwiseBinaryReuseDestType::DEST_TO_SRCB"}};
    if (cfg.odd_mode != FourNeoOddMode::None) {
        defines_map["ODD_NEO"] = std::to_string(cfg.odd_neo);
        defines_map[cfg.odd_mode == FourNeoOddMode::Add ? "ODD_MODE_ADD" : "ODD_MODE_MULACC"] = "1";
    }
    KernelSpec::CompilerOptions::Defines defines;
    for (auto& kv : defines_map) {
        defines.emplace(kv.first, kv.second);
    }

    const DFBSpecName INP0_DFB{"inp0_dfb"};
    const DFBSpecName INP1_DFB{"inp1_dfb"};
    const DFBSpecName INP2_DFB{"inp2_dfb"};
    const DFBSpecName OUT_DFB{"out_dfb"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};

    auto make_dfb = [&](const DFBSpecName& name) {
        return DataflowBufferSpec{
            .unique_id = name,
            .entry_size = static_cast<std::uint32_t>(tile_byte_size),
            .num_entries = num_tiles,
            .data_format_metadata = cfg.data_format,
            .tile_format_metadata = tt::tt_metal::Tile({32, 32}),
        };
    };

    auto dm_config = DataMovementHardwareConfig{
        .config_2xx =
            DataMovementHardwareConfig::DataMovement2XXConfig{
                .disable_dfb_implicit_sync_for_all = true,
            },
    };
    auto binding = [](const DFBSpecName& name, const char* accessor, DFBEndpointType type) {
        return KernelSpec::DFBBinding{
            .dfb_spec_name = name,
            .accessor_name = accessor,
            .endpoint_type = type,
            .access_pattern = DFBAccessPattern::STRIDED,
        };
    };

    KernelSpec reader_spec{
        .unique_id = READER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_binary_2_0.cpp",
        .num_threads = 1,
        .compiler_options = {.defines = defines},
        .dfb_bindings =
            {binding(INP0_DFB, "in0", DFBEndpointType::PRODUCER),
             binding(INP1_DFB, "in1", DFBEndpointType::PRODUCER),
             binding(INP2_DFB, "in2", DFBEndpointType::PRODUCER)},
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"src0_addr", "src0_bank_id", "src1_addr", "src1_bank_id", "num_tiles", "src2_addr", "src2_bank_id"}},
        .hw_config = dm_config,
    };
    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {binding(OUT_DFB, "in", DFBEndpointType::CONSUMER)},
        .runtime_arg_schema = {.runtime_arg_names = {"dst_addr", "bank_id", "num_tiles"}},
        .hw_config = dm_config,
    };
    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_binary_reuse_four_neo.cpp",
        .num_threads = kNumNeos,
        .compiler_options = {.defines = defines},
        .dfb_bindings =
            {binding(INP0_DFB, "in0", DFBEndpointType::CONSUMER),
             binding(INP1_DFB, "in1", DFBEndpointType::CONSUMER),
             binding(INP2_DFB, "in2", DFBEndpointType::CONSUMER),
             binding(OUT_DFB, "out", DFBEndpointType::PRODUCER)},
        .runtime_arg_schema = {.runtime_arg_names = {"per_core_block_cnt", "per_core_block_size"}},
        .hw_config =
            ComputeHardwareConfig{.fpu_math_fidelity = cfg.math_fidelity, .enable_32_bit_dest = cfg.enable_32_bit_dest},
    };

    ProgramSpec spec{
        .name = "four_neo_binary_dest_reuse",
        .kernels = {reader_spec, writer_spec, compute_spec},
        .dataflow_buffers = {make_dfb(INP0_DFB), make_dfb(INP1_DFB), make_dfb(INP2_DFB), make_dfb(OUT_DFB)},
        .work_units = {WorkUnitSpec{.name = "main", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = node}},
    };

    auto device_range = distributed::MeshCoordinateRange(mesh_device->shape());
    distributed::MeshWorkload workload;
    workload.add_program(device_range, Program(*mesh_device, spec));
    Program& program = workload.get_programs().at(device_range);

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = READER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"src0_addr", buffers.input0->address()},
                 {"src0_bank_id", 0u},
                 {"src1_addr", buffers.input1->address()},
                 {"src1_bank_id", 0u},
                 {"num_tiles", num_tiles},
                 {"src2_addr", buffers.input2->address()},
                 {"src2_bank_id", 0u}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node, {{"dst_addr", buffers.output->address()}, {"bank_id", 0u}, {"num_tiles", num_tiles}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = COMPUTE,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                node,
                {{"per_core_block_cnt", cfg.tiles_per_neo / cfg.block_size}, {"per_core_block_size", cfg.block_size}}),
        },
    };
    program.set_program_run_args(params);

    distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/true);

    std::vector<std::uint32_t> packed_result;
    distributed::ReadShard(cq, packed_result, buffers.output, zero_coord, false);
    const auto result_bits = unpack_u16_pairs(packed_result);
    TT_FATAL(result_bits.size() == num_elements, "unexpected output size {}", result_bits.size());

    // Tile t is computed by Neo t % 4. Dest reuse multiplies in0 by in2; the odd Neo's own ops are in the kernel
    // header.
    bool all_ok = true;
    for (std::uint32_t neo = 0; neo < kNumNeos; ++neo) {
        const bool odd = cfg.odd_mode != FourNeoOddMode::None && neo == cfg.odd_neo;
        std::uint32_t bad = 0;
        float worst_rel = 0.0f;
        for (std::uint32_t tile = neo; tile < num_tiles; tile += kNumNeos) {
            for (size_t e = tile * tile_elements; e < (tile + 1) * tile_elements; ++e) {
                const float a = format_bits_to_float(in0_bits[e], cfg.data_format);
                const float b = format_bits_to_float(in1_bits[e], cfg.data_format);
                const float c = format_bits_to_float(in2_bits[e], cfg.data_format);
                float expected = a * c;
                if (odd) {
                    expected = cfg.odd_mode == FourNeoOddMode::Add ? a + b : a * b + c;
                }
                const float actual = format_bits_to_float(result_bits[e], cfg.data_format);
                const float absdiff = std::fabs(actual - expected);
                // The fidelity phases approximate the product, so the error is relative to the product: with the
                // accumulating multiply a sum that cancels to near zero keeps that absolute error, which a bound on the
                // sum alone rejects.
                const float denom = std::max(
                    {std::fabs(actual),
                     std::fabs(expected),
                     odd && cfg.odd_mode == FourNeoOddMode::MulAcc ? std::fabs(a * b) : 0.0f});
                worst_rel = std::max(worst_rel, absdiff <= 0.001f ? 0.0f : absdiff / denom);
                if (!(absdiff <= 0.001f || absdiff <= 0.0155f * denom)) {
                    if (bad < 4) {
                        log_error(
                            tt::LogTest,
                            "Neo {} tile {} element {}: actual {} expected {} (in0 {} in1 {} in2 {})",
                            neo,
                            tile,
                            e - tile * tile_elements,
                            actual,
                            expected,
                            a,
                            b,
                            c);
                    }
                    bad++;
                }
            }
        }
        log_info(
            tt::LogTest,
            "Neo {} ({}): {} mismatching elements of {}, worst relative error {}",
            neo,
            odd ? (cfg.odd_mode == FourNeoOddMode::Add ? "Elwadd" : "Elwmul acc_to_dest") : "dest reuse",
            bad,
            cfg.tiles_per_neo * tile_elements,
            worst_rel);
        all_ok = all_ok && bad == 0;
    }
    return all_ok;
}

}  // namespace unit_tests::compute::binary

// Parametrized over fidelity so a single variant can be selected from the command
// line (e.g. --gtest_filter='*TensixBinaryComputeSingleCoreSingleTileAdd/LoFi'),
// which matters on simulator targets where one iteration costs about a minute.
// MathFidelity is a sparse enum, so the valid values are listed rather than counted.
class LLKMeshDeviceFixtureSlowDispatchOnlyFidelity : public LLKMeshDeviceFixtureSlowDispatchOnly,
                                                     public testing::WithParamInterface<MathFidelity> {
protected:
    void SetUp() override {
        // Every test here uses Float16_b operands: Quasar's first fidelity phase covers a Float16_b multiply in full,
        // and add and subtract take no extra phases, so the other fidelities add nothing.
        if (detail::detect_arch() == ARCH::QUASAR && GetParam() != MathFidelity::LoFi) {
            GTEST_SKIP() << "Quasar computes Float16_b add, sub and mul in full at LoFi";
        }
        LLKMeshDeviceFixtureSlowDispatchOnly::SetUp();
    }
};

TEST_P(LLKMeshDeviceFixtureSlowDispatchOnlyFidelity, TensixBinaryComputeSingleCoreSingleTileAdd) {
    unit_tests::compute::binary::SingleCoreBinaryConfig test_config = {
        .tile_byte_size = 2 * 32 * 32,
        .l1_input_data_format = tt::DataFormat::Float16_b,
        .l1_output_data_format = tt::DataFormat::Float16_b,
        .core = CoreCoord(0, 0),
        .binary_op = "add",
        .math_fidelity = GetParam()};
    test_config.num_tiles = 1;
    for (const auto& device : this->devices_) {
        ASSERT_TRUE(unit_tests::compute::binary::single_core_binary(device, test_config));
    }
}

TEST_P(LLKMeshDeviceFixtureSlowDispatchOnlyFidelity, TensixBinaryComputeSingleCoreSingleTileSub) {
    unit_tests::compute::binary::SingleCoreBinaryConfig test_config = {
        .tile_byte_size = 2 * 32 * 32,
        .l1_input_data_format = tt::DataFormat::Float16_b,
        .l1_output_data_format = tt::DataFormat::Float16_b,
        .core = CoreCoord(0, 0),
        .binary_op = "sub",
        .math_fidelity = GetParam()};
    test_config.num_tiles = 1;
    for (const auto& device : this->devices_) {
        ASSERT_TRUE(unit_tests::compute::binary::single_core_binary(device, test_config));
    }
}

TEST_P(LLKMeshDeviceFixtureSlowDispatchOnlyFidelity, TensixBinaryComputeSingleCoreSingleTileMul) {
    unit_tests::compute::binary::SingleCoreBinaryConfig test_config = {
        .tile_byte_size = 2 * 32 * 32,
        .l1_input_data_format = tt::DataFormat::Float16_b,
        .l1_output_data_format = tt::DataFormat::Float16_b,
        .core = CoreCoord(0, 0),
        .binary_op = "mul",
        .math_fidelity = GetParam()};
    test_config.num_tiles = 1;
    for (const auto& device : this->devices_) {
        ASSERT_TRUE(unit_tests::compute::binary::single_core_binary(device, test_config));
    }
}

TEST_P(LLKMeshDeviceFixtureSlowDispatchOnlyFidelity, TensixBinaryComputeSingleCoreSingleTileAddFullInit) {
    unit_tests::compute::binary::SingleCoreBinaryConfig test_config = {
        .tile_byte_size = 2 * 32 * 32,
        .l1_input_data_format = tt::DataFormat::Float16_b,
        .l1_output_data_format = tt::DataFormat::Float16_b,
        .core = CoreCoord(0, 0),
        .binary_op = "add",
        .math_fidelity = GetParam()};
    test_config.num_tiles = 1;
    for (const auto& device : this->devices_) {
        ASSERT_TRUE(unit_tests::compute::binary::single_core_binary(device, test_config));
    }
}

TEST_P(LLKMeshDeviceFixtureSlowDispatchOnlyFidelity, TensixBinaryComputeSingleCoreSingleTileSubFullInit) {
    unit_tests::compute::binary::SingleCoreBinaryConfig test_config = {
        .tile_byte_size = 2 * 32 * 32,
        .l1_input_data_format = tt::DataFormat::Float16_b,
        .l1_output_data_format = tt::DataFormat::Float16_b,
        .core = CoreCoord(0, 0),
        .binary_op = "sub",
        .math_fidelity = GetParam()};
    test_config.num_tiles = 1;
    for (const auto& device : this->devices_) {
        ASSERT_TRUE(unit_tests::compute::binary::single_core_binary(device, test_config));
    }
}

TEST_P(LLKMeshDeviceFixtureSlowDispatchOnlyFidelity, TensixBinaryComputeSingleCoreSingleTileMulFullInit) {
    unit_tests::compute::binary::SingleCoreBinaryConfig test_config = {
        .tile_byte_size = 2 * 32 * 32,
        .l1_input_data_format = tt::DataFormat::Float16_b,
        .l1_output_data_format = tt::DataFormat::Float16_b,
        .core = CoreCoord(0, 0),
        .binary_op = "mul",
        .math_fidelity = GetParam()};
    test_config.num_tiles = 1;
    for (const auto& device : this->devices_) {
        ASSERT_TRUE(unit_tests::compute::binary::single_core_binary(device, test_config));
    }
}

TEST_P(LLKMeshDeviceFixtureSlowDispatchOnlyFidelity, TensixBinaryComputeSingleCoreMultiTileAddWithDestReuse) {
    unit_tests::compute::binary::SingleCoreBinaryConfig test_config = {
        .tile_byte_size = 2 * 32 * 32,
        .l1_input_data_format = tt::DataFormat::Float16_b,
        .l1_output_data_format = tt::DataFormat::Float16_b,
        .core = CoreCoord(0, 0),
        .binary_op = "add_with_dest_reuse",
        .math_fidelity = GetParam()};
    test_config.num_tiles = 4;
    for (const auto& device : this->devices_) {
        ASSERT_TRUE(unit_tests::compute::binary::single_core_binary(device, test_config));
        // TODO: Remove early return once back-to-back tests are passing on Quasar
        if (this->arch_ == ARCH::QUASAR) {
            return;
        }
    }
}

TEST_P(LLKMeshDeviceFixtureSlowDispatchOnlyFidelity, TensixBinaryComputeSingleCoreMultiTileSubWithDestReuse) {
    unit_tests::compute::binary::SingleCoreBinaryConfig test_config = {
        .tile_byte_size = 2 * 32 * 32,
        .l1_input_data_format = tt::DataFormat::Float16_b,
        .l1_output_data_format = tt::DataFormat::Float16_b,
        .core = CoreCoord(0, 0),
        .binary_op = "sub_with_dest_reuse",
        .math_fidelity = GetParam()};
    test_config.num_tiles = 4;
    for (const auto& device : this->devices_) {
        ASSERT_TRUE(unit_tests::compute::binary::single_core_binary(device, test_config));
        // TODO: Remove early return once back-to-back tests are passing on Quasar
        if (this->arch_ == ARCH::QUASAR) {
            return;
        }
    }
}

TEST_P(LLKMeshDeviceFixtureSlowDispatchOnlyFidelity, TensixBinaryComputeSingleCoreMultiTileMulWithDestReuse) {
    unit_tests::compute::binary::SingleCoreBinaryConfig test_config = {
        .tile_byte_size = 2 * 32 * 32,
        .l1_input_data_format = tt::DataFormat::Float16_b,
        .l1_output_data_format = tt::DataFormat::Float16_b,
        .core = CoreCoord(0, 0),
        .binary_op = "mul_with_dest_reuse",
        .math_fidelity = GetParam()};
    test_config.num_tiles = 4;
    for (const auto& device : this->devices_) {
        ASSERT_TRUE(unit_tests::compute::binary::single_core_binary(device, test_config));
        // TODO: Remove early return once back-to-back tests are passing on Quasar
        if (this->arch_ == ARCH::QUASAR) {
            return;
        }
    }
}

// Four-Neo destination reuse (Quasar only): one compute kernel on all four Neos of the Tensix, each multiplying its own
// tiles. The mixed variants run another binary init and op on one Neo in the same tile loop. LoFi runs Float16_b, which
// a LoFi multiply covers in full; HiFi2 to HiFi4 run Float16, whose low mantissa bits the extra fidelity phases cover.
// FourNeoFp32DestFidelities runs Float16_b with a 32-bit Dest at HiFi3 and HiFi4: a Float16_b operand copied back from
// a 32-bit Dest reaches its source register as Tf32, which llk_math_eltwise_binary_init declares to the ALU.
struct FourNeoParam {
    MathFidelity math_fidelity;
    tt::DataFormat data_format;
    unit_tests::compute::binary::BinaryDestReuseType dest_reuse_type;
    bool enable_32_bit_dest = false;
};

class LLKMeshDeviceFixtureSlowDispatchOnlyFourNeo : public LLKMeshDeviceFixtureSlowDispatchOnly,
                                                    public testing::WithParamInterface<FourNeoParam> {
protected:
    void SetUp() override {
        if (detail::detect_arch() != ARCH::QUASAR) {
            GTEST_SKIP() << "The four-Neo tests need the four Neos of a Quasar Tensix";
        }
        LLKMeshDeviceFixtureSlowDispatchOnly::SetUp();
    }

    bool run(unit_tests::compute::binary::FourNeoOddMode odd_mode) {
        unit_tests::compute::binary::FourNeoConfig cfg;
        cfg.math_fidelity = GetParam().math_fidelity;
        cfg.data_format = GetParam().data_format;
        cfg.dest_reuse_type = GetParam().dest_reuse_type;
        cfg.enable_32_bit_dest = GetParam().enable_32_bit_dest;
        cfg.odd_mode = odd_mode;
        for (const auto& device : this->devices_) {
            if (!unit_tests::compute::binary::four_neo_binary_dest_reuse(device, cfg)) {
                return false;
            }
        }
        return true;
    }
};

TEST_P(LLKMeshDeviceFixtureSlowDispatchOnlyFourNeo, TensixBinaryComputeFourNeoMulWithDestReuse) {
    ASSERT_TRUE(run(unit_tests::compute::binary::FourNeoOddMode::None));
}

TEST_P(LLKMeshDeviceFixtureSlowDispatchOnlyFourNeo, TensixBinaryComputeFourNeoMixedElwaddMulWithDestReuse) {
    ASSERT_TRUE(run(unit_tests::compute::binary::FourNeoOddMode::Add));
}

TEST_P(LLKMeshDeviceFixtureSlowDispatchOnlyFourNeo, TensixBinaryComputeFourNeoMixedElwmulAccMulWithDestReuse) {
    ASSERT_TRUE(run(unit_tests::compute::binary::FourNeoOddMode::MulAcc));
}

INSTANTIATE_TEST_SUITE_P(
    FourNeoFidelities,
    LLKMeshDeviceFixtureSlowDispatchOnlyFourNeo,
    testing::Values(
        FourNeoParam{
            MathFidelity::LoFi, tt::DataFormat::Float16_b, unit_tests::compute::binary::BinaryDestReuseType::SrcA},
        FourNeoParam{
            MathFidelity::LoFi, tt::DataFormat::Float16_b, unit_tests::compute::binary::BinaryDestReuseType::SrcB},
        FourNeoParam{
            MathFidelity::HiFi2, tt::DataFormat::Float16, unit_tests::compute::binary::BinaryDestReuseType::SrcA},
        FourNeoParam{
            MathFidelity::HiFi2, tt::DataFormat::Float16, unit_tests::compute::binary::BinaryDestReuseType::SrcB},
        FourNeoParam{
            MathFidelity::HiFi3, tt::DataFormat::Float16, unit_tests::compute::binary::BinaryDestReuseType::SrcA},
        FourNeoParam{
            MathFidelity::HiFi3, tt::DataFormat::Float16, unit_tests::compute::binary::BinaryDestReuseType::SrcB},
        FourNeoParam{
            MathFidelity::HiFi4, tt::DataFormat::Float16, unit_tests::compute::binary::BinaryDestReuseType::SrcA},
        FourNeoParam{
            MathFidelity::HiFi4, tt::DataFormat::Float16, unit_tests::compute::binary::BinaryDestReuseType::SrcB}),
    [](const testing::TestParamInfo<FourNeoParam>& info) {
        // fmt renders the enum as "MathFidelity::LoFi"; gtest only accepts alphanumerics and underscore in a name.
        const std::string fidelity = fmt::format("{}", info.param.math_fidelity);
        return fidelity.substr(fidelity.rfind(':') + 1) +
               (info.param.dest_reuse_type == unit_tests::compute::binary::BinaryDestReuseType::SrcA ? "_SrcA"
                                                                                                     : "_SrcB");
    });

INSTANTIATE_TEST_SUITE_P(
    FourNeoFp32DestFidelities,
    LLKMeshDeviceFixtureSlowDispatchOnlyFourNeo,
    testing::Values(
        FourNeoParam{
            MathFidelity::HiFi3,
            tt::DataFormat::Float16_b,
            unit_tests::compute::binary::BinaryDestReuseType::SrcA,
            true},
        FourNeoParam{
            MathFidelity::HiFi3,
            tt::DataFormat::Float16_b,
            unit_tests::compute::binary::BinaryDestReuseType::SrcB,
            true},
        FourNeoParam{
            MathFidelity::HiFi4,
            tt::DataFormat::Float16_b,
            unit_tests::compute::binary::BinaryDestReuseType::SrcA,
            true},
        FourNeoParam{
            MathFidelity::HiFi4,
            tt::DataFormat::Float16_b,
            unit_tests::compute::binary::BinaryDestReuseType::SrcB,
            true}),
    [](const testing::TestParamInfo<FourNeoParam>& info) {
        const std::string fidelity = fmt::format("{}", info.param.math_fidelity);
        return fidelity.substr(fidelity.rfind(':') + 1) +
               (info.param.dest_reuse_type == unit_tests::compute::binary::BinaryDestReuseType::SrcA ? "_SrcA"
                                                                                                     : "_SrcB") +
               "_Dest32";
    });

TEST_F(LLKMeshDeviceFixtureSlowDispatchOnly, TensixBinaryComputeSingleCoreMultiTileDestReuseDirections) {
    if (this->arch_ == ARCH::QUASAR) {
        GTEST_SKIP() << "Back-to-back destination-reuse tests are not yet supported on Quasar";
    }

    for (const auto reuse_type :
         {unit_tests::compute::binary::BinaryDestReuseType::SrcA,
          unit_tests::compute::binary::BinaryDestReuseType::SrcB}) {
        unit_tests::compute::binary::SingleCoreBinaryConfig test_config = {
            .num_tiles = 8,
            .block_size = 8,
            .tile_byte_size = 2 * 32 * 32,
            .l1_input_data_format = tt::DataFormat::Float16_b,
            .l1_output_data_format = tt::DataFormat::Float16_b,
            .core = CoreCoord(0, 0),
            .binary_op = "sub_with_dest_reuse",
            .math_fidelity = MathFidelity::HiFi4,
            .dest_reuse_type = reuse_type,
        };

        log_info(
            tt::LogTest,
            "Testing destination reuse through {}",
            reuse_type == unit_tests::compute::binary::BinaryDestReuseType::SrcA ? "SrcA" : "SrcB");
        for (auto& device : this->devices_) {
            ASSERT_TRUE(unit_tests::compute::binary::single_core_binary(device, test_config, 2));
        }
    }
}

TEST_F(LLKMeshDeviceFixtureSlowDispatchOnly, TensixBinaryComputeSingleCoreMultiTileColBroadcastWithDestReuse) {
    if (this->arch_ != ARCH::BLACKHOLE) {
        GTEST_SKIP() << "FP32 COL-broadcast destination reuse is a Blackhole-specific regression";
    }

    unit_tests::compute::binary::SingleCoreBinaryConfig test_config = {
        .num_tiles = 4,
        .block_size = 4,
        .tile_byte_size = 4 * 32 * 32,
        .l1_input_data_format = tt::DataFormat::Float32,
        .l1_output_data_format = tt::DataFormat::Float32,
        .core = CoreCoord(0, 0),
        .binary_op = "mul_with_dest_reuse",
        .math_fidelity = MathFidelity::HiFi4,
        .dest_reuse_type = unit_tests::compute::binary::BinaryDestReuseType::SrcA,
        .col_broadcast = true,
        .enable_32_bit_dest = true,
    };

    for (auto& device : this->devices_) {
        ASSERT_TRUE(unit_tests::compute::binary::single_core_binary(device, test_config, 2));
    }
}

TEST_F(LLKMeshDeviceFixtureSlowDispatchOnly, TensixBinaryComputeTinyTileRowBroadcastWithDestReuse) {
    if (this->arch_ != ARCH::BLACKHOLE) {
        GTEST_SKIP() << "Tiny-tile ROW-broadcast destination reuse is a Blackhole-specific regression";
    }

    unit_tests::compute::binary::SingleCoreBinaryConfig test_config = {
        .num_tiles = 8,
        .block_size = 4,
        .tile_byte_size = 4 * 16 * 32,
        .l1_input_data_format = tt::DataFormat::Float32,
        .l1_output_data_format = tt::DataFormat::Float32,
        .core = CoreCoord(0, 0),
        .binary_op = "mul_with_dest_reuse",
        .math_fidelity = MathFidelity::HiFi4,
        .dest_reuse_type = unit_tests::compute::binary::BinaryDestReuseType::SrcA,
        .row_broadcast = true,
        .enable_32_bit_dest = true,
        .tile = tt::tt_metal::Tile({16, 32}),
    };

    for (auto& device : this->devices_) {
        ASSERT_TRUE(unit_tests::compute::binary::single_core_binary(device, test_config, 2));
    }
}

TEST_F(LLKMeshDeviceFixtureSlowDispatchOnly, TensixBinaryComputeColBroadcastThenDestReuseSrcB) {
    if (this->arch_ == ARCH::QUASAR) {
        GTEST_SKIP() << "Back-to-back destination-reuse tests are not yet supported on Quasar";
    }

    unit_tests::compute::binary::SingleCoreBinaryConfig test_config = {
        .num_tiles = 128,
        .block_size = 4,
        .tile_byte_size = 4 * 32 * 32,
        .l1_input_data_format = tt::DataFormat::Float32,
        .l1_output_data_format = tt::DataFormat::Float32,
        .core = CoreCoord(0, 0),
        .binary_op = "mul_with_dest_reuse",
        .math_fidelity = MathFidelity::HiFi4,
        .dest_reuse_type = unit_tests::compute::binary::BinaryDestReuseType::SrcB,
        .precede_dest_reuse_with_col_broadcast = true,
        .enable_32_bit_dest = true,
    };

    for (auto& device : this->devices_) {
        ASSERT_TRUE(unit_tests::compute::binary::single_core_binary(device, test_config, 10));
    }
}

TEST_P(LLKMeshDeviceFixtureSlowDispatchOnlyFidelity, TensixBinaryComputeSingleCoreMultiTileAdd) {
    unit_tests::compute::binary::SingleCoreBinaryConfig test_config = {
        .tile_byte_size = 2 * 32 * 32,
        .l1_input_data_format = tt::DataFormat::Float16_b,
        .l1_output_data_format = tt::DataFormat::Float16_b,
        .core = CoreCoord(0, 0),
        .binary_op = "add",
        .math_fidelity = GetParam()};
    test_config.num_tiles = 4;
    for (const auto& device : this->devices_) {
        ASSERT_TRUE(unit_tests::compute::binary::single_core_binary(device, test_config));
        // TODO: Remove early return once back-to-back tests are passing on Quasar
        if (this->arch_ == ARCH::QUASAR) {
            return;
        }
    }
}

TEST_P(LLKMeshDeviceFixtureSlowDispatchOnlyFidelity, TensixBinaryComputeSingleCoreMultiTileSub) {
    unit_tests::compute::binary::SingleCoreBinaryConfig test_config = {
        .tile_byte_size = 2 * 32 * 32,
        .l1_input_data_format = tt::DataFormat::Float16_b,
        .l1_output_data_format = tt::DataFormat::Float16_b,
        .core = CoreCoord(0, 0),
        .binary_op = "sub",
        .math_fidelity = GetParam()};
    test_config.num_tiles = 4;
    for (const auto& device : this->devices_) {
        ASSERT_TRUE(unit_tests::compute::binary::single_core_binary(device, test_config));
        // TODO: Remove early return once back-to-back tests are passing on Quasar
        if (this->arch_ == ARCH::QUASAR) {
            return;
        }
    }
}

TEST_P(LLKMeshDeviceFixtureSlowDispatchOnlyFidelity, TensixBinaryComputeSingleCoreMultiTileMul) {
    unit_tests::compute::binary::SingleCoreBinaryConfig test_config = {
        .tile_byte_size = 2 * 32 * 32,
        .l1_input_data_format = tt::DataFormat::Float16_b,
        .l1_output_data_format = tt::DataFormat::Float16_b,
        .core = CoreCoord(0, 0),
        .binary_op = "mul",
        .math_fidelity = GetParam()};
    test_config.num_tiles = 4;
    for (const auto& device : this->devices_) {
        ASSERT_TRUE(unit_tests::compute::binary::single_core_binary(device, test_config));
        // TODO: Remove early return once back-to-back tests are passing on Quasar
        if (this->arch_ == ARCH::QUASAR) {
            return;
        }
    }
}

TEST_P(LLKMeshDeviceFixtureSlowDispatchOnlyFidelity, TensixBinaryComputeSingleCoreMultiTileAddDestAcc) {
    unit_tests::compute::binary::SingleCoreBinaryConfig test_config = {
        .num_tiles = 4,
        .tile_byte_size = 2 * 32 * 32,
        .l1_input_data_format = tt::DataFormat::Float16_b,
        .l1_output_data_format = tt::DataFormat::Float16_b,
        .core = CoreCoord(0, 0),
        .binary_op = "add",
        .acc_to_dest = true,
        .math_fidelity = GetParam(),
    };
    for (const auto& device : this->devices_) {
        ASSERT_TRUE(unit_tests::compute::binary::single_core_binary(device, test_config));
        // TODO: Remove early return once back-to-back tests are passing on Quasar
        if (this->arch_ == ARCH::QUASAR) {
            return;
        }
    }
}

TEST_P(LLKMeshDeviceFixtureSlowDispatchOnlyFidelity, TensixBinaryComputeSingleCoreMultiTileSubDestAcc) {
    unit_tests::compute::binary::SingleCoreBinaryConfig test_config = {
        .num_tiles = 4,
        .tile_byte_size = 2 * 32 * 32,
        .l1_input_data_format = tt::DataFormat::Float16_b,
        .l1_output_data_format = tt::DataFormat::Float16_b,
        .core = CoreCoord(0, 0),
        .binary_op = "sub",
        .acc_to_dest = true,
        .math_fidelity = GetParam(),
    };
    for (const auto& device : this->devices_) {
        ASSERT_TRUE(unit_tests::compute::binary::single_core_binary(device, test_config));
        // TODO: Remove early return once back-to-back tests are passing on Quasar
        if (this->arch_ == ARCH::QUASAR) {
            return;
        }
    }
}

TEST_P(LLKMeshDeviceFixtureSlowDispatchOnlyFidelity, TensixBinaryComputeSingleCoreMultiTileMulDestAcc) {
    unit_tests::compute::binary::SingleCoreBinaryConfig test_config = {
        .num_tiles = 4,
        .tile_byte_size = 2 * 32 * 32,
        .l1_input_data_format = tt::DataFormat::Float16_b,
        .l1_output_data_format = tt::DataFormat::Float16_b,
        .core = CoreCoord(0, 0),
        .binary_op = "mul",
        .acc_to_dest = true,
        .math_fidelity = GetParam(),
    };
    for (const auto& device : this->devices_) {
        ASSERT_TRUE(unit_tests::compute::binary::single_core_binary(device, test_config));
        // TODO: Remove early return once back-to-back tests are passing on Quasar
        if (this->arch_ == ARCH::QUASAR) {
            return;
        }
    }
}

INSTANTIATE_TEST_SUITE_P(
    MathFidelities,
    LLKMeshDeviceFixtureSlowDispatchOnlyFidelity,
    testing::Values(MathFidelity::LoFi, MathFidelity::HiFi2, MathFidelity::HiFi3, MathFidelity::HiFi4),
    [](const testing::TestParamInfo<MathFidelity>& info) {
        // fmt renders the enum as "MathFidelity::LoFi"; gtest only accepts
        // alphanumerics and underscore in a parameter name.
        const std::string name = fmt::format("{}", info.param);
        return name.substr(name.rfind(':') + 1);
    });

// ============================================================================
// Id-free (2.0) eltwise binary ADD family, validated against a C++ host golden (elementwise A + B in
// bfloat16), not a legacy kernel. Covers plain add, blocked add (blocks of 4), and dest-reuse add (seed
// DST with A then fold B in). All Float16_b, tolerance is_close(rtol=0.0155). Runs on Blackhole (BH-only API).
// ============================================================================
namespace {
// Host golden: elementwise A + B for two packed Float16_b tile vectors.
std::vector<std::uint32_t> host_binary_add_golden(
    const std::vector<std::uint32_t>& src0, const std::vector<std::uint32_t>& src1) {
    auto a = tt::test_utils::unpack_vector<bfloat16, std::uint32_t>(src0);
    auto b = tt::test_utils::unpack_vector<bfloat16, std::uint32_t>(src1);
    TT_FATAL(a.size() == b.size(), "host_binary_add_golden: operand size mismatch");
    std::vector<bfloat16> out(a.size());
    for (size_t i = 0; i < a.size(); ++i) {
        out[i] = bfloat16(static_cast<float>(a[i]) + static_cast<float>(b[i]));
    }
    return tt::test_utils::pack_vector<std::uint32_t, bfloat16>(out);
}

void expect_binary_add_matches_golden(
    const std::vector<std::uint32_t>& result,
    const std::vector<std::uint32_t>& src0,
    const std::vector<std::uint32_t>& src1) {
    auto golden = host_binary_add_golden(src0, src1);
    EXPECT_EQ(golden.size(), result.size());
    bool close = tt::test_utils::is_close_packed_vectors<bfloat16, std::uint32_t>(
        result, golden, [](const bfloat16& a, const bfloat16& b) { return tt::test_utils::is_close(a, b, 0.0155f); });
    EXPECT_TRUE(close);
}
}  // namespace

TEST_F(LLKBlackholeSingleCardFixture, TensixBinaryAddIdFreeGolden) {
    constexpr std::uint32_t num_tiles = 64;
    auto src0 = create_random_vector_of_bfloat16(
        tt::tile_size(tt::DataFormat::Float16_b) * num_tiles, /*rand_max_float=*/20, /*seed=*/42, /*offset=*/-10.0f);
    auto src1 = create_random_vector_of_bfloat16(
        tt::tile_size(tt::DataFormat::Float16_b) * num_tiles, /*rand_max_float=*/20, /*seed=*/7, /*offset=*/-10.0f);
    auto result = unit_tests::llk::single_core::run_binary(
        *this->devices_.at(0),
        src0,
        src1,
        num_tiles,
        "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_binary_add_idfree.cpp");
    expect_binary_add_matches_golden(result, src0, src1);
}

TEST_F(LLKBlackholeSingleCardFixture, TensixBinaryAddBlockIdFreeGolden) {
    constexpr std::uint32_t num_tiles = 64;  // multiple of the 4-tile block
    auto src0 = create_random_vector_of_bfloat16(
        tt::tile_size(tt::DataFormat::Float16_b) * num_tiles, /*rand_max_float=*/20, /*seed=*/42, /*offset=*/-10.0f);
    auto src1 = create_random_vector_of_bfloat16(
        tt::tile_size(tt::DataFormat::Float16_b) * num_tiles, /*rand_max_float=*/20, /*seed=*/7, /*offset=*/-10.0f);
    auto result = unit_tests::llk::single_core::run_binary(
        *this->devices_.at(0),
        src0,
        src1,
        num_tiles,
        "tests/tt_metal/tt_metal/test_kernels/compute/binary_add_block_2_0.cpp",
        /*compute_defines=*/{},
        /*cb_depth_tiles=*/num_tiles);
    expect_binary_add_matches_golden(result, src0, src1);
}

TEST_F(LLKBlackholeSingleCardFixture, TensixBinaryReuseDestIdFreeGolden) {
    constexpr std::uint32_t num_tiles = 64;
    auto src0 = create_random_vector_of_bfloat16(
        tt::tile_size(tt::DataFormat::Float16_b) * num_tiles, /*rand_max_float=*/20, /*seed=*/42, /*offset=*/-10.0f);
    auto src1 = create_random_vector_of_bfloat16(
        tt::tile_size(tt::DataFormat::Float16_b) * num_tiles, /*rand_max_float=*/20, /*seed=*/7, /*offset=*/-10.0f);
    auto result = unit_tests::llk::single_core::run_binary(
        *this->devices_.at(0),
        src0,
        src1,
        num_tiles,
        "tests/tt_metal/tt_metal/test_kernels/compute/binary_reuse_dest_2_0.cpp");
    expect_binary_add_matches_golden(result, src0, src1);
}

}  // namespace tt::tt_metal
