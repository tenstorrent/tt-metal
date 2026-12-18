// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt_stl/reflection.hpp>
#include <algorithm>
#include <chrono>
#include <fmt/base.h>
#include <gtest/gtest.h>
#include <cstdint>
#include <cstring>
#include <tt-metalium/data_formats/bfloat8.hpp>
#include <cmath>
#include <functional>
#include <iterator>
#include <map>
#include <memory>
#include <string>
#include <type_traits>
#include <variant>
#include <vector>
#include <string_view>

#include <tt_stl/assert.hpp>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include "llk_device_fixture.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt_stl/span.hpp>
#include "test_golden_impls.hpp"
#include <tt-metalium/data_formats/data_format.hpp>
#include <impl/context/metal_context.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include "impl/program/program_impl.hpp"
#include "tt_metal/test_utils/comparison.hpp"
#include "tt_metal/test_utils/print_helpers.hpp"
#include "tt_metal/test_utils/df/float32.hpp"
#include "tt_metal/test_utils/packing.hpp"
#include "tt_metal/test_utils/stimulus.hpp"
#include "tt_metal/test_utils/int8.hpp"
#include "tt_metal/test_utils/uint8.hpp"
#include <tt-umd/types/arch.hpp>
#include "single_core_compute_runners.hpp"
#include "tt_metal/test_utils/bfloat_utils.hpp"
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"

namespace tt::tt_metal {

using std::map;
using namespace tt;
using namespace tt::test_utils;
using namespace tt::test_utils::df;

namespace unit_tests::compute::unary_broadcast {

enum BroadcastDim : std::uint8_t { ROW, COL, SCALAR, NONE, NUM_DIMS };

const map<BroadcastDim, std::string> broadcast_dim_to_type = {
    {BroadcastDim::ROW, "BroadcastType::ROW"},
    {BroadcastDim::COL, "BroadcastType::COL"},
    {BroadcastDim::SCALAR, "BroadcastType::SCALAR"},
    {BroadcastDim::NONE, "BroadcastType::NONE"}};

struct UnaryBroadcastConfig {
    BroadcastDim broadcast_dim;
    tt::DataFormat in_t;
    tt::DataFormat out_t;
    bool fp32_dest_acc_en = false;
    bool unpack_to_dest = false;
    std::uint32_t tiles_per_section = 1;
    bool dst_full_sync_en = false;
};

// Assume 1Xn tiles.
template <class T>
std::vector<T> get_broadcasted_vec(std::vector<T>& src, const std::vector<std::uint32_t>& shape, BroadcastDim dim) {
    int num_tiles = shape.at(0);
    int num_rows = shape.at(1);
    int num_cols = shape.at(2);
    int tile_elem_count = num_rows * num_cols;

    std::vector<T> vBroadcast(num_tiles * num_cols * num_rows);

    if (dim == BroadcastDim::NONE) {
        vBroadcast = src;
    } else {
        for (int t = 0; t < num_tiles; t++) {
            int tile_offset = tile_elem_count * t;
            for (int i = 0; i < num_rows; i++) {
                for (int j = 0; j < num_cols; j++) {
                    T broadcast_value{};
                    switch (dim) {
                        case BroadcastDim::ROW: {
                            broadcast_value = src[tile_offset + j];
                            break;
                        }
                        case BroadcastDim::COL: {
                            broadcast_value = src[tile_offset + (i * num_cols)];
                            break;
                        }
                        case BroadcastDim::SCALAR: {
                            broadcast_value = src[tile_offset];
                            break;
                        }
                        default: {
                            TT_THROW("Unsupported BroadcastDim={}", dim);
                            break;
                        }
                    }

                    vBroadcast[tile_offset + (i * num_cols + j)] = broadcast_value;
                }
            }
        }
    }

    return vBroadcast;
}

// T_in : type of src vector
// T_out : type of data the packer will pack out
// Assume nx1 tiles, row major data layout.
template <class T_in>
std::vector<std::uint32_t> get_tilized_packed_golden_broadcast(
    std::vector<T_in>& src, const std::vector<std::uint32_t>& shape, BroadcastDim dim, tt::DataFormat T_out) {
    static_assert(
        std::is_same_v<bfloat16, T_in> || std::is_same_v<float, T_in>, "Only float & Float_16b type as input allowed");
    std::vector<std::uint32_t> tilized_packed_res;
    ::unit_tests::compute::GoldenConfig config = {.num_tiles_r_dim = shape.at(0), .num_tiles_c_dim = 1};
    std::vector<T_in> vBroadcast = get_broadcasted_vec(src, shape, dim);
    if constexpr (std::is_same_v<bfloat16, T_in>) {
        if (T_out == tt::DataFormat::Float16_b) {
            auto packed_vec = pack_vector<std::uint32_t, bfloat16>(vBroadcast);
            tilized_packed_res = ::unit_tests::compute::gold_standard_tilize(packed_vec, config);
        } else if (T_out == tt::DataFormat::Bfp8_b) {
            std::vector<float> tempfp32v;
            tempfp32v.resize(vBroadcast.size());
            for (int i = 0; i < vBroadcast.size(); i++) {
                tempfp32v[i] = static_cast<float>(vBroadcast[i]);
            }
            tilized_packed_res = pack_as_bfp8_tiles(ttsl::make_const_span(tempfp32v), true, false);
        } else {
            TT_THROW("Testing infrastructure not setup for output data type {}", T_out);
        }
    } else if constexpr (std::is_same_v<float, T_in>) {
        if (T_out == tt::DataFormat::Float16_b) {
            std::vector<bfloat16> tempfp16bv;
            tempfp16bv.resize(vBroadcast.size());
            for (int i = 0; i < vBroadcast.size(); i++) {
                tempfp16bv[i] = vBroadcast[i];
            }
            auto packed_vec = pack_vector<std::uint32_t, bfloat16>(tempfp16bv);
            tilized_packed_res = ::unit_tests::compute::gold_standard_tilize(packed_vec, config);
        } else if (T_out == tt::DataFormat::Bfp8_b) {
            tilized_packed_res = pack_as_bfp8_tiles(ttsl::make_const_span(vBroadcast), true, false);
        } else {
            TT_THROW("Testing infrastructure not setup for output data type {}", T_out);
        }
    }
    return tilized_packed_res;
}

namespace {

void log_unpacked_vectors_for_mismatch(
    std::string_view result_label, const std::vector<float>& gold_f, const std::vector<float>& res_f) {
    log_info(tt::LogTest, "{} — golden ({} elements; 32 per row):", result_label, gold_f.size());
    print_vector_fixed_numel_per_row(gold_f, 32);
    log_info(tt::LogTest, "device:");
    print_vector_fixed_numel_per_row(res_f, 32);
}

void log_unpacked_vectors_for_mismatch(
    std::string_view result_label, const std::vector<bfloat16>& gold_bf16, const std::vector<bfloat16>& res_bf16) {
    TT_ASSERT(gold_bf16.size() == res_bf16.size());
    std::vector<float> gold_f;
    std::vector<float> res_f;
    gold_f.reserve(gold_bf16.size());
    res_f.reserve(res_bf16.size());
    std::transform(gold_bf16.begin(), gold_bf16.end(), std::back_inserter(gold_f), [](bfloat16 bf) {
        return static_cast<float>(bf);
    });
    std::transform(res_bf16.begin(), res_bf16.end(), std::back_inserter(res_f), [](bfloat16 bf) {
        return static_cast<float>(bf);
    });
    log_unpacked_vectors_for_mismatch(result_label, gold_f, res_f);
}

}  // namespace

bool check_is_close(
    std::vector<std::uint32_t>& packed_golden,
    std::vector<std::uint32_t>& device_res,
    tt::DataFormat T_out,
    std::string_view result_label) {
    if (T_out == tt::DataFormat::Float32 || T_out == tt::DataFormat::Int32 || T_out == tt::DataFormat::Int8 ||
        T_out == tt::DataFormat::UInt8) {
        // 32-bit and 8-bit integer formats: the broadcast is a datum copy, so the packed words must match bit-exactly.
        const size_t words_per_tile = tt::tile_size(T_out) / sizeof(std::uint32_t);
        if (packed_golden.size() != device_res.size()) {
            TT_THROW("{} mismatch: size golden={} device={}", result_label, packed_golden.size(), device_res.size());
        }
        const auto it = std::mismatch(packed_golden.begin(), packed_golden.end(), device_res.begin());
        if (it.first != packed_golden.end()) {
            const size_t i = static_cast<size_t>(it.first - packed_golden.begin());
            size_t num_mismatches = 0;
            for (size_t k = i; k < packed_golden.size(); ++k) {
                num_mismatches += (packed_golden[k] != device_res[k]) ? 1 : 0;
            }
            TT_THROW(
                "{} mismatch: first at index {} (tile {}, word {}) golden=0x{:08x} device=0x{:08x}, {} words differ",
                result_label,
                i,
                i / words_per_tile,
                i % words_per_tile,
                *it.first,
                *it.second,
                num_mismatches);
        }
        return true;
    }
    if (T_out == tt::DataFormat::Float16_b) {
        if (packed_golden.size() != device_res.size()) {
            TT_THROW("{} mismatch: size golden={} device={}", result_label, packed_golden.size(), device_res.size());
        }
        auto gold_bf16 = unpack_vector<bfloat16, std::uint32_t>(packed_golden);
        auto res_bf16 = unpack_vector<bfloat16, std::uint32_t>(device_res);
        auto it = std::mismatch(gold_bf16.begin(), gold_bf16.end(), res_bf16.begin(), [](bfloat16 a, bfloat16 b) {
            return is_close(a, b, 0.0f);
        });
        if (it.first != gold_bf16.end()) {
            const size_t i = static_cast<size_t>(it.first - gold_bf16.begin());
            log_unpacked_vectors_for_mismatch(result_label, gold_bf16, res_bf16);
            TT_THROW(
                "{} mismatch at index {} golden={} device={}",
                result_label,
                i,
                static_cast<float>(*it.first),
                static_cast<float>(*it.second));
        }
        return true;
    }
    if (T_out == tt::DataFormat::Bfp8_b) {
        // Host side may do nearest to even but device side may do nearest rounding, with rounding up
        // in case of tie. Also need to note packer source format, which may lead to additional rounding.
        constexpr float atol = 0.03125f;
        auto gold_refloat = unpack_bfp8_tiles_into_float_vec(packed_golden, true, false);
        auto res_refloat = unpack_bfp8_tiles_into_float_vec(device_res, true, false);
        if (gold_refloat.size() != res_refloat.size()) {
            TT_THROW("{} mismatch: size golden={} device={}", result_label, gold_refloat.size(), res_refloat.size());
        }
        auto it = std::mismatch(gold_refloat.begin(), gold_refloat.end(), res_refloat.begin(), [](float a, float b) {
            return std::fabs(a - b) <= atol;
        });
        if (it.first != gold_refloat.end()) {
            const size_t i = static_cast<size_t>(it.first - gold_refloat.begin());
            log_unpacked_vectors_for_mismatch(result_label, gold_refloat, res_refloat);
            TT_THROW("{} mismatch at index {} A={} B={} atol={}", result_label, i, *it.first, *it.second, atol);
        }
        return true;
    }
    TT_THROW("Testing infrastructure not setup for output data type {}", T_out);
}

auto CreateDramBuffer(distributed::MeshDevice& mesh_device, tt::DataFormat dformat, std::uint32_t num_tiles) {
    std::uint32_t single_tile_size = tile_size(dformat);
    std::uint32_t dram_buffer_size = single_tile_size * num_tiles;
    distributed::DeviceLocalBufferConfig dram_config{
        .page_size = single_tile_size, .buffer_type = tt_metal::BufferType::DRAM, .bottom_up = false};
    distributed::ReplicatedBufferConfig buffer_config{.size = dram_buffer_size};

    return distributed::MeshBuffer::create(buffer_config, dram_config, &mesh_device);
}

CBHandle CreateCircularBufferHelper(
    distributed::MeshWorkload& workload,
    CoreCoord& core,
    std::uint32_t num_pages,
    tt::DataFormat dformat,
    std::uint32_t id) {
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    std::uint32_t page_size = tile_size(dformat);
    tt_metal::CircularBufferConfig l1_cb_config =
        tt_metal::CircularBufferConfig(num_pages * page_size, {{id, dformat}}).set_page_size(id, page_size);
    return tt_metal::CreateCircularBuffer(workload.get_programs().at(device_range), core, l1_cb_config);
}

static inline tt::tt_metal::TensorSpec make_flat_dram_tensor_spec(
    std::uint32_t entry_size, std::uint32_t total_entries) {
    const std::uint32_t entry_size_words = entry_size / sizeof(std::uint32_t);
    auto page_config = tt::tt_metal::PageConfig(tt::tt_metal::Layout::ROW_MAJOR);
    auto memory_config =
        tt::tt_metal::MemoryConfig{tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::DRAM};
    auto tensor_layout = tt::tt_metal::TensorLayout(tt::tt_metal::DataType::UINT32, page_config, memory_config);
    return tt::tt_metal::TensorSpec(tt::tt_metal::Shape{total_entries, entry_size_words}, tensor_layout);
}

void get_packed_tilized_input_output_pair(
    tt::DataFormat in_t,
    tt::DataFormat out_t,
    std::uint32_t num_tiles,
    BroadcastDim bcast_dim,
    std::vector<std::uint32_t>& packed_tilized_input,
    std::vector<std::uint32_t>& packed_tilized_output);

void run_single_core_unary_broadcast_quasar(
    distributed::MeshDevice& mesh_device, const UnaryBroadcastConfig& test_config) {
    const NodeCoord node{0, 0};

    constexpr std::uint32_t num_tiles = 32;
    // SyncHalf dest holds 8 tiles (16-bit) or 4 tiles (32-bit dest_acc).
    const std::uint32_t block_size = test_config.fp32_dest_acc_en ? 4u : 8u;
    const std::uint32_t num_blocks = num_tiles / block_size;
    const tt::DataFormat in_t = test_config.in_t;
    const tt::DataFormat out_t = test_config.out_t;
    const std::uint32_t in_tile_size = tile_size(in_t);
    const std::uint32_t out_tile_size = tile_size(out_t);
    const std::uint32_t dfb_num_entries = block_size * 2;

    auto in_tensor = MeshTensor::allocate_on_device(mesh_device, make_flat_dram_tensor_spec(in_tile_size, num_tiles));
    auto out_tensor = MeshTensor::allocate_on_device(mesh_device, make_flat_dram_tensor_spec(out_tile_size, num_tiles));

    const DFBSpecName SRC_DFB{"src_dfb"};
    const DFBSpecName DST_DFB{"dst_dfb"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    const TensorParamName IN_TENSOR{"in_tensor"};
    const TensorParamName OUT_TENSOR{"out_tensor"};

    DataflowBufferSpec src_dfb_spec{
        .unique_id = SRC_DFB,
        .entry_size = in_tile_size,
        .num_entries = dfb_num_entries,
        .data_format_metadata = in_t,
    };
    DataflowBufferSpec dst_dfb_spec{
        .unique_id = DST_DFB,
        .entry_size = out_tile_size,
        .num_entries = dfb_num_entries,
        .data_format_metadata = out_t,
    };

    DataMovementHardwareConfig reader_hw_config;
    if (mesh_device.arch() == tt::ARCH::QUASAR) {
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
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_unary_8bank_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ProducerOf(SRC_DFB, "out_data")},
        .tensor_bindings = {{.tensor_parameter_name = IN_TENSOR, .accessor_name = "src_tensor"}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_tiles"}},
        .hw_config = reader_hw_config,
    };

    DataMovementHardwareConfig writer_hw_config;
    if (mesh_device.arch() == tt::ARCH::QUASAR) {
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
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary_8bank_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(DST_DFB, "in")},
        .tensor_bindings = {{.tensor_parameter_name = OUT_TENSOR, .accessor_name = "dst_tensor"}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_tiles"}},
        .hw_config = writer_hw_config,
    };

    KernelSpec::CompilerOptions::Defines compute_defines;
    compute_defines.emplace("BCAST_DIM", broadcast_dim_to_type.at(test_config.broadcast_dim));

    ComputeHardwareConfig::ComputeUnpackModes unpack_modes{};
    if (test_config.unpack_to_dest) {
        unpack_modes = {{SRC_DFB, tt::tt_metal::UnpackMode::UnpackToDest}};
    }

    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = "tests/tt_metal/tt_metal/test_kernels/compute/unary_bcast.cpp",
        .num_threads = 1,
        .compiler_options = {.defines = compute_defines},
        .dfb_bindings =
            {{
                 .dfb_spec_name = SRC_DFB,
                 .accessor_name = "src",
                 .endpoint_type = DFBEndpointType::CONSUMER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             },
             {
                 .dfb_spec_name = DST_DFB,
                 .accessor_name = "dst",
                 .endpoint_type = DFBEndpointType::PRODUCER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             }},
        .compile_time_args =
            {{"per_core_block_cnt", num_blocks},
             {"per_core_block_dim", block_size},
             {"tiles_per_section", test_config.tiles_per_section}},
        .hw_config =
            ComputeHardwareConfig{
                .enable_32_bit_dest = test_config.fp32_dest_acc_en,
                .double_buffer_dest = !test_config.dst_full_sync_en,
                .unpack_modes = unpack_modes,
            },
    };

    WorkUnitSpec wu{
        .name = "main",
        .kernels = {READER, WRITER, COMPUTE},
        .target_nodes = node,
    };

    ProgramSpec spec{
        .name = "unary_broadcast_quasar",
        .kernels = {reader_spec, writer_spec, compute_spec},
        .dataflow_buffers = {src_dfb_spec, dst_dfb_spec},
        .tensor_parameters =
            {{.unique_id = IN_TENSOR, .spec = in_tensor.tensor_spec()},
             {.unique_id = OUT_TENSOR, .spec = out_tensor.tensor_spec()}},
        .work_units = {wu},
    };

    Program program(mesh_device, spec);

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = READER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"num_tiles", num_tiles}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"num_tiles", num_tiles}}),
        },
    };
    params.tensor_args = {
        {IN_TENSOR, ProgramRunArgs::TensorArgument{in_tensor}},
        {OUT_TENSOR, ProgramRunArgs::TensorArgument{out_tensor}}};
    program.set_program_run_args(params);

    std::vector<std::uint32_t> packed_tilized_input;
    std::vector<std::uint32_t> golden_packed_tilized_output;
    get_packed_tilized_input_output_pair(
        in_t, out_t, num_tiles, test_config.broadcast_dim, packed_tilized_input, golden_packed_tilized_output);
    slow_dispatch::WriteToBuffer(in_tensor.mesh_buffer(), packed_tilized_input);

    LaunchProgram(mesh_device, std::move(program));

    std::vector<std::uint32_t> dest_buffer_data;
    slow_dispatch::ReadFromBuffer(out_tensor.mesh_buffer(), dest_buffer_data);

    ASSERT_TRUE(check_is_close(golden_packed_tilized_output, dest_buffer_data, out_t, "unary_broadcast_dram_out"));
}

void get_packed_tilized_input_output_pair(
    tt::DataFormat in_t,
    tt::DataFormat out_t,
    std::uint32_t num_tiles,
    BroadcastDim bcast_dim,
    std::vector<std::uint32_t>& packed_tilized_input,
    std::vector<std::uint32_t>& packed_tilized_output) {
    constexpr std::uint32_t tile_width = 32;
    constexpr std::uint32_t tile_height = 32;
    constexpr std::uint32_t num_single_tile_elem = tile_width * tile_height;
    if (in_t == tt::DataFormat::Float16_b) {
        std::vector<bfloat16> input = generate_uniform_random_vector<bfloat16>(
            1.0f, 2.0f, num_tiles * num_single_tile_elem, std::chrono::system_clock::now().time_since_epoch().count());

        ::unit_tests::compute::GoldenConfig config = {.num_tiles_r_dim = num_tiles, .num_tiles_c_dim = 1};
        auto packed_input = pack_vector<std::uint32_t, bfloat16>(input);
        packed_tilized_input = ::unit_tests::compute::gold_standard_tilize(packed_input, config);
        packed_tilized_output =
            get_tilized_packed_golden_broadcast(input, {num_tiles, tile_width, tile_height}, bcast_dim, out_t);
    } else if (in_t == tt::DataFormat::Bfp8_b) {
        packed_tilized_input = create_random_vector_of_bfp8(num_tiles * tile_size(in_t), false, 1, 1.0);
        std::vector<float> input = unpack_bfp8_tiles_into_float_vec(packed_tilized_input, true, false);
        packed_tilized_output =
            get_tilized_packed_golden_broadcast(input, {num_tiles, tile_width, tile_height}, bcast_dim, out_t);
    } else if (in_t == tt::DataFormat::Float32 || in_t == tt::DataFormat::Int32) {
        // 32-bit formats: the broadcast is a datum copy, so the golden is built on the raw 32-bit words (bit-exact).
        TT_FATAL(out_t == in_t, "32-bit unary broadcast expects in_t == out_t, got {} -> {}", in_t, out_t);
        constexpr std::uint32_t seed = 42;
        const std::size_t numel = num_tiles * num_single_tile_elem;
        std::vector<std::uint32_t> input;
        if (in_t == tt::DataFormat::Float32) {
            input = pack_vector<std::uint32_t, float>(generate_uniform_random_vector<float>(-2.0f, 2.0f, numel, seed));
        } else {
            // Two's-complement Int32 incl. negatives, the tt-llk test's 0.9 * INT32_MAX range.
            input = pack_vector<std::uint32_t, int32_t>(
                generate_uniform_random_vector<int32_t>(-1932735283, 1932735283, numel, seed));
        }
        ::unit_tests::compute::GoldenConfig config = {
            .num_tiles_r_dim = static_cast<int>(num_tiles), .num_tiles_c_dim = 1, .datum_bytes = 4};
        packed_tilized_input = ::unit_tests::compute::gold_standard_tilize(input, config);
        std::vector<std::uint32_t> bcast = get_broadcasted_vec(input, {num_tiles, tile_width, tile_height}, bcast_dim);
        packed_tilized_output = ::unit_tests::compute::gold_standard_tilize(bcast, config);
    } else if (in_t == tt::DataFormat::Int8 || in_t == tt::DataFormat::UInt8) {
        // 8-bit integers round-trip losslessly through a 32-bit DEST, so the golden is the byte broadcast (bit-exact).
        TT_FATAL(out_t == in_t, "8-bit unary broadcast expects in_t == out_t, got {} -> {}", in_t, out_t);
        constexpr int seed = 42;
        const std::size_t num_bytes = num_tiles * num_single_tile_elem;
        const std::vector<std::uint32_t> input = (in_t == tt::DataFormat::Int8)
                                                     ? tt::test_utils::create_random_vector_of_int8(num_bytes, seed)
                                                     : tt::test_utils::create_random_vector_of_uint8(num_bytes, seed);
        std::vector<std::uint8_t> input_bytes(num_bytes);
        std::memcpy(input_bytes.data(), input.data(), num_bytes);
        std::vector<std::uint8_t> bcast_bytes =
            get_broadcasted_vec(input_bytes, {num_tiles, tile_width, tile_height}, bcast_dim);
        std::vector<std::uint32_t> bcast(input.size());
        std::memcpy(bcast.data(), bcast_bytes.data(), num_bytes);
        ::unit_tests::compute::GoldenConfig config = {
            .num_tiles_r_dim = static_cast<int>(num_tiles), .num_tiles_c_dim = 1, .datum_bytes = 1};
        packed_tilized_input = ::unit_tests::compute::gold_standard_tilize(input, config);
        packed_tilized_output = ::unit_tests::compute::gold_standard_tilize(bcast, config);
    }
}

void run_single_core_unary_broadcast(distributed::MeshDevice& mesh_device, const UnaryBroadcastConfig& test_config) {
    if (MetalContext::instance().get_cluster().arch() == ARCH::QUASAR) {
        run_single_core_unary_broadcast_quasar(mesh_device, test_config);
        return;
    }

    auto& cq = mesh_device.mesh_command_queue(0);
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    distributed::MeshWorkload workload;
    Program program = tt_metal::CreateProgram(mesh_device);
    workload.add_program(device_range, std::move(program));
    auto& program_ = workload.get_programs().at(device_range);
    CoreCoord core = {0, 0};

    constexpr std::uint32_t num_tiles = 32;
    constexpr std::uint32_t num_blocks = 4;
    constexpr std::uint32_t block_size = num_tiles / num_blocks;
    const tt::DataFormat in_t = test_config.in_t;
    const tt::DataFormat out_t = test_config.out_t;

    auto src_dram_buffer = CreateDramBuffer(mesh_device, in_t, num_tiles);
    auto dst_dram_buffer = CreateDramBuffer(mesh_device, out_t, num_tiles);

    const std::uint32_t dfb_num_entries = block_size * 2;

    KernelHandle reader_kernel;
    KernelHandle writer_kernel;

    // Mesh DRAM: TensorAccessorArgs + reader_unary_8bank / writer_unary_8bank.
    std::vector<std::uint32_t> reader_compile_args;
    TensorAccessorArgs(src_dram_buffer).append_to(reader_compile_args);

    CreateCircularBufferHelper(workload, core, dfb_num_entries, in_t, 0);
    CreateCircularBufferHelper(workload, core, dfb_num_entries, out_t, 16);

    std::vector<std::uint32_t> writer_compile_args = {static_cast<std::uint32_t>(tt::CBIndex::c_16)};
    TensorAccessorArgs(dst_dram_buffer).append_to(writer_compile_args);

    reader_kernel = tt_metal::CreateKernel(
        program_,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_unary_8bank.cpp",
        core,
        tt_metal::DataMovementConfig{
            .processor = tt_metal::DataMovementProcessor::RISCV_1,
            .noc = tt_metal::NOC::RISCV_1_default,
            .compile_args = reader_compile_args});

    writer_kernel = tt_metal::CreateKernel(
        program_,
        "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary_8bank.cpp",
        core,
        tt_metal::DataMovementConfig{
            .processor = tt_metal::DataMovementProcessor::RISCV_0,
            .noc = tt_metal::NOC::RISCV_0_default,
            .compile_args = writer_compile_args});

    std::map<std::string, std::string> defines = {{"BCAST_DIM", broadcast_dim_to_type.at(test_config.broadcast_dim)}};

    tt_metal::CreateKernel(
        program_,
        "tests/tt_metal/tt_metal/test_kernels/compute/unary_bcast.cpp",
        core,
        tt_metal::ComputeConfig{.compile_args = {num_blocks, block_size}, .defines = defines});

    // reader_unary_8bank: arg 3 is num_tiles.
    tt_metal::SetRuntimeArgs(
        program_,
        reader_kernel,
        core,
        {
            (std::uint32_t)(src_dram_buffer->address()),
            (std::uint32_t)0,  // dram bank id
            (std::uint32_t)0,  // unused; keeps num_tiles at index 3
            (std::uint32_t)num_tiles,
        });

    // writer_unary_8bank: arg 0 = base addr, arg 2 = num_tiles
    tt_metal::SetRuntimeArgs(
        program_,
        writer_kernel,
        core,
        {
            (std::uint32_t)(dst_dram_buffer->address()),
            (std::uint32_t)0,  // unused
            (std::uint32_t)num_tiles,
        });

    std::vector<std::uint32_t> packed_tilized_input;
    std::vector<std::uint32_t> golden_packed_tilized_output;
    get_packed_tilized_input_output_pair(
        in_t, out_t, num_tiles, test_config.broadcast_dim, packed_tilized_input, golden_packed_tilized_output);
    distributed::WriteShard(cq, src_dram_buffer, packed_tilized_input, zero_coord);

    distributed::EnqueueMeshWorkload(cq, workload, /*blocking=*/false);
    distributed::Finish(cq);

    std::vector<std::uint32_t> dest_buffer_data;
    distributed::ReadShard(cq, dest_buffer_data, dst_dram_buffer, zero_coord);

    ASSERT_TRUE(check_is_close(golden_packed_tilized_output, dest_buffer_data, out_t, "unary_broadcast_dram_out"));
}
}  // namespace unit_tests::compute::unary_broadcast

using namespace unit_tests::compute::unary_broadcast;

TEST_F(LLKMeshDeviceFixture, TensixComputeSingleTileUnaryBroadcast) {
    if (this->arch_ == tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar uses TensixComputeUnaryBroadcastQuasarDfb";
    }
    for (BroadcastDim bcast_dim : {BroadcastDim::NONE, BroadcastDim::ROW, BroadcastDim::COL, BroadcastDim::SCALAR}) {
        for (tt::DataFormat in_t : {tt::DataFormat::Bfp8_b, tt::DataFormat::Float16_b}) {
            for (tt::DataFormat out_t : {tt::DataFormat::Bfp8_b, tt::DataFormat::Float16_b}) {
                UnaryBroadcastConfig test_config = {.broadcast_dim = bcast_dim, .in_t = in_t, .out_t = out_t};
                log_info(
                    tt::LogTest,
                    "Testing UNARY BROADCAST bcast={} in_t={} out_t={}",
                    broadcast_dim_to_type.at(test_config.broadcast_dim),
                    test_config.in_t,
                    test_config.out_t);
                run_single_core_unary_broadcast(*this->devices_.at(0), test_config);
            }
        }
    }
}

// 32 tiles in 4 blocks of 8; single src→dst DFB path (Quasar). ROW/COL/SCALAR only (not NONE).
TEST_F(LLKQuasarMeshDeviceSingleCardFixture, TensixComputeUnaryBroadcastQuasarDfb) {
    constexpr BroadcastDim k_quasar_dims[] = {BroadcastDim::ROW, BroadcastDim::COL, BroadcastDim::SCALAR};
    constexpr struct {
        tt::DataFormat in_t;
        tt::DataFormat out_t;
    } k_formats[] = {
        {tt::DataFormat::Float16_b, tt::DataFormat::Float16_b},
    };
    for (BroadcastDim bcast_dim : k_quasar_dims) {
        for (const auto& fmt : k_formats) {
            for (bool fp32_dest_acc_en : {false, true}) {
                UnaryBroadcastConfig test_config = {
                    .broadcast_dim = bcast_dim,
                    .in_t = fmt.in_t,
                    .out_t = fmt.out_t,
                    .fp32_dest_acc_en = fp32_dest_acc_en,
                };

                log_info(
                    tt::LogTest,
                    "Testing UNARY BROADCAST bcast={} in_t={} out_t={} fp32_dest_acc_en={}",
                    broadcast_dim_to_type.at(test_config.broadcast_dim),
                    test_config.in_t,
                    test_config.out_t,
                    test_config.fp32_dest_acc_en);
                run_single_core_unary_broadcast(this->device(), test_config);
            }
        }
    }
}

// Broadcast from DEST (UnpackToDestEn): 32-bit operands on a 32-bit DEST, Float16_b on a 16-bit DEST. Int8 / UInt8 on
// a 32-bit DEST do not fit and must still broadcast from SrcB under UnpackToDestEn.
TEST_F(LLKQuasarMeshDeviceSingleCardFixture, TensixComputeUnaryBroadcastQuasarDfbToDest) {
    constexpr BroadcastDim k_quasar_dims[] = {BroadcastDim::ROW, BroadcastDim::COL, BroadcastDim::SCALAR};
    struct SectionShape {
        std::uint32_t tiles_per_section;
        bool dst_full_sync_en;
    };
    constexpr SectionShape k_section_shapes[] = {{1, false}, {4, false}, {4, true}};
    struct Operand {
        tt::DataFormat fmt;
        bool fp32_dest_acc_en;
    };
    constexpr Operand k_operands[] = {
        {tt::DataFormat::Float32, true},
        {tt::DataFormat::Int32, true},
        {tt::DataFormat::Float16_b, false},
        {tt::DataFormat::Int8, true},
        {tt::DataFormat::UInt8, true}};
    for (const SectionShape& shape : k_section_shapes) {
        for (BroadcastDim bcast_dim : k_quasar_dims) {
            for (const Operand& operand : k_operands) {
                UnaryBroadcastConfig test_config = {
                    .broadcast_dim = bcast_dim,
                    .in_t = operand.fmt,
                    .out_t = operand.fmt,
                    .fp32_dest_acc_en = operand.fp32_dest_acc_en,
                    .unpack_to_dest = true,
                    .tiles_per_section = shape.tiles_per_section,
                    .dst_full_sync_en = shape.dst_full_sync_en,
                };
                log_info(
                    tt::LogTest,
                    "Testing UNARY BROADCAST from DEST bcast={} in_t={} out_t={} fp32_dest_acc_en={} "
                    "tiles_per_section={} dst_full_sync_en={}",
                    broadcast_dim_to_type.at(test_config.broadcast_dim),
                    test_config.in_t,
                    test_config.out_t,
                    test_config.fp32_dest_acc_en,
                    test_config.tiles_per_section,
                    test_config.dst_full_sync_en);
                run_single_core_unary_broadcast(this->device(), test_config);
            }
        }
    }
}

// ============================================================================
// Id-free (2.0) unary_bcast (BroadcastType::ROW): broadcasts row 0 across all rows of a tile. The device reads
// a TILED tile, so we feed it gold_standard_tilize(raw) and validate against gold_standard_tilize(broadcast(raw))
// -- both operate on the same tilized data. Single Float16_b tile, exact compare. Runs on Blackhole (BH-only).
// ============================================================================
TEST_F(LLKBlackholeSingleCardFixture, TensixUnaryBcastRowIdFreeGolden) {
    auto raw = create_random_vector_of_bfloat16(
        tt::tile_size(tt::DataFormat::Float16_b), /*rand_max_float=*/20, /*seed=*/42, /*offset=*/-10.0f);
    auto raw_bf16 = unpack_vector<bfloat16, std::uint32_t>(raw);
    auto bcast_bf16 = get_broadcasted_vec<bfloat16>(raw_bf16, {1, 32, 32}, BroadcastDim::ROW);
    auto bcast_packed = pack_vector<std::uint32_t, bfloat16>(bcast_bf16);

    ::unit_tests::compute::GoldenConfig config{
        .num_tiles_r_dim = 1, .num_tiles_c_dim = 1, .face_r_dim = 16, .face_c_dim = 16, .num_faces = 4};
    auto device_input = ::unit_tests::compute::gold_standard_tilize(raw, config);
    auto golden = ::unit_tests::compute::gold_standard_tilize(bcast_packed, config);

    auto result = unit_tests::llk::single_core::run_unary(
        this->device(),
        tt::DataFormat::Float16_b,
        tt::DataFormat::Float16_b,
        device_input,
        /*num_tiles=*/1,
        /*fp32_dest_acc_en=*/false,
        "tests/tt_metal/tt_metal/test_kernels/compute/unary_bcast_2_0.cpp");
    EXPECT_EQ(golden, result);
}

}  // namespace tt::tt_metal
