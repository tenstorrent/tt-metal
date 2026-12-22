// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt_stl/reflection.hpp>
#include <bit>
#include <chrono>
#include <fmt/base.h>
#include <gtest/gtest.h>
#include <sys/types.h>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/data_formats/tilize_utils.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include "impl/program/program_impl.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <variant>
#include <vector>

#include <tt_stl/assert.hpp>
#include <tt-metalium/workload/specification/compute_modes.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include "llk_device_fixture.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include "hostdevcommon/kernel_structs.h"
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt_stl/span.hpp>
#include "test_golden_impls.hpp"
#include <tt-metalium/data_formats/data_format.hpp>
#include "tt_metal/test_utils/env_vars.hpp"
#include <tt-umd/types/arch.hpp>
#include "impl/data_format/bfloat16_utils.hpp"
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <impl/context/metal_context.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/data_formats/mxfp4.hpp>
#include <tt-metalium/data_formats/tile.hpp>
#include "single_core_compute_runners.hpp"
#include "single_node_dfb_program.hpp"
#include "tt_metal/test_utils/float8_utils.hpp"
#include "tt_metal/test_utils/int8.hpp"
#include "tt_metal/test_utils/packing.hpp"
#include <random>

namespace tt::tt_metal {

using std::vector;
using namespace tt;
using namespace tt::test_utils;
using namespace constants;

namespace unit_tests::compute::reduce {

enum ReduceDim : std::uint8_t { H = 0, W = 1, HW = 2 };

enum ReduceType : std::uint8_t { SUM = 0, AVG = 1, MAX = 2 };
struct ReduceConfig {
    tt_metal::Tile tile_shape = tt_metal::Tile({TILE_HEIGHT, TILE_WIDTH});
    std::vector<std::uint32_t> shape;
    ReduceDim reduce_dim;
    ReduceType reduce_type = ReduceType::SUM;
    float data_gen_rand_max;
    int data_gen_seed;
    float data_gen_offset;
    float atol;
    float rtol;
    std::function<std::vector<std::uint16_t>(
        const std::vector<std::uint16_t>&, const std::vector<std::uint32_t>&, float, std::uint8_t, bool)>
        golden_function;
    std::vector<std::uint32_t> result_shape;
    bool math_only_reduce = false;
    // Whether or not we want the result to be stored in DST in FP32:
    bool fp32_dest_acc_en = false;
    // Whether or not to sync full/half DST between MATH and PACK:
    bool dst_full_sync_en = false;
    MathFidelity math_fidelity = MathFidelity::HiFi4;
    // Input (srcA) L1 data format. Default Float16_b uses the random-bf16 stimulus path.
    // Set to MxFp4 to drive the MxFp4 stimulus path: random floats are packed to MxFp4 for the
    // device and decoded back to bf16 to feed the golden. Output stays Float16_b.
    tt::DataFormat input_format = tt::DataFormat::Float16_b;
};

float get_scaler(const ReduceConfig& test_config) {
    std::uint32_t H = test_config.shape[2];
    std::uint32_t W = test_config.shape[3];
    // If PoolType is MAX or SUM, then the operation is determined by PoolType,
    // but the scaler is 1
    if (test_config.reduce_type != ReduceType::AVG) {
        return 1.0f;
    }  // If PoolType is AVG, the scaler depends on PoolDim, but the op is SUM
    switch (test_config.reduce_dim) {
        case ReduceDim::H: return (1.0f / H);
        case ReduceDim::W: return (1.0f / W);
        case ReduceDim::HW: return (1.0f / (H * W));
        default: {
            TT_THROW("Unsupported ReduceDim={}", test_config.reduce_dim);
            break;
        }
    }
}

// Tiled dimensions and buffer sizes derived from a 4-D NCHW tensor shape, with shared validation.
struct ReduceDims {
    std::uint32_t tile_H;
    std::uint32_t tile_W;
    std::uint32_t W;
    std::uint32_t H;
    std::uint32_t NC;
    std::uint32_t N;
    std::uint32_t Wt;
    std::uint32_t Ht;
    std::uint32_t num_tensor_tiles;
    std::uint32_t single_tile_bytes;
    std::uint32_t dram_buffer_size;
    std::uint32_t num_golden_elements;
    std::uint32_t output_size_bytes;
};

static ReduceDims compute_and_validate_reduce_dims(const ReduceConfig& test_config) {
    ReduceDims dims{};
    dims.tile_H = test_config.tile_shape.get_tile_shape()[0];
    dims.tile_W = test_config.tile_shape.get_tile_shape()[1];
    dims.W = test_config.shape[3];
    dims.H = test_config.shape[2];
    dims.NC = test_config.shape[1] * test_config.shape[0];
    dims.N = test_config.shape[0] * test_config.shape[1];

    TT_FATAL(
        (dims.tile_H == 16 && dims.tile_W == 32) || (dims.tile_H == 32 && dims.tile_W == 32),
        "Error: Invalid tile shape");
    TT_FATAL(
        dims.W % dims.tile_W == 0 && dims.H % dims.tile_H == 0,
        "Error: Tensor height/width must be multiple of tile height/width");
    TT_FATAL(dims.H > 0 && dims.W > 0 && dims.NC > 0, "Error: All tensor dims must be greater than 0");

    dims.Wt = dims.W / dims.tile_W;
    dims.Ht = dims.H / dims.tile_H;
    dims.num_tensor_tiles = dims.NC * dims.H * dims.W / (dims.tile_W * dims.tile_H);

    const std::uint32_t divisor = test_config.reduce_dim == ReduceDim::W ? dims.Wt : dims.Ht;
    TT_FATAL(dims.num_tensor_tiles % divisor == 0, "Error");

    dims.single_tile_bytes = 2 * (dims.tile_W * dims.tile_H);
    dims.dram_buffer_size = dims.single_tile_bytes * dims.num_tensor_tiles;

    switch (test_config.reduce_dim) {
        case ReduceDim::H:
            dims.num_golden_elements = dims.NC * dims.W * 32 / 2;
            dims.output_size_bytes = dims.dram_buffer_size / dims.Ht;
            break;
        case ReduceDim::W:
            dims.num_golden_elements = dims.NC * dims.H * dims.tile_W / 2;
            dims.output_size_bytes = dims.dram_buffer_size / dims.Wt;
            break;
        case ReduceDim::HW:
            dims.num_golden_elements = dims.NC * 32 * 32 / 2;
            dims.output_size_bytes = dims.dram_buffer_size / (dims.Ht * dims.Wt);
            break;
        default: TT_THROW("Unsupported reduce dim!");
    }

    return dims;
}

void set_math_fid_masks_binary(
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

std::string get_reduce_dim_define_string(const ReduceDim& reduce_dim) {
    std::string reduce_dim_define_str;
    switch (reduce_dim) {
        case ReduceDim::H: reduce_dim_define_str = "ReduceDim::REDUCE_COL"; break;
        case ReduceDim::W: reduce_dim_define_str = "ReduceDim::REDUCE_ROW"; break;
        case ReduceDim::HW: reduce_dim_define_str = "ReduceDim::REDUCE_SCALAR"; break;
        default: TT_THROW("Unsupported reduce dim!");
    }
    return reduce_dim_define_str;
}

std::string get_compute_kernel_name(const ReduceDim& reduce_dim) {
    std::string compute_kernel_name;
    switch (reduce_dim) {
        case ReduceDim::H: compute_kernel_name = "tests/tt_metal/tt_metal/test_kernels/compute/reduce_h.cpp"; break;
        case ReduceDim::W: compute_kernel_name = "tests/tt_metal/tt_metal/test_kernels/compute/reduce_w.cpp"; break;
        case ReduceDim::HW: compute_kernel_name = "tests/tt_metal/tt_metal/test_kernels/compute/reduce_hw.cpp"; break;
        default: TT_THROW("Unsupported reduce dim!");
    }
    return compute_kernel_name;
}

void validate_reduce_result(
    const std::vector<std::uint32_t>& result_vec,
    std::uint32_t num_golden_elements,
    const ReduceConfig& test_config,
    const std::vector<std::uint32_t>& src_vec,
    float scaler) {
    EXPECT_EQ(result_vec.size(), num_golden_elements);

    int argfail = -1;
    auto comparison_function = [&](float a, float b) {
        float maxabs = fmaxf(fabsf(a), fabsf(b));
        float absdiff = fabsf(a - b);
        auto result = (absdiff <= test_config.atol) || (absdiff <= test_config.rtol * maxabs);
        return result;
    };

    auto u16_src0_vec = u16_from_u32_vector(src_vec);
    if (test_config.reduce_type == ReduceType::AVG) {
        std::uint16_t srca_fid_mask = 0xFFFF;
        std::uint16_t srcb_fid_mask = 0xFFFF;
        set_math_fid_masks_binary(srca_fid_mask, srcb_fid_mask, test_config.math_fidelity);
        std::uint32_t uint32_scaler = *reinterpret_cast<std::uint32_t*>(&scaler);
        uint32_scaler &= (0xFFFFFFFF & (srcb_fid_mask << 16));
        scaler = *reinterpret_cast<float*>(&uint32_scaler);
        for (unsigned short& val : u16_src0_vec) {
            val &= srca_fid_mask;
        }
    }
    std::uint32_t tile_H = test_config.tile_shape.get_tile_shape()[0];
    std::uint32_t tile_W = test_config.tile_shape.get_tile_shape()[1];
    std::vector<std::uint16_t> src_linear = convert_layout<std::uint16_t>(
        u16_src0_vec,
        test_config.shape,
        TensorLayoutType::TILED_NFACES,
        TensorLayoutType::LIN_ROW_MAJOR,
        PhysicalSize{tile_H, tile_W});
    std::vector<std::uint16_t> gold_reduced =
        test_config.golden_function(src_linear, test_config.shape, scaler, std::uint8_t(test_config.reduce_type), true);

    auto gold_4f_u32 = u32_from_u16_vector(convert_layout<std::uint16_t>(
        gold_reduced,
        test_config.result_shape,
        TensorLayoutType::LIN_ROW_MAJOR,
        TensorLayoutType::TILED_NFACES,
        PhysicalSize{tile_H, tile_W}));

    bool pass = packed_uint32_t_vector_comparison(result_vec, gold_4f_u32, comparison_function, &argfail);
    if (!pass) {
        log_error(LogTest, "Failure position={}", argfail);
    }
    EXPECT_TRUE(pass);
}

static KernelSpec::CompilerOptions::Defines build_reduce_defines(const ReduceConfig& test_config) {
    KernelSpec::CompilerOptions::Defines reduce_defines;
    reduce_defines.emplace("REDUCE_DIM", get_reduce_dim_define_string(test_config.reduce_dim));
    switch (test_config.reduce_type) {
        case ReduceType::SUM: reduce_defines.emplace("REDUCE_OP", "PoolType::SUM"); break;
        case ReduceType::AVG: reduce_defines.emplace("REDUCE_OP", "PoolType::AVG"); break;
        case ReduceType::MAX: reduce_defines.emplace("REDUCE_OP", "PoolType::MAX"); break;
    }
    reduce_defines.emplace("MATH_ONLY", test_config.math_only_reduce ? "1" : "0");
    return reduce_defines;
}

// Build a TensorSpec describing a flat DRAM-interleaved buffer of `total_entries`
// pages, each `entry_size` bytes. Used to bind src/dst tensors as TensorParameters
// to the reader/writer kernels via the Metal 2.0 named TensorAccessor ctor.
static inline tt::tt_metal::TensorSpec make_flat_dram_tensor_spec(
    std::uint32_t entry_size, std::uint32_t total_entries) {
    const std::uint32_t entry_size_words = entry_size / sizeof(std::uint32_t);
    auto page_config = tt::tt_metal::PageConfig(tt::tt_metal::Layout::ROW_MAJOR);
    auto memory_config =
        tt::tt_metal::MemoryConfig{tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::DRAM};
    auto tensor_layout = tt::tt_metal::TensorLayout(tt::tt_metal::DataType::UINT32, page_config, memory_config);
    return tt::tt_metal::TensorSpec(tt::tt_metal::Shape{total_entries, entry_size_words}, tensor_layout);
}

// Packs floats as bf16, two per word, in the order given.
std::vector<std::uint32_t> pack_floats_as_bf16_words(const std::vector<float>& floats) {
    std::vector<std::uint32_t> words(floats.size() / 2);
    for (size_t i = 0; i < words.size(); i++) {
        words[i] = pack_two_bfloat16_into_uint32({bfloat16(floats[2 * i]), bfloat16(floats[2 * i + 1])});
    }
    return words;
}

void run_single_core_reduce_program(distributed::MeshDevice& mesh_device, const ReduceConfig& test_config) {
    const NodeCoord node{0, 0};

    const ReduceDims dims = compute_and_validate_reduce_dims(test_config);

    float scaler = get_scaler(test_config);
    if (test_config.reduce_dim == ReduceDim::HW) {
        scaler = std::sqrt(scaler);
    }

    // srcA L1 page size follows the input format (MxFp4 tiles are smaller than bf16); the dim
    // bookkeeping (tile counts, output sizing, golden) stays in bf16 terms. dims.single_tile_bytes
    // already honors tiny-tile shapes, so only the MxFp4 path needs the format-derived size.
    const std::uint32_t input_tile_bytes = (test_config.input_format == tt::DataFormat::MxFp4)
                                               ? tt::tile_size(tt::DataFormat::MxFp4)
                                               : dims.single_tile_bytes;
    const std::uint32_t num_input_pages = dims.dram_buffer_size / dims.single_tile_bytes;
    const std::uint32_t num_output_pages = dims.output_size_bytes / dims.single_tile_bytes;
    auto in_tensor =
        MeshTensor::allocate_on_device(mesh_device, make_flat_dram_tensor_spec(input_tile_bytes, num_input_pages));
    auto out_tensor = MeshTensor::allocate_on_device(
        mesh_device, make_flat_dram_tensor_spec(dims.single_tile_bytes, num_output_pages));

    constexpr std::uint32_t num_buffer_tiles = 32;
    constexpr std::uint32_t num_output_buffer_tiles = 32;
    const DFBSpecName SRC0_DFB{"src0_dfb"};
    const DFBSpecName SRC1_DFB{"src1_dfb"};
    const DFBSpecName DST_DFB{"dst_dfb"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    const TensorParamName IN_TENSOR{"in_tensor"};
    const TensorParamName OUT_TENSOR{"out_tensor"};

    DataflowBufferSpec src0_dfb_spec{
        .unique_id = SRC0_DFB,
        .entry_size = input_tile_bytes,
        .num_entries = num_buffer_tiles,
        .data_format_metadata = test_config.input_format,
        .tile_format_metadata = test_config.tile_shape,
    };
    DataflowBufferSpec src1_dfb_spec{
        .unique_id = SRC1_DFB,
        .entry_size = 2 * TILE_WIDTH * TILE_HEIGHT,
        .num_entries = 2,
        .data_format_metadata = tt::DataFormat::Float16_b,
        .tile_format_metadata = tt_metal::Tile({32, 32}),
    };
    DataflowBufferSpec dst_dfb_spec{
        .unique_id = DST_DFB,
        .entry_size = dims.single_tile_bytes,
        .num_entries = num_output_buffer_tiles,
        .data_format_metadata = tt::DataFormat::Float16_b,
        .tile_format_metadata = test_config.tile_shape,
    };

    // Build reader spec depending on reduce dim
    std::string reader_kernel_path;
    KernelSpec::CompileTimeArgs reader_cta_bindings;
    KernelSpec::CompilerOptions::Defines reader_defines;
    std::vector<std::string> reader_runtime_arg_names;
    if (test_config.reduce_dim == ReduceDim::H) {
        reader_kernel_path = "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_unary_transpose_wh_interleaved.cpp";
        bfloat16 bfloat_scaler_value = bfloat16(scaler);
        std::uint32_t packed_scaler_value = pack_two_bfloat16_into_uint32({bfloat_scaler_value, bfloat_scaler_value});
        reader_cta_bindings = {{"scaler", packed_scaler_value}};
        reader_defines.emplace("REDUCE_SCALER", "1");
        reader_runtime_arg_names = {"N", "Ht", "Wt", "HtWt"};
    } else {
        reader_kernel_path = "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_unary_8bank_2_0.cpp";
        reader_defines.emplace("GENERATE_BCAST_SCALER", "1");
        reader_defines.emplace("BLOCK_SIZE", "1");
        reader_runtime_arg_names = {"num_tiles", "scaler"};
    }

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
        .source = reader_kernel_path,
        .num_threads = 1,
        .compiler_options = {.defines = reader_defines},
        .dfb_bindings =
            {{
                 .dfb_spec_name = SRC0_DFB,
                 .accessor_name = "out_data",
                 .endpoint_type = DFBEndpointType::PRODUCER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             },
             {
                 .dfb_spec_name = SRC1_DFB,
                 .accessor_name = "out_scaler",
                 .endpoint_type = DFBEndpointType::PRODUCER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             }},
        .tensor_bindings = {{.tensor_parameter_name = IN_TENSOR, .accessor_name = "src_tensor"}},
        .compile_time_args = reader_cta_bindings,
        .runtime_arg_schema = {.runtime_arg_names = reader_runtime_arg_names},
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
        .source =

            "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary_8bank_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(DST_DFB, "in")},
        .tensor_bindings = {{.tensor_parameter_name = OUT_TENSOR, .accessor_name = "dst_tensor"}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_tiles"}},
        .hw_config = writer_hw_config,
    };

    ComputeHardwareConfig compute_hw_config;
    compute_hw_config = ComputeHardwareConfig{
        .fpu_math_fidelity = test_config.math_fidelity,
        .enable_32_bit_dest = test_config.fp32_dest_acc_en,
        .double_buffer_dest = !test_config.dst_full_sync_en,
    };
    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = get_compute_kernel_name(test_config.reduce_dim),
        .num_threads = 1,
        .compiler_options = {.defines = build_reduce_defines(test_config)},
        .dfb_bindings =
            {{
                 .dfb_spec_name = SRC0_DFB,
                 .accessor_name = "in_data",
                 .endpoint_type = DFBEndpointType::CONSUMER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             },
             {
                 .dfb_spec_name = SRC1_DFB,
                 .accessor_name = "in_scaler",
                 .endpoint_type = DFBEndpointType::CONSUMER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             },
             {
                 .dfb_spec_name = DST_DFB,
                 .accessor_name = "out",
                 .endpoint_type = DFBEndpointType::PRODUCER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             }},
        .compile_time_args = {{"Ht", dims.Ht}, {"Wt", dims.Wt}, {"NC", dims.NC}},
        .hw_config = compute_hw_config,
    };

    WorkUnitSpec wu{
        .name = "main",
        .kernels = {READER, WRITER, COMPUTE},
        .target_nodes = node,
    };

    ProgramSpec spec{
        .name = "single_core_reduce",
        .kernels = {reader_spec, writer_spec, compute_spec},
        .dataflow_buffers = {src0_dfb_spec, src1_dfb_spec, dst_dfb_spec},
        .tensor_parameters =
            {
                {.unique_id = IN_TENSOR, .spec = in_tensor.tensor_spec()},
                {.unique_id = OUT_TENSOR, .spec = out_tensor.tensor_spec()},
            },
        .work_units = {wu},
    };

    Program program(mesh_device, spec);

    // Reader/writer RTAs depend on reduce_dim
    KernelRunArgs::RuntimeArgValues reader_named_rtas;
    std::uint32_t writer_num_tiles;
    if (test_config.reduce_dim == ReduceDim::H) {
        reader_named_rtas = MakeRuntimeArgsForSingleNode(
            node,
            {
                {"N", dims.N},
                {"Ht", dims.Ht},
                {"Wt", dims.Wt},
                {"HtWt", dims.Ht * dims.Wt},
            });
        writer_num_tiles = dims.num_tensor_tiles / dims.Ht;
    } else {
        reader_named_rtas = MakeRuntimeArgsForSingleNode(
            node,
            {
                {"num_tiles", dims.num_tensor_tiles},
                {"scaler", *reinterpret_cast<std::uint32_t*>(&scaler)},
            });
        writer_num_tiles = test_config.reduce_dim == ReduceDim::W ? (dims.num_tensor_tiles / dims.Wt)
                                                                  : (dims.num_tensor_tiles / (dims.Wt * dims.Ht));
    }

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = READER,
            .runtime_arg_values = std::move(reader_named_rtas),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"num_tiles", writer_num_tiles}}),
        },
        ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
    };
    params.tensor_args = {
        {IN_TENSOR, ProgramRunArgs::TensorArgument{in_tensor}},
        {OUT_TENSOR, ProgramRunArgs::TensorArgument{out_tensor}},
    };
    program.set_program_run_args(params);

    // Shared seeded stimulus (packed bf16, TILED_NFACES). For bf16 input this is written to the
    // device as-is; for MxFp4 input it is quantized to MxFp4 for the device.
    vector<std::uint32_t> src_vec = create_random_vector_of_bfloat16(
        dims.dram_buffer_size, test_config.data_gen_rand_max, test_config.data_gen_seed, test_config.data_gen_offset);
    if (test_config.input_format == tt::DataFormat::MxFp4) {
        std::vector<bfloat16> native = unpack_uint32_vec_into_bfloat16_vec(src_vec);
        std::vector<float> in_floats(native.begin(), native.end());
        // src_vec is already tile-major (TILED_NFACES), so pack as tile-major (no row-major
        // transform) - matching how the matmul stimulus feeds tile-major data.
        std::vector<std::uint32_t> mxfp4_packed =
            tt::tt_metal::pack_as_mxfp4_tiles(ttsl::make_const_span(in_floats), /*row_major_input=*/false);
        slow_dispatch::WriteToBuffer(in_tensor.mesh_buffer(), mxfp4_packed);
        // Decode the quantized values back (tile-major) and repack as bf16 for the golden source.
        std::vector<float> quantized = tt::tt_metal::unpack_mxfp4_tiles_into_float_vec(
            ttsl::make_const_span(mxfp4_packed), /*row_major_output=*/false);
        src_vec = pack_floats_as_bf16_words(quantized);
    } else {
        slow_dispatch::WriteToBuffer(in_tensor.mesh_buffer(), src_vec);
    }

    LaunchProgram(mesh_device, std::move(program));

    std::vector<std::uint32_t> result_vec;
    slow_dispatch::ReadFromBuffer(out_tensor.mesh_buffer(), result_vec);

    validate_reduce_result(result_vec, dims.num_golden_elements, test_config, src_vec, get_scaler(test_config));

    log_info(
        LogTest,
        "TileDimH = {}, TileDimW = {}, MathFid = {}, ReduceType = {}, FP32DestAcc = {}, DstSyncFull = {}",
        test_config.tile_shape.get_tile_shape()[0],
        test_config.tile_shape.get_tile_shape()[1],
        test_config.math_fidelity,
        test_config.reduce_type,
        test_config.fp32_dest_acc_en,
        test_config.dst_full_sync_en);
}

// Quasar 2x column reduce at the metal layer, plus the restore that follows it. One MxFp4 data tile is
// column-reduced (SUM) by an MxFp4 scaler -- both operands MxFp4 is what selects the 2x-packed src-register
// format -- and then added to that scaler with an ordinary add on the same two buffers. The add unpacks
// through UNP_A and UNP_B on the op-agnostic Float16_b formats, so it is only right if reduce_uninit put
// both unpackers and the ALU back. The scaler is laid out like the bf16 scaler the other readers generate
// (1.0 in the first row of each face, 0 elsewhere), which MxFp4 encodes exactly, so gold_reduce_h applies.
void run_single_core_reduce_h_mxfp4_2x_then_add(distributed::MeshDevice& mesh_device, bool fp32_dest_acc_en) {
    const NodeCoord node{0, 0};
    constexpr std::uint32_t num_input_tiles = 1;
    const std::uint32_t mxfp4_tile_bytes = tt::tile_size(tt::DataFormat::MxFp4);
    const std::uint32_t bf16_tile_bytes = tt::tile_size(tt::DataFormat::Float16_b);
    constexpr std::uint32_t num_output_tiles = 2;  // tile 0: reduce, tile 1: add

    const ReduceConfig reduce_config = {
        .shape = {1, 1, TILE_HEIGHT, TILE_WIDTH},
        .reduce_dim = ReduceDim::H,
        .reduce_type = ReduceType::SUM,
        .data_gen_rand_max = 12.0f,
        .data_gen_seed = 1234,
        .data_gen_offset = -6.0f,
        .atol = 0.1f,
        .rtol = 0.1f,
        .golden_function = ::unit_tests::compute::gold_reduce_h,
        .result_shape = {1, 1, TILE_HEIGHT, TILE_WIDTH},
        .fp32_dest_acc_en = fp32_dest_acc_en,
        // One fidelity phase multiplies FP4 by FP4 in full; a second would add nothing and cancel the 2x saving.
        .math_fidelity = MathFidelity::LoFi,
    };
    const float scaler = get_scaler(reduce_config);

    auto in_tensor =
        MeshTensor::allocate_on_device(mesh_device, make_flat_dram_tensor_spec(mxfp4_tile_bytes, num_input_tiles));
    auto scaler_tensor =
        MeshTensor::allocate_on_device(mesh_device, make_flat_dram_tensor_spec(mxfp4_tile_bytes, num_input_tiles));
    auto out_tensor =
        MeshTensor::allocate_on_device(mesh_device, make_flat_dram_tensor_spec(bf16_tile_bytes, num_output_tiles));

    const DFBSpecName SRC0_DFB{"src0_dfb"};
    const DFBSpecName SRC1_DFB{"src1_dfb"};
    const DFBSpecName DST_DFB{"dst_dfb"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    const TensorParamName IN_TENSOR{"in_tensor"};
    const TensorParamName SCALER_TENSOR{"scaler_tensor"};
    const TensorParamName OUT_TENSOR{"out_tensor"};

    const DataflowBufferSpec src0_dfb_spec{
        .unique_id = SRC0_DFB,
        .entry_size = mxfp4_tile_bytes,
        .num_entries = 2,
        .data_format_metadata = tt::DataFormat::MxFp4,
        .tile_format_metadata = tt_metal::Tile({TILE_HEIGHT, TILE_WIDTH}),
    };
    const DataflowBufferSpec src1_dfb_spec{
        .unique_id = SRC1_DFB,
        .entry_size = mxfp4_tile_bytes,
        .num_entries = 2,
        .data_format_metadata = tt::DataFormat::MxFp4,
        .tile_format_metadata = tt_metal::Tile({TILE_HEIGHT, TILE_WIDTH}),
    };
    const DataflowBufferSpec dst_dfb_spec{
        .unique_id = DST_DFB,
        .entry_size = bf16_tile_bytes,
        .num_entries = num_output_tiles,
        .data_format_metadata = tt::DataFormat::Float16_b,
        .tile_format_metadata = tt_metal::Tile({TILE_HEIGHT, TILE_WIDTH}),
    };

    const DataMovementHardwareConfig dm_hw_config{
        .config_2xx =
            DataMovementHardwareConfig::DataMovement2XXConfig{
                .disable_dfb_implicit_sync_for_all = true,
            },
    };
    const KernelSpec reader_spec{
        .unique_id = READER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_data_and_scaler_tile_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings =
            {{
                 .dfb_spec_name = SRC0_DFB,
                 .accessor_name = "out_data",
                 .endpoint_type = DFBEndpointType::PRODUCER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             },
             {
                 .dfb_spec_name = SRC1_DFB,
                 .accessor_name = "out_scaler",
                 .endpoint_type = DFBEndpointType::PRODUCER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             }},
        .tensor_bindings =
            {{.tensor_parameter_name = IN_TENSOR, .accessor_name = "src_tensor"},
             {.tensor_parameter_name = SCALER_TENSOR, .accessor_name = "scaler_tensor"}},
        .hw_config = dm_hw_config,
    };
    const KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary_8bank_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(DST_DFB, "in")},
        .tensor_bindings = {{.tensor_parameter_name = OUT_TENSOR, .accessor_name = "dst_tensor"}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_tiles"}},
        .hw_config = dm_hw_config,
    };
    const KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = "tests/tt_metal/tt_metal/test_kernels/compute/reduce_h_2x_then_add.cpp",
        .num_threads = 1,
        .dfb_bindings =
            {{
                 .dfb_spec_name = SRC0_DFB,
                 .accessor_name = "in_data",
                 .endpoint_type = DFBEndpointType::CONSUMER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             },
             {
                 .dfb_spec_name = SRC1_DFB,
                 .accessor_name = "in_scaler",
                 .endpoint_type = DFBEndpointType::CONSUMER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             },
             {
                 .dfb_spec_name = DST_DFB,
                 .accessor_name = "out",
                 .endpoint_type = DFBEndpointType::PRODUCER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             }},
        .hw_config =
            ComputeHardwareConfig{
                .fpu_math_fidelity = reduce_config.math_fidelity,
                .enable_32_bit_dest = reduce_config.fp32_dest_acc_en,
                .double_buffer_dest = true,
            },
    };

    const WorkUnitSpec wu{
        .name = "main",
        .kernels = {READER, WRITER, COMPUTE},
        .target_nodes = node,
    };
    const ProgramSpec spec{
        .name = "single_core_reduce_h_mxfp4_2x_then_add",
        .kernels = {reader_spec, writer_spec, compute_spec},
        .dataflow_buffers = {src0_dfb_spec, src1_dfb_spec, dst_dfb_spec},
        .tensor_parameters =
            {
                {.unique_id = IN_TENSOR, .spec = in_tensor.tensor_spec()},
                {.unique_id = SCALER_TENSOR, .spec = scaler_tensor.tensor_spec()},
                {.unique_id = OUT_TENSOR, .spec = out_tensor.tensor_spec()},
            },
        .work_units = {wu},
    };
    Program program(mesh_device, spec);

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{.kernel = READER},
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"num_tiles", num_output_tiles}}),
        },
        ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
    };
    params.tensor_args = {
        {IN_TENSOR, ProgramRunArgs::TensorArgument{in_tensor}},
        {SCALER_TENSOR, ProgramRunArgs::TensorArgument{scaler_tensor}},
        {OUT_TENSOR, ProgramRunArgs::TensorArgument{out_tensor}},
    };
    program.set_program_run_args(params);

    // Data: the same seeded stimulus as the other MxFp4 reduce tests, quantized to MxFp4 (tile-major).
    // Scaler: the SUM scaler (1.0) in the first row of each face, 0 elsewhere (tile-major).
    const std::vector<std::uint32_t> data_bf16 = create_random_vector_of_bfloat16(
        bf16_tile_bytes, reduce_config.data_gen_rand_max, reduce_config.data_gen_seed, reduce_config.data_gen_offset);
    const std::vector<bfloat16> data_native = unpack_uint32_vec_into_bfloat16_vec(data_bf16);
    const std::vector<float> data_floats(data_native.begin(), data_native.end());
    std::vector<float> scaler_floats(TILE_HW, 0.0f);
    for (std::uint32_t face = 0; face < TILE_HW / FACE_HW; face++) {
        for (std::uint32_t col = 0; col < FACE_WIDTH; col++) {
            scaler_floats[face * FACE_HW + col] = scaler;
        }
    }
    const std::vector<std::uint32_t> data_mxfp4 =
        tt::tt_metal::pack_as_mxfp4_tiles(ttsl::make_const_span(data_floats), /*row_major_input=*/false);
    const std::vector<std::uint32_t> scaler_mxfp4 =
        tt::tt_metal::pack_as_mxfp4_tiles(ttsl::make_const_span(scaler_floats), /*row_major_input=*/false);
    slow_dispatch::WriteToBuffer(in_tensor.mesh_buffer(), data_mxfp4);
    slow_dispatch::WriteToBuffer(scaler_tensor.mesh_buffer(), scaler_mxfp4);
    const std::vector<float> data_quantized =
        tt::tt_metal::unpack_mxfp4_tiles_into_float_vec(ttsl::make_const_span(data_mxfp4), /*row_major_output=*/false);
    const std::vector<float> scaler_quantized = tt::tt_metal::unpack_mxfp4_tiles_into_float_vec(
        ttsl::make_const_span(scaler_mxfp4), /*row_major_output=*/false);
    ASSERT_EQ(scaler_quantized, scaler_floats) << "the scaler must be exact in MxFp4";

    LaunchProgram(mesh_device, std::move(program));

    std::vector<std::uint32_t> result_vec;
    slow_dispatch::ReadFromBuffer(out_tensor.mesh_buffer(), result_vec);
    const std::uint32_t words_per_tile = TILE_HW / 2;
    ASSERT_EQ(result_vec.size(), num_output_tiles * words_per_tile);

    // Tile 0: the 2x column reduce, against the same golden the other column reduce tests use.
    const std::vector<std::uint32_t> reduce_result(result_vec.begin(), result_vec.begin() + words_per_tile);
    validate_reduce_result(
        reduce_result, words_per_tile, reduce_config, pack_floats_as_bf16_words(data_quantized), scaler);

    // Tile 1: data + scaler on the restored Float16_b formats (both inputs tile-major, as is the output).
    std::vector<float> add_floats(TILE_HW);
    for (std::uint32_t i = 0; i < TILE_HW; i++) {
        add_floats[i] = data_quantized[i] + scaler_quantized[i];
    }
    const std::vector<std::uint32_t> add_golden = pack_floats_as_bf16_words(add_floats);
    const std::vector<std::uint32_t> add_result(result_vec.begin() + words_per_tile, result_vec.end());
    int argfail = -1;
    const bool add_pass = packed_uint32_t_vector_comparison(
        add_result,
        add_golden,
        [&](float a, float b) {
            const float absdiff = fabsf(a - b);
            return absdiff <= reduce_config.atol || absdiff <= reduce_config.rtol * fmaxf(fabsf(a), fabsf(b));
        },
        &argfail);
    EXPECT_TRUE(add_pass) << "add after the 2x reduce is wrong at position " << argfail
                          << ": reduce_uninit did not restore the unpacker/ALU formats";
}

// Quasar, 32-bit Dest, in a kernel that unpacks to Dest: an Int8 row SUM reduce, a Float16_b copy on the SrcA route,
// then the same reduce again (see the kernel). The row SUM reduce feeds the data to SrcB through unpacker 1, and the
// copy init sets unpacker 1 to Float16_b, so the second reduce init must give unpacker 1 the data's Int8 format.
// Expected: both reduces give the exact Int32 row sums at column 0, and zero elsewhere (the reduce's packer mask).
bool single_tile_reduce_row_int8_around_bf16_copy_quasar(distributed::MeshDevice& mesh_device) {
    constexpr int tile_dim = 32;
    std::mt19937 gen(0 /*seed*/);
    std::uniform_int_distribution<int> distrib(-5, 5);
    std::vector<int8_t> data(TILE_HW);
    for (int8_t& value : data) {
        value = static_cast<int8_t>(distrib(gen));
    }
    // The SUM scaler (1) in the first row of each face, 0 elsewhere, as the other reduce readers lay it out.
    std::vector<int8_t> scaler(TILE_HW, 0);
    for (std::uint32_t face = 0; face < TILE_HW / FACE_HW; face++) {
        for (std::uint32_t col = 0; col < FACE_WIDTH; col++) {
            scaler[(face * FACE_HW) + col] = 1;
        }
    }
    // Each row's sum at column 0 of that row, zero elsewhere; data and output share the face-major order.
    std::vector<std::uint32_t> golden_one(TILE_HW, 0);
    for (int row = 0; row < tile_dim; row++) {
        int32_t sum = 0;
        for (int col = 0; col < tile_dim; col++) {
            sum += data[byte_tile_face_major_index(col, row)];
        }
        golden_one[byte_tile_face_major_index(0, row)] = int32_to_sign_mag_word(sum);
    }
    std::vector<std::uint32_t> golden_output = golden_one;  // DST[0], then DST[2]
    golden_output.insert(golden_output.end(), golden_one.begin(), golden_one.end());

    auto int8_input = [](std::vector<int8_t> values, const char* accessor) {
        for (int8_t& value : values) {  // Int8 is sign-magnitude in L1
            if (value < 0) {
                value = static_cast<int8_t>(0x80 | -value);
            }
        }
        return llk::single_node_dfb::Input{
            .data = pack_vector<std::uint32_t>(values),
            .format = tt::DataFormat::Int8,
            .num_tiles = 1,
            .accessor = accessor,
            .num_entries = 1};
    };
    // The copied tile is not packed; any Float16_b values do.
    std::vector<std::uint32_t> bf16_tile(TILE_HW / 2, pack_two_bfloat16_into_uint32({bfloat16(1.5f), bfloat16(-2.0f)}));

    // The harness names the DFB of input i "in<i>_dfb". The Float16_b input (in2) is in the to-Dest mode, so the
    // kernel unpacks to Dest (UnpackToDestEn); on a 32-bit Dest it still takes the SrcA route.
    ComputeHardwareConfig::ComputeUnpackModes unpack_modes = {
        {DFBSpecName{"in2_dfb"}, tt::tt_metal::UnpackMode::UnpackToDest}};
    std::vector<std::uint32_t> dest_buffer_data = llk::single_node_dfb::run(
        mesh_device,
        {.name = "reduce_row_int8_around_bf16_copy",
         .inputs =
             {int8_input(data, "in0"),
              int8_input(scaler, "in1"),
              {.data = bf16_tile,
               .format = tt::DataFormat::Float16_b,
               .num_tiles = 1,
               .accessor = "bf16_in",
               .num_entries = 1}},
         .output = {.format = tt::DataFormat::Int32, .num_tiles = 2, .accessor = "out", .num_entries = 2},
         .compute_kernel = "tests/tt_metal/tt_metal/test_kernels/compute/reduce_row_int8_around_bf16_copy_quasar.cpp",
         .hw_config = ComputeHardwareConfig{.enable_32_bit_dest = true, .unpack_modes = unpack_modes}});

    if (dest_buffer_data.size() != golden_output.size()) {
        log_error(tt::LogTest, "size mismatch: device {} vs. golden {}", dest_buffer_data.size(), golden_output.size());
        return false;
    }
    size_t mismatches = 0;
    for (size_t i = 0; i < golden_output.size(); i++) {
        if (dest_buffer_data[i] != golden_output[i] && mismatches++ < 8) {
            log_info(
                tt::LogTest,
                "DST[{}] element {}: {} vs. golden {}",
                i < TILE_HW ? 0 : 2,
                i % TILE_HW,
                dest_buffer_data[i],
                golden_output[i]);
        }
    }
    if (mismatches != 0) {
        log_error(tt::LogTest, "Total mismatches: {}/{}", mismatches, golden_output.size());
    }
    return mismatches == 0;
}

}  // namespace unit_tests::compute::reduce

using namespace unit_tests::compute::reduce;

TEST_F(LLKMeshDeviceSingleCardFixture, TensixComputeReduceH) {
    if (this->arch_ != tt::ARCH::BLACKHOLE && this->arch_ != tt::ARCH::QUASAR) {
        // (issue #10181: disabling due to sporadic failures in slow dispatch mode)
        GTEST_SKIP();
    }
    std::vector<std::uint32_t> shape = {1, 3, 19 * TILE_HEIGHT, 17 * TILE_WIDTH};
    std::vector<std::uint32_t> result_shape = {shape[0], shape[1], TILE_HEIGHT, shape[3]};
    for (std::uint8_t math_fid = std::uint8_t(MathFidelity::LoFi); math_fid <= std::uint8_t(MathFidelity::HiFi4);
         math_fid++) {
        // MathFidelity : {0, 2, 3, 4}; so skip value 1
        if (math_fid == 1) {
            continue;
        }
        // Quasar's first fidelity phase covers Float16_b in full
        if (this->arch_ == tt::ARCH::QUASAR && math_fid != std::uint8_t(MathFidelity::LoFi)) {
            continue;
        }
        for (std::uint8_t reduce_type = std::uint8_t(ReduceType::SUM); reduce_type <= std::uint8_t(ReduceType::MAX);
             reduce_type++) {
            for (bool fp32_dest_acc_en : {true, false}) {
                for (bool dst_full_sync_en : {true, false}) {
                    if (this->arch_ == tt::ARCH::QUASAR &&
                        !(!fp32_dest_acc_en && !dst_full_sync_en && reduce_type == ReduceType::AVG &&
                          math_fid == std::uint8_t(MathFidelity::LoFi))) {
                        // TODO (#38092): Remove when we can run back to back tests on Quasar
                        continue;
                    }
                    ReduceConfig test_config = {
                        .shape = shape,
                        .reduce_type = ReduceType(reduce_type),
                        .data_gen_rand_max = 10.0f,
                        .data_gen_seed = std::chrono::system_clock::now().time_since_epoch().count(),
                        .data_gen_offset = -10.0f,
                        .atol = 1e-2f,
                        .rtol = 0.08f,
                        .golden_function = ::unit_tests::compute::gold_reduce_h,
                        .result_shape = result_shape,
                        .fp32_dest_acc_en = fp32_dest_acc_en,
                        .dst_full_sync_en = dst_full_sync_en,
                        .math_fidelity = MathFidelity(math_fid),
                    };
                    run_single_core_reduce_program(this->device(), test_config);
                }
            }
        }
    }
}

TEST_F(LLKMeshDeviceSingleCardFixture, TensixComputeReduceW) {
    std::vector<std::uint32_t> shape = {1, 3, 17 * TILE_HEIGHT, 19 * TILE_WIDTH};
    std::vector<std::uint32_t> result_shape = {shape[0], shape[1], shape[2], 32};
    for (std::uint8_t math_fid = std::uint8_t(MathFidelity::LoFi); math_fid <= std::uint8_t(MathFidelity::HiFi4);
         math_fid++) {
        // MathFidelity : {0, 2, 3, 4}; so skip value 1
        if (math_fid == 1) {
            continue;
        }
        // Quasar's first fidelity phase covers Float16_b in full
        if (this->arch_ == tt::ARCH::QUASAR && math_fid != std::uint8_t(MathFidelity::LoFi)) {
            continue;
        }
        for (std::uint8_t reduce_type = std::uint8_t(ReduceType::SUM); reduce_type <= std::uint8_t(ReduceType::MAX);
             reduce_type++) {
            for (bool fp32_dest_acc_en : {true, false}) {
                for (bool dst_full_sync_en : {true, false}) {
                    ReduceConfig test_config = {
                        .shape = shape,
                        .reduce_dim = ReduceDim::W,
                        .reduce_type = ReduceType(reduce_type),
                        .data_gen_rand_max = 10.0f,
                        .data_gen_seed = std::chrono::system_clock::now().time_since_epoch().count(),
                        .data_gen_offset = -10.0f,
                        .atol = 1e-2f,
                        .rtol = 0.08f,
                        .golden_function = ::unit_tests::compute::gold_reduce_w,
                        .result_shape = result_shape,
                        .fp32_dest_acc_en = fp32_dest_acc_en,
                        .dst_full_sync_en = dst_full_sync_en,
                        .math_fidelity = MathFidelity(math_fid),
                    };
                    run_single_core_reduce_program(this->device(), test_config);
                }
            }
        }
    }
}

TEST_F(LLKMeshDeviceSingleCardFixture, TensixComputeReduceHW) {
    std::vector<std::uint32_t> shape = {1, 2, 7 * TILE_HEIGHT, 5 * TILE_WIDTH};
    std::vector<std::uint32_t> result_shape = {shape[0], shape[1], 32, 32};
    for (std::uint8_t math_fid = std::uint8_t(MathFidelity::LoFi); math_fid <= std::uint8_t(MathFidelity::HiFi4);
         math_fid++) {
        // MathFidelity : {0, 2, 3, 4}; so skip value 1
        if (math_fid == 1) {
            continue;
        }
        // Quasar's first fidelity phase covers Float16_b in full
        if (this->arch_ == tt::ARCH::QUASAR && math_fid != std::uint8_t(MathFidelity::LoFi)) {
            continue;
        }
        for (std::uint8_t reduce_type = std::uint8_t(ReduceType::SUM); reduce_type <= std::uint8_t(ReduceType::MAX);
             reduce_type++) {
            for (bool fp32_dest_acc_en : {true, false}) {
                // Currently fp32 dest unsupported with reduce scalar
                if (fp32_dest_acc_en && this->arch_ != tt::ARCH::QUASAR) {
                    continue;
                }
                for (bool dst_full_sync_en : {true, false}) {
                    if (this->arch_ == tt::ARCH::QUASAR &&
                        !(!fp32_dest_acc_en && !dst_full_sync_en && reduce_type == ReduceType::AVG &&
                          math_fid == std::uint8_t(MathFidelity::LoFi))) {
                        // TODO (#38092): Remove when we can run back to back tests on Quasar
                        continue;
                    }
                    ReduceConfig test_config = {
                        .shape = shape,
                        .reduce_dim = ReduceDim::HW,
                        .reduce_type = ReduceType(reduce_type),
                        .data_gen_rand_max = 10.0f,
                        .data_gen_seed = std::chrono::system_clock::now().time_since_epoch().count(),
                        .data_gen_offset = -10.0f,
                        .atol = 1e-2f,
                        .rtol = 0.08f,
                        .golden_function = ::unit_tests::compute::gold_reduce_hw,
                        .result_shape = result_shape,
                        .fp32_dest_acc_en = fp32_dest_acc_en,
                        .dst_full_sync_en = dst_full_sync_en,
                        .math_fidelity = MathFidelity(math_fid)};
                    run_single_core_reduce_program(this->device(), test_config);
                }
            }
        }
    }
}

TEST_F(LLKMeshDeviceSingleCardFixture, TensixComputeReduceHMathOnly) {
    if (this->arch_ != tt::ARCH::BLACKHOLE && this->arch_ != tt::ARCH::QUASAR) {
        // (issue #10181: disabling due to sporadic failures in slow dispatch mode)
        GTEST_SKIP();
    }
    std::vector<std::uint32_t> shape = {1, 3, 19 * TILE_HEIGHT, 17 * TILE_WIDTH};
    std::vector<std::uint32_t> result_shape = {shape[0], shape[1], TILE_HEIGHT, shape[3]};
    for (std::uint8_t math_fid = std::uint8_t(MathFidelity::LoFi); math_fid <= std::uint8_t(MathFidelity::HiFi4);
         math_fid++) {
        // MathFidelity : {0, 2, 3, 4}; so skip value 1
        if (math_fid == 1) {
            continue;
        }
        // Quasar's first fidelity phase covers Float16_b in full
        if (this->arch_ == tt::ARCH::QUASAR && math_fid != std::uint8_t(MathFidelity::LoFi)) {
            continue;
        }
        for (std::uint8_t reduce_type = std::uint8_t(ReduceType::SUM); reduce_type <= std::uint8_t(ReduceType::MAX);
             reduce_type++) {
            for (bool fp32_dest_acc_en : {true, false}) {
                for (bool dst_full_sync_en : {true, false}) {
                    if (this->arch_ == tt::ARCH::QUASAR &&
                        !(!fp32_dest_acc_en && !dst_full_sync_en && reduce_type == ReduceType::AVG &&
                          math_fid == std::uint8_t(MathFidelity::LoFi))) {
                        // TODO (#38092): Remove when we can run back to back tests on Quasar
                        continue;
                    }
                    ReduceConfig test_config = {
                        .shape = shape,
                        .reduce_dim = ReduceDim::H,
                        .reduce_type = ReduceType(reduce_type),
                        .data_gen_rand_max = 10.0f,
                        .data_gen_seed = std::chrono::system_clock::now().time_since_epoch().count(),
                        .data_gen_offset = -10.0f,
                        .atol = 1e-2f,
                        .rtol = 0.08f,
                        .golden_function = ::unit_tests::compute::gold_reduce_h,
                        .result_shape = result_shape,
                        .math_only_reduce = true,
                        .fp32_dest_acc_en = fp32_dest_acc_en,
                        .dst_full_sync_en = dst_full_sync_en,
                        .math_fidelity = MathFidelity(math_fid)};
                    run_single_core_reduce_program(this->device(), test_config);
                }
            }
        }
    }
}

TEST_F(LLKMeshDeviceSingleCardFixture, TensixComputeReduceWMathOnly) {
    std::vector<std::uint32_t> shape = {1, 3, 17 * TILE_HEIGHT, 19 * TILE_WIDTH};
    std::vector<std::uint32_t> result_shape = {shape[0], shape[1], shape[2], 32};
    for (std::uint8_t math_fid = std::uint8_t(MathFidelity::LoFi); math_fid <= std::uint8_t(MathFidelity::HiFi4);
         math_fid++) {
        // MathFidelity : {0, 2, 3, 4}; so skip value 1
        if (math_fid == 1) {
            continue;
        }
        // Quasar's first fidelity phase covers Float16_b in full
        if (this->arch_ == tt::ARCH::QUASAR && math_fid != std::uint8_t(MathFidelity::LoFi)) {
            continue;
        }
        for (std::uint8_t reduce_type = std::uint8_t(ReduceType::SUM); reduce_type <= std::uint8_t(ReduceType::MAX);
             reduce_type++) {
            for (bool fp32_dest_acc_en : {true, false}) {
                for (bool dst_full_sync_en : {true, false}) {
                    if (this->arch_ == tt::ARCH::QUASAR &&
                        !(!fp32_dest_acc_en && !dst_full_sync_en && reduce_type == ReduceType::AVG &&
                          math_fid == std::uint8_t(MathFidelity::LoFi))) {
                        // TODO (#38092): Remove when we can run back to back tests on Quasar
                        continue;
                    }
                    ReduceConfig test_config = {
                        .shape = shape,
                        .reduce_dim = ReduceDim::W,
                        .reduce_type = ReduceType(reduce_type),
                        .data_gen_rand_max = 10.0f,
                        .data_gen_seed = std::chrono::system_clock::now().time_since_epoch().count(),
                        .data_gen_offset = -10.0f,
                        .atol = 1e-2f,
                        .rtol = 0.08f,
                        .golden_function = ::unit_tests::compute::gold_reduce_w,
                        .result_shape = result_shape,
                        .math_only_reduce = true,
                        .fp32_dest_acc_en = fp32_dest_acc_en,
                        .dst_full_sync_en = dst_full_sync_en,
                        .math_fidelity = MathFidelity(math_fid)};
                    run_single_core_reduce_program(this->device(), test_config);
                }
            }
        }
    }
}

TEST_F(LLKMeshDeviceSingleCardFixture, TensixComputeReduceHWMathOnly) {
    std::vector<std::uint32_t> shape = {1, 2, 7 * TILE_HEIGHT, 5 * TILE_WIDTH};
    std::vector<std::uint32_t> result_shape = {shape[0], shape[1], 32, 32};
    for (std::uint8_t math_fid = std::uint8_t(MathFidelity::LoFi); math_fid <= std::uint8_t(MathFidelity::HiFi4);
         math_fid++) {
        // MathFidelity : {0, 2, 3, 4}; so skip value 1
        if (math_fid == 1) {
            continue;
        }
        // Quasar's first fidelity phase covers Float16_b in full
        if (this->arch_ == tt::ARCH::QUASAR && math_fid != std::uint8_t(MathFidelity::LoFi)) {
            continue;
        }
        for (std::uint8_t reduce_type = std::uint8_t(ReduceType::SUM); reduce_type <= std::uint8_t(ReduceType::MAX);
             reduce_type++) {
            for (bool fp32_dest_acc_en : {true, false}) {
                // Currently fp32 dest unsupported with reduce scalar
                if (fp32_dest_acc_en && this->arch_ != tt::ARCH::QUASAR) {
                    continue;
                }
                for (bool dst_full_sync_en : {true, false}) {
                    if (this->arch_ == tt::ARCH::QUASAR &&
                        !(!fp32_dest_acc_en && !dst_full_sync_en && reduce_type == ReduceType::AVG &&
                          math_fid == std::uint8_t(MathFidelity::LoFi))) {
                        // TODO (#38092): Remove when we can run back to back tests on Quasar
                        continue;
                    }
                    ReduceConfig test_config = {
                        .shape = shape,
                        .reduce_dim = ReduceDim::HW,
                        .reduce_type = ReduceType(reduce_type),
                        .data_gen_rand_max = 10.0f,
                        .data_gen_seed = std::chrono::system_clock::now().time_since_epoch().count(),
                        .data_gen_offset = -10.0f,
                        .atol = 1e-2f,
                        .rtol = 0.08f,
                        .golden_function = ::unit_tests::compute::gold_reduce_hw,
                        .result_shape = result_shape,
                        .math_only_reduce = true,
                        .fp32_dest_acc_en = fp32_dest_acc_en,
                        .dst_full_sync_en = dst_full_sync_en,
                        .math_fidelity = MathFidelity(math_fid)};
                    run_single_core_reduce_program(this->device(), test_config);
                }
            }
        }
    }
}

TEST_F(LLKMeshDeviceSingleCardFixture, TensixComputeReduceWTinyTiles) {
    tt_metal::Tile tile_shape = tt_metal::Tile({TILE_HEIGHT / 2, TILE_WIDTH});
    std::vector<std::uint32_t> shape = {1, 1, 1 * tile_shape.get_tile_shape()[0], 13 * tile_shape.get_tile_shape()[1]};
    std::vector<std::uint32_t> result_shape = {shape[0], shape[1], shape[2], tile_shape.get_tile_shape()[1]};
    for (std::uint8_t math_fid = std::uint8_t(MathFidelity::LoFi); math_fid <= std::uint8_t(MathFidelity::HiFi4);
         math_fid++) {
        // MathFidelity : {0, 2, 3, 4}; so skip value 1
        if (math_fid == 1) {
            continue;
        }
        // Quasar's first fidelity phase covers Float16_b in full
        if (this->arch_ == tt::ARCH::QUASAR && math_fid != std::uint8_t(MathFidelity::LoFi)) {
            continue;
        }
        for (std::uint8_t reduce_type = std::uint8_t(ReduceType::SUM); reduce_type <= std::uint8_t(ReduceType::MAX);
             reduce_type++) {
            for (bool fp32_dest_acc_en : {true, false}) {
                for (bool dst_full_sync_en : {true, false}) {
                    if (this->arch_ == tt::ARCH::QUASAR &&
                        !(!fp32_dest_acc_en && !dst_full_sync_en && reduce_type == ReduceType::AVG &&
                          math_fid == std::uint8_t(MathFidelity::LoFi))) {
                        // TODO (#38092): Remove when we can run back to back tests on Quasar
                        continue;
                    }
                    ReduceConfig test_config = {
                        .tile_shape = tile_shape,
                        .shape = shape,
                        .reduce_dim = ReduceDim::W,
                        .reduce_type = ReduceType(reduce_type),
                        .data_gen_rand_max = 0.0f,
                        .data_gen_seed = std::chrono::system_clock::now().time_since_epoch().count(),
                        .data_gen_offset = 1.0f,
                        .atol = 1e-2f,
                        .rtol = 0.08f,
                        .golden_function = ::unit_tests::compute::gold_reduce_w,
                        .result_shape = result_shape,
                        .fp32_dest_acc_en = fp32_dest_acc_en,
                        .dst_full_sync_en = dst_full_sync_en,
                        .math_fidelity = MathFidelity(math_fid),
                    };
                    run_single_core_reduce_program(this->device(), test_config);
                }
            }
        }
    }
}

// Quasar-only: MxFp4 column-reduce (SUM) via GAPOOL with the reader's Float16_b scaler, so it runs the
// plain MxFp4 -> Float16_b path; TensixComputeReduceColumnMxFp4X2 below covers the 2x-packed path, which
// also needs an MxFp4 scaler. Only the
// column (H) reduce is valid for MxFp4_2x: it issues GAPOOLs, the only op_mmul-family op (with
// MVMUL/MVMULDI) that reads the 2x-packed SrcA correctly. Row/Scalar reduce commit per-face
// results via ELWADDDI (not op_mmul), which reads MxFp4_2x SrcA as zero.
TEST_F(LLKQuasarMeshDeviceSingleCardFixture, TensixComputeReduceColumnMxFp4) {
    if (MetalContext::instance().get_cluster().get_quasar_ip_variant() == tt::IpVariant::TRINITY) {
        GTEST_SKIP() << "MxFp4_2x register formats do not exist on Trinity";
    }
    ReduceConfig test_config = {
        .shape = {1, 1, TILE_HEIGHT, TILE_WIDTH},
        .reduce_dim = ReduceDim::H,
        .reduce_type = ReduceType::SUM,
        // Broad signed stimulus spanning MxFp4's full E2M1 element grid: uniform [-6, 6), so the
        // test exercises the sign bit and the largest representable element magnitude (6.0).
        // (create_random_vector_of_bfloat16 generates U(0, rand_max) + offset.)
        .data_gen_rand_max = 12.0f,
        .data_gen_seed = 1234,
        .data_gen_offset = -6.0f,
        .atol = 0.1f,
        .rtol = 0.1f,
        .golden_function = ::unit_tests::compute::gold_reduce_h,
        .result_shape = {1, 1, TILE_HEIGHT, TILE_WIDTH},
        // Quasar's first fidelity phase covers the Float16_b operands in full
        .math_fidelity = MathFidelity::LoFi,
        // Plain MxFp4 path: the reader's scaler is Float16_b (see the comment above the test)
        .input_format = tt::DataFormat::MxFp4,
    };
    run_single_core_reduce_program(this->device(), test_config);
}

// Quasar-only, Compute API pairing (reduce_init -> llk_unpack_AB_reduce_init and llk_math_reduce_init, both with
// col_tile_bank): a full Float16_b tile column-reduced with a Float16_b scaler, 32-bit Dest, at HiFi4 and HiFi3. Both CBs are Float16_b,
// so kernel_table_has_low_mantissa() is false and reduce_tile_bank<..., true>() folds to false at compile time. These two tests
// therefore show that the gate compiles out and the per-face path is kept; they do not instantiate the column tile-bank branch or the
// reduce_col_multi_phase fallback. The result is checked against gold_reduce_h. One config per test: Quasar cannot run back to back
// configs in one process (#38092).
void run_quasar_column_float16b_fp32_dest(distributed::MeshDevice& mesh_device, ReduceType reduce_type, MathFidelity fidelity) {
    ReduceConfig test_config = {
        .shape = {1, 1, TILE_HEIGHT, TILE_WIDTH},
        .reduce_dim = ReduceDim::H,
        .reduce_type = reduce_type,
        .data_gen_rand_max = 10.0f,
        .data_gen_seed = 1234,
        .data_gen_offset = -10.0f,
        .atol = 1e-2f,
        .rtol = 0.08f,
        .golden_function = ::unit_tests::compute::gold_reduce_h,
        .result_shape = {1, 1, TILE_HEIGHT, TILE_WIDTH},
        .fp32_dest_acc_en = true,
        .math_fidelity = fidelity,
    };
    run_single_core_reduce_program(mesh_device, test_config);
}

TEST_F(LLKQuasarMeshDeviceSingleCardFixture, TensixComputeReduceColumnSumFloat16bHiFi4Fp32Dest) {
    run_quasar_column_float16b_fp32_dest(this->device(), ReduceType::SUM, MathFidelity::HiFi4);
}

TEST_F(LLKQuasarMeshDeviceSingleCardFixture, TensixComputeReduceColumnAvgFloat16bHiFi3Fp32Dest) {
    run_quasar_column_float16b_fp32_dest(this->device(), ReduceType::AVG, MathFidelity::HiFi3);
}

// Quasar-only: MxFp4 column-reduce (SUM) with an MxFp4 scaler, which runs the 2x-packed src-register
// format (both operands MxFp4), then an ordinary add on the same buffers to check that reduce_uninit
// restores both unpackers and the ALU. The metal-layer counterpart of the LLK test_reduce_mxfp4_2x_gapool_quasar
// python test (which drives the LLK directly, not the llk_api init/uninit), for SUM with 16- and 32-bit Dest.
// AVG takes the same GAPOOL path with a different scaler value, so SUM covers it.
TEST_F(LLKQuasarMeshDeviceSingleCardFixture, TensixComputeReduceColumnMxFp4X2) {
    if (MetalContext::instance().get_cluster().get_quasar_ip_variant() == tt::IpVariant::TRINITY) {
        GTEST_SKIP() << "MxFp4_2x register formats do not exist on Trinity";
    }
    run_single_core_reduce_h_mxfp4_2x_then_add(this->device(), /*fp32_dest_acc_en=*/false);
}

TEST_F(LLKQuasarMeshDeviceSingleCardFixture, TensixComputeReduceColumnMxFp4X2Fp32Dest) {
    if (MetalContext::instance().get_cluster().get_quasar_ip_variant() == tt::IpVariant::TRINITY) {
        GTEST_SKIP() << "MxFp4_2x register formats do not exist on Trinity";
    }
    run_single_core_reduce_h_mxfp4_2x_then_add(this->device(), /*fp32_dest_acc_en=*/true);
}

// ============================================================================
// Id-free (2.0) reduce, validated against the gold_reduce_h/w/hw host goldens (not a legacy kernel). Single
// Float16_b data tile in c_0, a broadcast-scaler tile (scalar 1.0) in c_1, reduced -> c_16. The 2.0 kernel's
// ReduceDim maps to the golden as: REDUCE_SCALAR -> gold_reduce_hw, REDUCE_ROW -> gold_reduce_w,
// REDUCE_COL -> gold_reduce_h. scaler 1.0 (survives the HW double-apply since 1.0^2 == 1.0). Runs on Blackhole.
// ============================================================================
namespace {
// Build the reduce broadcast-scaler tile (matches generate_bcast_scaler in reader_unary_8bank_2_0.cpp):
// a 32x32 bf16 tile, zero everywhere except the first 16 datums of each of the 4 faces = `scalar`.
std::vector<std::uint32_t> make_reduce_scaler_tile(float scalar) {
    std::vector<std::uint16_t> datums(1024, 0);
    const std::uint16_t packed = static_cast<std::uint16_t>(std::bit_cast<std::uint32_t>(scalar) >> 16);
    for (int k = 0; k < 4; ++k) {
        for (int j = 0; j < 16; ++j) {
            datums[k * 256 + j] = packed;
        }
    }
    return u32_from_u16_vector(datums);
}

// Compare a reduce device result against the gold_reduce_* golden, scaler 1.0. shape is the NCHW tensor shape
// (C tiles are reduced independently, matching reduce_block's N-in/N-out per-tile semantics).
void expect_reduce_matches_golden(
    const std::vector<std::uint32_t>& result,
    const std::vector<std::uint32_t>& data_src,
    const std::function<std::vector<std::uint16_t>(
        const std::vector<std::uint16_t>&, const std::vector<std::uint32_t>&, float, std::uint8_t, bool)>& golden_fn,
    std::uint8_t red_type,
    const std::vector<std::uint32_t>& shape = {1, 1, 32, 32}) {
    auto src_linear = convert_layout<std::uint16_t>(
        u16_from_u32_vector(data_src),
        shape,
        TensorLayoutType::TILED_NFACES,
        TensorLayoutType::LIN_ROW_MAJOR,
        PhysicalSize{32, 32});
    auto gold_lin = golden_fn(src_linear, shape, /*scaler=*/1.0f, red_type, /*zeropad=*/true);
    auto gold_tiled = u32_from_u16_vector(convert_layout<std::uint16_t>(
        gold_lin, shape, TensorLayoutType::LIN_ROW_MAJOR, TensorLayoutType::TILED_NFACES, PhysicalSize{32, 32}));

    EXPECT_EQ(gold_tiled.size(), result.size());
    int argfail = -1;
    auto cmp = [](float a, float b) {
        float maxabs = fmaxf(fabsf(a), fabsf(b));
        float absdiff = fabsf(a - b);
        return (absdiff <= 0.1f) || (absdiff <= 0.1f * maxabs);
    };
    bool pass = packed_uint32_t_vector_comparison(result, gold_tiled, cmp, &argfail);
    if (!pass) {
        log_error(LogTest, "Reduce golden mismatch at position {}", argfail);
    }
    EXPECT_TRUE(pass);
}

// Kernel-side ckernel enum numeric values passed to the fused reduce_2_0.cpp as get_compile_time_arg_val(1)
// (PoolType) / (2) (ReduceDim). PoolType: SUM=0, MAX=2. ReduceDim: REDUCE_ROW=0, REDUCE_COL=1, REDUCE_SCALAR=2.
constexpr std::uint32_t kPoolSum = 0;
constexpr std::uint32_t kPoolMax = 2;
constexpr std::uint32_t kReduceRow = 0;
constexpr std::uint32_t kReduceCol = 1;
constexpr std::uint32_t kReduceScalar = 2;

std::vector<std::uint32_t> run_reduce_idfree(
    distributed::MeshDevice& md, const std::vector<std::uint32_t>& data, std::uint32_t pool, std::uint32_t dim) {
    auto scaler = make_reduce_scaler_tile(1.0f);
    return unit_tests::llk::single_core::run_binary(
        md,
        data,
        scaler,
        /*num_tiles=*/1,
        "tests/tt_metal/tt_metal/test_kernels/compute/reduce_2_0.cpp",
        /*compute_defines=*/{},
        /*cb_depth_tiles=*/1,
        /*out_tiles=*/1,
        /*extra_compile_args=*/{pool, dim});
}
}  // namespace

TEST_F(LLKBlackholeSingleCardFixture, TensixReduceScalarSumIdFreeGolden) {
    auto data = create_random_vector_of_bfloat16(
        tt::tile_size(tt::DataFormat::Float16_b), /*rand_max_float=*/20, /*seed=*/42, /*offset=*/-10.0f);
    auto result = run_reduce_idfree(this->device(), data, kPoolSum, kReduceScalar);
    expect_reduce_matches_golden(result, data, ::unit_tests::compute::gold_reduce_hw, /*red_type=*/0);
}

TEST_F(LLKBlackholeSingleCardFixture, TensixReduceRowSumIdFreeGolden) {
    auto data = create_random_vector_of_bfloat16(
        tt::tile_size(tt::DataFormat::Float16_b), /*rand_max_float=*/20, /*seed=*/42, /*offset=*/-10.0f);
    auto result = run_reduce_idfree(this->device(), data, kPoolSum, kReduceRow);
    expect_reduce_matches_golden(result, data, ::unit_tests::compute::gold_reduce_w, /*red_type=*/0);
}

TEST_F(LLKBlackholeSingleCardFixture, TensixReduceColSumIdFreeGolden) {
    auto data = create_random_vector_of_bfloat16(
        tt::tile_size(tt::DataFormat::Float16_b), /*rand_max_float=*/20, /*seed=*/42, /*offset=*/-10.0f);
    auto result = run_reduce_idfree(this->device(), data, kPoolSum, kReduceCol);
    expect_reduce_matches_golden(result, data, ::unit_tests::compute::gold_reduce_h, /*red_type=*/0);
}

TEST_F(LLKBlackholeSingleCardFixture, TensixReduceScalarMaxIdFreeGolden) {
    auto data = create_random_vector_of_bfloat16(
        tt::tile_size(tt::DataFormat::Float16_b), /*rand_max_float=*/20, /*seed=*/42, /*offset=*/-10.0f);
    auto result = run_reduce_idfree(this->device(), data, kPoolMax, kReduceScalar);
    expect_reduce_matches_golden(result, data, ::unit_tests::compute::gold_reduce_hw, /*red_type=*/2);
}

// reduce_block: N data tiles -> N output tiles, each output = REDUCE_SCALAR SUM of the matching input tile.
// Modeled as a {1, N, 32, 32} HW reduce (each C tile reduced independently). scaler tile 0 in c_1.
TEST_F(LLKBlackholeSingleCardFixture, TensixReduceBlockIdFreeGolden) {
    constexpr std::uint32_t num_tiles = 4;
    auto data = create_random_vector_of_bfloat16(
        tt::tile_size(tt::DataFormat::Float16_b) * num_tiles, /*rand_max_float=*/20, /*seed=*/42, /*offset=*/-10.0f);
    // c_1 holds num_tiles tiles; reduce_block uses scaler tile 0. Fill every slot with the 1.0 scaler tile.
    auto scaler_tile = make_reduce_scaler_tile(1.0f);
    std::vector<std::uint32_t> scaler;
    for (std::uint32_t i = 0; i < num_tiles; ++i) {
        scaler.insert(scaler.end(), scaler_tile.begin(), scaler_tile.end());
    }
    auto result = unit_tests::llk::single_core::run_binary(
        this->device(),
        data,
        scaler,
        num_tiles,
        "tests/tt_metal/tt_metal/test_kernels/compute/reduce_block_2_0.cpp",
        /*compute_defines=*/{},
        /*cb_depth_tiles=*/num_tiles,
        /*out_tiles=*/num_tiles);
    expect_reduce_matches_golden(
        result, data, ::unit_tests::compute::gold_reduce_hw, /*red_type=*/0, /*shape=*/{1, num_tiles, 32, 32});
}

TEST_F(LLKQuasarMeshDeviceSingleCardFixture, TensixComputeReduceRowInt8AroundBf16CopyOn32BitDest) {
    ASSERT_TRUE(
        unit_tests::compute::reduce::single_tile_reduce_row_int8_around_bf16_copy_quasar(*this->devices_.at(0)));
}

}  // namespace tt::tt_metal
