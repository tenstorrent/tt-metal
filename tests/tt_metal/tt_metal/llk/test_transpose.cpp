// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <bit>
#include <fmt/base.h>
#include <gtest/gtest.h>
#include <cmath>
#include <cstdint>
#include <iterator>
#include <random>
#include <sys/types.h>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/data_formats/tilize_utils.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include "impl/program/program_impl.hpp"
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include <tt_stl/assert.hpp>
#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include "llk_device_fixture.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include "hostdevcommon/kernel_structs.h"
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt_stl/span.hpp>
#include "test_golden_impls.hpp"
#include <tt-metalium/data_formats/data_format.hpp>
#include "tt_metal/test_utils/df/float32.hpp"
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include "impl/data_format/bfloat16_utils.hpp"
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "single_core_compute_runners.hpp"

namespace tt::tt_metal {

using std::vector;
using namespace tt;
using namespace tt::test_utils;
using namespace tt::test_utils::df;

namespace unit_tests::compute::transpose {

enum TransposeType : std::uint8_t { WH = 0 };

struct TransposeConfig {
    bool short_init;
    bool transpose_dest;
    std::uint32_t single_tile_size;
    std::vector<std::uint32_t> shape;
    TransposeType transpose_type;
    tt::DataFormat data_format = tt::DataFormat::Float16_b;
    bool dst_full_sync_en = false;
    bool unpack_to_dest = false;
    bool reconfig_srca = false;
    // Whether to use a 32-bit dest register for a 16-bit data_format.
    bool force_32_bit_dest = false;
    // When set, the compute kernel passes an extra DFB of this format (STARTUP_SRCB_DFB) to
    // compute_kernel_hw_startup as the SrcB operand. The kernel never reads or writes that DFB. This covers
    // the case in #69319, where the format of an unused SrcB operand makes the unpack of the input DFB fail.
    std::optional<tt::DataFormat> startup_srcb_format = std::nullopt;
};

// Tiled dimensions derived from a 4-D NCHW tensor shape, with shared validation.
struct TransposeDims {
    std::uint32_t W;
    std::uint32_t H;
    std::uint32_t NC;
    std::uint32_t Wt;
    std::uint32_t Ht;
    std::uint32_t num_tensor_tiles;
};

static TransposeDims compute_and_validate_transpose_dims(const std::vector<std::uint32_t>& shape) {
    TT_FATAL(shape.size() == 4, "Error");
    const std::uint32_t W = shape[3];
    const std::uint32_t H = shape[2];
    const std::uint32_t NC = shape[1] * shape[0];
    TT_FATAL(W % 32 == 0 && H % 32 == 0, "Error");
    TT_FATAL(H > 0 && W > 0 && NC > 0, "Error");
    const std::uint32_t Wt = W / 32;
    // size of DST register, with unary r/w this currently only works if the entire Wt fits into DST for reduce
    TT_FATAL(Wt <= 16, "Error");
    const std::uint32_t Ht = H / 32;
    return TransposeDims{
        .W = W,
        .H = H,
        .NC = NC,
        .Wt = Wt,
        .Ht = Ht,
        .num_tensor_tiles = NC * H * W / (32 * 32),
    };
}

// Validate a WH-transpose device result against a CPU golden for any tested data format.
// 16-bit (bfloat16) packs two datums per uint32 and goes through format conversions, so it uses a
// tolerant float compare. 32-bit formats (Float32/Int32) are exact, lossless data movement, so they
// use an exact word compare.
void validate_transpose_wh(
    const std::vector<std::uint32_t>& src_vec,
    const std::vector<std::uint32_t>& shape,
    const std::vector<std::uint32_t>& result_vec,
    tt::DataFormat data_format) {
    TT_FATAL(shape.size() == 4, "Error");
    const vector<std::uint32_t> shapeR{shape[0], shape[1], shape[3], shape[2]};

    bool pass = false;
    int argfail = -1;
    if (tt::datum_size(data_format) == sizeof(std::uint32_t)) {
        // 32-bit datum: one uint32 per element, exact compare.
        auto src_linear = convert_layout<std::uint32_t>(
            src_vec, shape, TensorLayoutType::TILED_NFACES, TensorLayoutType::LIN_ROW_MAJOR);
        auto gold_lin = ::unit_tests::compute::gold_transpose_wh(src_linear, shape);
        auto gold_tiled = convert_layout<std::uint32_t>(
            gold_lin, shapeR, TensorLayoutType::LIN_ROW_MAJOR, TensorLayoutType::TILED_NFACES);

        ASSERT_EQ(result_vec.size(), gold_tiled.size());
        const auto res_it = std::mismatch(result_vec.begin(), result_vec.end(), gold_tiled.begin()).first;
        pass = (res_it == result_vec.end());
        if (!pass) {
            argfail = static_cast<int>(std::distance(result_vec.begin(), res_it));
        }
    } else {
        // 16-bit datum (bfloat16): two datums packed per uint32, tolerant float compare.
        auto comparison_function = [](float a, float b) {
            const float rtol = 0.02f;
            const float atol = 1e-3f;
            const float absdiff = fabsf(a - b);
            return (absdiff <= atol) || (absdiff < rtol * fmaxf(fabsf(a), fabsf(b)));
        };
        auto src_linear = convert_layout<std::uint16_t>(
            u16_from_u32_vector(src_vec), shape, TensorLayoutType::TILED_NFACES, TensorLayoutType::LIN_ROW_MAJOR);
        auto gold_lin = ::unit_tests::compute::gold_transpose_wh(src_linear, shape);
        auto gold_tiled = u32_from_u16_vector(convert_layout<std::uint16_t>(
            gold_lin, shapeR, TensorLayoutType::LIN_ROW_MAJOR, TensorLayoutType::TILED_NFACES));

        pass = packed_uint32_t_vector_comparison(result_vec, gold_tiled, comparison_function, &argfail);
    }

    if (!pass) {
        log_error(LogTest, "Transpose WH mismatch at position {}", argfail);
    }
    EXPECT_TRUE(pass);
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

void run_single_core_transpose(distributed::MeshDevice& mesh_device, const TransposeConfig& test_config) {
    const NodeCoord node{0, 0};

    const TransposeDims dims = compute_and_validate_transpose_dims(test_config.shape);
    const std::uint32_t NC = dims.NC, Wt = dims.Wt, Ht = dims.Ht, num_tensor_tiles = dims.num_tensor_tiles;

    std::uint32_t dram_buffer_size = test_config.single_tile_size * num_tensor_tiles;

    auto in_tensor = MeshTensor::allocate_on_device(
        mesh_device, make_flat_dram_tensor_spec(test_config.single_tile_size, num_tensor_tiles));
    auto out_tensor = MeshTensor::allocate_on_device(
        mesh_device, make_flat_dram_tensor_spec(test_config.single_tile_size, num_tensor_tiles));

    constexpr std::uint32_t num_buffer_tiles = 32;
    constexpr std::uint32_t num_output_buffer_tiles = 32;

    const DFBSpecName INPUT_DFB{"input_dfb"};
    const DFBSpecName OUTPUT_DFB{"output_dfb"};
    const DFBSpecName STARTUP_SRCB_DFB{"startup_srcb_dfb"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    const TensorParamName IN_TENSOR{"in_tensor"};
    const TensorParamName OUT_TENSOR{"out_tensor"};

    DataflowBufferSpec input_dfb_spec{
        .unique_id = INPUT_DFB,
        .entry_size = test_config.single_tile_size,
        .num_entries = num_buffer_tiles,
        .data_format_metadata = test_config.data_format,
    };
    DataflowBufferSpec output_dfb_spec{
        .unique_id = OUTPUT_DFB,
        .entry_size = test_config.single_tile_size,
        .num_entries = num_output_buffer_tiles,
        .data_format_metadata = test_config.data_format,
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
        .source =

            "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_unary_transpose_wh_8bank.cpp",
        .num_threads = 1,
        .dfb_bindings = {ProducerOf(INPUT_DFB, "out")},
        .tensor_bindings = {{.tensor_parameter_name = IN_TENSOR, .accessor_name = "src_tensor"}},
        .runtime_arg_schema = {.runtime_arg_names = {"N", "Ht", "Wt", "HtWt"}},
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
        .dfb_bindings = {ConsumerOf(OUTPUT_DFB, "in")},
        .tensor_bindings = {{.tensor_parameter_name = OUT_TENSOR, .accessor_name = "dst_tensor"}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_tiles"}},
        .hw_config = writer_hw_config,
    };

    KernelSpec::CompilerOptions::Defines compute_defines;
    if (test_config.short_init) {
        compute_defines.emplace("SHORT_INIT", "1");
    }
    if (test_config.reconfig_srca) {
        compute_defines.emplace("RECONFIG_SRCA", "1");
    }
    if (test_config.startup_srcb_format.has_value()) {
        compute_defines.emplace("STARTUP_SRCB", "1");
    }

    const char* compute_kernel_path = test_config.transpose_dest
                                          ? "tests/tt_metal/tt_metal/test_kernels/compute/transpose_wh_dest.cpp"
                                          : "tests/tt_metal/tt_metal/test_kernels/compute/transpose_wh.cpp";

    // Enable 32-bit dest accumulate for the 32-bit formats (Float32/Int32); the compute kernel forwards
    // DST_ACCUM_MODE as the transpose-dest EN_32BIT_DEST template arg, so the two must agree.
    const bool fp32_dest_acc_en =
        test_config.force_32_bit_dest ||
        (test_config.data_format == tt::DataFormat::Float32 || test_config.data_format == tt::DataFormat::Int32);
    ComputeHardwareConfig compute_hw_config;
    ComputeHardwareConfig::ComputeUnpackModes unpack_modes{};
    if (test_config.unpack_to_dest) {
        unpack_modes = {{INPUT_DFB, tt::tt_metal::UnpackMode::UnpackToDest}};
    }
    compute_hw_config = ComputeHardwareConfig{
        .enable_32_bit_dest = fp32_dest_acc_en,
        .double_buffer_dest = !test_config.dst_full_sync_en,
        .unpack_modes = unpack_modes,
    };
    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = compute_kernel_path,
        .num_threads = 1,
        .compiler_options = {.defines = compute_defines},
        .dfb_bindings =
            {{
                 .dfb_spec_name = INPUT_DFB,
                 .accessor_name = "in",
                 .endpoint_type = DFBEndpointType::CONSUMER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             },
             {
                 .dfb_spec_name = OUTPUT_DFB,
                 .accessor_name = "out",
                 .endpoint_type = DFBEndpointType::PRODUCER,
                 .access_pattern = DFBAccessPattern::STRIDED,
             }},
        .compile_time_args = {{"NHtWt", Ht * Wt * NC}},
        .hw_config = compute_hw_config,
    };

    std::vector<DataflowBufferSpec> dfb_specs = {input_dfb_spec, output_dfb_spec};
    if (test_config.startup_srcb_format.has_value()) {
        // The compute kernel is the only kernel bound to this DFB, at both endpoints, and never touches it.
        const tt::DataFormat srcb_format = test_config.startup_srcb_format.value();
        dfb_specs.push_back(DataflowBufferSpec{
            .unique_id = STARTUP_SRCB_DFB,
            .entry_size = tt::tile_size(srcb_format),
            .num_entries = 1,
            .data_format_metadata = srcb_format,
        });
        for (const auto endpoint_type : {DFBEndpointType::PRODUCER, DFBEndpointType::CONSUMER}) {
            compute_spec.dfb_bindings.push_back({
                .dfb_spec_name = STARTUP_SRCB_DFB,
                .accessor_name = "startup_srcb",
                .endpoint_type = endpoint_type,
                .access_pattern = DFBAccessPattern::STRIDED,
            });
        }
    }

    WorkUnitSpec wu{
        .name = "main",
        .kernels = {READER, WRITER, COMPUTE},
        .target_nodes = node,
    };

    ProgramSpec spec{
        .name = "transpose_wh",
        .kernels = {reader_spec, writer_spec, compute_spec},
        .dataflow_buffers = dfb_specs,
        .tensor_parameters =
            {
                {.unique_id = IN_TENSOR, .spec = in_tensor.tensor_spec()},
                {.unique_id = OUT_TENSOR, .spec = out_tensor.tensor_spec()},
            },
        .work_units = {wu},
    };

    Program program(mesh_device, spec);

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = READER,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(node, {{"N", NC}, {"Ht", Ht}, {"Wt", Wt}, {"HtWt", Ht * Wt}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"num_tiles", num_tensor_tiles}}),
        },
        ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
    };
    params.tensor_args = {
        {IN_TENSOR, ProgramRunArgs::TensorArgument{in_tensor}},
        {OUT_TENSOR, ProgramRunArgs::TensorArgument{out_tensor}},
    };
    program.set_program_run_args(params);

    // Fixed seed so each test produces a repeatable input vector across runs.
    constexpr std::uint32_t kRandomSeed = 0x1234;
    vector<std::uint32_t> src_vec;
    const std::uint32_t n_u32 = dram_buffer_size / sizeof(std::uint32_t);
    // Fill src_vec with seeded random words: `dist` draws values and `convert` reinterprets
    // each draw into its uint32 word representation for the given data format.
    auto fill_random = [&](auto dist, auto convert) {
        src_vec.resize(n_u32);
        std::mt19937 rng(kRandomSeed);
        std::generate(src_vec.begin(), src_vec.end(), [&]() { return convert(dist(rng)); });
    };
    if (test_config.data_format == tt::DataFormat::Float32) {
        fill_random(std::uniform_real_distribution<float>(-100.0f, 100.0f), [](float v) {
            return std::bit_cast<std::uint32_t>(v);
        });
    } else if (test_config.data_format == tt::DataFormat::Int32) {
        fill_random(std::uniform_int_distribution<std::int32_t>(-10000, 10000), [](std::int32_t v) {
            return static_cast<std::uint32_t>(v);
        });
    } else {
        src_vec = create_random_vector_of_bfloat16(dram_buffer_size, 100.0f, kRandomSeed);
    }
    slow_dispatch::WriteToBuffer(in_tensor.mesh_buffer(), src_vec);

    LaunchProgram(mesh_device, std::move(program));

    std::vector<uint32_t> result_vec;
    slow_dispatch::ReadFromBuffer(out_tensor.mesh_buffer(), result_vec);

    const std::uint32_t bytes_per_elem = tt::datum_size(test_config.data_format);
    EXPECT_EQ(result_vec.size(), (dims.NC * dims.H * dims.W * bytes_per_elem) / sizeof(std::uint32_t));

    validate_transpose_wh(src_vec, test_config.shape, result_vec, test_config.data_format);
}

}  // namespace unit_tests::compute::transpose

TEST_F(LLKMeshDeviceFixture, TensixComputeTransposeWH) {
    unit_tests::compute::transpose::TransposeConfig test_config = {
        .short_init = false,
        .transpose_dest = false,
        .single_tile_size = 2 * 1024,
        .shape = {1, 3, 3 * 32 * 1, 4 * 32 * 1},
        .transpose_type = unit_tests::compute::transpose::TransposeType::WH};
    unit_tests::compute::transpose::run_single_core_transpose(*this->devices_.at(0), test_config);
}

TEST_F(LLKMeshDeviceFixture, TensixComputeTransposeWHShortInit) {
    unit_tests::compute::transpose::TransposeConfig test_config = {
        .short_init = true,
        .transpose_dest = false,
        .single_tile_size = 2 * 1024,
        .shape = {1, 3, 3 * 32 * 1, 4 * 32 * 1},
        .transpose_type = unit_tests::compute::transpose::TransposeType::WH};
    unit_tests::compute::transpose::run_single_core_transpose(*this->devices_.at(0), test_config);
}

TEST_F(LLKMeshDeviceFixture, TensixComputeTransposeWHDest) {
    if (MetalContext::instance().get_cluster().arch() == ARCH::QUASAR) {
        GTEST_SKIP() << "TensixComputeTransposeWHDest not implemented for Quasar yet";
    }
    unit_tests::compute::transpose::TransposeConfig test_config = {
        .short_init = false,
        .transpose_dest = true,
        .single_tile_size = 2 * 1024,
        .shape = {1, 3, 3 * 32 * 1, 4 * 32 * 1},
        .transpose_type = unit_tests::compute::transpose::TransposeType::WH};
    unit_tests::compute::transpose::run_single_core_transpose(*this->devices_.at(0), test_config);
}

TEST_F(LLKQuasarMeshDeviceSingleCardFixture, QuasarTransposeWHDestFloat32) {
    // Tests SyncHalf and SyncFull
    for (const bool dst_full_sync_en : {false, true}) {
        SCOPED_TRACE(dst_full_sync_en ? "dst_full_sync_en=true (SyncFull)" : "dst_full_sync_en=false (SyncHalf)");
        unit_tests::compute::transpose::TransposeConfig test_config = {
            .short_init = false,
            .transpose_dest = true,
            .single_tile_size = constants::TILE_HW * sizeof(std::uint32_t),
            .shape = {1, 1, 64, 64},
            .transpose_type = unit_tests::compute::transpose::TransposeType::WH,
            .data_format = tt::DataFormat::Float32,
            .dst_full_sync_en = dst_full_sync_en,
            .unpack_to_dest = true,
        };
        unit_tests::compute::transpose::run_single_core_transpose(this->device(), test_config);
    }
}

TEST_F(LLKQuasarMeshDeviceSingleCardFixture, QuasarTransposeWHFloat32) {
    for (const bool dst_full_sync_en : {false, true}) {
        SCOPED_TRACE(dst_full_sync_en ? "dst_full_sync_en=true (SyncFull)" : "dst_full_sync_en=false (SyncHalf)");
        unit_tests::compute::transpose::TransposeConfig test_config = {
            .short_init = false,
            .transpose_dest = false,
            .single_tile_size = constants::TILE_HW * sizeof(std::uint32_t),
            .shape = {1, 1, 64, 64},
            .transpose_type = unit_tests::compute::transpose::TransposeType::WH,
            .data_format = tt::DataFormat::Float32,
            .dst_full_sync_en = dst_full_sync_en,
            .unpack_to_dest = true,
        };
        unit_tests::compute::transpose::run_single_core_transpose(this->device(), test_config);
    }
}

TEST_F(LLKQuasarMeshDeviceSingleCardFixture, QuasarTransposeWHInt32) {
    for (const bool dst_full_sync_en : {false, true}) {
        SCOPED_TRACE(dst_full_sync_en ? "dst_full_sync_en=true (SyncFull)" : "dst_full_sync_en=false (SyncHalf)");
        unit_tests::compute::transpose::TransposeConfig test_config = {
            .short_init = false,
            .transpose_dest = false,
            .single_tile_size = constants::TILE_HW * sizeof(std::uint32_t),
            .shape = {1, 1, 64, 64},
            .transpose_type = unit_tests::compute::transpose::TransposeType::WH,
            .data_format = tt::DataFormat::Int32,
            .dst_full_sync_en = dst_full_sync_en,
            .unpack_to_dest = true,
        };
        unit_tests::compute::transpose::run_single_core_transpose(this->device(), test_config);
    }
}

// reconfig_data_format_srca on a to-dest DFB; only fails through LLK_ASSERT.
TEST_F(LLKQuasarMeshDeviceSingleCardFixture, QuasarTransposeWHFloat32ReconfigSrcA) {
    for (const bool dst_full_sync_en : {false, true}) {
        SCOPED_TRACE(dst_full_sync_en ? "dst_full_sync_en=true (SyncFull)" : "dst_full_sync_en=false (SyncHalf)");
        unit_tests::compute::transpose::TransposeConfig test_config = {
            .short_init = false,
            .transpose_dest = false,
            .single_tile_size = constants::TILE_HW * sizeof(std::uint32_t),
            .shape = {1, 1, 64, 64},
            .transpose_type = unit_tests::compute::transpose::TransposeType::WH,
            .data_format = tt::DataFormat::Float32,
            .dst_full_sync_en = dst_full_sync_en,
            .unpack_to_dest = true,
            .reconfig_srca = true,
        };
        unit_tests::compute::transpose::run_single_core_transpose(this->device(), test_config);
    }
}

TEST_F(LLKQuasarMeshDeviceSingleCardFixture, QuasarTransposeWHInt32ReconfigSrcA) {
    for (const bool dst_full_sync_en : {false, true}) {
        SCOPED_TRACE(dst_full_sync_en ? "dst_full_sync_en=true (SyncFull)" : "dst_full_sync_en=false (SyncHalf)");
        unit_tests::compute::transpose::TransposeConfig test_config = {
            .short_init = false,
            .transpose_dest = false,
            .single_tile_size = constants::TILE_HW * sizeof(std::uint32_t),
            .shape = {1, 1, 64, 64},
            .transpose_type = unit_tests::compute::transpose::TransposeType::WH,
            .data_format = tt::DataFormat::Int32,
            .dst_full_sync_en = dst_full_sync_en,
            .unpack_to_dest = true,
            .reconfig_srca = true,
        };
        unit_tests::compute::transpose::run_single_core_transpose(this->device(), test_config);
    }
}

// A Float16_b SrcA operand with a 32-bit dest register. The kernel never unpacks the SrcB operand that it gives
// to compute_kernel_hw_startup, and the callers vary only the format of that operand.
static void run_transpose_float16b_32_bit_dest(
    distributed::MeshDevice& mesh_device, const std::optional<tt::DataFormat> startup_srcb_format) {
    unit_tests::compute::transpose::TransposeConfig test_config = {
        .short_init = false,
        .transpose_dest = false,
        .single_tile_size = constants::TILE_HW * sizeof(std::uint16_t),
        .shape = {1, 1, 64, 64},
        .transpose_type = unit_tests::compute::transpose::TransposeType::WH,
        .data_format = tt::DataFormat::Float16_b,
        .force_32_bit_dest = true,
        .startup_srcb_format = startup_srcb_format,
    };
    unit_tests::compute::transpose::run_single_core_transpose(mesh_device, test_config);
}

TEST_F(LLKQuasarMeshDeviceSingleCardFixture, QuasarTransposeWHFloat16b32BitDest) {
    run_transpose_float16b_32_bit_dest(this->device(), std::nullopt);
}

// Disabled because this case fails (#69319): with an Int32 SrcB startup operand, the one-row unpack that the LLK
// issues on unpacker 1 for each SrcA tile reads the Float16_b input DFB with an Int32 output format, which stops
// the run. Enable this test only if the LLK accepts such an operand. If the LLK instead requires a SrcB startup
// operand whose format is valid for the SrcA buffer, this case is not a valid kernel and the test does not apply.
TEST_F(LLKQuasarMeshDeviceSingleCardFixture, DISABLED_QuasarTransposeWHFloat16b32BitDestStartupSrcBInt32) {
    run_transpose_float16b_32_bit_dest(this->device(), tt::DataFormat::Int32);
}

TEST_F(LLKQuasarMeshDeviceSingleCardFixture, QuasarTransposeWHDestFloat16b) {
    // 16-bit dest (EN_32BIT_DEST=false): exercises the implied-math-format-disabled config path.
    // Tests SyncHalf and SyncFull
    for (const bool dst_full_sync_en : {false, true}) {
        SCOPED_TRACE(dst_full_sync_en ? "dst_full_sync_en=true (SyncFull)" : "dst_full_sync_en=false (SyncHalf)");
        unit_tests::compute::transpose::TransposeConfig test_config = {
            .short_init = false,
            .transpose_dest = true,
            .single_tile_size = constants::TILE_HW * sizeof(std::uint16_t),
            .shape = {1, 1, 64, 64},
            .transpose_type = unit_tests::compute::transpose::TransposeType::WH,
            .data_format = tt::DataFormat::Float16_b,
            .dst_full_sync_en = dst_full_sync_en,
            .unpack_to_dest = true,
        };
        unit_tests::compute::transpose::run_single_core_transpose(this->device(), test_config);
    }
}

// ============================================================================
// Id-free (2.0) transpose (WH): per-tile within-tile transpose, tiled c_0 -> tiled c_16. Validated against the
// gold_transpose_wh host golden via the file's validate_transpose_wh helper (packed compare, rtol 0.02).
// Single Float16_b tile ({1,1,32,32}). Runs on Blackhole (BH-only API).
// ============================================================================
TEST_F(LLKBlackholeSingleCardFixture, TensixTransposeIdFreeGolden) {
    constexpr std::uint32_t num_tiles = 1;
    const std::vector<std::uint32_t> shape{1, 1, 32, 32};
    auto src = create_random_vector_of_bfloat16(
        tt::tile_size(tt::DataFormat::Float16_b) * num_tiles, /*rand_max_float=*/100, /*seed=*/0x1234, /*offset=*/0.0f);
    auto result = unit_tests::llk::single_core::run_unary(
        this->device(),
        tt::DataFormat::Float16_b,
        tt::DataFormat::Float16_b,
        src,
        num_tiles,
        /*fp32_dest_acc_en=*/false,
        "tests/tt_metal/tt_metal/test_kernels/compute/transpose_2_0.cpp");
    unit_tests::compute::transpose::validate_transpose_wh(src, shape, result, tt::DataFormat::Float16_b);
}

}  // namespace tt::tt_metal
