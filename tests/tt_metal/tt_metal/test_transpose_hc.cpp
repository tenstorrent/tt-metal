// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt_stl/reflection.hpp>
#include "common/device_fixture.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-metalium/data_formats/tilize_utils.hpp>
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "impl/program/program_impl.hpp"
#include "test_gold_impls.hpp"
#include "impl/data_format/bfloat16_utils.hpp"

using namespace tt;
using namespace tt::tt_metal;

// Flat 2D UINT32 page layout: one DRAM page per tile. The element type is UINT32 only so DRAM exposes raw tile-paged
// storage; the kernels still operate on bfloat16 tiles.
// Named namespace so helper names cannot collide with other tests in the unity build.
namespace test_transpose_hc_ns {

static TensorSpec make_flat_dram_tensor_spec(uint32_t entry_size, uint32_t total_entries) {
    const uint32_t entry_size_words = entry_size / sizeof(uint32_t);
    auto page_config = PageConfig(Layout::ROW_MAJOR);
    auto memory_config = MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
    auto tensor_layout = TensorLayout(DataType::UINT32, page_config, memory_config);
    return TensorSpec(Shape{total_entries, entry_size_words}, tensor_layout);
}

// Wormhole/Blackhole pick the processor/noc through config_1xx; Quasar ignores it and runs the DFB with explicit sync.
static DataMovementHardwareConfig make_dm_config(tt::ARCH arch, DataMovementProcessor processor, NOC noc) {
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

TEST_F(UnitMeshFixture, TransposeHC) {
    auto& mesh_device = this->device();
    const NodeCoord node{0, 0};

    constexpr uint32_t subtile_elements = 16U;
    constexpr uint32_t subtile_line_bytes = subtile_elements * 2U;
    constexpr uint32_t tile_elements = 32U;
    constexpr uint32_t tile_size = tile_elements * tile_elements;

    const std::vector<uint32_t> shape = {2U, tile_elements * 3U, tile_elements * 5U, tile_elements * 2U};
    const uint32_t num_elements =
        std::accumulate(std::cbegin(shape), std::cend(shape), 1U, [](const uint32_t left, const uint32_t right) {
            return left * right;
        });
    const uint32_t num_tensor_tiles = num_elements / tile_size;

    const uint32_t single_tile_bytes = 2U * tile_size;
    const uint32_t dram_buffer_bytes = single_tile_bytes * num_tensor_tiles;

    // One DRAM page per tile (the multibank layout of the original test).
    auto src0_tensor =
        MeshTensor::allocate_on_device(mesh_device, make_flat_dram_tensor_spec(single_tile_bytes, num_tensor_tiles));
    auto dst_tensor =
        MeshTensor::allocate_on_device(mesh_device, make_flat_dram_tensor_spec(single_tile_bytes, num_tensor_tiles));
    const uint32_t alignment = dst_tensor.mesh_buffer().get_reference_buffer()->alignment();
    const bool misaligned = alignment > subtile_line_bytes;

    const DFBSpecName INPUT_DFB{"input_dfb"};
    const DFBSpecName OUTPUT_DFB{"output_dfb"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    const TensorParamName SRC_TENSOR{"src_tensor"};
    const TensorParamName DST_TENSOR{"dst_tensor"};
    const ScratchpadSpecName SCRATCH{"scratch"};

    const uint32_t num_buffer_tiles = 2U;
    DataflowBufferSpec input_dfb_spec{
        .unique_id = INPUT_DFB,
        .entry_size = single_tile_bytes,
        .num_entries = num_buffer_tiles,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };
    DataflowBufferSpec output_dfb_spec{
        .unique_id = OUTPUT_DFB,
        .entry_size = single_tile_bytes,
        .num_entries = num_buffer_tiles,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };

    const uint32_t W = shape[3U], H = shape[2U], C = shape[1U], N = shape[0U];
    const uint32_t HW = H * W;
    const uint32_t CHW = C * H * W;

    KernelSpec reader_spec{
        .unique_id = READER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/transpose_hc_8bank.cpp",
        .num_threads = 1,
        .dfb_bindings = {ProducerOf(INPUT_DFB, "out")},
        .tensor_bindings = {{.tensor_parameter_name = SRC_TENSOR, .accessor_name = "src_tensor"}},
        .compile_time_args = {{"alignment", alignment}},
        .runtime_arg_schema = {.runtime_arg_names = {"W", "H", "C", "HW", "N", "CHW"}},
        .hw_config = make_dm_config(mesh_device.arch(), DataMovementProcessor::RISCV_1, NOC::RISCV_1_default),
    };
    ProgramSpec spec{
        .name = "transpose_hc",
        .dataflow_buffers = {input_dfb_spec, output_dfb_spec},
        .tensor_parameters =
            {
                {.unique_id = SRC_TENSOR, .spec = src0_tensor.tensor_spec()},
                {.unique_id = DST_TENSOR, .spec = dst_tensor.tensor_spec()},
            },
    };
    if (misaligned) {
        // Intermediate L1 buffer the reader uses to realign DRAM reads when the DRAM alignment exceeds a subtile line.
        reader_spec.compiler_options.defines.emplace("MISALIGNED_SCRATCH", "1");
        reader_spec.scratchpad_bindings.push_back(
            KernelSpec::ScratchpadBinding{.scratchpad_spec_name = SCRATCH, .accessor_name = "scratch"});
        spec.scratchpads = {ScratchpadSpec{.unique_id = SCRATCH, .size_per_node = alignment}};
    }

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary_8bank_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(OUTPUT_DFB, "in")},
        .tensor_bindings = {{.tensor_parameter_name = DST_TENSOR, .accessor_name = "dst_tensor"}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_tiles"}},
        .hw_config = make_dm_config(mesh_device.arch(), DataMovementProcessor::RISCV_0, NOC::RISCV_0_default),
    };

    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_copy_2_0.cpp",
        .num_threads = 1,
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
        .compile_time_args = {{"per_core_tile_cnt", num_tensor_tiles}},
        .hw_config = ComputeHardwareConfig{},
    };

    spec.kernels = {reader_spec, writer_spec, compute_spec};
    spec.work_units = {{.name = "main", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = node}};

    Program program = Program(mesh_device, spec);

    // Execute
    std::vector<uint32_t> src0_vec = create_random_vector_of_bfloat16(dram_buffer_bytes, 100U, 0x1234);
    auto src_4f_16 = u16_from_u32_vector(src0_vec);
    slow_dispatch::WriteToBuffer(src0_tensor.mesh_buffer(), src0_vec);

    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = READER,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(node, {{"W", W}, {"H", H}, {"C", C}, {"HW", HW}, {"N", N}, {"CHW", CHW}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"num_tiles", num_tensor_tiles}}),
        },
        ProgramRunArgs::KernelRunArgs{.kernel = COMPUTE},
    };
    params.tensor_args = {
        {SRC_TENSOR, ProgramRunArgs::TensorArgument{src0_tensor}},
        {DST_TENSOR, ProgramRunArgs::TensorArgument{dst_tensor}},
    };
    program.set_program_run_args(params);

    LaunchProgram(mesh_device, std::move(program));

    std::vector<uint32_t> result_vec;
    slow_dispatch::ReadFromBuffer(dst_tensor.mesh_buffer(), result_vec);

    // Validation
    auto comparison_function = [](float a, float b) {
        const float rtol{0.001f};
        const float atol{1e-3f};
        const float maxabs{std::fmaxf(std::abs(a), std::abs(b))};
        float absdiff{std::abs(a - b)};
        return (absdiff <= atol) || (absdiff < rtol * maxabs);
    };

    std::vector<uint16_t> src_linear =
        convert_layout<uint16_t>(src_4f_16, shape, TensorLayoutType::TILED_NFACES, TensorLayoutType::LIN_ROW_MAJOR);
    std::vector<uint16_t> gold_reduced = gold_transpose_hc(src_linear, shape);

    std::vector<uint32_t> shapeR = {shape[0U], shape[2U], shape[1U], shape[3U]};
    const auto gold_16_4f =
        convert_layout<uint16_t>(gold_reduced, shapeR, TensorLayoutType::LIN_ROW_MAJOR, TensorLayoutType::TILED_NFACES);
    const auto gold_4f_u32 = u32_from_u16_vector(gold_16_4f);

    int argfail = -1;
    bool pass = packed_uint32_t_vector_comparison(result_vec, gold_4f_u32, comparison_function, &argfail);
    EXPECT_TRUE(pass) << "Failure position=" << argfail;
}

}  // namespace test_transpose_hc_ns
