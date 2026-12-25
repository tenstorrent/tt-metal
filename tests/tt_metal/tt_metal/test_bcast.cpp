// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <tt_stl/reflection.hpp>
#include "common/device_fixture.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <map>
#include <string>
#include <vector>

#include <tt-metalium/data_formats/bfloat16.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/data_formats/tilize_utils.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/memory/tensor/mesh_tensor.hpp>
#include <tt-logger/tt-logger.hpp>
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "impl/program/program_impl.hpp"
#include "test_gold_impls.hpp"
#include "impl/data_format/bfloat16_utils.hpp"

using std::vector;
using namespace tt;
using namespace tt::constants;
using namespace tt::tt_metal;

// Named (not anonymous) so helper names cannot collide with other tests in the unity build.
namespace test_bcast_ns {

const char* get_reader_name(bool multibank, BcastDim::Enum bcast_dim) {
    TT_FATAL(multibank && "Only multibank is supported correctly.", "Error");
    switch (bcast_dim) {
        case BcastDim::H: return "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_bcast_h_8bank_2_0.cpp";
        case BcastDim::W: return "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_bcast_w_8bank_2_0.cpp";
        case BcastDim::HW: return "tests/tt_metal/tt_metal/test_kernels/dataflow/reader_bcast_hw_8bank_2_0.cpp";
        default: TT_THROW("Unexpected bcast_dim!");
    }
    return "";
}

const char* get_compute_name(BcastDim::Enum bcast_dim) {
    switch (bcast_dim) {
        case BcastDim::H: return "tests/tt_metal/tt_metal/test_kernels/compute/bcast_h_2_0.cpp";
        case BcastDim::W: return "tests/tt_metal/tt_metal/test_kernels/compute/bcast_w_2_0.cpp";
        case BcastDim::HW: return "tests/tt_metal/tt_metal/test_kernels/compute/bcast_hw_2_0.cpp";
        default: TT_THROW("Unexpected bcast_dim!");
    }
    return "";
}

// Flat 2D UINT32 page layout: one DRAM page per tile (the multibank layout of the test). The element type is UINT32
// only so DRAM exposes raw tile-paged storage; the kernels still operate on bfloat16 tiles.
TensorSpec make_flat_dram_tensor_spec(uint32_t entry_size, uint32_t total_entries) {
    const uint32_t entry_size_words = entry_size / sizeof(uint32_t);
    auto page_config = PageConfig(Layout::ROW_MAJOR);
    auto memory_config = MemoryConfig{TensorMemoryLayout::INTERLEAVED, BufferType::DRAM};
    auto tensor_layout = TensorLayout(DataType::UINT32, page_config, memory_config);
    return TensorSpec(Shape{total_entries, entry_size_words}, tensor_layout);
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

const char* bdim_to_log_string[] = {"", "BCAST_H", "BCAST_W", "", "BCAST_HW"};
const char* op_id_to_op_define[] = {"add_tiles_bcast", "sub_tiles_bcast", "mul_tiles_bcast"};
const char* op_id_to_llkop_define[] = {
    "EltwiseBinaryType::ELWADD", "EltwiseBinaryType::ELWSUB", "EltwiseBinaryType::ELWMUL"};
const char* bdim_to_llkdim_define[] = {"", "BroadcastType::ROW", "BroadcastType::COL", "", "BroadcastType::SCALAR"};
const char* op_id_to_op_name[] = {"ADD", "SUB", "MUL"};

void run_bcast_test(distributed::MeshDevice& mesh_device, BcastDim::Enum bcast_dim, BcastOp::Enum bcast_op) {
    bool multibank = true;

    log_info(LogTest, "=============================================================");
    log_info(
        LogTest,
        "======= Running bcast test for bdim={}, op={}",
        bdim_to_log_string[bcast_dim],
        op_id_to_op_name[bcast_op]);

    TT_FATAL(multibank, "Only the multibank (one DRAM page per tile) layout is supported.");

    const NodeCoord node{0, 0};

    vector<uint32_t> shape = {2, 4, 2 * TILE_HEIGHT, 3 * TILE_WIDTH};
    uint32_t W = shape[3], H = shape[2], NC = shape[1] * shape[0], N = shape[0], C = shape[1];
    TT_FATAL(W % TILE_WIDTH == 0 && H % TILE_HEIGHT == 0, "Error");
    TT_FATAL(H > 0 && W > 0 && NC > 0, "Error");
    uint32_t Wt = W / TILE_WIDTH;
    uint32_t Ht = H / TILE_HEIGHT;
    uint32_t num_tensor_tiles = NC * H * W / (32 * 32);

    uint32_t single_tile_bytes = 2 * 1024;
    uint32_t dram_buffer_bytes = single_tile_bytes * num_tensor_tiles;

    // One DRAM page per tile.
    auto src0_tensor =
        MeshTensor::allocate_on_device(mesh_device, make_flat_dram_tensor_spec(single_tile_bytes, num_tensor_tiles));
    auto dst_tensor =
        MeshTensor::allocate_on_device(mesh_device, make_flat_dram_tensor_spec(single_tile_bytes, num_tensor_tiles));

    const DFBSpecName SRC0_DFB{"src0_dfb"};
    const DFBSpecName SRC1_DFB{"src1_dfb"};
    const DFBSpecName OUT_DFB{"out_dfb"};
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const KernelSpecName COMPUTE{"compute"};
    const TensorParamName SRC0_TENSOR{"src0_tensor"};
    const TensorParamName SRC1_TENSOR{"src1_tensor"};
    const TensorParamName DST_TENSOR{"dst_tensor"};

    uint32_t num_buffer_tiles = 2;
    DataflowBufferSpec src0_dfb_spec{
        .unique_id = SRC0_DFB,
        .entry_size = single_tile_bytes,
        .num_entries = num_buffer_tiles,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };
    DataflowBufferSpec src1_dfb_spec{
        .unique_id = SRC1_DFB,
        .entry_size = single_tile_bytes,
        .num_entries = num_buffer_tiles,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };
    uint32_t num_output_buffer_tiles = 2;
    DataflowBufferSpec out_dfb_spec{
        .unique_id = OUT_DFB,
        .entry_size = single_tile_bytes,
        .num_entries = num_output_buffer_tiles,
        .data_format_metadata = tt::DataFormat::Float16_b,
    };

    vector<uint16_t> tiled_bcast_values;
    vector<uint16_t> ref_bcast_values;
    float bcast_1value = 10.0f;
    unsigned num_bcast_tiles = 0;

    // build the constant tiles to be broadcast
    if (bcast_dim == BcastDim::HW) {
        ref_bcast_values.resize(NC, 0);
        vector<uint32_t> ref_bcast_shape_with_tile_padding = {N, C, TILE_HEIGHT, TILE_WIDTH};
        vector<uint16_t> ref_bcast_values_with_tile_padding;
        ref_bcast_values_with_tile_padding.resize(NC * TILE_HEIGHT * TILE_WIDTH, 0);
        for (uint32_t j = 0; j < NC; j++) {
            auto val = std::bit_cast<uint16_t>(bfloat16(bcast_1value + (j % 7)));
            ref_bcast_values[j] = val;
            ref_bcast_values_with_tile_padding[j * TILE_HEIGHT * TILE_WIDTH] = val;
        }
        tiled_bcast_values = convert_layout<uint16_t>(
            ref_bcast_values_with_tile_padding,
            ref_bcast_shape_with_tile_padding,
            TensorLayoutType::LIN_ROW_MAJOR,
            TensorLayoutType::TILED_NFACES);
        num_bcast_tiles = NC;
    } else if (bcast_dim == BcastDim::H) {
        TT_FATAL(W % 32 == 0, "Error");
        ref_bcast_values.resize(NC * W, 0);
        vector<uint32_t> ref_bcast_shape_with_tile_padding = {N, C, TILE_HEIGHT, W};
        vector<uint16_t> ref_bcast_values_with_tile_padding;
        ref_bcast_values_with_tile_padding.resize(NC * TILE_HEIGHT * W, 0);
        for (uint32_t j = 0; j < NC * W; j++) {
            auto val = std::bit_cast<uint16_t>(bfloat16(bcast_1value + (j % 7)));
            ref_bcast_values[j] = val;
            ref_bcast_values_with_tile_padding[(j % W) + ((j / W) * TILE_HEIGHT * W)] = val;
        }
        tiled_bcast_values = convert_layout<uint16_t>(
            ref_bcast_values_with_tile_padding,
            ref_bcast_shape_with_tile_padding,
            TensorLayoutType::LIN_ROW_MAJOR,
            TensorLayoutType::TILED_NFACES);
        num_bcast_tiles = NC * Wt;
    } else if (bcast_dim == BcastDim::W) {
        ref_bcast_values.resize(NC * H, 0);
        vector<uint32_t> ref_bcast_shape_with_tile_padding = {N, C, H, TILE_WIDTH};
        vector<uint16_t> ref_bcast_values_with_tile_padding;
        ref_bcast_values_with_tile_padding.resize(NC * H * TILE_WIDTH, 0);
        for (uint32_t j = 0; j < NC * H; j++) {
            auto val = std::bit_cast<uint16_t>(bfloat16(bcast_1value + (j % 7)));
            ref_bcast_values[j] = val;
            ref_bcast_values_with_tile_padding[j * TILE_WIDTH] = val;
        }
        tiled_bcast_values = convert_layout<uint16_t>(
            ref_bcast_values_with_tile_padding,
            ref_bcast_shape_with_tile_padding,
            TensorLayoutType::LIN_ROW_MAJOR,
            TensorLayoutType::TILED_NFACES);
        num_bcast_tiles = NC * Ht;
    }

    auto bcast_tiled_u32 = u32_from_u16_vector(tiled_bcast_values);
    auto bcast_vals_nbytes = bcast_tiled_u32.size() * sizeof(bcast_tiled_u32[0]);
    TT_FATAL(bcast_vals_nbytes == num_bcast_tiles * single_tile_bytes, "Error");

    auto src1_tensor =
        MeshTensor::allocate_on_device(mesh_device, make_flat_dram_tensor_spec(single_tile_bytes, num_bcast_tiles));
    slow_dispatch::WriteToBuffer(src1_tensor.mesh_buffer(), bcast_tiled_u32);

    const auto arch = mesh_device.arch();
    constexpr auto PRODUCER = DFBEndpointType::PRODUCER;
    constexpr auto CONSUMER = DFBEndpointType::CONSUMER;
    constexpr auto STRIDED = DFBAccessPattern::STRIDED;

    KernelSpec reader_spec{
        .unique_id = READER,
        .source = std::filesystem::path(get_reader_name(multibank, bcast_dim)),
        .num_threads = 1,
        .dfb_bindings =
            {{.dfb_spec_name = SRC0_DFB, .accessor_name = "in0", .endpoint_type = PRODUCER, .access_pattern = STRIDED},
             {.dfb_spec_name = SRC1_DFB, .accessor_name = "in1", .endpoint_type = PRODUCER, .access_pattern = STRIDED}},
        .tensor_bindings =
            {{.tensor_parameter_name = SRC0_TENSOR, .accessor_name = "src0_tensor"},
             {.tensor_parameter_name = SRC1_TENSOR, .accessor_name = "src1_tensor"}},
        .runtime_arg_schema = {.runtime_arg_names = {"NC", "Ht", "Wt", "nc1"}},
        .hw_config = make_dm_config(arch, DataMovementProcessor::RISCV_1, NOC::RISCV_1_default),
    };

    KernelSpec writer_spec{
        .unique_id = WRITER,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/writer_unary_8bank_2_0.cpp",
        .num_threads = 1,
        .dfb_bindings = {ConsumerOf(OUT_DFB, "in")},
        .tensor_bindings = {{.tensor_parameter_name = DST_TENSOR, .accessor_name = "dst_tensor"}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_tiles"}},
        .hw_config = make_dm_config(arch, DataMovementProcessor::RISCV_0, NOC::RISCV_0_default),
    };

    KernelSpec::CompilerOptions::Defines compute_defines;
    compute_defines.emplace("BCAST_DIM", bdim_to_llkdim_define[bcast_dim]);
    compute_defines.emplace("BCAST_OP", op_id_to_op_define[bcast_op]);
    compute_defines.emplace("BCAST_LLKOP", op_id_to_llkop_define[bcast_op]);
    KernelSpec compute_spec{
        .unique_id = COMPUTE,
        .source = std::filesystem::path(get_compute_name(bcast_dim)),
        .num_threads = 1,
        .compiler_options = {.defines = compute_defines},
        .dfb_bindings =
            {{.dfb_spec_name = SRC0_DFB, .accessor_name = "in0", .endpoint_type = CONSUMER, .access_pattern = STRIDED},
             {.dfb_spec_name = SRC1_DFB, .accessor_name = "in1", .endpoint_type = CONSUMER, .access_pattern = STRIDED},
             {.dfb_spec_name = OUT_DFB, .accessor_name = "out", .endpoint_type = PRODUCER, .access_pattern = STRIDED}},
        .runtime_arg_schema = {.runtime_arg_names = {"B", "Ht", "Wt"}},
        .hw_config = ComputeHardwareConfig{},
    };

    WorkUnitSpec wu{.name = "main", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = node};
    ProgramSpec spec{
        .name = "bcast",
        .kernels = {reader_spec, writer_spec, compute_spec},
        .dataflow_buffers = {src0_dfb_spec, src1_dfb_spec, out_dfb_spec},
        .tensor_parameters =
            {
                {.unique_id = SRC0_TENSOR, .spec = src0_tensor.tensor_spec()},
                {.unique_id = SRC1_TENSOR, .spec = src1_tensor.tensor_spec()},
                {.unique_id = DST_TENSOR, .spec = dst_tensor.tensor_spec()},
            },
        .work_units = {wu},
    };
    Program program = Program(mesh_device, spec);

    uint32_t nc1 = 0;
    ProgramRunArgs params;
    params.kernel_run_args = {
        ProgramRunArgs::KernelRunArgs{
            .kernel = READER,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(node, {{"NC", NC}, {"Ht", Ht}, {"Wt", Wt}, {"nc1", nc1}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = WRITER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"num_tiles", num_tensor_tiles}}),
        },
        ProgramRunArgs::KernelRunArgs{
            .kernel = COMPUTE,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"B", NC}, {"Ht", Ht}, {"Wt", Wt}}),
        },
    };
    params.tensor_args = {
        {SRC0_TENSOR, ProgramRunArgs::TensorArgument{src0_tensor}},
        {SRC1_TENSOR, ProgramRunArgs::TensorArgument{src1_tensor}},
        {DST_TENSOR, ProgramRunArgs::TensorArgument{dst_tensor}},
    };
    program.set_program_run_args(params);

    // Execute
    vector<uint32_t> src0_vec = create_random_vector_of_bfloat16(dram_buffer_bytes, 10.0f, 0x1234);
    slow_dispatch::WriteToBuffer(src0_tensor.mesh_buffer(), src0_vec);

    LaunchProgram(mesh_device, std::move(program));

    vector<uint32_t> result_vec;
    slow_dispatch::ReadFromBuffer(dst_tensor.mesh_buffer(), result_vec);

    // Validation
    auto comparison_function = [](float a, float b) {
        const float rtol = 0.02f;
        const float atol = 1e-3f;
        float maxabs = fmaxf(fabsf(a), fabsf(b));
        float absdiff = fabsf(a - b);
        return (absdiff <= atol) || absdiff < rtol * maxabs;
    };

    auto u16_src0_vec = u16_from_u32_vector(src0_vec);
    vector<uint16_t> src_linear =
        convert_layout<uint16_t>(u16_src0_vec, shape, TensorLayoutType::TILED_NFACES, TensorLayoutType::LIN_ROW_MAJOR);
    vector<uint16_t> gold_added = gold_bcast_op(src_linear, shape, ref_bcast_values, bcast_dim, bcast_op);

    vector<uint32_t> shapeR{shape[0], shape[1], shape[2], shape[3]};
    auto gold_4f_u32 = u32_from_u16_vector(
        convert_layout<uint16_t>(gold_added, shapeR, TensorLayoutType::LIN_ROW_MAJOR, TensorLayoutType::TILED_NFACES));

    int argfail = -1;
    bool pass = packed_uint32_t_vector_comparison(result_vec, gold_4f_u32, comparison_function, &argfail);
    EXPECT_TRUE(pass) << "Failure position=" << argfail;
}

TEST_F(UnitMeshFixture, BcastHAdd) { run_bcast_test(this->device(), BcastDim::H, BcastOp::ADD); }
TEST_F(UnitMeshFixture, BcastHSub) { run_bcast_test(this->device(), BcastDim::H, BcastOp::SUB); }
TEST_F(UnitMeshFixture, BcastHMul) { run_bcast_test(this->device(), BcastDim::H, BcastOp::MUL); }

TEST_F(UnitMeshFixture, BcastWAdd) { run_bcast_test(this->device(), BcastDim::W, BcastOp::ADD); }
TEST_F(UnitMeshFixture, BcastWSub) { run_bcast_test(this->device(), BcastDim::W, BcastOp::SUB); }
TEST_F(UnitMeshFixture, BcastWMul) { run_bcast_test(this->device(), BcastDim::W, BcastOp::MUL); }

TEST_F(UnitMeshFixture, BcastHWAdd) { run_bcast_test(this->device(), BcastDim::HW, BcastOp::ADD); }
TEST_F(UnitMeshFixture, BcastHWSub) { run_bcast_test(this->device(), BcastDim::HW, BcastOp::SUB); }
TEST_F(UnitMeshFixture, BcastHWMul) { run_bcast_test(this->device(), BcastDim::HW, BcastOp::MUL); }

}  // namespace test_bcast_ns
