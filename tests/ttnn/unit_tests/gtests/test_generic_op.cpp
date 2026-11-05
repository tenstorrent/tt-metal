// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <tt_metal/api/tt-metalium/vocabulary/core_coord.hpp>
#include <tt_metal/api/tt-metalium/utils/work_split.hpp>
#include <tt_metal/api/tt-metalium/workload/legacy/host_api.hpp>
#include <tt_metal/impl/buffers/semaphore.hpp>
#include <tt_stl/assert.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/experimental/mesh_program_descriptor.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/discovery/hal.hpp>

#include <tt-logger/tt-logger.hpp>
#include "hostdevcommon/fabric_common.h"
#include "ttnn_test_fixtures.hpp"
#include "tt_metal/api/tt-metalium/discovery/cluster.hpp"
#include "tt_metal/tt_metal/common/multi_device_fixture.hpp"
#include "ttnn/tensor/tensor.hpp"
#include "ttnn/tensor/types.hpp"
#include "ttnn/tensor/to_string.hpp"
#include "ttnn/operations/functions.hpp"
#include "ttnn/operations/generic/generic_op.hpp"
#include "ttnn/operations/eltwise/unary/unary.hpp"
#include "ttnn/operations/matmul/matmul.hpp"
#include "ttnn/operations/eltwise/binary/binary.hpp"
#include "ttnn/operations/reduction/argmax/argmax.hpp"
#include "ttnn/operations/point_to_point/point_to_point.hpp"
#include "ttnn/operations/point_to_point/device/host/point_to_point_device_op.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/operations/ccl/ccl_common.hpp"
#include "ttnn/operations/ccl/shared_with_host/ccl_runtime_args.hpp"
#include "ttnn/global_semaphore.hpp"
#include "ttnn/graph/graph_processor.hpp"
#include "ttnn/distributed/api.hpp"
#include "ttnn/tensor/unit_mesh/unit_mesh_utils.hpp"
#include <ttnn/distributed/distributed_tensor.hpp>
#include <tt-umd/types/cluster_descriptor_types.hpp>
#include "ttnn/tensor/shape/shape.hpp"
#include <llrt/tt_cluster.hpp>
#include "tt_metal/fabric/control_plane.hpp"
#include <tt-metalium/utils/math.hpp>
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "tt_metal/fabric/fabric_context.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_status.h"
#include "tests/tt_metal/tt_fabric/common/fabric_fixture.hpp"

namespace ttnn::operations::generic::test {

namespace {

using ::testing::HasSubstr;
using ::testing::ThrowsMessage;

constexpr const char* kEmptyKernelSource = "void kernel_main() {}";

std::vector<Tensor> make_io_tensors(tt::tt_metal::distributed::MeshDevice* device) {
    const tt::tt_metal::TensorSpec spec(
        ttnn::Shape({1, 1, tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH}),
        TensorLayout(tt::tt_metal::DataType::BFLOAT16, PageConfig(tt::tt_metal::Layout::TILE), MemoryConfig{}));
    return {ttnn::create_device_tensor(spec, device), ttnn::create_device_tensor(spec, device)};
}

// A single-core program whose only kernel is `kernel_source`.
ProgramDescriptor make_single_core_program(const std::string& kernel_source) {
    const CoreCoord core(0, 0);
    return ProgramDescriptor{
        .kernels = {KernelDescriptor{
            .kernel_source = kernel_source,
            .source_type = KernelDescriptor::SourceType::SOURCE_CODE,
            .core_ranges = CoreRangeSet(CoreRange(core, core)),
            .config = tt::tt_metal::ReaderConfigDescriptor{},
        }},
    };
}

}  // namespace

TEST_F(TTNNFixtureWithDevice, TestGenericOpArgmaxSingleCore) {
    uint32_t batch = 1;
    uint32_t channels = 4;
    ttnn::Shape shape{batch, channels, tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH};
    Tensor input_tensor = ttnn::random::random(shape, DataType::BFLOAT16);
    Tensor device_input_tensor = input_tensor.to_device(this->device_);
    Tensor golden = ttnn::argmax(device_input_tensor).cpu();

    Tensor device_output_tensor = ttnn::create_device_tensor(golden.tensor_spec(), this->device_);

    const tt::DataFormat cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(input_tensor.dtype());
    const uint32_t unit_size = input_tensor.element_size();

    const CoreCoord core_coord(0, 0);
    const CoreRangeSet core = std::set<CoreRange>({core_coord, core_coord});

    const auto& input_shape = input_tensor.padded_shape();
    const uint32_t rank = input_shape.size();
    const bool reduce_all = true;
    const uint32_t red_dim_units = input_shape[rank - 1];  // Last dimension in input i.e. reduction dimension
    const auto output_last_dim = 1;                        // Last dimension in output i.e. the dim left after reduction

    // Create input CB to read reduction dim worth of data at once
    // Create output CB based on the output shape's last dimension
    const tt::CBIndex src_cb_idx = tt::CBIndex::c_0;
    const tt::CBIndex dst_cb_idx = tt::CBIndex::c_1;
    const uint32_t src_page_size = tt::round_up(red_dim_units * unit_size, 32u);
    const uint32_t dst_page_size = tt::round_up(output_last_dim * unit_size, 32u);

    CBFormatDescriptor input_format_descriptor = {
        .buffer_index = src_cb_idx,
        .data_format = cb_data_format,
        .page_size = src_page_size,
    };
    CBFormatDescriptor output_format_descriptor = {
        .buffer_index = dst_cb_idx,
        .data_format = cb_data_format,
        .page_size = dst_page_size,
    };
    CBDescriptor input_cb_descriptor = {
        .total_size = src_page_size,
        .core_ranges = core,
        .format_descriptors = {input_format_descriptor},
    };
    CBDescriptor output_cb_descriptor = {
        .total_size = dst_page_size,
        .core_ranges = core,
        .format_descriptors = {output_format_descriptor},
    };

    auto* const src_buffer = device_input_tensor.buffer();
    auto* const dst_buffer = device_output_tensor.buffer();

    const auto inner_dim_units = output_last_dim;
    const auto outer_dim_units = input_tensor.logical_volume() / inner_dim_units / red_dim_units;

    KernelDescriptor::CompileTimeArgs compile_time_args = {
        (uint32_t)src_cb_idx,
        (uint32_t)dst_cb_idx,
        src_page_size,
        dst_page_size,
        outer_dim_units,
        inner_dim_units,
        red_dim_units,
        (uint32_t)(reduce_all),
    };
    TensorAccessorArgs(*src_buffer).append_to(compile_time_args);
    TensorAccessorArgs(*dst_buffer).append_to(compile_time_args);

    const KernelDescriptor::CoreRuntimeArgs runtime_args = {
        src_buffer->address(),
        dst_buffer->address(),
    };
    const KernelDescriptor::RuntimeArgs runtime_args_per_cores = {{{0, 0}, runtime_args}};  // single-core

    KernelDescriptor kernel_descriptor = {
        .kernel_source = "ttnn/cpp/ttnn/operations/reduction/argmax/device/kernels/reader_argmax_interleaved.cpp",
        .core_ranges = core,
        .compile_time_args = compile_time_args,
        .runtime_args = runtime_args_per_cores,
        .common_runtime_args = {},
        .config = tt::tt_metal::ReaderConfigDescriptor{},
    };

    ProgramDescriptor program_descriptor = {
        .kernels = {kernel_descriptor},
        .semaphores = {},
        .cbs = {input_cb_descriptor, output_cb_descriptor},
    };

    // The launch after preparation reuses the prepared workload and still computes the correct result.
    const std::size_t cache_entries_before_preparation = this->device_->num_program_cache_entries();
    ttnn::experimental::prepare_generic_op(
        std::vector<Tensor>{device_input_tensor, device_output_tensor}, program_descriptor);
    EXPECT_EQ(this->device_->num_program_cache_entries(), cache_entries_before_preparation + 1);
    ttnn::generic_op(std::vector<Tensor>{device_input_tensor, device_output_tensor}, program_descriptor);
    EXPECT_EQ(this->device_->num_program_cache_entries(), cache_entries_before_preparation + 1);
    Tensor output_tensor = device_output_tensor.cpu();
    auto allclose = ttnn::allclose<uint32_t>(golden, output_tensor);
    ASSERT_TRUE(allclose);
}

TEST_F(TTNNFixtureWithDevice, TestGenericOpUnaryReluSharded) {
    const std::vector<std::pair<std::string, std::string>> defines_relu = {
        {"SFPU_OP_CHAIN_0", "SFPU_OP_CHAIN_0_INIT_0 SFPU_OP_CHAIN_0_FUNC_0"},
        {"SFPU_OP_CHAIN_0_FUNC_0", "relu_tile(0);"},
        {"SFPU_OP_CHAIN_0_INIT_0", "relu_tile_init();"},
        {"SFPU_OP_RELU_FAMILY_INCLUDE", "1"}};

    auto shape = ttnn::Shape{64, 16, tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH};
    CoreCoord compute_with_storage_grid_size = this->device_->compute_with_storage_grid_size();
    CoreRange all_cores_range = {
        CoreCoord(0, 0), CoreCoord(compute_with_storage_grid_size.x - 1, compute_with_storage_grid_size.y - 1)};
    CoreRangeSet all_cores = std::set<CoreRange>({all_cores_range});
    uint32_t num_cores_x = compute_with_storage_grid_size.x;
    uint32_t num_cores_y = compute_with_storage_grid_size.y;

    ttnn::MemoryConfig mem_config = ttnn::MemoryConfig{
        tt::tt_metal::TensorMemoryLayout::HEIGHT_SHARDED,
        tt::tt_metal::BufferType::L1,
        tt::tt_metal::ShardSpec(
            all_cores,
            {(num_cores_x * num_cores_y) * tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH},
            tt::tt_metal::ShardOrientation::ROW_MAJOR),
    };

    auto input_tensor = ttnn::random::uniform(bfloat16(-1.0f), bfloat16(1.0f), shape, Layout::TILE);
    auto device_input_tensor = input_tensor.to_device(this->device_, mem_config);
    auto device_output_tensor = ttnn::create_device_tensor(device_input_tensor.tensor_spec(), this->device_);

    auto shard_spec = device_input_tensor.shard_spec().value();
    TT_FATAL(shard_spec.grid == all_cores, "shard spec grid should be same as all_cores");

    log_info(tt::LogTest, "Running ttnn unary relu sharded");
    auto golden = ttnn::relu(device_input_tensor).cpu();

    log_info(tt::LogTest, "Running generic_op unary relu sharded");
    auto act_df = tt::tt_metal::datatype_to_dataformat_converter(device_input_tensor.dtype());
    auto out_df = tt::tt_metal::datatype_to_dataformat_converter(device_output_tensor.dtype());
    uint32_t input_tile_size = tt::tile_size(act_df);
    uint32_t output_tile_size = tt::tile_size(out_df);
    TT_FATAL(input_tile_size == output_tile_size, "input and output tile size should be the same");

    uint32_t num_tile_per_core = 0;
    size_t shard_height = shard_spec.shape[0];
    size_t shard_width = shard_spec.shape[1];
    size_t shard_size_in_bytes = shard_height * shard_width * datum_size(act_df);
    TT_FATAL(shard_size_in_bytes % input_tile_size == 0, "Shard Size must be multiple of input_tile_size");
    num_tile_per_core = (shard_size_in_bytes + input_tile_size - 1) / input_tile_size;  // ceil value

    uint32_t buffering_factor = 1;  // data is already fully buffered in the CBs since its sharded
    uint32_t aligned_input_tile_nbytes =
        tt::round_up(input_tile_size, 32u);  // will have issue if the page is not multiple of 32
    uint32_t in_cb_pagesize = aligned_input_tile_nbytes;
    uint32_t in_cb_npages = num_tile_per_core * buffering_factor;

    tt::CBIndex in_cb_id = tt::CBIndex::c_0;
    tt::CBIndex out_cb_id = tt::CBIndex::c_2;
    CBFormatDescriptor in_format_descriptor = {
        .buffer_index = in_cb_id,
        .data_format = act_df,
        .page_size = in_cb_pagesize,
    };
    CBFormatDescriptor out_format_descriptor = {
        .buffer_index = out_cb_id,
        .data_format = out_df,
        .page_size = in_cb_pagesize,
    };
    CBDescriptor input_cb_descriptor = {
        .total_size = in_cb_npages * in_cb_pagesize,
        .core_ranges = all_cores,
        .format_descriptors = {in_format_descriptor},
        .tensor = &device_input_tensor.mesh_tensor(),
    };
    CBDescriptor output_cb_descriptor = {
        .total_size = in_cb_npages * in_cb_pagesize,
        .core_ranges = all_cores,
        .format_descriptors = {out_format_descriptor},
        .tensor = &device_output_tensor.mesh_tensor(),
    };

    const KernelDescriptor::CompileTimeArgs reader_ct_args = {(std::uint32_t)in_cb_id};

    // calculate data movement runtime arguments: every core has the same runtime args
    KernelDescriptor::RuntimeArgs reader_rt_args_per_core;
    KernelDescriptor::RuntimeArgs compute_rt_args_per_core;
    for (uint32_t i = 0; i < num_cores_x * num_cores_y; i++) {
        uint32_t core_x = i / num_cores_y;
        uint32_t core_y = i % num_cores_y;
        reader_rt_args_per_core.push_back({{core_x, core_y}, {num_tile_per_core}});
        compute_rt_args_per_core.push_back({{core_x, core_y}, {num_tile_per_core}});
    }

    KernelDescriptor reader_kernel_descriptor = {
        .kernel_source = "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/reader_unary_sharded.cpp",
        .core_ranges = all_cores,
        .compile_time_args = reader_ct_args,
        .runtime_args = reader_rt_args_per_core,
        .common_runtime_args = {},
        .config = tt::tt_metal::ReaderConfigDescriptor{},
    };
    KernelDescriptor compute_kernel_descriptor = {
        .kernel_source = "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/compute/eltwise_sfpu.cpp",
        .core_ranges = all_cores,
        .compile_time_args = {},
        .defines = defines_relu,
        .runtime_args = compute_rt_args_per_core,
        .common_runtime_args = {},
        .config = tt::tt_metal::ComputeConfigDescriptor{},
    };

    ProgramDescriptor program_descriptor = {
        .kernels = {reader_kernel_descriptor, compute_kernel_descriptor},
        .semaphores = {},
        .cbs = {input_cb_descriptor, output_cb_descriptor},
    };
    ttnn::generic_op(std::vector{device_input_tensor, device_output_tensor}, program_descriptor);
    auto device_output = device_output_tensor.cpu();
    auto allclose = ttnn::allclose<bfloat16>(golden, device_output, 1e-1f, 1e-5f);
    ASSERT_TRUE(allclose);
}

TEST_F(TTNNFixtureWithDevice, TestGenericOpBinaryEltwiseAdd) {
    const std::vector<std::pair<std::string, std::string>> defines_eltwise_add = {
        {"ELTWISE_OP", "add_tiles"},
        {"ELTWISE_OP_TYPE", "EltwiseBinaryType::ELWADD"},
    };

    log_info(tt::LogTest, "Running ttnn binary add interleaved");
    ttnn::Shape shape{11, 9, tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH};
    auto input_tensor_a = ttnn::random::random(shape, DataType::BFLOAT16);
    auto input_tensor_b = ttnn::random::random(shape, DataType::BFLOAT16);
    auto device_input_tensor_a = input_tensor_a.to_layout(Layout::TILE).to_device(this->device_);
    auto device_input_tensor_b = input_tensor_b.to_layout(Layout::TILE).to_device(this->device_);

    auto golden = ttnn::add(device_input_tensor_a, device_input_tensor_b).cpu().to_layout(Layout::ROW_MAJOR);

    log_info(tt::LogTest, "Running generic add interleaved");

    // Data movement kernel needs output tensor address to be passed as a runtime argument.
    auto device_output_tensor = ttnn::create_device_tensor(device_input_tensor_a.tensor_spec(), this->device_);

    auto compute_with_storage_grid_size = this->device_->compute_with_storage_grid_size();
    CoreRange all_cores_range = {
        CoreCoord(0, 0), CoreCoord(compute_with_storage_grid_size.x - 1, compute_with_storage_grid_size.y - 1)};
    CoreRangeSet all_cores = std::set<CoreRange>({all_cores_range});

    auto input_a_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(device_input_tensor_a.dtype());
    auto input_b_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(device_input_tensor_b.dtype());
    auto output_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(device_output_tensor.dtype());

    tt::CBIndex src0_cb_index = tt::CBIndex::c_0;
    tt::CBIndex src1_cb_index = tt::CBIndex::c_1;
    tt::CBIndex dst_cb_index = tt::CBIndex::c_2;

    CBFormatDescriptor in0_cb_format_descriptor = {
        .buffer_index = src0_cb_index,
        .data_format = input_a_cb_data_format,
        .page_size = tt::tile_size(input_a_cb_data_format),
    };
    CBFormatDescriptor in1_cb_format_descriptor = {
        .buffer_index = src1_cb_index,
        .data_format = input_b_cb_data_format,
        .page_size = tt::tile_size(input_b_cb_data_format),
    };
    CBFormatDescriptor out_cb_format_descriptor = {
        .buffer_index = dst_cb_index,
        .data_format = output_cb_data_format,
        .page_size = tt::tile_size(output_cb_data_format),
    };
    CBDescriptor in0_cb_descriptor = {
        .total_size = 2 * tt::tile_size(input_a_cb_data_format),
        .core_ranges = all_cores,
        .format_descriptors = {in0_cb_format_descriptor},
    };
    CBDescriptor in1_cb_descriptor = {
        .total_size = 2 * tt::tile_size(input_b_cb_data_format),
        .core_ranges = all_cores,
        .format_descriptors = {in1_cb_format_descriptor},
    };
    CBDescriptor output_cb_descriptor = {
        .total_size = 2 * tt::tile_size(output_cb_data_format),
        .core_ranges = all_cores,
        .format_descriptors = {out_cb_format_descriptor},
    };

    bool block_or_width_sharded = false;
    KernelDescriptor::CompileTimeArgs reader_compile_time_args = {(uint32_t)block_or_width_sharded};
    TensorAccessorArgs(device_input_tensor_a.mesh_tensor()).append_to(reader_compile_time_args);
    TensorAccessorArgs(device_input_tensor_b.mesh_tensor()).append_to(reader_compile_time_args);

    KernelDescriptor::CompileTimeArgs writer_compile_time_args = {dst_cb_index};
    TensorAccessorArgs(device_output_tensor.mesh_tensor()).append_to(writer_compile_time_args);

    // setup runtime arguments for data movement kernels
    uint32_t num_cores_total = compute_with_storage_grid_size.x * compute_with_storage_grid_size.y;
    uint32_t num_tiles = device_input_tensor_a.physical_volume() / tt::constants::TILE_HW;
    bool row_major = true;
    auto [num_cores, _, core_group_1, core_group_2, num_tiles_per_core_group_1, num_tiles_per_core_group_2] =
        tt::tt_metal::split_work_to_cores(compute_with_storage_grid_size, num_tiles, row_major);

    uint32_t block_size_per_core_group_1 = 1;
    uint32_t block_size_per_core_group_2 = 1;
    uint32_t block_cnt_per_core_group_1 = num_tiles_per_core_group_1;
    uint32_t block_cnt_per_core_group_2 = num_tiles_per_core_group_2;
    auto cores =
        grid_to_cores(num_cores_total, compute_with_storage_grid_size.x, compute_with_storage_grid_size.y, row_major);

    uint32_t g1_numcores = core_group_1.num_cores();
    KernelDescriptor::RuntimeArgs reader_rt_args_per_core;
    KernelDescriptor::RuntimeArgs writer_rt_args_per_core;
    KernelDescriptor::RuntimeArgs compute_rt_args_per_core;
    for (uint32_t i = 0, num_tiles_read = 0; i < num_cores_total; ++i) {
        const CoreCoord& core = cores.at(i);
        uint32_t core_x = core.x;
        uint32_t core_y = core.y;
        uint32_t num_tiles_per_core = 0;
        uint32_t block_cnt_per_core = 0;
        uint32_t block_size_per_core = 0;
        if (i < g1_numcores) {
            num_tiles_per_core = num_tiles_per_core_group_1;
            block_cnt_per_core = block_cnt_per_core_group_1;
            block_size_per_core = block_size_per_core_group_1;
        } else if (i < num_cores) {
            num_tiles_per_core = num_tiles_per_core_group_2;
            block_cnt_per_core = block_cnt_per_core_group_2;
            block_size_per_core = block_size_per_core_group_2;
        }

        reader_rt_args_per_core.push_back(
            {{core_x, core_y},
             {
                 device_input_tensor_a.buffer()->address(),
                 device_input_tensor_b.buffer()->address(),
                 num_tiles_per_core,
                 num_tiles_read,  // start_id
                 0,               // block_height = 0 when not sharded
                 0,               // block_width = 0 when not sharded
                 0,               // num_cores_y = 0 when not sharded
             }});
        writer_rt_args_per_core.push_back(
            {{core_x, core_y},
             {
                 device_output_tensor.buffer()->address(),
                 num_tiles_per_core,
                 num_tiles_read  // start_id
             }});
        compute_rt_args_per_core.push_back({{core_x, core_y}, {block_cnt_per_core, block_size_per_core}});

        num_tiles_read += num_tiles_per_core;
    }

    KernelDescriptor reader_kernel_descriptor = {
        .kernel_source =
            "ttnn/cpp/ttnn/operations/eltwise/binary/device/kernels/dataflow/reader_binary_interleaved_start_id.cpp",
        .core_ranges = all_cores,
        .compile_time_args = reader_compile_time_args,
        .runtime_args = reader_rt_args_per_core,
        .common_runtime_args = {},
        .config = tt::tt_metal::ReaderConfigDescriptor{},
    };
    KernelDescriptor writer_kernel_descriptor = {
        .kernel_source =
            "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/writer_unary_interleaved_start_id.cpp",
        .core_ranges = all_cores,
        .compile_time_args = writer_compile_time_args,
        .runtime_args = writer_rt_args_per_core,
        .common_runtime_args = {},
        .config = tt::tt_metal::WriterConfigDescriptor{},
    };
    KernelDescriptor compute_kernel_descriptor = {
        .kernel_source = "ttnn/cpp/ttnn/operations/eltwise/binary/device/kernels/compute/eltwise_binary_kernel.cpp",
        .core_ranges = all_cores,
        .compile_time_args = {},
        .defines = defines_eltwise_add,
        .runtime_args = compute_rt_args_per_core,
        .common_runtime_args = {},
        .config = tt::tt_metal::ComputeConfigDescriptor{},
    };

    ProgramDescriptor program_descriptor = {
        .kernels = {reader_kernel_descriptor, writer_kernel_descriptor, compute_kernel_descriptor},
        .semaphores = {},
        .cbs = {in0_cb_descriptor, in1_cb_descriptor, output_cb_descriptor},
    };

    ttnn::generic_op(
        std::vector<Tensor>{device_input_tensor_a, device_input_tensor_b, device_output_tensor}, program_descriptor);

    auto device_output = device_output_tensor.cpu().to_layout(Layout::ROW_MAJOR);
    auto allclose = ttnn::allclose<bfloat16>(golden, device_output);
    ASSERT_TRUE(allclose);
}

TEST_F(TTNNFixtureWithDevice, TestGenericOpMatmul) {
    if (tt::tt_metal::MetalContext::instance().get_cluster().get_board_type(0) == tt::BoardType::P150) {
        GTEST_SKIP();
    }
    log_info(tt::LogTest, "Running ttnn matmul");
    uint32_t Mt_original = 10;
    uint32_t Kt_original = 2;
    uint32_t Nt_original = 4;
    uint32_t B_original = 3;

    ttnn::Shape shapea(
        {B_original, 1, Mt_original * tt::constants::TILE_HEIGHT, Kt_original * tt::constants::TILE_WIDTH});
    ttnn::Shape shapeb(
        {B_original, 1, Kt_original * tt::constants::TILE_HEIGHT, Nt_original * tt::constants::TILE_WIDTH});
    Tensor input_tensor_a = ttnn::random::random(shapea).to_layout(Layout::TILE).to_device(this->device_);
    Tensor input_tensor_b = ttnn::random::random(shapeb).to_layout(Layout::TILE).to_device(this->device_);

    Tensor golden = ttnn::matmul(
        input_tensor_a,
        input_tensor_b,
        false,                                  // transpose_a
        false,                                  // transpose_b
        std::nullopt,                           // memory_config
        std::nullopt,                           // dtype
        matmul::MatmulMultiCoreProgramConfig{}  // program_config to indicate we want multi-core
    );

    log_info(tt::LogTest, "Running matmul generic test");

    // Parameters for matmul call - copy paste from matmul_multi_core in bmm_op_multi_core.cpp
    bool bcast_batch = false;

    ttnn::Shape output_shape =
        ttnn::Shape{B_original, 1, Mt_original * tt::constants::TILE_HEIGHT, Nt_original * tt::constants::TILE_WIDTH};
    auto output = ttnn::create_device_tensor(
        tt::tt_metal::TensorSpec(
            output_shape,
            tt::tt_metal::TensorLayout(
                input_tensor_a.dtype(),
                tt::tt_metal::PageConfig(input_tensor_a.layout()),
                input_tensor_a.memory_config())),
        input_tensor_a.device());

    tt::tt_metal::Buffer* src0_buffer = input_tensor_a.buffer();
    tt::tt_metal::Buffer* src1_buffer = input_tensor_b.buffer();

    ttnn::Shape cshape = output.logical_shape();  // C=A*B, N1MK*11KN->N1MN

    auto compute_with_storage_grid_size = this->device_->compute_with_storage_grid_size();
    uint32_t num_cores_x = compute_with_storage_grid_size.x;
    uint32_t num_cores_y = compute_with_storage_grid_size.y;
    uint32_t c_batch_size = get_batch_size(cshape);
    auto num_output_tiles_total = c_batch_size * cshape[-2] * cshape[-1] / tt::constants::TILE_HW;
    auto
        [num_cores,
         all_cores,
         core_group_1,
         core_group_2,
         num_output_tiles_per_core_group_1,
         num_output_tiles_per_core_group_2] =
            tt::tt_metal::split_work_to_cores(compute_with_storage_grid_size, num_output_tiles_total);

    TT_FATAL(
        !core_group_2.ranges().empty(),
        "Core group 2 for matmul generic test is empty. We should never hit this case.");

    tt::tt_metal::Buffer* dst_buffer = output.buffer();
    TT_FATAL(dst_buffer != nullptr, "Output buffer should be allocated on device!");

    const auto &ashape = input_tensor_a.logical_shape(), bshape = input_tensor_b.logical_shape();
    uint32_t B = get_batch_size(ashape);
    uint32_t Mt = ashape[-2] / tt::constants::TILE_HEIGHT;
    uint32_t Kt = ashape[-1] / tt::constants::TILE_WIDTH;
    uint32_t Nt = bshape[-1] / tt::constants::TILE_WIDTH;
    uint32_t KtNt = Kt * Nt;
    uint32_t MtKt = Mt * Kt;
    uint32_t MtNt = Mt * Nt;

    uint32_t src0_addr = src0_buffer->address();
    uint32_t src1_addr = src1_buffer->address();
    uint32_t dst_addr = dst_buffer->address();

    auto src0_cb_index = tt::CBIndex::c_0;
    auto src1_cb_index = tt::CBIndex::c_1;
    auto output_cb_index = tt::CBIndex::c_16;
    uint32_t num_input_tiles = 2;
    uint32_t num_output_tiles = 2;

    tt::DataFormat in0_data_format = tt::tt_metal::datatype_to_dataformat_converter(input_tensor_a.dtype());
    tt::DataFormat in1_data_format = tt::tt_metal::datatype_to_dataformat_converter(input_tensor_b.dtype());
    tt::DataFormat output_data_format = tt::tt_metal::datatype_to_dataformat_converter(output.dtype());
    uint32_t in0_single_tile_size = tt::tile_size(in0_data_format);
    uint32_t in1_single_tile_size = tt::tile_size(in1_data_format);
    uint32_t output_single_tile_size = tt::tile_size(output_data_format);

    auto all_device_cores_set = CoreRangeSet({all_cores});

    tt::tt_metal::CBFormatDescriptor in0_format_descriptor = {
        .buffer_index = src0_cb_index,
        .data_format = in0_data_format,
        .page_size = in0_single_tile_size,
    };
    tt::tt_metal::CBFormatDescriptor in1_format_descriptor = {
        .buffer_index = src1_cb_index,
        .data_format = in1_data_format,
        .page_size = in1_single_tile_size,
    };
    tt::tt_metal::CBFormatDescriptor output_format_descriptor = {
        .buffer_index = output_cb_index,
        .data_format = output_data_format,
        .page_size = output_single_tile_size,
    };

    tt::tt_metal::CBDescriptor in0_cb_descriptor = {
        .total_size = num_input_tiles * in0_single_tile_size,
        .core_ranges = all_device_cores_set,
        .format_descriptors = {in0_format_descriptor},
    };
    tt::tt_metal::CBDescriptor in1_cb_descriptor = {
        .total_size = num_input_tiles * in1_single_tile_size,
        .core_ranges = all_device_cores_set,
        .format_descriptors = {in1_format_descriptor},
    };
    tt::tt_metal::CBDescriptor output_cb_descriptor = {
        .total_size = num_output_tiles * output_single_tile_size,
        .core_ranges = all_device_cores_set,
        .format_descriptors = {output_format_descriptor},
    };

    uint32_t last_ktile_w = input_tensor_a.logical_shape()[-1] % tt::constants::TILE_WIDTH;
    uint32_t last_ktile_h = 0;
    KernelDescriptor::CompileTimeArgs reader_compile_time_args = {last_ktile_w, last_ktile_h};
    TensorAccessorArgs(*src0_buffer).append_to(reader_compile_time_args);
    TensorAccessorArgs(*src1_buffer).append_to(reader_compile_time_args);

    KernelDescriptor::CompileTimeArgs writer_compile_time_args = {(uint32_t)output_cb_index};
    TensorAccessorArgs(*dst_buffer).append_to(writer_compile_time_args);

    log_info(tt::LogTest, "num_cores: {}, num_core_x: {}, num_core_y: {}", num_cores, num_cores_x, num_cores_y);
    KernelDescriptor::RuntimeArgs reader_rt_args_per_core;
    KernelDescriptor::RuntimeArgs writer_rt_args_per_core;

    // setup reader/writer runtime args
    for (uint32_t i = 0, num_tiles_written = 0; i < num_cores; i++) {
        uint32_t core_x = i / num_cores_y;
        uint32_t core_y = i % num_cores_y;
        CoreCoord core = {core_x, core_y};

        uint32_t num_output_tiles_per_core = 0;
        if (core_group_1.contains(core)) {
            num_output_tiles_per_core = num_output_tiles_per_core_group_1;
        } else if (core_group_2.contains(core)) {
            num_output_tiles_per_core = num_output_tiles_per_core_group_2;
        } else {
            TT_FATAL(false, "Core not in specified core ranges");
        }

        reader_rt_args_per_core.push_back(
            {{core_x, core_y},
             {src0_addr,
              src1_addr,
              Mt,
              Kt,
              Nt,
              MtKt,
              KtNt,
              B,
              uint32_t(bcast_batch),
              num_tiles_written,
              num_output_tiles_per_core,
              MtNt}});

        writer_rt_args_per_core.push_back({{core_x, core_y}, {dst_addr, num_output_tiles_per_core, num_tiles_written}});

        log_info(
            tt::LogTest,
            "core: {}, reader_rt_args {}, writer_rt_args {}",
            core,
            reader_rt_args_per_core.back().second,
            writer_rt_args_per_core.back().second);

        num_tiles_written += num_output_tiles_per_core;
    }
    tt::tt_metal::KernelDescriptor reader_kernel_descriptor = {
        .kernel_source =
            "ttnn/cpp/ttnn/operations/matmul/device/kernels/dataflow/reader_bmm_8bank_output_tiles_partitioned.cpp",
        .core_ranges = all_device_cores_set,
        .compile_time_args = reader_compile_time_args,
        .named_compile_time_args = {{"cb_in0", src0_cb_index}, {"cb_in1", src1_cb_index}},
        .runtime_args = reader_rt_args_per_core,
        .common_runtime_args = {},
        .config = tt::tt_metal::ReaderConfigDescriptor{},
    };
    tt::tt_metal::KernelDescriptor writer_kernel_descriptor = {
        .kernel_source =
            "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/writer_unary_interleaved_start_id.cpp",
        .core_ranges = all_device_cores_set,
        .compile_time_args = writer_compile_time_args,
        .runtime_args = writer_rt_args_per_core,
        .common_runtime_args = {},
        .config = tt::tt_metal::WriterConfigDescriptor{},
    };

    const KernelDescriptor::CompileTimeArgs compute_ct_args_group_1 = {
        1,                                 // B
        1,                                 // Mt
        Kt,                                // Kt
        num_output_tiles_per_core_group_1  // Nt
    };  // bmm compute kernel the B, Mt, Nt are just 3 for loops that technically act as 1 large loop, so only set Nt
        // for simplicity
    const KernelDescriptor::CompileTimeArgs compute_ct_args_group_2 = {
        1,                                 // B
        1,                                 // Mt
        Kt,                                // Kt
        num_output_tiles_per_core_group_2  // Nt
    };
    log_info(tt::LogTest, "core_group_1: {}, core_group_2: {}", core_group_1.ranges(), core_group_2.ranges());
    KernelDescriptor::NamedCompileTimeArgs compute_named_args = {
        {"cb_in0", src0_cb_index}, {"cb_in1", src1_cb_index}, {"cb_out", output_cb_index}};
    tt::tt_metal::KernelDescriptor compute_kernel_descriptor_1 = {
        .kernel_source = "ttnn/cpp/ttnn/operations/matmul/device/kernels/compute/bmm.cpp",
        .core_ranges = core_group_1,
        .compile_time_args = compute_ct_args_group_1,
        .named_compile_time_args = compute_named_args,
        .defines = {},
        .runtime_args = {{{}}},
        .common_runtime_args = {},
        .config = tt::tt_metal::ComputeConfigDescriptor{.dst_full_sync_en = true},
    };
    tt::tt_metal::KernelDescriptor compute_kernel_descriptor_2 = {
        .kernel_source = "ttnn/cpp/ttnn/operations/matmul/device/kernels/compute/bmm.cpp",
        .core_ranges = core_group_2,
        .compile_time_args = compute_ct_args_group_2,
        .named_compile_time_args = compute_named_args,
        .defines = {},
        .runtime_args = {{{}}},
        .common_runtime_args = {},
        .config = tt::tt_metal::ComputeConfigDescriptor{.dst_full_sync_en = true},
    };

    tt::tt_metal::ProgramDescriptor program_descriptor = {
        .kernels =
            {reader_kernel_descriptor,
             writer_kernel_descriptor,
             compute_kernel_descriptor_1,
             compute_kernel_descriptor_2},
        .semaphores = {},
        .cbs = {in0_cb_descriptor, in1_cb_descriptor, output_cb_descriptor},
    };

    ttnn::generic_op(std::vector<Tensor>{input_tensor_a, input_tensor_b, output}, program_descriptor);
    auto output_tensor = output.cpu();
    auto allclose = ttnn::allclose<bfloat16>(golden.cpu(), output_tensor, 1e-1f, 1e-5f);

    ASSERT_TRUE(allclose);
}

TEST_F(TTNNFixtureWithDevice, TestGenericOpEltwiseSFPU) {
    const std::vector<std::pair<std::string, std::string>> sfpu_defines = {
        {"SFPU_OP_EXP_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "exp_tile_init(); exp_tile(0);"}};

    uint32_t num_tiles = 4;
    uint32_t src_bank_id = 0;
    uint32_t dst_bank_id = 0;

    auto shape = ttnn::Shape{1, num_tiles, tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH};
    Tensor input_tensor = ttnn::random::random(shape, DataType::BFLOAT16);
    ttnn::MemoryConfig dram_memory_config =
        ttnn::MemoryConfig{tt::tt_metal::TensorMemoryLayout::INTERLEAVED, tt::tt_metal::BufferType::DRAM};

    Tensor device_input_tensor = input_tensor.to_layout(Layout::TILE).to_device(this->device_, dram_memory_config);
    Tensor device_output_tensor = ttnn::create_device_tensor(
        tt::tt_metal::TensorSpec(
            device_input_tensor.logical_shape(),
            tt::tt_metal::TensorLayout(
                device_input_tensor.dtype(),
                ttnn::PageConfig(device_input_tensor.layout()),
                device_input_tensor.memory_config())),
        device_input_tensor.device());

    auto input_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(device_input_tensor.dtype());

    CoreCoord core = {0, 0};
    CoreRange core_range = {core, core};
    CoreRangeSet device_cores = std::set<CoreRange>({core_range});
    tt::CBIndex cb_in_id = tt::CBIndex::c_0;
    tt::CBIndex cb_out_id = tt::CBIndex::c_16;

    CBFormatDescriptor input_cb_format_descriptor = {
        .buffer_index = cb_in_id,
        .data_format = input_cb_data_format,
        .page_size = tt::tile_size(input_cb_data_format),
    };
    CBFormatDescriptor output_cb_format_descriptor = {
        .buffer_index = cb_out_id,
        .data_format = input_cb_data_format,
        .page_size = tt::tile_size(input_cb_data_format),
    };
    CBDescriptor input_cb_descriptor = {
        .total_size = 2 * tt::tile_size(input_cb_data_format),
        .core_ranges = device_cores,
        .format_descriptors = {input_cb_format_descriptor},
    };
    CBDescriptor output_cb_descriptor = {
        .total_size = 2 * tt::tile_size(input_cb_data_format),
        .core_ranges = device_cores,
        .format_descriptors = {output_cb_format_descriptor},
    };

    KernelDescriptor::CompileTimeArgs reader_compile_time_args;
    TensorAccessorArgs(device_input_tensor.mesh_tensor()).append_to(reader_compile_time_args);
    KernelDescriptor::CompileTimeArgs writer_compile_time_args = {(std::uint32_t)cb_out_id};
    TensorAccessorArgs(device_output_tensor.mesh_tensor()).append_to(writer_compile_time_args);

    // only core (0, 0) is used
    const KernelDescriptor::CoreRuntimeArgs reader_rt_args = {
        device_input_tensor.buffer()->address(), num_tiles, src_bank_id};
    const KernelDescriptor::RuntimeArgs reader_rt_args_per_core = {{{0, 0}, reader_rt_args}};

    const KernelDescriptor::CoreRuntimeArgs writer_rt_args = {
        device_output_tensor.buffer()->address(), num_tiles, dst_bank_id};
    const KernelDescriptor::RuntimeArgs writer_rt_args_per_core = {{{0, 0}, writer_rt_args}};

    KernelDescriptor reader_kernel_descriptor = {
        .kernel_source =
            "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/reader_unary_interleaved_start_id.cpp",
        .core_ranges = device_cores,
        .compile_time_args = reader_compile_time_args,
        .runtime_args = reader_rt_args_per_core,
        .common_runtime_args = {},
        .config = tt::tt_metal::ReaderConfigDescriptor{},
    };
    KernelDescriptor writer_kernel_descriptor = {
        .kernel_source =
            "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/writer_unary_interleaved_start_id.cpp",
        .core_ranges = device_cores,
        .compile_time_args = writer_compile_time_args,
        .runtime_args = writer_rt_args_per_core,
        .common_runtime_args = {},
        .config = tt::tt_metal::WriterConfigDescriptor{},
    };
    KernelDescriptor compute_kernel_descriptor = {
        .kernel_source = "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_sfpu.cpp",
        .core_ranges = device_cores,
        .compile_time_args = {num_tiles, 1},
        .defines = sfpu_defines,
        .runtime_args = {{{0, 0}, {}}},
        .common_runtime_args = {},
        .config = tt::tt_metal::ComputeConfigDescriptor{},
    };

    ProgramDescriptor program_descriptor = {
        .kernels = {reader_kernel_descriptor, writer_kernel_descriptor, compute_kernel_descriptor},
        .semaphores = {},
        .cbs = {input_cb_descriptor, output_cb_descriptor},
    };

    log_info(tt::LogTest, "Running ttnn unary exp");
    Tensor golden = ttnn::exp(device_input_tensor);
    log_info(tt::LogTest, "Running generic_op unary exp");
    Tensor device_output = ttnn::generic_op(std::vector{device_input_tensor, device_output_tensor}, program_descriptor);

    auto allclose = ttnn::allclose<bfloat16>(golden.cpu(), device_output.cpu());

    ASSERT_TRUE(allclose);
}

TEST_F(TTNNFixtureWithDevice, TestGenericOpProgramCache) {
    log_info(tt::LogTest, "Running {}", __func__);

    const std::vector<std::pair<std::string, std::string>> sfpu_defines = {
        {"SFPU_OP_EXP_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "exp_tile_init(); exp_tile(0);"}};

    ttnn::Shape shape{1, 1, tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH};

    // Setup initial tensors
    Tensor input_tensor_1 = ttnn::random::random(shape, DataType::BFLOAT16);
    Tensor device_input_tensor_1 = input_tensor_1.to_layout(Layout::TILE).to_device(this->device_);
    Tensor device_output_tensor_1 = ttnn::create_device_tensor(device_input_tensor_1.tensor_spec(), this->device_);

    auto input_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(device_input_tensor_1.dtype());
    uint32_t num_tiles = device_input_tensor_1.physical_volume() / tt::constants::TILE_HW;

    CoreCoord core = {0, 0};
    CoreRange core_range = {core, core};
    CoreRangeSet device_cores = CoreRangeSet(core_range);
    tt::CBIndex cb_in_id = tt::CBIndex::c_0;
    tt::CBIndex cb_out_id = tt::CBIndex::c_16;

    CBDescriptor input_cb_descriptor = {
        .total_size = 2 * tt::tile_size(input_cb_data_format),
        .core_ranges = device_cores,
        .format_descriptors = {{cb_in_id, input_cb_data_format, tt::tile_size(input_cb_data_format)}},
    };
    CBDescriptor output_cb_descriptor = {
        .total_size = 2 * tt::tile_size(input_cb_data_format),
        .core_ranges = device_cores,
        .format_descriptors = {{cb_out_id, input_cb_data_format, tt::tile_size(input_cb_data_format)}},
    };

    KernelDescriptor::CompileTimeArgs reader_ct_args;
    TensorAccessorArgs(device_input_tensor_1.mesh_tensor()).append_to(reader_ct_args);
    KernelDescriptor::CompileTimeArgs writer_ct_args = {(uint32_t)cb_out_id};
    TensorAccessorArgs(device_output_tensor_1.mesh_tensor()).append_to(writer_ct_args);

    ProgramDescriptor program_descriptor = {
        .kernels =
            {{
                 .kernel_source = "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/"
                                  "reader_unary_interleaved_start_id.cpp",
                 .core_ranges = device_cores,
                 .compile_time_args = reader_ct_args,
                 .runtime_args = {{{0, 0}, {device_input_tensor_1.buffer()->address(), num_tiles, 0u}}},
                 .config = tt::tt_metal::ReaderConfigDescriptor{},
             },
             {
                 .kernel_source = "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/"
                                  "writer_unary_interleaved_start_id.cpp",
                 .core_ranges = device_cores,
                 .compile_time_args = writer_ct_args,
                 .runtime_args = {{{0, 0}, {device_output_tensor_1.buffer()->address(), num_tiles, 0u}}},
                 .config = tt::tt_metal::WriterConfigDescriptor{},
             },
             {
                 .kernel_source = "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_sfpu.cpp",
                 .core_ranges = device_cores,
                 .compile_time_args = {num_tiles, 1},
                 .defines = sfpu_defines,
                 .runtime_args = {{{0, 0}, {}}},
                 .config = tt::tt_metal::ComputeConfigDescriptor{},
             }},
        .semaphores = {},
        .cbs = {input_cb_descriptor, output_cb_descriptor},
    };

    // Test 1: Program Cache Miss - first run
    log_info(tt::LogTest, "Test 1: Program Cache Miss");
    ttnn::generic_op(std::vector{device_input_tensor_1, device_output_tensor_1}, program_descriptor);
    Tensor golden_1 = ttnn::exp(device_input_tensor_1);
    TT_FATAL(ttnn::allclose<bfloat16>(golden_1.cpu(), device_output_tensor_1.cpu()), "First run correctness failed");
    TT_FATAL(
        this->device_->num_program_cache_entries() == 2,
        "Expected 2 cache entries, got {}",
        this->device_->num_program_cache_entries());

    // Test 2: Program Cache Hit - same tensors
    log_info(tt::LogTest, "Test 2: Program Cache Hit - same tensors");
    ttnn::generic_op(std::vector{device_input_tensor_1, device_output_tensor_1}, program_descriptor);
    TT_FATAL(ttnn::allclose<bfloat16>(golden_1.cpu(), device_output_tensor_1.cpu()), "Second run correctness failed");
    TT_FATAL(
        this->device_->num_program_cache_entries() == 2,
        "Expected 2 cache entries after cache hit, got {}",
        this->device_->num_program_cache_entries());

    // Test 3: Program Cache Hit with different tensors (different addresses)
    log_info(tt::LogTest, "Test 3: Program Cache Hit - different tensor addresses");
    auto dummy_tensor = ttnn::random::uniform(bfloat16(0.0f), bfloat16(0.0f), ttnn::Shape({1, 1, 32, 32}))
                            .to_layout(Layout::TILE)
                            .to_device(this->device_);

    Tensor input_tensor_2 = ttnn::random::random(shape, DataType::BFLOAT16);
    Tensor device_input_tensor_2 = input_tensor_2.to_layout(Layout::TILE).to_device(this->device_);
    Tensor device_output_tensor_2 = ttnn::create_device_tensor(device_input_tensor_2.tensor_spec(), this->device_);

    program_descriptor.kernels[0].runtime_args[0].first = {0, 0};
    program_descriptor.kernels[0].runtime_args[0].second = {device_input_tensor_2.buffer()->address(), num_tiles, 0};
    program_descriptor.kernels[1].runtime_args[0].first = {0, 0};
    program_descriptor.kernels[1].runtime_args[0].second = {device_output_tensor_2.buffer()->address(), num_tiles, 0};

    ttnn::generic_op(std::vector{device_input_tensor_2, device_output_tensor_2}, program_descriptor);
    Tensor golden_2 = ttnn::exp(device_input_tensor_2);
    TT_FATAL(
        ttnn::allclose<bfloat16>(golden_2.cpu(), device_output_tensor_2.cpu()),
        "Third run with different addresses failed - override_runtime_arguments not working correctly!");
    TT_FATAL(
        this->device_->num_program_cache_entries() == 2,
        "Expected 2 cache entries after cache hit with new addresses, got {}",
        this->device_->num_program_cache_entries());
}

TEST_F(TTNNFixtureWithDevice, TestGenericOpProgramCacheCommonRuntimeArgs) {
    // Regression test: apply_descriptor_runtime_args must update common_runtime_args
    // in-place on cache hits.  SetCommonRuntimeArgs has a TT_FATAL requiring the
    // args to be empty, so calling it on a reused program crashes.
    log_info(tt::LogTest, "Running {}", __func__);

    const std::vector<std::pair<std::string, std::string>> sfpu_defines = {
        {"SFPU_OP_EXP_INCLUDE", "1"}, {"SFPU_OP_CHAIN_0", "exp_tile_init(); exp_tile(0);"}};

    ttnn::Shape shape{1, 1, tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH};

    Tensor input_tensor_1 = ttnn::random::random(shape, DataType::BFLOAT16);
    Tensor device_input_tensor_1 = input_tensor_1.to_layout(Layout::TILE).to_device(this->device_);
    Tensor device_output_tensor_1 = ttnn::create_device_tensor(device_input_tensor_1.tensor_spec(), this->device_);

    auto input_cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(device_input_tensor_1.dtype());
    uint32_t num_tiles = device_input_tensor_1.physical_volume() / tt::constants::TILE_HW;

    CoreCoord core = {0, 0};
    CoreRange core_range = {core, core};
    CoreRangeSet device_cores = CoreRangeSet(core_range);
    tt::CBIndex cb_in_id = tt::CBIndex::c_0;
    tt::CBIndex cb_out_id = tt::CBIndex::c_16;

    CBDescriptor input_cb_descriptor = {
        .total_size = 2 * tt::tile_size(input_cb_data_format),
        .core_ranges = device_cores,
        .format_descriptors = {{cb_in_id, input_cb_data_format, tt::tile_size(input_cb_data_format)}},
    };
    CBDescriptor output_cb_descriptor = {
        .total_size = 2 * tt::tile_size(input_cb_data_format),
        .core_ranges = device_cores,
        .format_descriptors = {{cb_out_id, input_cb_data_format, tt::tile_size(input_cb_data_format)}},
    };

    KernelDescriptor::CompileTimeArgs reader_ct_args;
    TensorAccessorArgs(device_input_tensor_1.mesh_tensor()).append_to(reader_ct_args);
    KernelDescriptor::CompileTimeArgs writer_ct_args = {(uint32_t)cb_out_id};
    TensorAccessorArgs(device_output_tensor_1.mesh_tensor()).append_to(writer_ct_args);

    // Use common_runtime_args on the reader kernel — the kernel reads per-core
    // args for the buffer address, and the common args are unused padding, but
    // the descriptor infrastructure must handle them on cache hits without crashing.
    ProgramDescriptor program_descriptor = {
        .kernels =
            {{
                 .kernel_source = "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/"
                                  "reader_unary_interleaved_start_id.cpp",
                 .core_ranges = device_cores,
                 .compile_time_args = reader_ct_args,
                 .runtime_args = {{{0, 0}, {device_input_tensor_1.buffer()->address(), num_tiles, 0u}}},
                 .common_runtime_args = {device_input_tensor_1.buffer()->address(), num_tiles, 0u},
                 .config = tt::tt_metal::ReaderConfigDescriptor{},
             },
             {
                 .kernel_source = "ttnn/cpp/ttnn/operations/eltwise/unary/device/kernels/dataflow/"
                                  "writer_unary_interleaved_start_id.cpp",
                 .core_ranges = device_cores,
                 .compile_time_args = writer_ct_args,
                 .runtime_args = {{{0, 0}, {device_output_tensor_1.buffer()->address(), num_tiles, 0u}}},
                 .common_runtime_args = {device_output_tensor_1.buffer()->address(), num_tiles, 0u},
                 .config = tt::tt_metal::WriterConfigDescriptor{},
             },
             {
                 .kernel_source = "tests/tt_metal/tt_metal/test_kernels/compute/eltwise_sfpu.cpp",
                 .core_ranges = device_cores,
                 .compile_time_args = {num_tiles, 1},
                 .defines = sfpu_defines,
                 .runtime_args = {{{0, 0}, {}}},
                 .config = tt::tt_metal::ComputeConfigDescriptor{},
             }},
        .semaphores = {},
        .cbs = {input_cb_descriptor, output_cb_descriptor},
    };

    // Run 1: Cache miss — creates program, sets common_runtime_args for the first time
    log_info(tt::LogTest, "Run 1: Cache miss with common_runtime_args");
    ttnn::generic_op(std::vector{device_input_tensor_1, device_output_tensor_1}, program_descriptor);
    Tensor golden_1 = ttnn::exp(device_input_tensor_1);
    TT_FATAL(ttnn::allclose<bfloat16>(golden_1.cpu(), device_output_tensor_1.cpu()), "First run correctness failed");

    // Run 2: Cache hit — apply_descriptor_runtime_args must update common_runtime_args
    // in-place.  Before the fix, this would crash with:
    //   TT_FATAL: "Illegal Common Runtime Args: Can only set common runtime args once."
    log_info(tt::LogTest, "Run 2: Cache hit with common_runtime_args (regression check)");
    ttnn::generic_op(std::vector{device_input_tensor_1, device_output_tensor_1}, program_descriptor);
    TT_FATAL(
        ttnn::allclose<bfloat16>(golden_1.cpu(), device_output_tensor_1.cpu()),
        "Second run (cache hit) correctness failed — common_runtime_args update broken");

    // Run 3: Cache hit with different buffer addresses in common_runtime_args
    log_info(tt::LogTest, "Run 3: Cache hit with updated common_runtime_args addresses");
    auto dummy_tensor = ttnn::random::uniform(bfloat16(0.0f), bfloat16(0.0f), ttnn::Shape({1, 1, 32, 32}))
                            .to_layout(Layout::TILE)
                            .to_device(this->device_);

    Tensor input_tensor_2 = ttnn::random::random(shape, DataType::BFLOAT16);
    Tensor device_input_tensor_2 = input_tensor_2.to_layout(Layout::TILE).to_device(this->device_);
    Tensor device_output_tensor_2 = ttnn::create_device_tensor(device_input_tensor_2.tensor_spec(), this->device_);

    // Update both per-core and common runtime args with new addresses
    program_descriptor.kernels[0].runtime_args[0].second = {device_input_tensor_2.buffer()->address(), num_tiles, 0};
    program_descriptor.kernels[0].common_runtime_args = {device_input_tensor_2.buffer()->address(), num_tiles, 0};
    program_descriptor.kernels[1].runtime_args[0].second = {device_output_tensor_2.buffer()->address(), num_tiles, 0};
    program_descriptor.kernels[1].common_runtime_args = {device_output_tensor_2.buffer()->address(), num_tiles, 0};

    ttnn::generic_op(std::vector{device_input_tensor_2, device_output_tensor_2}, program_descriptor);
    Tensor golden_2 = ttnn::exp(device_input_tensor_2);
    TT_FATAL(
        ttnn::allclose<bfloat16>(golden_2.cpu(), device_output_tensor_2.cpu()),
        "Third run with updated common_runtime_args addresses failed");
}

TEST_F(TTNNFixtureWithDevice, TestGenericOpSemaphoreDescriptorValidId) {
    // Test that valid semaphore IDs work correctly
    log_info(tt::LogTest, "Running {}", __func__);

    CoreCoord core = {0, 0};
    CoreRange core_range = {core, core};
    CoreRangeSet device_cores = CoreRangeSet(core_range);

    SemaphoreDescriptor sem_descriptor_1 = {
        .id = 0,
        .core_type = tt::CoreType::WORKER,
        .core_ranges = device_cores,
        .initial_value = 0,
    };
    SemaphoreDescriptor sem_descriptor_2 = {
        .id = 1,
        .core_type = tt::CoreType::WORKER,
        .core_ranges = device_cores,
        .initial_value = 1,
    };

    ProgramDescriptor program_descriptor = {
        .kernels = {},
        .semaphores = {sem_descriptor_1, sem_descriptor_2},
        .cbs = {},
    };

    EXPECT_NO_THROW({ tt::tt_metal::Program program(*this->device_, program_descriptor); });
}

TEST_F(TTNNFixtureWithDevice, TestGenericOpSemaphoreDescriptorInvalidIdExceedsMax) {
    // Test that semaphore ID exceeding NUM_SEMAPHORES (16) throws an error
    log_info(tt::LogTest, "Running {}", __func__);

    CoreCoord core = {0, 0};
    CoreRange core_range = {core, core};
    CoreRangeSet device_cores = CoreRangeSet(core_range);

    SemaphoreDescriptor invalid_sem_descriptor = {
        .id = NUM_SEMAPHORES,
        .core_type = tt::CoreType::WORKER,
        .core_ranges = device_cores,
        .initial_value = 0,
    };

    ProgramDescriptor program_descriptor = {
        .kernels = {},
        .semaphores = {invalid_sem_descriptor},
        .cbs = {},
    };

    EXPECT_THROW({ tt::tt_metal::Program program(*this->device_, program_descriptor); }, std::exception);
}

TEST_F(TTNNFixtureWithDevice, TestGenericOpSemaphoreDescriptorDuplicateIdOnOverlappingCores) {
    // Test that duplicate semaphore IDs on overlapping cores throw an error
    log_info(tt::LogTest, "Running {}", __func__);

    // Overlap on core (0, 0)
    CoreRange core_range_1 = {CoreCoord(0, 0), CoreCoord(0, 1)};
    CoreRange core_range_2 = {CoreCoord(0, 0), CoreCoord(1, 0)};

    SemaphoreDescriptor sem_descriptor_1 = {
        .id = 0,
        .core_type = tt::CoreType::WORKER,
        .core_ranges = CoreRangeSet(core_range_1),
        .initial_value = 0,
    };
    SemaphoreDescriptor sem_descriptor_2 = {
        .id = 0,
        .core_type = tt::CoreType::WORKER,
        .core_ranges = CoreRangeSet(core_range_2),
        .initial_value = 1,
    };

    ProgramDescriptor program_descriptor = {
        .kernels = {},
        .semaphores = {sem_descriptor_1, sem_descriptor_2},
        .cbs = {},
    };

    EXPECT_THROW({ tt::tt_metal::Program program(*this->device_, program_descriptor); }, std::exception);
}

TEST_F(TTNNFixtureWithDevice, TestGenericOpSemaphoreDescriptorSameIdNonOverlappingCores) {
    // Test that same semaphore ID on non-overlapping cores is allowed
    log_info(tt::LogTest, "Running {}", __func__);

    CoreRangeSet cores_0 = CoreRangeSet(CoreRange({0, 0}, {0, 0}));
    CoreRangeSet cores_1 = CoreRangeSet(CoreRange({1, 0}, {1, 0}));

    SemaphoreDescriptor sem_on_core_0 = {
        .id = 0,
        .core_type = tt::CoreType::WORKER,
        .core_ranges = cores_0,
        .initial_value = 0,
    };
    SemaphoreDescriptor sem_on_core_1 = {
        .id = 0,
        .core_type = tt::CoreType::WORKER,
        .core_ranges = cores_1,
        .initial_value = 1,
    };

    ProgramDescriptor program_descriptor = {
        .kernels = {},
        .semaphores = {sem_on_core_0, sem_on_core_1},
        .cbs = {},
    };

    EXPECT_NO_THROW({ tt::tt_metal::Program program(*this->device_, program_descriptor); });
}

class MeshDevice1x4FabricFixture : public MeshDeviceFixtureBase {
protected:
    MeshDevice1x4FabricFixture() : MeshDeviceFixtureBase(Config{.mesh_shape = MeshShape{1, 4}}) {
        tt::tt_fabric::SetFabricConfig(tt::tt_fabric::FabricConfig::FABRIC_1D);
    }
    void TearDown() override {
        MeshDeviceFixtureBase::TearDown();
        tt::tt_fabric::SetFabricConfig(tt::tt_fabric::FabricConfig::DISABLED);
    }
};

TEST_F(MeshDevice1x4FabricFixture, TestGenericOpAllGather) {
    // This test replicates AllGatherReturnedTensor test in test_multi_tensor_ccl.cpp but with the generic op.
    // Hardcoded for 1x4 linear topology with 1 worker per direction and 1 link.
    log_info(tt::LogTest, "Running {}: all_gather via generic_op with MUX", __func__);

    constexpr uint32_t ring_size = 4;

    tt::tt_metal::TensorSpec tensor_spec(
        ttnn::Shape({1, 8, 1024, 768}),
        TensorLayout(tt::tt_metal::DataType::BFLOAT16, PageConfig(tt::tt_metal::Layout::TILE), MemoryConfig{}));
    tt::tt_metal::TensorSpec output_tensor_spec(
        ttnn::Shape({ring_size, 8, 1024, 768}),
        TensorLayout(tt::tt_metal::DataType::BFLOAT16, PageConfig(tt::tt_metal::Layout::TILE), MemoryConfig{}));

    // Create per-device tensors with unique data
    // Note: submeshes must be kept alive until after aggregate() is called
    std::vector<std::shared_ptr<tt::tt_metal::distributed::MeshDevice>> submeshes;
    std::vector<ttnn::Tensor> input_tensors, output_tensors;
    for (uint32_t dev_idx = 0; dev_idx < ring_size; dev_idx++) {
        submeshes.push_back(mesh_device_->create_submesh(MeshShape(1, 1), MeshCoordinate(0, dev_idx)));
        std::vector<bfloat16> data(tensor_spec.logical_shape().volume(), bfloat16(static_cast<float>(dev_idx)));
        input_tensors.push_back(Tensor::from_vector(std::move(data), tensor_spec).to_device(submeshes.back().get()));
        std::vector<bfloat16> out_data(output_tensor_spec.logical_shape().volume(), bfloat16(-1));
        output_tensors.push_back(
            Tensor::from_vector(std::move(out_data), output_tensor_spec).to_device(submeshes.back().get()));
    }

    auto input_tensor = ttnn::experimental::unit_mesh::aggregate(input_tensors);
    auto output_tensor = ttnn::experimental::unit_mesh::aggregate(output_tensors);

    mesh_device_->quiesce_devices();

    // =========================================================================
    // Configuration - hardcoded for this test case
    // =========================================================================
    tt::DataFormat df = tt::tt_metal::datatype_to_dataformat_converter(tt::tt_metal::DataType::BFLOAT16);
    const size_t packet_size_bytes = tt::tt_fabric::get_tt_fabric_channel_buffer_size_bytes(*mesh_device_);
    const uint32_t page_size = tensor_spec.compute_page_size_bytes();
    const uint32_t num_pages_per_packet = static_cast<uint32_t>(packet_size_bytes / page_size);
    const uint32_t num_tiles_to_write_per_packet = std::min(4u, num_pages_per_packet);
    const uint32_t cb_num_pages = 3 * num_tiles_to_write_per_packet;

    // Shape info for {1, 8, 1024, 768} with gather_dim=0
    const auto& input_shape = input_tensor.padded_shape();
    const auto& output_shape = output_tensor.padded_shape();
    const uint32_t input_tensor_Wt = input_shape[-1] / tt::constants::TILE_WIDTH;
    const uint32_t input_tensor_Ht = input_shape[-2] / tt::constants::TILE_HEIGHT;
    const uint32_t output_tensor_Wt = output_shape[-1] / tt::constants::TILE_WIDTH;
    const uint32_t output_tensor_Ht = output_shape[-2] / tt::constants::TILE_HEIGHT;
    const uint32_t batch_head_size = input_shape[0] * input_shape[1];  // 1 * 8 = 8
    const uint32_t input_tensor_C = input_shape[1];                    // 8
    const uint32_t output_tensor_C = output_shape[1];                  // 8
    const uint32_t input_tensor_num_pages = input_tensor.physical_volume() / tt::constants::TILE_HW;
    const uint32_t single_batch_head_num_pages = input_tensor_num_pages / batch_head_size;

    // Tile range - single worker handles all pages
    const uint32_t tile_start = 0;
    const uint32_t tile_end = single_batch_head_num_pages;
    constexpr uint32_t HEURISTIC_MAX_CHUNKS_PER_SYNC = 160;
    const uint32_t chunks_per_sync =
        std::min(std::max(tile_end / num_tiles_to_write_per_packet, 1u), HEURISTIC_MAX_CHUNKS_PER_SYNC);

    auto sd_id = mesh_device_->get_sub_device_ids().at(0);
    auto available_cores = mesh_device_->worker_cores(tt::tt_metal::HalProgrammableCoreType::TENSIX, sd_id);
    std::vector<ttnn::GlobalSemaphore> global_semaphores = {
        ttnn::global_semaphore::create_global_semaphore(mesh_device_.get(), available_cores, 0),
        ttnn::global_semaphore::create_global_semaphore(mesh_device_.get(), available_cores, 0),
    };
    tt::tt_metal::distributed::Synchronize(*mesh_device_, std::nullopt, {});

    // Fixed core layout for all devices
    CoreCoord mux_fwd_core = {0, 0};
    CoreCoord worker_fwd_core = {1, 0};
    CoreCoord mux_bwd_core = {2, 0};
    CoreCoord worker_bwd_core = {3, 0};

    CoreRangeSet worker_cores(std::set<CoreRange>{CoreRange(worker_fwd_core), CoreRange(worker_bwd_core)});
    CoreRangeSet mux_fwd_core_set(std::set<CoreRange>{CoreRange(mux_fwd_core)});
    CoreRangeSet mux_bwd_core_set(std::set<CoreRange>{CoreRange(mux_bwd_core)});

    auto mux_fwd_virtual = mesh_device_->worker_core_from_logical_core(mux_fwd_core);
    auto mux_bwd_virtual = mesh_device_->worker_core_from_logical_core(mux_bwd_core);
    auto worker_fwd_virtual = mesh_device_->worker_core_from_logical_core(worker_fwd_core);
    auto worker_bwd_virtual = mesh_device_->worker_core_from_logical_core(worker_bwd_core);

    // =========================================================================
    // Build MeshProgramDescriptor for each device in the 1x4 line
    // =========================================================================
    tt::tt_metal::experimental::MeshProgramDescriptor mesh_program_descriptor;

    for (uint32_t ring_index = 0; ring_index < ring_size; ring_index++) {
        MeshCoordinate device_coord(0, ring_index);

        // For 1x4 linear topology:
        // - has_forward: all except last device (index 3)
        // - has_backward: all except first device (index 0)
        // - num_targets_forward: devices after this one = ring_size - 1 - ring_index
        // - num_targets_backward: devices before this one = ring_index
        const bool has_forward = ring_index < ring_size - 1;
        const bool has_backward = ring_index > 0;
        const uint32_t num_targets_forward = ring_size - 1 - ring_index;
        const uint32_t num_targets_backward = ring_index;

        // Circular Buffer
        tt::CBIndex sender_cb_index = tt::CBIndex::c_0;
        CBDescriptor cb_desc = {
            .total_size = cb_num_pages * page_size,
            .core_ranges = worker_cores,
            .format_descriptors = {{sender_cb_index, df, page_size}},
        };

        // Semaphores - 5 per worker core
        ProgramDescriptor::SemaphoreDescriptors semaphores;
        for (uint32_t i = 0; i < 5; i++) {
            semaphores.push_back(
                {.id = i,
                 .core_type = tt::CoreType::WORKER,
                 .core_ranges = CoreRangeSet({CoreRange(worker_fwd_core)}),
                 .initial_value = 0});
        }
        for (uint32_t i = 0; i < 5; i++) {
            semaphores.push_back(
                {.id = i,
                 .core_type = tt::CoreType::WORKER,
                 .core_ranges = CoreRangeSet({CoreRange(worker_bwd_core)}),
                 .initial_value = 0});
        }

        ProgramDescriptor program_desc = {.kernels = {}, .semaphores = semaphores, .cbs = {cb_desc}};

        // The mux map goes in program-local L1 on this device's mux cores, so the config's addresses are offsets.
        // The writer waits for the address the mux publishes and adds it to them.
        tt::tt_fabric::FabricMuxConfig mux_config(
            *mesh_device_,
            1,  // num_workers_per_direction
            0,  // num_header_only_channels
            1,  // num_buffers_per_channel
            0,  // num_buffers_header_only_channel
            packet_size_bytes,
            0);  // base_l1_address
        std::set<CoreRange> active_mux_cores;
        if (has_forward) {
            active_mux_cores.insert(CoreRange(mux_fwd_core));
        }
        if (has_backward) {
            active_mux_cores.insert(CoreRange(mux_bwd_core));
        }
        mux_config.place_in_program_local_l1(program_desc, CoreRangeSet(active_mux_cores));
        const auto mux_ct_args = mux_config.get_fabric_mux_compile_time_args();

        // Common CT args for reader/writer
        std::vector<uint32_t> common_ct_args = {
            ring_size,
            ring_index,
            static_cast<uint32_t>(sender_cb_index),
            num_tiles_to_write_per_packet,
            page_size,
            num_targets_forward,
            num_targets_backward,
            static_cast<uint32_t>(ttnn::ccl::Topology::Linear),
            0,  // gather_dim
            batch_head_size,
            input_tensor_Wt,
            input_tensor_Ht,
            input_tensor_C,
            output_tensor_Wt,
            output_tensor_Ht,
            output_tensor_C,
            0,  // fuse_op
            0,  // reverse_order
        };

        // Reader CT args
        std::vector<uint32_t> reader_ct_args = common_ct_args;
        tt::tt_metal::TensorAccessorArgs(input_tensor.mesh_tensor()).append_to(reader_ct_args);
        tt::tt_metal::TensorAccessorArgs(output_tensor.mesh_tensor()).append_to(reader_ct_args);

        // Writer CT args
        std::vector<uint32_t> writer_ct_args = common_ct_args;
        // Keep this manual descriptor in sync with minimal_default_writer.cpp. The writer
        // consumes this argument before the optional worker-mux configuration; the reader
        // does not consume it, so it must not be part of common_ct_args.
        writer_ct_args.push_back(ring_size - 1);  // barrier_target_count
        // fabric_mux_connection_ct_args
        writer_ct_args.push_back(mux_config.get_num_buffers(tt::tt_fabric::FabricMuxChannelType::FULL_SIZE_CHANNEL));
        writer_ct_args.push_back(
            mux_config.get_buffer_size_bytes(tt::tt_fabric::FabricMuxChannelType::FULL_SIZE_CHANNEL));
        writer_ct_args.push_back(mux_config.get_l1_base_semaphore_id());
        writer_ct_args.push_back(mux_config.get_termination_signal_address());
        writer_ct_args.push_back(1);  // num_workers_per_direction

        // Routing args: unicast (2 args) + mcast (6 args) per direction
        // Forward direction
        if (has_forward) {
            writer_ct_args.insert(writer_ct_args.end(), {0u, 1u});  // unicast: {dst_mesh_id=0, distance=1}
            writer_ct_args.insert(writer_ct_args.end(), {1u, num_targets_forward, 0u, 0u, 0u, 0u});  // mcast
        } else {
            writer_ct_args.insert(writer_ct_args.end(), {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u});  // no target
        }
        // Backward direction
        if (has_backward) {
            writer_ct_args.insert(writer_ct_args.end(), {0u, 1u});  // unicast: {dst_mesh_id=0, distance=1}
            writer_ct_args.insert(writer_ct_args.end(), {1u, num_targets_backward, 0u, 0u, 0u, 0u});  // mcast
        } else {
            writer_ct_args.insert(writer_ct_args.end(), {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u});  // no target
        }
        tt::tt_metal::TensorAccessorArgs(output_tensor.mesh_tensor()).append_to(writer_ct_args);

        // Keep this manual descriptor in sync with minimal_default_reader.cpp / minimal_default_writer.cpp.
        // Tensor addresses and semaphores are common RT args laid out by ttnn::ccl::AllGatherCommonArgs;
        // each kernel picks its direction's semaphore as semaphore_0 + direction.
        using AllGatherArgs = ttnn::ccl::AllGatherCommonArgs;
        tt::tt_metal::KernelDescriptor::RTArgList common_rt_args;
        common_rt_args.reserve(AllGatherArgs::count);
        common_rt_args.push_back(input_tensor.mesh_tensor());
        common_rt_args.push_back(output_tensor.mesh_tensor());
        common_rt_args.push_back(0u);  // barrier_sem (unused: use_barrier_sem = false)
        common_rt_args.push_back(static_cast<uint32_t>(global_semaphores.at(0).address()));
        common_rt_args.push_back(static_cast<uint32_t>(global_semaphores.at(1).address()));

        // Build worker RT args helper
        auto build_worker_rt_args = [&](uint32_t dir,
                                        CoreCoord worker_virtual,
                                        CoreCoord mux_virtual,
                                        CoreCoord opposite_virtual,
                                        bool mux_valid) {
            std::vector<uint32_t> reader_rt = {
                dir,
                tile_start,
                tile_end,
                0,  // start_pages_in_row (tile_start % input_tensor_Wt = 0)
                0,  // start_row_offset (tile_start / input_tensor_Wt * output_tensor_Wt = 0)
                chunks_per_sync,
            };

            std::vector<uint32_t> writer_rt = {
                worker_virtual.x,
                worker_virtual.y,
                0u,  // use_barrier_sem = false
                opposite_virtual.x,
                opposite_virtual.y,
                dir,
                tile_start,
                tile_end,
                0,  // start_pages_in_row
                0,  // start_row_offset
                chunks_per_sync,
            };

            // fabric_mux_connection_rt_args
            writer_rt.push_back(mux_valid ? 1 : 0);
            writer_rt.push_back(1);  // is_termination_master
            writer_rt.push_back(mux_virtual.x);
            writer_rt.push_back(mux_virtual.y);
            writer_rt.push_back(
                mux_config.get_channel_base_address(tt::tt_fabric::FabricMuxChannelType::FULL_SIZE_CHANNEL, 0));
            writer_rt.push_back(
                mux_config.get_connection_info_address(tt::tt_fabric::FabricMuxChannelType::FULL_SIZE_CHANNEL, 0));
            writer_rt.push_back(
                mux_config.get_connection_handshake_address(tt::tt_fabric::FabricMuxChannelType::FULL_SIZE_CHANNEL, 0));
            writer_rt.push_back(
                mux_config.get_flow_control_address(tt::tt_fabric::FabricMuxChannelType::FULL_SIZE_CHANNEL, 0));
            writer_rt.push_back(
                mux_config.get_buffer_index_address(tt::tt_fabric::FabricMuxChannelType::FULL_SIZE_CHANNEL, 0));
            writer_rt.push_back(
                mux_config.get_channel_credits_stream_id(tt::tt_fabric::FabricMuxChannelType::FULL_SIZE_CHANNEL, 0));
            // Semaphore IDs 0-4
            for (uint32_t i = 0; i < 5; i++) {
                writer_rt.push_back(i);
            }
            writer_rt.push_back(worker_virtual.x);  // termination_master coords = self
            writer_rt.push_back(worker_virtual.y);

            return std::make_pair(reader_rt, writer_rt);
        };

        auto [fwd_reader_rt, fwd_writer_rt] =
            build_worker_rt_args(0, worker_fwd_virtual, mux_fwd_virtual, worker_bwd_virtual, has_forward);
        auto [bwd_reader_rt, bwd_writer_rt] =
            build_worker_rt_args(1, worker_bwd_virtual, mux_bwd_virtual, worker_fwd_virtual, has_backward);

        // MUX RT args
        const auto src_node_id = mesh_device_->get_fabric_node_id(device_coord);

        std::vector<uint32_t> fwd_mux_rt, bwd_mux_rt;
        if (has_forward) {
            const auto dst_node_id = mesh_device_->get_fabric_node_id(MeshCoordinate(0, ring_index + 1));
            fwd_mux_rt = mux_config.get_fabric_mux_run_time_args<ProgramDescriptor>(
                *mesh_device_, src_node_id, dst_node_id, 0, program_desc, mux_fwd_core);
        }
        if (has_backward) {
            const auto dst_node_id = mesh_device_->get_fabric_node_id(MeshCoordinate(0, ring_index - 1));
            bwd_mux_rt = mux_config.get_fabric_mux_run_time_args<ProgramDescriptor>(
                *mesh_device_, src_node_id, dst_node_id, 0, program_desc, mux_bwd_core);
        }

        // Kernel Descriptors
        program_desc.kernels.push_back({
            .kernel_source =
                "ttnn/cpp/ttnn/operations/experimental/ccl/all_gather_async/device/kernels/minimal_default_reader.cpp",
            .core_ranges = worker_cores,
            .compile_time_args = reader_ct_args,
            .runtime_args = {{worker_fwd_core, fwd_reader_rt}, {worker_bwd_core, bwd_reader_rt}},
            .config = tt::tt_metal::ReaderConfigDescriptor{},
        });

        program_desc.kernels.push_back({
            .kernel_source =
                "ttnn/cpp/ttnn/operations/experimental/ccl/all_gather_async/device/kernels/minimal_default_writer.cpp",
            .core_ranges = worker_cores,
            .compile_time_args = writer_ct_args,
            .defines = {{"USE_WORKER_MUX", "1"}},
            .runtime_args = {{worker_fwd_core, fwd_writer_rt}, {worker_bwd_core, bwd_writer_rt}},
            .config = tt::tt_metal::WriterConfigDescriptor{},
        });
        program_desc.kernels[0].emplace_common_runtime_args(common_rt_args);
        program_desc.kernels[1].emplace_common_runtime_args(common_rt_args);

        if (has_forward) {
            program_desc.kernels.push_back({
                .kernel_source = "tt_metal/fabric/impl/kernels/tt_fabric_mux.cpp",
                .core_ranges = mux_fwd_core_set,
                .compile_time_args = mux_ct_args,
                .runtime_args = {{mux_fwd_core, fwd_mux_rt}},
                .config =
                    tt::tt_metal::DataMovementConfigDescriptor{
                        .processor = tt::tt_metal::DataMovementProcessor::RISCV_0,
                        .noc = tt::tt_metal::NOC::RISCV_0_default},
            });
        }
        if (has_backward) {
            program_desc.kernels.push_back({
                .kernel_source = "tt_metal/fabric/impl/kernels/tt_fabric_mux.cpp",
                .core_ranges = mux_bwd_core_set,
                .compile_time_args = mux_ct_args,
                .runtime_args = {{mux_bwd_core, bwd_mux_rt}},
                .config =
                    tt::tt_metal::DataMovementConfigDescriptor{
                        .processor = tt::tt_metal::DataMovementProcessor::RISCV_0,
                        .noc = tt::tt_metal::NOC::RISCV_0_default},
            });
        }

        mesh_program_descriptor.mesh_programs.emplace_back(
            ttnn::MeshCoordinateRange(device_coord), std::move(program_desc));
    }

    log_info(tt::LogTest, "Executing all_gather via generic_op with MUX...");
    ttnn::generic_op(std::vector<Tensor>{input_tensor, output_tensor}, mesh_program_descriptor);
    mesh_device_->quiesce_devices();

    auto disaggregated_output = ttnn::experimental::unit_mesh::disaggregate(output_tensor);
    for (uint32_t dev_idx = 0; dev_idx < ring_size; dev_idx++) {
        auto data = disaggregated_output[dev_idx].to_vector<bfloat16>();
        for (size_t i = 0; i < data.size(); i++) {
            // NOLINTNEXTLINE(bugprone-integer-division)
            auto expected = static_cast<float>(i / tensor_spec.logical_shape().volume());
            EXPECT_EQ(static_cast<float>(data[i]), expected);
        }
    }
}

class Fabric1DFixtureGeneric : public tt::tt_fabric::fabric_router_tests::Fabric1DFixture {
public:
    Fabric1DFixtureGeneric() : tt::tt_fabric::fabric_router_tests::Fabric1DFixture() {}
};

TEST_F(Fabric1DFixtureGeneric, TestLinearFabricUnicastNocUnicastWrite) {
    auto sender_device_coord = distributed::MeshCoordinate(0, 0);
    auto receiver_device_coord = distributed::MeshCoordinate(0, 0);
    uint32_t num_hops = 1;
    CoreCoord sender_logical_core = {0, 0};
    CoreCoord receiver_logical_core = {1, 0};
    tt::tt_fabric::FabricNodeId sender_fabric_node_id(tt::tt_fabric::MeshId{0}, 0);
    std::vector<tt::tt_fabric::FabricNodeId> receiver_fabric_node_ids;
    receiver_fabric_node_ids.emplace_back(tt::tt_fabric::MeshId{0}, 1);
    uint32_t num_packets = 10;
    uint32_t time_seed = std::chrono::system_clock::now().time_since_epoch().count();
    tt::tt_fabric::FabricApiType api_type = tt::tt_fabric::FabricApiType::Linear;
    bool with_state = false;

    auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    const auto topology = control_plane.get_fabric_context().get_fabric_topology();

    auto sender_device =
        this->get_device(control_plane.get_physical_chip_id_from_fabric_node_id(sender_fabric_node_id));
    auto receiver_device =
        this->get_device(control_plane.get_physical_chip_id_from_fabric_node_id(receiver_fabric_node_ids[0]));
    CoreCoord receiver_virtual_core = receiver_device->worker_core_from_logical_core(receiver_logical_core);

    auto worker_mem_map = this->generate_worker_mem_map(sender_device, topology);

    std::vector<uint32_t> compile_time_args = {
        worker_mem_map.test_results_address,
        worker_mem_map.test_results_size_bytes,
        worker_mem_map.notification_mailbox_address,
        worker_mem_map.target_address,
        0,  // tt::tt_metal::NocSendType::NOC_UNICAST_WRITE
        1,  // num_send_dir
        with_state,
        0  // is_chip_multicast = 0
    };

    std::vector<uint32_t> sender_runtime_args = {
        worker_mem_map.source_l1_buffer_address,
        worker_mem_map.packet_payload_size_bytes,
        num_packets,
        time_seed,
        receiver_virtual_core.x,
        receiver_virtual_core.y,
        num_hops};

    // Create kernel descriptor (with empty runtime args initially)
    KernelDescriptor sender_kernel_descriptor = {
        .kernel_source =
            "tests/tt_metal/tt_fabric/fabric_data_movement/kernels/test_linear_api_unicast_write_sender.cpp",
        .core_ranges = {sender_logical_core},
        .compile_time_args = compile_time_args,
        .runtime_args = {},  // Will be set after append call
        .common_runtime_args = {},
        .config = tt::tt_metal::DataMovementConfigDescriptor{},
    };

    // Create program descriptor so append_routing_plane_connection_manager_rt_args can add semaphores and defines
    ProgramDescriptor sender_program_descriptor = {
        .kernels = {sender_kernel_descriptor},
        .semaphores = {},
        .cbs = {{}, {}},
    };

    // Append fabric connection args - this modifies sender_runtime_args and adds semaphores/defines to descriptor
    tt::tt_metal::KernelHandle kernel_id = static_cast<tt::tt_metal::KernelHandle>(0);
    tt::tt_fabric::append_routing_plane_connection_manager_rt_args<ProgramDescriptor>(
        *sender_device,
        sender_fabric_node_id,
        std::vector<tt::tt_fabric::eth_chan_directions>{tt::tt_fabric::eth_chan_directions::EAST},
        std::vector<uint32_t>{},
        sender_program_descriptor,
        kernel_id,
        {sender_logical_core},
        sender_runtime_args,
        api_type);

    // NOW set the complete runtime args on the kernel (after append has added connection args)
    sender_program_descriptor.kernels[kernel_id].runtime_args = {{sender_logical_core, sender_runtime_args}};

    ProgramDescriptor receiver_program_descriptor;

    std::vector<uint32_t> receiver_runtime_args = {
        worker_mem_map.packet_payload_size_bytes,
        num_packets,
        time_seed,
    };

    KernelDescriptor receiver_kernel_descriptor = {
        .kernel_source = "tests/tt_metal/tt_fabric/fabric_data_movement/kernels/test_linear_api_receiver.cpp",
        .core_ranges = {receiver_logical_core},
        .compile_time_args = compile_time_args,
        .runtime_args = {{receiver_logical_core, receiver_runtime_args}},
        .common_runtime_args = {},
        .config = tt::tt_metal::DataMovementConfigDescriptor{},
    };

    receiver_program_descriptor = {
        .kernels = {receiver_kernel_descriptor},
        .semaphores = {},
        .cbs = {{}, {}},
    };

    log_info(tt::LogTest, "Executing fabric unicast test via generic_op...");
    tt::tt_metal::experimental::MeshProgramDescriptor receiver_mesh_program_descriptor;
    receiver_mesh_program_descriptor.mesh_programs.emplace_back(
        ttnn::MeshCoordinateRange(receiver_device_coord), std::move(receiver_program_descriptor));
    tt::tt_metal::experimental::MeshProgramDescriptor sender_mesh_program_descriptor;
    sender_mesh_program_descriptor.mesh_programs.emplace_back(
        ttnn::MeshCoordinateRange(sender_device_coord), std::move(sender_program_descriptor));

    // Create placeholder tensors - generic_op requires at least one input and one output tensor
    ttnn::Shape shape{1, 1, tt::constants::TILE_HEIGHT, tt::constants::TILE_WIDTH};
    Tensor input_tensor = ttnn::random::random(shape, tt::tt_metal::DataType::BFLOAT16);
    Tensor output_tensor = ttnn::random::random(shape, tt::tt_metal::DataType::BFLOAT16);
    Tensor device_input_tensor_sender = input_tensor.to_device(sender_device.get());
    Tensor device_output_tensor_sender = output_tensor.to_device(sender_device.get());
    Tensor device_input_tensor_receiver = input_tensor.to_device(receiver_device.get());
    Tensor device_output_tensor_receiver = output_tensor.to_device(receiver_device.get());

    ttnn::generic_op(
        std::vector<Tensor>{device_input_tensor_receiver, device_output_tensor_receiver},
        receiver_mesh_program_descriptor);
    ttnn::generic_op(
        std::vector<Tensor>{device_input_tensor_sender, device_output_tensor_sender}, sender_mesh_program_descriptor);
    sender_device->quiesce_devices();
    receiver_device->quiesce_devices();

    std::vector<uint32_t> sender_status;
    tt::tt_metal::slow_dispatch::ReadFromL1(
        *sender_device,
        sender_logical_core,
        worker_mem_map.test_results_address,
        worker_mem_map.test_results_size_bytes,
        sender_status,
        tt::CoreType::WORKER);
    EXPECT_EQ(sender_status[TT_FABRIC_STATUS_INDEX], TT_FABRIC_STATUS_PASS);

    std::vector<uint32_t> receiver_status;

    tt::tt_metal::slow_dispatch::ReadFromL1(
        *receiver_device,
        receiver_logical_core,
        worker_mem_map.test_results_address,
        worker_mem_map.test_results_size_bytes,
        receiver_status,
        tt::CoreType::WORKER);
    EXPECT_EQ(receiver_status[TT_FABRIC_STATUS_INDEX], TT_FABRIC_STATUS_PASS);
    uint64_t sender_words =
        ((uint64_t)sender_status[TT_FABRIC_WORD_CNT_INDEX + 1] << 32) | sender_status[TT_FABRIC_WORD_CNT_INDEX];
    uint64_t receiver_words =
        ((uint64_t)receiver_status[TT_FABRIC_WORD_CNT_INDEX + 1] << 32) | receiver_status[TT_FABRIC_WORD_CNT_INDEX];
    EXPECT_EQ(sender_words, receiver_words);
}

TEST_F(TTNNFixtureWithDevice, TestGenericOpPreparationReusesProgramCache) {
    const std::vector<Tensor> io_tensors = make_io_tensors(this->device_);
    const ProgramDescriptor program_descriptor = make_single_core_program(kEmptyKernelSource);

    const std::size_t cache_entries_before = this->device_->num_program_cache_entries();
    ttnn::experimental::prepare_generic_op(io_tensors, program_descriptor);
    EXPECT_EQ(this->device_->num_program_cache_entries(), cache_entries_before + 1);
    ttnn::experimental::prepare_generic_op(io_tensors, program_descriptor);
    EXPECT_EQ(this->device_->num_program_cache_entries(), cache_entries_before + 1);
}

TEST_F(TTNNFixtureWithDevice, TestGenericOpPreparationUnderNoDispatchCaptureLeavesProgramCacheUnchanged) {
    const std::vector<Tensor> io_tensors = make_io_tensors(this->device_);
    const ProgramDescriptor cached_program_descriptor = make_single_core_program(kEmptyKernelSource);
    ttnn::experimental::prepare_generic_op(io_tensors, cached_program_descriptor);
    // Any hash that differs from the cached program's makes this preparation a cache miss.
    constexpr std::uint64_t kUncachedProgramHash = 1;
    ProgramDescriptor uncached_program_descriptor = cached_program_descriptor;
    uncached_program_descriptor.custom_program_hash = kUncachedProgramHash;

    const std::size_t cache_entries_before = this->device_->num_program_cache_entries();
    {
        ttnn::graph::ScopedGraphCapture capture(ttnn::graph::GraphProcessor::RunMode::NO_DISPATCH);
        ttnn::experimental::prepare_generic_op(io_tensors, cached_program_descriptor);
        ttnn::experimental::prepare_generic_op(io_tensors, uncached_program_descriptor);
    }
    EXPECT_EQ(this->device_->num_program_cache_entries(), cache_entries_before);
}

TEST_F(TTNNFixtureWithDevice, TestGenericOpRejectsOverlappingMeshCoordinateRanges) {
    const std::vector<Tensor> io_tensors = make_io_tensors(this->device_);
    const ProgramDescriptor program = make_single_core_program(kEmptyKernelSource);
    const std::size_t cache_entries_before = this->device_->num_program_cache_entries();

    auto expect_overlap_rejected = [&](ttnn::MeshCoordinateRange left, ttnn::MeshCoordinateRange right) {
        tt::tt_metal::experimental::MeshProgramDescriptor mesh_program;
        mesh_program.mesh_programs.emplace_back(std::move(left), program);
        mesh_program.mesh_programs.emplace_back(std::move(right), program);
        EXPECT_THAT(
            [&] { ttnn::experimental::prepare_generic_op(io_tensors, mesh_program); },
            ThrowsMessage<std::runtime_error>(HasSubstr("overlaps")));
    };

    expect_overlap_rejected(
        ttnn::MeshCoordinateRange(ttnn::MeshCoordinate(0, 0), ttnn::MeshCoordinate(0, 1)),
        ttnn::MeshCoordinateRange(ttnn::MeshCoordinate(0, 1), ttnn::MeshCoordinate(0, 2)));
    expect_overlap_rejected(
        ttnn::MeshCoordinateRange(ttnn::MeshCoordinate(0, 0), ttnn::MeshCoordinate(0, 1)),
        ttnn::MeshCoordinateRange(ttnn::MeshCoordinate(0, 0), ttnn::MeshCoordinate(0, 1)));
    EXPECT_EQ(this->device_->num_program_cache_entries(), cache_entries_before);
}

TEST_F(TTNNFixtureWithDevice, TestGenericOpCacheHitRejectsRuntimeArgCountChange) {
    const std::vector<Tensor> io_tensors = make_io_tensors(this->device_);
    ProgramDescriptor cached = make_single_core_program(kEmptyKernelSource);
    cached.kernels[0].core_ranges = CoreRangeSet(CoreRange(CoreCoord(0, 0), CoreCoord(0, 1)));
    cached.kernels[0].runtime_args = {
        {CoreCoord(0, 0), {1u, 2u, 3u, 4u}},
        {CoreCoord(0, 1), {5u, 6u, 7u, 8u}},
    };

    ttnn::experimental::prepare_generic_op(io_tensors, cached);
    const std::size_t cache_entries = this->device_->num_program_cache_entries();

    ProgramDescriptor longer = cached;
    longer.kernels[0].runtime_args[0].second = {1u, 2u, 3u, 4u, 90u, 91u, 92u, 93u};
    EXPECT_THAT(
        [&] { ttnn::experimental::prepare_generic_op(io_tensors, longer); },
        ThrowsMessage<std::runtime_error>(HasSubstr("Runtime args size mismatch")));

    ProgramDescriptor shorter = cached;
    shorter.kernels[0].runtime_args[0].second = {1u, 2u};
    EXPECT_THAT(
        [&] { ttnn::experimental::prepare_generic_op(io_tensors, shorter); },
        ThrowsMessage<std::runtime_error>(HasSubstr("Runtime args size mismatch")));

    ProgramDescriptor empty_core = cached;
    empty_core.kernels[0].runtime_args[0].second.clear();
    EXPECT_THAT(
        [&] { ttnn::experimental::prepare_generic_op(io_tensors, empty_core); },
        ThrowsMessage<std::runtime_error>(HasSubstr("Runtime args size mismatch")));

    ProgramDescriptor same_count = cached;
    same_count.kernels[0].runtime_args[0].second = {9u, 8u, 7u, 6u};
    same_count.kernels[0].runtime_args[1].second = {4u, 3u, 2u, 1u};
    ttnn::experimental::prepare_generic_op(io_tensors, same_count);
    EXPECT_EQ(this->device_->num_program_cache_entries(), cache_entries);
}

TEST_F(TTNNFixtureWithDevice, TestGenericOpCacheHitRejectsCommonRuntimeArgCountChange) {
    const std::vector<Tensor> io_tensors = make_io_tensors(this->device_);
    // A fixed custom hash keeps common-arg length out of the cache key.
    constexpr std::uint64_t kSharedProgramHash = 7;
    ProgramDescriptor cached = make_single_core_program(kEmptyKernelSource);
    cached.custom_program_hash = kSharedProgramHash;
    cached.kernels[0].runtime_args = {{CoreCoord(0, 0), {1u, 2u, 3u, 4u}}};
    cached.kernels[0].common_runtime_args = {10u, 11u};

    ttnn::experimental::prepare_generic_op(io_tensors, cached);
    const std::size_t cache_entries = this->device_->num_program_cache_entries();

    ProgramDescriptor longer = cached;
    longer.kernels[0].common_runtime_args = {10u, 11u, 12u};
    EXPECT_THAT(
        [&] { ttnn::experimental::prepare_generic_op(io_tensors, longer); },
        ThrowsMessage<std::runtime_error>(HasSubstr("Common runtime args size mismatch")));

    ProgramDescriptor empty_common = cached;
    empty_common.kernels[0].common_runtime_args.clear();
    EXPECT_THAT(
        [&] { ttnn::experimental::prepare_generic_op(io_tensors, empty_common); },
        ThrowsMessage<std::runtime_error>(HasSubstr("Common runtime args size mismatch")));

    EXPECT_EQ(this->device_->num_program_cache_entries(), cache_entries);
}

TEST_F(TTNNFixtureWithDevice, TestGenericOpCacheHitAcceptsUnequalRuntimeArgCounts) {
    const std::vector<Tensor> io_tensors = make_io_tensors(this->device_);
    ProgramDescriptor cached = make_single_core_program(kEmptyKernelSource);
    cached.kernels[0].core_ranges = CoreRangeSet(CoreRange(CoreCoord(0, 0), CoreCoord(0, 1)));
    cached.kernels[0].runtime_args = {
        {CoreCoord(0, 0), {1u, 2u}},
        {CoreCoord(0, 1), {5u, 6u, 7u, 8u}},
    };

    ttnn::experimental::prepare_generic_op(io_tensors, cached);
    const std::size_t cache_entries = this->device_->num_program_cache_entries();

    ProgramDescriptor same_count = cached;
    same_count.kernels[0].runtime_args[0].second = {3u, 4u};
    same_count.kernels[0].runtime_args[1].second = {9u, 10u, 11u, 12u};
    ttnn::experimental::prepare_generic_op(io_tensors, same_count);

    // 2 -> 4 matches the dispatch padding of the longer core and must still be rejected.
    ProgramDescriptor padded = same_count;
    padded.kernels[0].runtime_args[0].second = {3u, 4u, 90u, 91u};
    EXPECT_THAT(
        [&] { ttnn::experimental::prepare_generic_op(io_tensors, padded); },
        ThrowsMessage<std::runtime_error>(HasSubstr("Runtime args size mismatch")));
    EXPECT_EQ(this->device_->num_program_cache_entries(), cache_entries);
}

TEST_F(TTNNFixtureWithDevice, TestGenericOpCacheHitRejectsMissingRuntimeArgCore) {
    const std::vector<Tensor> io_tensors = make_io_tensors(this->device_);
    // Dropping a core changes the default key, so a shared custom hash is what keeps the entry.
    constexpr std::uint64_t kSharedProgramHash = 13;
    ProgramDescriptor cached = make_single_core_program(kEmptyKernelSource);
    cached.custom_program_hash = kSharedProgramHash;
    cached.kernels[0].core_ranges = CoreRangeSet(CoreRange(CoreCoord(0, 0), CoreCoord(0, 1)));
    cached.kernels[0].runtime_args = {
        {CoreCoord(0, 0), {1u, 2u, 3u, 4u}},
        {CoreCoord(0, 1), {5u, 6u, 7u, 8u}},
    };

    ttnn::experimental::prepare_generic_op(io_tensors, cached);
    const std::size_t cache_entries = this->device_->num_program_cache_entries();

    ProgramDescriptor missing_core = cached;
    missing_core.kernels[0].runtime_args = {{CoreCoord(0, 0), {1u, 2u, 3u, 4u}}};
    EXPECT_THAT(
        [&] { ttnn::experimental::prepare_generic_op(io_tensors, missing_core); },
        ThrowsMessage<std::runtime_error>(HasSubstr("Runtime args size mismatch")));
    EXPECT_EQ(this->device_->num_program_cache_entries(), cache_entries);
}

TEST_F(TTNNFixtureWithDevice, TestGenericOpCacheHitAcceptsEmptyCommonRuntimeArgs) {
    const std::vector<Tensor> io_tensors = make_io_tensors(this->device_);
    constexpr std::uint64_t kSharedProgramHash = 17;
    ProgramDescriptor cached = make_single_core_program(kEmptyKernelSource);
    cached.custom_program_hash = kSharedProgramHash;
    cached.kernels[0].runtime_args = {{CoreCoord(0, 0), {1u, 2u, 3u, 4u}}};

    ttnn::experimental::prepare_generic_op(io_tensors, cached);
    const std::size_t cache_entries = this->device_->num_program_cache_entries();

    ProgramDescriptor same = cached;
    same.kernels[0].runtime_args[0].second = {9u, 8u, 7u, 6u};
    ttnn::experimental::prepare_generic_op(io_tensors, same);

    ProgramDescriptor nonempty = same;
    nonempty.kernels[0].common_runtime_args = {1u};
    EXPECT_THAT(
        [&] { ttnn::experimental::prepare_generic_op(io_tensors, nonempty); },
        ThrowsMessage<std::runtime_error>(HasSubstr("Common runtime args size mismatch")));
    EXPECT_EQ(this->device_->num_program_cache_entries(), cache_entries);
}

// Kernels compile after the workload is created, so a compilation failure exercises the order in which a new workload
// is used and then cached.
TEST_F(TTNNFixtureWithDevice, TestGenericOpCompilationFailureLeavesProgramCacheUnchanged) {
    const std::vector<Tensor> io_tensors = make_io_tensors(this->device_);
    const ProgramDescriptor program_descriptor =
        make_single_core_program("void kernel_main() { undefined_function(); }");

    const std::size_t cache_entries_before = this->device_->num_program_cache_entries();
    EXPECT_THAT(
        [&] { ttnn::experimental::prepare_generic_op(io_tensors, program_descriptor); },
        ThrowsMessage<std::runtime_error>(HasSubstr("Failed to generate binaries")));
    EXPECT_EQ(this->device_->num_program_cache_entries(), cache_entries_before);
    EXPECT_THAT(
        [&] { ttnn::generic_op(io_tensors, program_descriptor); },
        ThrowsMessage<std::runtime_error>(HasSubstr("Failed to generate binaries")));
    EXPECT_EQ(this->device_->num_program_cache_entries(), cache_entries_before);
}

}  // namespace ttnn::operations::generic::test
