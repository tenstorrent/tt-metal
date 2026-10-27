// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <limits>
#include <vector>
#include <tt-metalium/constants.hpp>
#include <tt-metalium/core_coord.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/tt_align.hpp>
#include <tt-metalium/work_split.hpp>
#include "ttnn/distributed/types.hpp"
#include "ttnn/operations/ccl/common/host/moe_utils.hpp"
#include "cpp/ttnn/operations/ccl/all_to_all_combine/device/all_to_all_combine_untilize_device_operation.hpp"

namespace ttnn::operations::ccl {

namespace {

// Largest number of tiles one pack_untilize_block call takes in 16-bit half-sync DEST mode.
constexpr uint32_t MAX_PACK_UNTILIZE_BLOCK_TILES = 8;
// Most cores that each find the hit blocks of a slice of the tokens. Each one reads the whole expert mapping and
// multicasts its part of the hit map; past ~8 the scan is a few us and the extra multicasts stop paying off.
constexpr uint32_t MAX_PLANNERS = 8;
// Untilized rows in flight from compute to writer, in units.
constexpr uint32_t OUT_CB_UNITS = 2;
// L1 a planner uses for the metadata pages of one read; it reads its token slice in batches of this size, so the
// scratch does not grow with the token count.
constexpr uint32_t METADATA_READ_BATCH_BYTES = 16 * 1024;

tt::tt_metal::CBDescriptor make_cb(
    const CoreRangeSet& cores, tt::CBIndex cb_id, tt::DataFormat format, uint32_t page_size, uint32_t num_pages) {
    return tt::tt_metal::CBDescriptor{
        .total_size = num_pages * page_size,
        .core_ranges = cores,
        .format_descriptors = {{tt::tt_metal::CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(cb_id),
            .data_format = format,
            .page_size = page_size,
        }}},
    };
}

tt::tt_metal::ProgramDescriptor build_untilize_program_descriptor(
    const AllToAllCombineUntilizeDeviceOperation::operation_attributes_t& operation_attributes,
    const AllToAllCombineUntilizeDeviceOperation::tensor_args_t& tensor_args,
    AllToAllCombineUntilizeDeviceOperation::tensor_return_value_t& output_tensor,
    const ttnn::MeshCoordinate& mesh_coordinate) {
    using namespace tt::tt_metal;
    using tt::constants::TILE_HEIGHT;
    using tt::constants::TILE_WIDTH;

    ProgramDescriptor desc;

    const auto& input_tensor = tensor_args.input_tensor;
    const auto& metadata_tensor = tensor_args.metadata_tensor;
    const auto& mapping_tensor = tensor_args.mapping_tensor;

    auto* mesh_device = input_tensor.device();
    const auto& mesh_view = mesh_device->get_view();

    const auto& input_shape = input_tensor.logical_shape();
    const auto& metadata_shape = metadata_tensor.logical_shape();
    const uint32_t experts = mapping_tensor.logical_shape()[-2];
    const uint32_t experts_per_device = experts / mesh_view.num_devices();
    const uint32_t tokens = metadata_shape[1] * metadata_shape[2];
    const uint32_t selected_experts_k = metadata_shape[-1];

    const uint32_t num_chunks = operation_attributes.num_width_chunks;
    const uint32_t tiles_per_row = input_shape[-1] / TILE_WIDTH;
    const uint32_t chunk_tiles = tiles_per_row / num_chunks;
    uint32_t block_ct_dim = std::min(MAX_PACK_UNTILIZE_BLOCK_TILES, chunk_tiles);
    while (chunk_tiles % block_ct_dim != 0) {
        --block_ct_dim;
    }

    const auto input_data_format = datatype_to_dataformat_converter(input_tensor.dtype());
    const uint32_t tile_size_bytes = input_tensor.tensor_spec().compute_page_size_bytes();
    const uint32_t chunk_row_size_bytes = chunk_tiles * TILE_WIDTH * input_tensor.element_size();

    const auto l1_alignment = hal::get_l1_alignment();
    // The planners read mapping and metadata one DRAM bank at a time, as the pages sit in the bank.
    const uint32_t num_dram_banks = mesh_device->allocator()->get_num_banks(BufferType::DRAM);
    const uint32_t aligned_mapping_page_size_bytes = mapping_tensor.buffer()->aligned_page_size();
    const uint32_t aligned_metadata_page_size_bytes = metadata_tensor.buffer()->aligned_page_size();

    TT_FATAL(
        experts_per_device < std::numeric_limits<uint8_t>::max(),
        "{} experts per device do not fit the uint8 expert lookup table",
        experts_per_device);

    const CoreRangeSet& core_grid = operation_attributes.worker_core_range_set;
    const CoreRange core_rect = *core_grid.ranges().begin();
    const std::vector<CoreCoord> cores = corerange_to_cores(core_grid, std::nullopt, true);
    const uint32_t num_cores = cores.size();

    // Each expert's rows of the expert output are padded to whole tiles.
    const uint32_t token_blocks = tt::div_up(tokens, TILE_HEIGHT);
    uint32_t num_planners = std::min({MAX_PLANNERS, num_cores, token_blocks});
    while (token_blocks % num_planners != 0) {
        --num_planners;
    }
    const uint32_t tokens_per_planner = (token_blocks / num_planners) * TILE_HEIGHT;
    const uint32_t metadata_pages_per_read =
        std::clamp(METADATA_READ_BATCH_BYTES / aligned_metadata_page_size_bytes, 1u, tokens_per_planner);
    const uint32_t segment_bytes =
        tt::align((token_blocks / num_planners) * experts_per_device * sizeof(uint8_t), l1_alignment);

    // Every core gets every CB so that each CB sits at the same L1 address on all cores: the planners multicast their
    // hit map segments into hit_map_cb of the others. Planner scratch (mapping, lookup table, metadata) is unused
    // elsewhere.
    constexpr auto in_cb_id = tt::CBIndex::c_0;
    constexpr auto out_cb_id = tt::CBIndex::c_1;
    constexpr auto mapping_cb_id = tt::CBIndex::c_2;
    constexpr auto expert_lut_cb_id = tt::CBIndex::c_3;
    constexpr auto metadata_cb_id = tt::CBIndex::c_4;
    constexpr auto hit_map_cb_id = tt::CBIndex::c_5;
    constexpr auto unit_count_cb_id = tt::CBIndex::c_6;

    // Two sub-blocks: the reader fetches the next sub-block while compute packs this one. The kernels stream a chunk
    // through it one sub-block at a time, so it does not grow with the chunk width.
    const uint32_t in_cb_tiles = 2 * block_ct_dim;
    desc.cbs.push_back(make_cb(core_grid, in_cb_id, input_data_format, tile_size_bytes, in_cb_tiles));
    desc.cbs.push_back(
        make_cb(core_grid, out_cb_id, input_data_format, chunk_row_size_bytes, OUT_CB_UNITS * TILE_HEIGHT));
    desc.cbs.push_back(make_cb(
        core_grid,
        mapping_cb_id,
        datatype_to_dataformat_converter(mapping_tensor.dtype()),
        aligned_mapping_page_size_bytes,
        tt::round_up(experts, num_dram_banks)));
    desc.cbs.push_back(make_cb(
        core_grid, expert_lut_cb_id, tt::DataFormat::UInt8, tt::align(experts * sizeof(uint8_t), l1_alignment), 1));
    desc.cbs.push_back(make_cb(
        core_grid,
        metadata_cb_id,
        datatype_to_dataformat_converter(metadata_tensor.dtype()),
        aligned_metadata_page_size_bytes,
        tt::round_up(metadata_pages_per_read, num_dram_banks)));
    desc.cbs.push_back(make_cb(core_grid, hit_map_cb_id, tt::DataFormat::UInt8, num_planners * segment_bytes, 1));
    desc.cbs.push_back(make_cb(core_grid, unit_count_cb_id, tt::DataFormat::UInt32, l1_alignment, 1));

    constexpr uint32_t plan_ready_semaphore_id = 0;
    desc.semaphores.push_back(SemaphoreDescriptor{
        .id = plan_ready_semaphore_id,
        .core_type = tt::CoreType::WORKER,
        .core_ranges = core_grid,
        .initial_value = 0});

    std::vector<uint32_t> reader_compile_time_args = {
        mapping_cb_id,
        expert_lut_cb_id,
        metadata_cb_id,
        hit_map_cb_id,
        unit_count_cb_id,
        in_cb_id,
        experts_per_device,
        tokens,
        experts,
        common::get_linearized_index(mesh_coordinate, mesh_view),
        selected_experts_k,
        num_dram_banks,
        aligned_mapping_page_size_bytes,
        aligned_metadata_page_size_bytes,
        num_planners,
        segment_bytes,
        TILE_HEIGHT,
        tiles_per_row,
        num_chunks,
        block_ct_dim,
        tile_size_bytes,
        num_cores,
        plan_ready_semaphore_id,
        metadata_pages_per_read,
    };
    TensorAccessorArgs(input_tensor.buffer()).append_to(reader_compile_time_args);
    TensorAccessorArgs(mapping_tensor.buffer()).append_to(reader_compile_time_args);
    TensorAccessorArgs(metadata_tensor.buffer()).append_to(reader_compile_time_args);

    std::vector<uint32_t> writer_compile_time_args = {
        hit_map_cb_id,
        out_cb_id,
        experts_per_device,
        tokens,
        num_planners,
        segment_bytes,
        num_chunks,
        num_cores,
        TILE_HEIGHT,
        chunk_row_size_bytes,
    };
    TensorAccessorArgs(output_tensor.buffer()).append_to(writer_compile_time_args);

    // The reader multicasts on NOC 0, where a rectangle is given by its lowest and highest coordinates.
    KernelDescriptor reader_kernel_desc;
    reader_kernel_desc.kernel_source =
        "ttnn/cpp/ttnn/operations/ccl/all_to_all_combine/device/kernels/dataflow/"
        "reader_all_to_all_combine_untilize.cpp";
    reader_kernel_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    reader_kernel_desc.core_ranges = core_grid;
    reader_kernel_desc.compile_time_args = reader_compile_time_args;
    reader_kernel_desc.config = DataMovementConfigDescriptor{
        .processor = DataMovementProcessor::RISCV_0,
        .noc = NOC::NOC_0,
    };

    KernelDescriptor writer_kernel_desc;
    writer_kernel_desc.kernel_source =
        "ttnn/cpp/ttnn/operations/ccl/all_to_all_combine/device/kernels/dataflow/"
        "writer_all_to_all_combine_untilize.cpp";
    writer_kernel_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    writer_kernel_desc.core_ranges = core_grid;
    writer_kernel_desc.compile_time_args = writer_compile_time_args;
    writer_kernel_desc.config = DataMovementConfigDescriptor{
        .processor = DataMovementProcessor::RISCV_1,
        .noc = NOC::NOC_1,
    };

    KernelDescriptor compute_kernel_desc;
    compute_kernel_desc.kernel_source =
        "ttnn/cpp/ttnn/operations/ccl/all_to_all_combine/device/kernels/compute/untilize_all_to_all_combine.cpp";
    compute_kernel_desc.source_type = KernelDescriptor::SourceType::FILE_PATH;
    compute_kernel_desc.core_ranges = core_grid;
    compute_kernel_desc.compile_time_args = {
        in_cb_id,
        out_cb_id,
        unit_count_cb_id,
        chunk_tiles,
        block_ct_dim,
        TILE_HEIGHT,
    };
    compute_kernel_desc.config = ComputeConfigDescriptor{};

    const CoreCoord mcast_start = mesh_device->worker_core_from_logical_core(core_rect.start_coord);
    const CoreCoord mcast_end = mesh_device->worker_core_from_logical_core(core_rect.end_coord);
    const uint32_t num_mcast_dests = num_cores - 1;  // a planner does not multicast to itself

    for (uint32_t core_idx = 0; core_idx < num_cores; ++core_idx) {
        const CoreCoord& core = cores[core_idx];
        KernelDescriptor::RTArgList reader_rt_args;
        reader_rt_args.push_back(input_tensor.buffer());
        reader_rt_args.push_back(mapping_tensor.buffer());
        reader_rt_args.push_back(metadata_tensor.buffer());
        reader_rt_args.push_back(core_idx);
        reader_rt_args.push_back(static_cast<uint32_t>(mcast_start.x));
        reader_rt_args.push_back(static_cast<uint32_t>(mcast_start.y));
        reader_rt_args.push_back(static_cast<uint32_t>(mcast_end.x));
        reader_rt_args.push_back(static_cast<uint32_t>(mcast_end.y));
        reader_rt_args.push_back(num_mcast_dests);
        reader_kernel_desc.emplace_runtime_args(core, reader_rt_args);

        KernelDescriptor::RTArgList writer_rt_args;
        writer_rt_args.push_back(output_tensor.buffer());
        writer_rt_args.push_back(core_idx);
        writer_kernel_desc.emplace_runtime_args(core, writer_rt_args);
    }

    desc.kernels.push_back(std::move(reader_kernel_desc));
    desc.kernels.push_back(std::move(writer_kernel_desc));
    desc.kernels.push_back(std::move(compute_kernel_desc));
    return desc;
}

}  // namespace

tt::tt_metal::WorkloadDescriptor AllToAllCombineUntilizeDeviceOperation::HitBlocks::create_workload_descriptor(
    const operation_attributes_t& operation_attributes,
    const tensor_args_t& tensor_args,
    tensor_return_value_t& tensor_return_value,
    const ttnn::MeshCoordinateRangeSet& tensor_coords) {
    tt::tt_metal::WorkloadDescriptor workload_descriptor;
    workload_descriptor.programs.reserve(tensor_coords.coords().size());
    for (const auto& coord : tensor_coords.coords()) {
        workload_descriptor.programs.push_back(
            {ttnn::MeshCoordinateRange(coord),
             build_untilize_program_descriptor(operation_attributes, tensor_args, tensor_return_value, coord)});
    }
    return workload_descriptor;
}

}  // namespace ttnn::operations::ccl
