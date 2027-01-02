// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/data_movement/repeat/codegen/repeat_codegen_program_factory.hpp"

#include <algorithm>
#include <array>
#include <functional>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <tt_stl/assert.hpp>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/utils/work_split.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/tensor/tensor.hpp"

using namespace tt::tt_metal;

namespace ttnn::prim {

namespace {

constexpr const char* kReaderSequenced =
    "ttnn/cpp/ttnn/operations/data_movement/common/kernels/codegen/reader_tile_interleaved_unified.cpp";
constexpr const char* kWriterInterleaved =
    "ttnn/cpp/ttnn/operations/data_movement/common/kernels/codegen/writer_interleaved.cpp";
constexpr const char* kOuterTileDirect =
    "ttnn/cpp/ttnn/operations/data_movement/repeat/codegen/kernels/repeat_outer_tile_direct.cpp";
constexpr const char* kReaderLastDimRm =
    "ttnn/cpp/ttnn/operations/data_movement/repeat/codegen/kernels/reader_repeat_last_dim_rm.cpp";
constexpr const char* kReaderHigherDimRm =
    "ttnn/cpp/ttnn/operations/data_movement/repeat/codegen/kernels/reader_repeat_higherdim_rm.cpp";
constexpr const char* kReaderLastDimRmDoubling =
    "ttnn/cpp/ttnn/operations/data_movement/repeat/codegen/kernels/reader_repeat_last_dim_rm_doubling.cpp";

// SEQ_REPEAT, see common/kernels/codegen/sequencers.h.
constexpr uint32_t kSeqRepeat = 1;

// Blackhole: a full grid writing into a small shard grid saturates the NoC links into it, so cap the workers.
constexpr uint32_t kCoreCapMinRepeats = 4;
constexpr uint32_t kBlockShardedOuterRepeatCores = 100;
constexpr uint32_t kWidthShardedOuterRepeatCores = 64;
constexpr uint32_t kWidthShardedCapMinOutPages = 1024;

constexpr uint32_t kFirstTileAxis = 2;
constexpr uint32_t kLastAxis = 3;

struct CoreSplit {
    CoreRangeSet all_cores;
    std::vector<CoreCoord> cores_in_order;
    std::vector<uint32_t> work;
};

std::optional<uint32_t> tuned_core_cap(
    const Tensor& input, const Tensor& output, const RepeatCodegenParams& params, const RepeatPageMap& page_map) {
    if (input.device()->arch() != tt::ARCH::BLACKHOLE || input.layout() != ttnn::TILE_LAYOUT ||
        params.rep_dim >= kFirstTileAxis || params.num_repeats < kCoreCapMinRepeats) {
        return std::nullopt;
    }
    const auto out_layout = output.memory_config().memory_layout();
    if (out_layout == TensorMemoryLayout::BLOCK_SHARDED) {
        return kBlockShardedOuterRepeatCores;
    }
    if (out_layout == TensorMemoryLayout::WIDTH_SHARDED && page_map.total_out_pages >= kWidthShardedCapMinOutPages) {
        return kWidthShardedOuterRepeatCores;
    }
    return std::nullopt;
}

CoreSplit split_work(const Tensor& input, uint32_t total_work, std::optional<uint32_t> max_cores = std::nullopt) {
    MeshDevice* device = input.device();
    auto grid_size = device->compute_with_storage_grid_size();
    // row_wise=false (column-major core enumeration) to match the generator's
    // split_cores()/emit_per_core_rt(), which always calls ttnn.split_work_to_cores
    // and corerange_to_cores at their row_wise=False default. This is a no-op for
    // work counts that fill the whole grid, but for the small per-core-page RM
    // cases (a handful of sticks spread over a mostly-idle grid) the enumeration
    // order picks a different physical core per page range, which changes NOC
    // hop distance to the DRAM channel enough to show up as a device-time delta.
    const auto grid_cores = static_cast<uint32_t>(grid_size.x * grid_size.y);
    auto [num_cores, all_cores, core_group_1, core_group_2, work_per_core_1, work_per_core_2] =
        max_cores.has_value() ? tt::tt_metal::split_work_to_cores(
                                    num_cores_to_corerangeset(
                                        std::min({*max_cores, total_work, grid_cores}), grid_size, /*row_wise=*/false),
                                    total_work,
                                    /*row_wise=*/false)
                              : tt::tt_metal::split_work_to_cores(grid_size, total_work, /*row_wise=*/false);
    CoreSplit split{
        .all_cores = all_cores, .cores_in_order = corerange_to_cores(all_cores, num_cores, /*row_wise=*/false)};
    split.work.reserve(split.cores_in_order.size());
    for (const auto& core : split.cores_in_order) {
        uint32_t work = 0;
        if (core_group_1.contains(core)) {
            work = work_per_core_1;
        } else if (core_group_2.contains(core)) {
            work = work_per_core_2;
        }
        split.work.push_back(work);
    }
    return split;
}

}  // namespace

uint32_t spec_aligned_page_bytes(const Tensor& device_tensor, const TensorSpec& spec) {
    const uint32_t alignment = device_tensor.device()->allocator()->get_alignment(spec.memory_config().buffer_type());
    return tt::round_up(static_cast<uint32_t>(spec.compute_page_size_bytes()), alignment);
}

std::optional<RepeatRmCbPlan> rm_cb_plan_for_call(
    const Tensor& input, const TensorSpec& output_spec, const RepeatCodegenParams& params) {
    const uint32_t slot = rm_slot_bytes(
        static_cast<uint32_t>(input.mesh_buffer().aligned_page_size()),
        spec_aligned_page_bytes(input, output_spec),
        input.device()->allocator()->get_alignment(input.memory_config().buffer_type()));
    const uint64_t l1_budget = ttnn::operations::data_movement::get_max_l1_space(input);
    const uint32_t stick_bytes = static_cast<uint32_t>(input.logical_shape()[-1] * input.element_size());
    const bool doubling =
        input.device()->arch() == tt::ARCH::WORMHOLE_B0 && input.layout() == ttnn::ROW_MAJOR_LAYOUT &&
        params.rep_dim == kLastAxis && !input.is_sharded() && !output_spec.memory_config().is_sharded() &&
        (stick_bytes == 2 || stick_bytes == 4 || stick_bytes == 8) && (stick_bytes * params.num_repeats) % 4 == 0 &&
        2ull * kLastDimRmDoublingBatch * slot <= l1_budget;
    if (doubling) {
        return RepeatRmCbPlan{
            .slot_bytes = slot,
            .batch = kLastDimRmDoublingBatch,
            .depth = 2 * kLastDimRmDoublingBatch,
            .doubling = true};
    }
    return plan_rm_cb(slot, l1_budget);
}

RepeatPageMap derive_page_map(const Tensor& input, uint32_t rep_dim, uint32_t num_repeats) {
    const auto& shape = input.logical_shape();
    RepeatPageMap map;
    if (input.layout() == ttnn::TILE_LAYOUT) {
        const std::array<uint32_t, 4> dim_pages = {
            shape[0],
            shape[1],
            tt::div_up(shape[2], tt::constants::TILE_HEIGHT),
            tt::div_up(shape[3], tt::constants::TILE_WIDTH)};
        map.lower_pages = std::accumulate(dim_pages.begin() + rep_dim + 1, dim_pages.end(), 1u, std::multiplies<>());
        map.rep_dim_pages = dim_pages[rep_dim];
        map.total_out_pages = dim_pages[0] * dim_pages[1] * dim_pages[2] * dim_pages[3] * num_repeats;
        return map;
    }
    map.stick_size = shape[3] * input.element_size();
    const uint32_t sticks = shape[0] * shape[1] * shape[2];
    if (rep_dim == kLastAxis) {
        map.total_out_pages = sticks;
        return map;
    }
    const std::array<uint32_t, 4> dim_pages = {shape[0], shape[1], shape[2], 1};
    map.lower_pages = std::accumulate(dim_pages.begin() + rep_dim + 1, dim_pages.end(), 1u, std::multiplies<>());
    map.rep_dim_pages = dim_pages[rep_dim];
    map.total_out_pages = sticks * num_repeats;
    return map;
}

ttnn::device_operation::ProgramArtifacts RepeatCodegenProgramFactory::create_program_artifacts(
    const RepeatCodegenParams& operation_attributes,
    const RepeatCodegenInputs& tensor_args,
    Tensor& tensor_return_value) {
    const Tensor& input = tensor_args.input;
    Tensor& output = tensor_return_value;
    Buffer* src_buffer = input.buffer();
    Buffer* dst_buffer = output.buffer();
    TT_FATAL(src_buffer != nullptr, "RepeatCodegen input must be allocated on device!");
    TT_FATAL(dst_buffer != nullptr, "RepeatCodegen output must be allocated on device!");
    const RepeatPageMap page_map =
        derive_page_map(input, operation_attributes.rep_dim, operation_attributes.num_repeats);

    const bool is_row_major = input.layout() == ttnn::ROW_MAJOR_LAYOUT;
    const bool is_last_dim_rm = is_row_major && operation_attributes.rep_dim == kLastAxis;
    tt::DataFormat cb_data_format = tt::tt_metal::datatype_to_dataformat_converter(input.dtype());

    const auto& input_mesh_tensor = input.mesh_tensor();
    const auto& output_mesh_tensor = output.mesh_tensor();

    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const DFBSpecName PAGES_DFB{"pages"};
    const ScratchpadSpecName STAGING{"staging"};
    const TensorParamName SRC{"src"};
    const TensorParamName DST{"dst"};

    ProgramSpec spec;
    spec.name = "repeat_codegen";
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = SRC, .spec = input_mesh_tensor.tensor_spec()});
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = DST, .spec = output_mesh_tensor.tensor_spec()});

    ProgramRunArgs run_args;
    run_args.tensor_args = {{SRC, input_mesh_tensor}, {DST, output_mesh_tensor}};
    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};

    // Reads each source tile once and writes all its copies. BLOCK_SHARDED keeps the sequenced pair and its core cap.
    const auto out_layout = output.memory_config().memory_layout();
    const bool direct_outer_tile =
        !is_row_major && operation_attributes.rep_dim < kFirstTileAxis && dst_buffer->buffer_type() == BufferType::L1 &&
        (out_layout == TensorMemoryLayout::INTERLEAVED || out_layout == TensorMemoryLayout::WIDTH_SHARDED ||
         out_layout == TensorMemoryLayout::HEIGHT_SHARDED);
    if (direct_outer_tile) {
        const uint32_t tile_bytes = tt::tile_size(cb_data_format);
        // The kernel's accessors take their page size from the bindings.
        TT_FATAL(
            src_buffer->aligned_page_size() == tile_bytes && dst_buffer->aligned_page_size() == tile_bytes,
            "RepeatCodegen: {}-byte tiles must fill the input and output pages ({} and {} B)",
            tile_bytes,
            src_buffer->aligned_page_size(),
            dst_buffer->aligned_page_size());
        const uint32_t total_in_pages = page_map.total_out_pages / operation_attributes.num_repeats;
        const CoreSplit split =
            split_work(input, total_in_pages, tuned_core_cap(input, output, operation_attributes, page_map));

        // The staging tile never leaves the kernel, so it is a scratchpad rather than a DFB.
        spec.scratchpads.push_back(ScratchpadSpec{.unique_id = STAGING, .size_per_node = tile_bytes});
        spec.kernels.push_back(KernelSpec{
            .unique_id = READER,
            .source = kOuterTileDirect,
            .scratchpad_bindings = {ScratchpadBinding{.scratchpad_spec_name = STAGING, .accessor_name = "staging"}},
            .tensor_bindings =
                {
                    TensorBinding{.tensor_parameter_name = SRC, .accessor_name = "src"},
                    TensorBinding{.tensor_parameter_name = DST, .accessor_name = "dst"},
                },
            .compile_time_args =
                {
                    {"page_bytes", tile_bytes},
                    {"lower_pages", page_map.lower_pages},
                    {"rep_dim_pages", page_map.rep_dim_pages},
                },
            .runtime_arg_schema =
                {.runtime_arg_names = {"start_page", "num_pages"}, .common_runtime_arg_names = {"repetitions"}},
            .hw_config = ttnn::create_reader_datamovement_config(),
        });
        spec.work_units.push_back(WorkUnitSpec{.name = "main", .kernels = {READER}, .target_nodes = split.all_cores});

        reader_run_args.common_runtime_arg_values = {{"repetitions", operation_attributes.num_repeats}};
        uint32_t start = 0;
        for (size_t i = 0; i < split.cores_in_order.size(); ++i) {
            const uint32_t n = split.work[i];
            AddRuntimeArgsForNode(
                reader_run_args.runtime_arg_values, split.cores_in_order[i], {{"start_page", start}, {"num_pages", n}});
            start += n;
        }

        run_args.kernel_run_args.push_back(std::move(reader_run_args));
        return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
    }

    const CoreSplit split = split_work(
        input,
        page_map.total_out_pages,
        is_row_major ? std::nullopt : tuned_core_cap(input, output, operation_attributes, page_map));

    const DFBBinding reader_pages{
        .dfb_spec_name = PAGES_DFB, .accessor_name = "out", .endpoint_type = DFBEndpointType::PRODUCER};
    const DFBBinding writer_pages{
        .dfb_spec_name = PAGES_DFB, .accessor_name = "in", .endpoint_type = DFBEndpointType::CONSUMER};
    const TensorBinding reader_src{.tensor_parameter_name = SRC, .accessor_name = "src"};
    const TensorBinding writer_dst{.tensor_parameter_name = DST, .accessor_name = "dst"};

    uint32_t dfb_entry_size = 0;
    uint32_t dfb_num_entries = 0;
    uint32_t write_size = 0;
    uint32_t write_batch = 0;
    if (!is_row_major) {
        const uint32_t page_size = static_cast<uint32_t>(dst_buffer->aligned_page_size());
        dfb_entry_size = page_size;
        dfb_num_entries = kRepeatCbDepth;
        write_size = page_size;
        write_batch = kRepeatBatch;

        spec.kernels.push_back(KernelSpec{
            .unique_id = READER,
            .source = kReaderSequenced,
            .compiler_options = {.defines = {{"SEQ_ID", std::to_string(kSeqRepeat)}}},
            .dfb_bindings = {reader_pages},
            .tensor_bindings = {reader_src},
            .compile_time_args = {{"batch", kRepeatBatch}},
            .runtime_arg_schema =
                {.runtime_arg_names = {"num_pages", "start_id"},
                 .common_runtime_arg_names = {"num_repeats", "lower_pages", "rep_dim_pages"}},
            .hw_config = ttnn::create_reader_datamovement_config(),
        });
        reader_run_args.common_runtime_arg_values = {
            {"num_repeats", operation_attributes.num_repeats},
            {"lower_pages", page_map.lower_pages},
            {"rep_dim_pages", page_map.rep_dim_pages},
        };
    } else {
        const uint32_t in_aligned = static_cast<uint32_t>(src_buffer->aligned_page_size());
        const uint32_t out_aligned = static_cast<uint32_t>(dst_buffer->aligned_page_size());
        const uint32_t slot_size = rm_slot_bytes(in_aligned, out_aligned, src_buffer->alignment());
        // The program-cache key sized the DFB plan from the output spec.
        TT_FATAL(
            out_aligned == spec_aligned_page_bytes(input, output.tensor_spec()),
            "RepeatCodegen: output aligned page {} does not match its spec",
            out_aligned);
        const auto cb_plan = rm_cb_plan_for_call(input, output.tensor_spec(), operation_attributes);
        TT_FATAL(
            cb_plan.has_value(), "RepeatCodegen: a {}-byte row-major DFB entry does not fit in free L1", slot_size);
        const uint32_t cb_batch = cb_plan->batch;
        dfb_entry_size = slot_size;
        dfb_num_entries = cb_plan->depth;
        // The writer takes its L1 stride from the DFB, so only the output's aligned page is passed.
        write_size = out_aligned;
        write_batch = cb_batch;

        if (is_last_dim_rm) {
            spec.kernels.push_back(KernelSpec{
                .unique_id = READER,
                .source = cb_plan->doubling ? kReaderLastDimRmDoubling : kReaderLastDimRm,
                .dfb_bindings = {reader_pages},
                .tensor_bindings = {reader_src},
                .compile_time_args =
                    {
                        {"stick_size", page_map.stick_size},
                        {"in_read_size", in_aligned},
                        {"out_l1_stride", slot_size},
                        {"num_repeats", operation_attributes.num_repeats},
                        {"batch", cb_batch},
                    },
                .runtime_arg_schema = {.runtime_arg_names = {"num_pages", "start_id"}},
                .hw_config = ttnn::create_reader_datamovement_config(),
            });
        } else {
            spec.kernels.push_back(KernelSpec{
                .unique_id = READER,
                .source = kReaderHigherDimRm,
                .dfb_bindings = {reader_pages},
                .tensor_bindings = {reader_src},
                .compile_time_args =
                    {
                        {"xfer_size", in_aligned},
                        {"l1_stride", slot_size},
                        {"num_repeats", operation_attributes.num_repeats},
                        {"lower_pages", page_map.lower_pages},
                        {"rep_dim_pages", page_map.rep_dim_pages},
                        {"batch", cb_batch},
                    },
                .runtime_arg_schema = {.runtime_arg_names = {"num_pages", "start_id"}},
                .hw_config = ttnn::create_reader_datamovement_config(),
            });
        }
    }

    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = PAGES_DFB,
        .entry_size = dfb_entry_size,
        .num_entries = dfb_num_entries,
        .data_format_metadata = cb_data_format,
    });
    spec.kernels.push_back(KernelSpec{
        .unique_id = WRITER,
        .source = kWriterInterleaved,
        .dfb_bindings = {writer_pages},
        .tensor_bindings = {writer_dst},
        .compile_time_args = {{"write_size", write_size}, {"batch", write_batch}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_pages", "start_id"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    });
    spec.work_units.push_back(
        WorkUnitSpec{.name = "main", .kernels = {READER, WRITER}, .target_nodes = split.all_cores});

    uint32_t start = 0;
    for (size_t i = 0; i < split.cores_in_order.size(); ++i) {
        const auto& core = split.cores_in_order[i];
        const uint32_t n = split.work[i];
        AddRuntimeArgsForNode(reader_run_args.runtime_arg_values, core, {{"num_pages", n}, {"start_id", start}});
        AddRuntimeArgsForNode(writer_run_args.runtime_arg_values, core, {{"num_pages", n}, {"start_id", start}});
        start += n;
    }

    run_args.kernel_run_args.push_back(std::move(reader_run_args));
    run_args.kernel_run_args.push_back(std::move(writer_run_args));
    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::prim
