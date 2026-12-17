// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/data_movement/repeat_interleave/codegen/repeat_interleave_codegen_program_factory.hpp"

#include <algorithm>
#include <string>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/utils/work_split.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/data_movement/repeat_interleave/codegen/repeat_interleave_codegen_supported.hpp"
#include "ttnn/tensor/types.hpp"

namespace ttnn::prim {

using namespace tt;
using namespace tt::tt_metal;

namespace {

// Pages per read / write batch, shared by the TILE and RM branches below. Prefixed: unity builds
// merge anonymous namespaces across TUs, so unprefixed names collide with
// repeat_codegen_program_factory.cpp.
constexpr uint32_t kRiReadBatch = 4;
constexpr uint32_t kRiWriteBatch = 4;
// Double-buffers whichever side batches more, so one batch fills while the other drains.
constexpr uint32_t kRiCbDepth = 2 * std::max(kRiReadBatch, kRiWriteBatch);

// SEQ_REPEAT_INTERLEAVE in common/kernels/codegen/sequencers.h, which the unified tile reader
// switches on at compile time.
constexpr uint32_t kSeqRepeatInterleave = 9;

// Shared by several data_movement ops, hence common/ rather than this op's own kernels dir.
constexpr const char* kTileReaderSrc =
    "ttnn/cpp/ttnn/operations/data_movement/common/kernels/codegen/reader_tile_interleaved_unified.cpp";
constexpr const char* kWriterSrc =
    "ttnn/cpp/ttnn/operations/data_movement/common/kernels/codegen/writer_interleaved.cpp";
constexpr const char* kRmReaderSrc =
    "ttnn/cpp/ttnn/operations/data_movement/repeat_interleave/codegen/kernels/"
    "reader_repeat_interleave_rm.cpp";

struct CoreWork {
    CoreCoord core;
    uint32_t num_pages;
    uint32_t start_page;
};

std::vector<CoreWork> layout_cores(
    const std::vector<CoreCoord>& cores,
    const CoreRangeSet& core_group_1,
    const CoreRangeSet& core_group_2,
    uint32_t units_per_core_group_1,
    uint32_t units_per_core_group_2) {
    std::vector<CoreWork> layout;
    layout.reserve(cores.size());
    uint32_t start_page = 0;
    for (const auto& core : cores) {
        uint32_t num_pages;
        if (core_group_1.contains(core)) {
            num_pages = units_per_core_group_1;
        } else if (core_group_2.contains(core)) {
            num_pages = units_per_core_group_2;
        } else {
            TT_THROW("repeat_interleave codegen: core not in either work-split group");
        }
        layout.push_back({core, num_pages, start_page});
        start_page += num_pages;
    }
    return layout;
}

}  // namespace

ttnn::device_operation::ProgramArtifacts RepeatInterleaveCodegenProgramFactory::create_program_artifacts(
    const RepeatInterleaveCodegenParams& operation_attributes,
    const RepeatInterleaveCodegenInputs& tensor_args,
    Tensor& tensor_return_value) {
    const Tensor& input = tensor_args.input;
    Tensor& output = tensor_return_value;

    auto grid = input.device()->compute_with_storage_grid_size();
    const auto [num_cores, all_cores, core_group_1, core_group_2, units_per_core_group_1, units_per_core_group_2] =
        split_work_to_cores(grid, operation_attributes.total_out_pages);
    const auto cores = grid_to_cores(num_cores, grid.x, grid.y);
    const auto layout = layout_cores(cores, core_group_1, core_group_2, units_per_core_group_1, units_per_core_group_2);

    const auto& input_mesh_tensor = input.mesh_tensor();
    const auto& output_mesh_tensor = output.mesh_tensor();

    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const DFBSpecName PAGES_DFB{"pages"};
    const TensorParamName SRC{"src"};
    const TensorParamName DST{"dst"};

    ProgramSpec spec;
    spec.name = "repeat_interleave_codegen";
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = SRC, .spec = input_mesh_tensor.tensor_spec()});
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = DST, .spec = output_mesh_tensor.tensor_spec()});

    const DFBBinding reader_pages{
        .dfb_spec_name = PAGES_DFB, .accessor_name = "out", .endpoint_type = DFBEndpointType::PRODUCER};
    const DFBBinding writer_pages{
        .dfb_spec_name = PAGES_DFB, .accessor_name = "in", .endpoint_type = DFBEndpointType::CONSUMER};
    const TensorBinding reader_src{.tensor_parameter_name = SRC, .accessor_name = "src"};
    const TensorBinding writer_dst{.tensor_parameter_name = DST, .accessor_name = "dst"};
    const KernelSpec::RuntimeArgSchema page_range_schema{.runtime_arg_names = {"num_pages", "start_id"}};

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};

    if (input.layout() == Layout::TILE) {
        // TILE outer-dim path: unified reader on the REPEAT_INTERLEAVE sequencer + the shared
        // interleaved writer. The DFB entry is one tile whatever the shape, so unlike the RM branch
        // below its footprint needs no L1 bound.
        const auto out_data_format = datatype_to_dataformat_converter(output.dtype());
        const uint32_t dfb_entry_size = tile_size(out_data_format);
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = PAGES_DFB,
            .entry_size = dfb_entry_size,
            .num_entries = kRiCbDepth,
            .data_format_metadata = out_data_format,
        });

        spec.kernels.push_back(KernelSpec{
            .unique_id = READER,
            .source = kTileReaderSrc,
            .compiler_options = {.defines = {{"SEQ_ID", std::to_string(kSeqRepeatInterleave)}}},
            .dfb_bindings = {reader_pages},
            .tensor_bindings = {reader_src},
            .compile_time_args = {{"batch", kRiReadBatch}},
            .runtime_arg_schema =
                {.runtime_arg_names = {"num_pages", "start_id"},
                 .common_runtime_arg_names = {"num_repeats", "lower_pages", "rep_dim_pages"}},
            .hw_config = ttnn::create_reader_datamovement_config(),
        });
        reader_run_args.common_runtime_arg_values = {
            {"num_repeats", operation_attributes.num_repeats},
            {"lower_pages", operation_attributes.lower_pages},
            {"rep_dim_pages", operation_attributes.rep_dim_pages},
        };

        const uint32_t out_page_size = static_cast<uint32_t>(output_mesh_tensor.mesh_buffer().aligned_page_size());
        spec.kernels.push_back(KernelSpec{
            .unique_id = WRITER,
            .source = kWriterSrc,
            .dfb_bindings = {writer_pages},
            .tensor_bindings = {writer_dst},
            .compile_time_args = {{"write_size", out_page_size}, {"batch", kRiWriteBatch}},
            .runtime_arg_schema = page_range_schema,
            .hw_config = ttnn::create_writer_datamovement_config(),
        });
    } else {
        // ROW_MAJOR whole-stick (outer/H) path. The within-stick (last-dim) case has no reader wired
        // here; validate_on_program_cache_miss rejects it before this factory runs.
        //
        // An RM entry is a whole stick, so kRiReadBatch/kRiWriteBatch worth of them is not guaranteed to
        // fit: shrink the batch (and with it the DFB depth) to what per-core L1 admits. Validation
        // rejects anything below kRmCbMinSlots, so the loop always terminates with batch >= 1.
        const auto cb_budget =
            ttnn::operations::data_movement::repeat_interleave_codegen::rm_cb_budget(input, output.memory_config());
        const uint32_t slot_stride = cb_budget.slot_stride;
        uint32_t batch = kRiReadBatch;
        while (2 * batch > cb_budget.max_slots) {
            batch /= 2;
        }
        spec.dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = PAGES_DFB,
            .entry_size = slot_stride,
            .num_entries = 2 * batch,
            .data_format_metadata = datatype_to_dataformat_converter(input.dtype()),
        });

        spec.kernels.push_back(KernelSpec{
            .unique_id = READER,
            .source = kRmReaderSrc,
            .dfb_bindings = {reader_pages},
            .tensor_bindings = {reader_src},
            .compile_time_args =
                {
                    {"stick_size", operation_attributes.stick_size},
                    {"l1_slot_stride", slot_stride},
                    {"num_repeats", operation_attributes.num_repeats},
                    {"lower_pages", operation_attributes.lower_pages},
                    {"rep_dim_pages", operation_attributes.rep_dim_pages},
                    {"batch", batch},
                },
            .runtime_arg_schema = page_range_schema,
            .hw_config = ttnn::create_reader_datamovement_config(),
        });

        // write_size is the requested transfer size; the writer takes the destination pitch from the accessor
        // and the L1 stride from the DFB, then clamps the transfer to the smallest of the three. Requesting the
        // stick keeps each output page's alignment padding untouched, which is what the host expects to trim on
        // read-back.
        spec.kernels.push_back(KernelSpec{
            .unique_id = WRITER,
            .source = kWriterSrc,
            .dfb_bindings = {writer_pages},
            .tensor_bindings = {writer_dst},
            .compile_time_args = {{"write_size", operation_attributes.stick_size}, {"batch", batch}},
            .runtime_arg_schema = page_range_schema,
            .hw_config = ttnn::create_writer_datamovement_config(),
        });
    }

    spec.work_units.push_back(WorkUnitSpec{.name = "main", .kernels = {READER, WRITER}, .target_nodes = all_cores});
    for (const auto& work : layout) {
        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            work.core,
            {{"num_pages", work.num_pages}, {"start_id", work.start_page}});
        AddRuntimeArgsForNode(
            writer_run_args.runtime_arg_values,
            work.core,
            {{"num_pages", work.num_pages}, {"start_id", work.start_page}});
    }

    ProgramRunArgs run_args;
    run_args.kernel_run_args.push_back(std::move(reader_run_args));
    run_args.kernel_run_args.push_back(std::move(writer_run_args));
    run_args.tensor_args = {{SRC, input_mesh_tensor}, {DST, output_mesh_tensor}};
    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

}  // namespace ttnn::prim
