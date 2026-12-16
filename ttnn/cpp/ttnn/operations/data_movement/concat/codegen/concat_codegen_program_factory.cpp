// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/data_movement/concat/codegen/concat_codegen_program_factory.hpp"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include <tt_stl/assert.hpp>

#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/operations/data_movement/concat/codegen/concat_codegen_supported.hpp"
#include "ttnn/tensor/tensor.hpp"

using namespace tt::tt_metal;

namespace ttnn::prim {

namespace {

constexpr const char* kConcatKernelDir = "ttnn/cpp/ttnn/operations/data_movement/concat/codegen/kernels/";
constexpr const char* kCommonKernelDir = "ttnn/cpp/ttnn/operations/data_movement/common/kernels/codegen/";

constexpr const char* kReaderRmInterleaved = "reader_concat_rm_interleaved.cpp";
constexpr const char* kReaderRmNonwidthNway = "reader_concat_rm_nonwidth_nway.cpp";
constexpr const char* kReaderRmWidthInterleaved = "reader_concat_rm_width_interleaved.cpp";
constexpr const char* kReaderRmWidthNway = "reader_concat_rm_width_nway.cpp";
constexpr const char* kWriterInterleaved = "writer_interleaved.cpp";

struct CoreSplit {
    CoreRangeSet all_cores;
    std::vector<CoreCoord> cores_in_order;
    CoreRangeSet core_group_1;
    CoreRangeSet core_group_2;
    uint32_t work_per_core_1 = 0;
    uint32_t work_per_core_2 = 0;
};

// row_wise=false for both the split and the core walk so the per-core ranges line up.
CoreSplit split_work(const Tensor& input, uint32_t total_work) {
    const auto grid_size = input.device()->compute_with_storage_grid_size();
    auto [num_cores, all_cores, core_group_1, core_group_2, work_per_core_1, work_per_core_2] =
        tt::tt_metal::split_work_to_cores(grid_size, total_work, /*row_wise=*/false);
    return CoreSplit{
        .all_cores = all_cores,
        .cores_in_order = corerange_to_cores(all_cores, num_cores, /*row_wise=*/false),
        .core_group_1 = core_group_1,
        .core_group_2 = core_group_2,
        .work_per_core_1 = work_per_core_1,
        .work_per_core_2 = work_per_core_2,
    };
}

uint32_t work_for_core(const CoreSplit& split, const CoreCoord& core) {
    if (split.core_group_1.contains(core)) {
        return split.work_per_core_1;
    }
    if (split.core_group_2.contains(core)) {
        return split.work_per_core_2;
    }
    return 0;
}

// Where a core that starts at output page `start` picks up each input: the tensor it is reading, how far into that
// tensor's current block it is, and the first page of every tensor it will touch.
struct BlockCursor {
    uint32_t curr_tensor = 0;
    uint32_t curr_tensor_id = 0;
    std::vector<uint32_t> page_id;
};

BlockCursor block_cursor(uint32_t start, const std::vector<uint32_t>& pages_per_block, uint32_t output_per_block) {
    BlockCursor cursor;
    cursor.page_id.resize(pages_per_block.size());
    const uint32_t block_id = start / output_per_block;
    uint32_t id_within_block = start % output_per_block;
    for (uint32_t i = 0; i < pages_per_block.size(); ++i) {
        cursor.page_id[i] = block_id * pages_per_block[i];
        if (id_within_block == 0) {
            continue;
        }
        if (id_within_block >= pages_per_block[i]) {
            cursor.page_id[i] += pages_per_block[i];
            id_within_block -= pages_per_block[i];
            cursor.curr_tensor = i + 1;
        } else {
            cursor.page_id[i] += id_within_block;
            cursor.curr_tensor = i;
            cursor.curr_tensor_id = id_within_block;
            id_within_block = 0;
        }
    }
    return cursor;
}

}  // namespace

// The output is allocated by now, so the live L1 already excludes it; the program hash keys the same plan. Forced
// codegen only checked the static window, so having no live room here is an error.
ttnn::device_operation::ProgramArtifacts ConcatCodegenProgramFactory::create_program_artifacts(
    const ConcatCodegenParams& operation_attributes,
    const ConcatCodegenInputs& tensor_args,
    Tensor& tensor_return_value) {
    namespace cc = operations::data_movement::concat_codegen;
    const auto& inputs = tensor_args.input_tensors;
    const Tensor& first = inputs.front();

    const auto batches = cc::plan_batches_live(inputs, operation_attributes, /*output_allocated=*/true);
    if (!batches.has_value()) {
        TT_THROW(
            "ttnn.concat: codegen path needs {} B of L1 per core for its dataflow buffers but only {} B is free",
            cc::cb_footprint_bytes(inputs, operation_attributes, cc::BatchPlan{}),
            operations::data_movement::get_max_l1_space(first));
    }

    const uint32_t num_inputs = inputs.size();
    const uint32_t dim = operation_attributes.dim;
    const bool width = cc::concats_width(inputs, operation_attributes);
    const bool two_input = cc::has_two_inputs(inputs);
    const tt::DataFormat format = datatype_to_dataformat_converter(first.dtype());
    const cc::CbPages pages = cc::cb_pages(inputs, operation_attributes);

    const auto& output_mesh_tensor = tensor_return_value.mesh_tensor();
    const auto& out_shape = tensor_return_value.logical_shape();
    const uint32_t num_output_pages = out_shape.volume() / out_shape[cc::kLastAxis];

    std::vector<uint32_t> src_page_bytes;
    std::vector<uint32_t> src_stick_bytes;
    for (const Tensor& input : inputs) {
        src_page_bytes.push_back(input.mesh_buffer().aligned_page_size());
        src_stick_bytes.push_back(input.logical_shape()[cc::kLastAxis] * input.element_size());
    }

    // Non-width concat interleaves whole blocks of sticks from each input, one block per outer prefix.
    std::vector<uint32_t> pages_per_block(num_inputs, 1);
    uint32_t output_per_block = 1;
    if (!width) {
        uint32_t accum_pages = 1;
        const auto rank = first.logical_shape().rank();
        for (uint32_t d = dim + 1; d + 1 < rank; ++d) {
            accum_pages *= first.logical_shape()[d];
        }
        output_per_block = 0;
        for (uint32_t i = 0; i < num_inputs; ++i) {
            pages_per_block[i] = accum_pages * inputs[i].logical_shape()[dim];
            output_per_block += pages_per_block[i];
        }
    }

    const CoreSplit split = split_work(first, num_output_pages);

    // Function-local: the unity build concatenates factories into one translation unit.
    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const DFBSpecName STICKS_DFB{"sticks"};
    const ScratchpadSpecName SCRATCH{"scratch"};
    const TensorParamName OUTPUT{"output"};
    std::vector<TensorParamName> INPUTS;
    std::vector<std::string> input_accessor_names;
    for (uint32_t i = 0; i < num_inputs; ++i) {
        INPUTS.emplace_back("input_" + std::to_string(i));
        input_accessor_names.push_back("in" + std::to_string(i));
    }

    ProgramSpec spec;
    spec.name = "concat_codegen";
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = STICKS_DFB,
        .entry_size = pages.out_page,
        .num_entries = cc::cb_depth(batches->read_batch, batches->write_batch),
        .data_format_metadata = format,
    });
    const bool uses_scratch = pages.scratch_page > 0;
    if (uses_scratch) {
        spec.scratchpads.push_back(ScratchpadSpec{
            .unique_id = SCRATCH,
            .size_per_node = pages.scratch_page,
        });
    }
    for (uint32_t i = 0; i < num_inputs; ++i) {
        spec.tensor_parameters.push_back(
            TensorParameter{.unique_id = INPUTS[i], .spec = inputs[i].mesh_tensor().tensor_spec()});
    }
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = OUTPUT, .spec = output_mesh_tensor.tensor_spec()});

    // Two-input readers bind in0/in1 by name; N-way readers reach the inputs positionally through the `inputs`
    // sequence.
    KernelSpec reader{
        .unique_id = READER,
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = STICKS_DFB,
            .accessor_name = "out",
            .endpoint_type = DFBEndpointType::PRODUCER,
        }},
        // Stick reads land at byte offsets inside a reserved batch, so the explicit reserve/push stays authoritative.
        .hw_config = ttnn::create_reader_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };
    for (uint32_t i = 0; i < num_inputs; ++i) {
        reader.tensor_bindings.push_back(
            TensorBinding{.tensor_parameter_name = INPUTS[i], .accessor_name = input_accessor_names[i]});
    }
    if (!two_input) {
        reader.advanced_options.tensor_binding_sequences = {
            tt::tt_metal::experimental::KernelAdvancedOptions::TensorBindingSequence{
                .sequence_name = "inputs",
                .members = input_accessor_names,
            },
        };
    }
    if (uses_scratch) {
        reader.scratchpad_bindings = {ScratchpadBinding{.scratchpad_spec_name = SCRATCH, .accessor_name = "scratch"}};
    }

    // The DFB entry size again as a compile-time arg: a constant stride lets the compiler specialize the stick loops.
    reader.compile_time_args = {{"batch", batches->read_batch}, {"out_page_size", pages.out_page}};
    if (!width && two_input) {
        reader.source = std::string(kConcatKernelDir) + kReaderRmInterleaved;
        reader.compile_time_args["ppb_0"] = pages_per_block[0];
        reader.compile_time_args["ppb_1"] = pages_per_block[1];
        reader.runtime_arg_schema = {
            .runtime_arg_names = {"num_sticks", "start_tensor", "start_tensor_id", "page_id_0", "page_id_1"},
        };
    } else if (!width) {
        reader.source = std::string(kConcatKernelDir) + kReaderRmNonwidthNway;
        reader.runtime_arg_schema = {
            .runtime_arg_names = {"num_sticks", "start_tensor", "start_tensor_id"},
            .runtime_array_args = {ArrayArgDecl{.name = "page_ids", .size = num_inputs}},
            .common_runtime_array_args = {ArrayArgDecl{.name = "sticks_per_block", .size = num_inputs}},
        };
    } else if (two_input) {
        reader.source = std::string(kConcatKernelDir) + kReaderRmWidthInterleaved;
        reader.compile_time_args["in0_stick_size"] = src_stick_bytes[0];
        reader.compile_time_args["in1_stick_size"] = src_stick_bytes[1];
        reader.compile_time_args["in1_noc_alignment"] = inputs[1].buffer()->alignment();
        reader.runtime_arg_schema = {.runtime_arg_names = {"num_sticks", "stick_id_0", "stick_id_1"}};
    } else {
        reader.source = std::string(kConcatKernelDir) + kReaderRmWidthNway;
        uint32_t src_alignment = 0;
        for (const Tensor& input : inputs) {
            src_alignment = std::max(src_alignment, input.buffer()->alignment());
        }
        reader.compile_time_args["src_noc_alignment"] = src_alignment;
        reader.runtime_arg_schema = {
            .runtime_arg_names = {"num_pages", "start_id"},
            .common_runtime_array_args =
                {ArrayArgDecl{.name = "stick_bytes", .size = num_inputs},
                 ArrayArgDecl{.name = "page_bytes", .size = num_inputs}},
        };
    }

    // A whole aligned page per write: a sub-burst DRAM write for an unaligned stick costs more than the padding it
    // saves.
    KernelSpec writer{
        .unique_id = WRITER,
        .source = std::string(kCommonKernelDir) + kWriterInterleaved,
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = STICKS_DFB,
            .accessor_name = "in",
            .endpoint_type = DFBEndpointType::CONSUMER,
        }},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "dst"}},
        .compile_time_args =
            {
                {"write_size", static_cast<uint32_t>(output_mesh_tensor.mesh_buffer().aligned_page_size())},
                {"batch", batches->write_batch},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"num_pages", "start_id"}},
        .hw_config = ttnn::create_writer_datamovement_config(/*disable_dfb_implicit_sync_for_all=*/true),
    };

    spec.kernels.push_back(std::move(reader));
    spec.kernels.push_back(std::move(writer));
    spec.work_units.push_back(WorkUnitSpec{
        .name = "main",
        .kernels = {READER, WRITER},
        .target_nodes = split.all_cores,
    });

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};

    // Per-input geometry is identical on every core, so it travels as common args.
    if (!width && !two_input) {
        reader_run_args.common_runtime_array_arg_values["sticks_per_block"] = pages_per_block;
    } else if (width && !two_input) {
        reader_run_args.common_runtime_array_arg_values["stick_bytes"] = src_stick_bytes;
        reader_run_args.common_runtime_array_arg_values["page_bytes"] = src_page_bytes;
    }

    uint32_t start = 0;
    for (const auto& core : split.cores_in_order) {
        const uint32_t n = work_for_core(split, core);

        if (!width) {
            const BlockCursor cursor = block_cursor(start, pages_per_block, output_per_block);
            AddRuntimeArgsForNode(
                reader_run_args.runtime_arg_values,
                core,
                {{"num_sticks", n}, {"start_tensor", cursor.curr_tensor}, {"start_tensor_id", cursor.curr_tensor_id}});
            if (two_input) {
                AddRuntimeArgsForNode(
                    reader_run_args.runtime_arg_values,
                    core,
                    {{"page_id_0", cursor.page_id[0]}, {"page_id_1", cursor.page_id[1]}});
            } else {
                reader_run_args.runtime_array_arg_values["page_ids"][core] = cursor.page_id;
            }
        } else if (two_input) {
            AddRuntimeArgsForNode(
                reader_run_args.runtime_arg_values,
                core,
                {{"num_sticks", n}, {"stick_id_0", start}, {"stick_id_1", start}});
        } else {
            AddRuntimeArgsForNode(reader_run_args.runtime_arg_values, core, {{"num_pages", n}, {"start_id", start}});
        }

        AddRuntimeArgsForNode(writer_run_args.runtime_arg_values, core, {{"num_pages", n}, {"start_id", start}});
        start += n;
    }

    ProgramRunArgs run_args;
    run_args.kernel_run_args.push_back(std::move(reader_run_args));
    run_args.kernel_run_args.push_back(std::move(writer_run_args));
    for (uint32_t i = 0; i < num_inputs; ++i) {
        run_args.tensor_args.emplace(INPUTS[i], inputs[i].mesh_tensor());
    }
    run_args.tensor_args.emplace(OUTPUT, output_mesh_tensor);

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace ttnn::prim
