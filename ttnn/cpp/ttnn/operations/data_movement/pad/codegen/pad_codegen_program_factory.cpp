// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/data_movement/pad/codegen/pad_codegen_program_factory.hpp"

#include <algorithm>
#include <string>
#include <utility>
#include <vector>

#include <tt_stl/assert.hpp>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/utils/math.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/operations/data_movement/pad/codegen/pad_codegen_supported.hpp"
#include "ttnn/tensor/tensor.hpp"

using namespace tt::tt_metal;

namespace ttnn::prim {

namespace {

// SEQ_PAD, see common/kernels/codegen/sequencers.h.
constexpr uint32_t kSeqPad = 5;

constexpr const char* kSharedKernelDir = "ttnn/cpp/ttnn/operations/data_movement/common/kernels/codegen";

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

// Elements of one dim that lie before `coord` inside the data window [front, front + extent).
uint32_t data_before(uint32_t coord, uint32_t front, uint32_t extent) {
    return std::clamp(coord, front, front + extent) - front;
}

bool in_window(uint32_t coord, uint32_t front, uint32_t extent) { return coord >= front && coord < front + extent; }

struct Coord4 {
    uint32_t n, c, h, w;
};

Coord4 unflatten(uint32_t index, uint32_t C, uint32_t H, uint32_t W) {
    Coord4 r;
    r.w = index % W;
    index /= W;
    r.h = index % H;
    index /= H;
    r.c = index % C;
    r.n = index / C;
    return r;
}

// Input tiles consumed before output tile `p`.
uint32_t source_index_before(const Coord4& p, const Coord4& front, const Coord4& in) {
    uint32_t count = data_before(p.n, front.n, in.n) * in.c * in.h * in.w;
    if (in_window(p.n, front.n, in.n)) {
        count += data_before(p.c, front.c, in.c) * in.h * in.w;
        if (in_window(p.c, front.c, in.c)) {
            count += data_before(p.h, front.h, in.h) * in.w;
            if (in_window(p.h, front.h, in.h)) {
                count += data_before(p.w, front.w, in.w);
            }
        }
    }
    return count;
}

ttnn::device_operation::ProgramArtifacts build_pad_tiled(
    const PadCodegenParams& attrs,
    const operations::data_movement::pad_codegen::BatchPlan& batches,
    const Tensor& input,
    Tensor& output,
    tt::DataFormat format) {
    const auto tile = input.tensor_spec().tile();
    const uint32_t tile_h = tile.get_height();
    const uint32_t tile_w = tile.get_width();
    const uint32_t tile_bytes = operations::data_movement::pad_codegen::dram_aligned_tile_bytes(input, input.dtype());

    const auto& in_shape = input.logical_shape();
    const Coord4 in_tiles{in_shape[0], in_shape[1], tt::div_up(in_shape[2], tile_h), tt::div_up(in_shape[3], tile_w)};
    const auto& out_shape = attrs.output_logical_shape;
    const Coord4 out_tiles{
        out_shape[0], out_shape[1], tt::div_up(out_shape[2], tile_h), tt::div_up(out_shape[3], tile_w)};
    // The gate declines leading padding, so the data window starts at the origin of every dim.
    const Coord4 front_tiles{};

    const uint32_t total = out_tiles.n * out_tiles.c * out_tiles.h * out_tiles.w;
    const CoreSplit split = split_work(input, total);

    const KernelSpecName READER{"reader"};
    const KernelSpecName WRITER{"writer"};
    const DFBSpecName OUT_DFB{"out"};
    const ScratchpadSpecName PAD_SCRATCH{"pad"};
    const TensorParamName INPUT{"input"};
    const TensorParamName OUTPUT{"output"};

    const auto& input_mesh_tensor = input.mesh_tensor();
    const auto& output_mesh_tensor = output.mesh_tensor();

    ProgramSpec spec;
    spec.name = "pad_codegen_tiled";
    spec.dataflow_buffers.push_back(DataflowBufferSpec{
        .unique_id = OUT_DFB,
        .entry_size = tile_bytes,
        .num_entries = operations::data_movement::pad_codegen::cb_depth(batches.read_batch, batches.write_batch),
        .data_format_metadata = format,
    });
    // The reader fills one tile with the pad value and NoC-reads it into every pad page.
    spec.scratchpads.push_back(ScratchpadSpec{
        .unique_id = PAD_SCRATCH,
        .size_per_node = tile_bytes,
    });
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = INPUT, .spec = input_mesh_tensor.tensor_spec()});
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = OUTPUT, .spec = output_mesh_tensor.tensor_spec()});

    spec.kernels.push_back(KernelSpec{
        .unique_id = READER,
        .source = std::string(kSharedKernelDir) + "/reader_tile_interleaved_unified.cpp",
        .compiler_options = {.defines = {{"SEQ_ID", std::to_string(kSeqPad)}}},
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = OUT_DFB,
                    .accessor_name = "out",
                    .endpoint_type = DFBEndpointType::PRODUCER,
                },
            },
        .scratchpad_bindings = {ScratchpadBinding{.scratchpad_spec_name = PAD_SCRATCH, .accessor_name = "pad"}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "src"}},
        .compile_time_args = {{"batch", batches.read_batch}},
        .runtime_arg_schema =
            {
                .runtime_arg_names = {"num_pages", "start_id", "start_wt", "start_ht", "start_c", "start_n"},
                .common_runtime_arg_names =
                    {"Wt_in",
                     "Ht_in",
                     "C_in",
                     "N_in",
                     "Wt_out",
                     "Ht_out",
                     "C_out",
                     "N_out",
                     "tile_bytes",
                     "packed_pad_val",
                     "front_wt",
                     "front_ht",
                     "front_c",
                     "front_n"},
            },
        .hw_config = ttnn::create_reader_datamovement_config(),
    });

    spec.kernels.push_back(KernelSpec{
        .unique_id = WRITER,
        .source = std::string(kSharedKernelDir) + "/writer_interleaved.cpp",
        .dfb_bindings =
            {
                DFBBinding{
                    .dfb_spec_name = OUT_DFB,
                    .accessor_name = "in",
                    .endpoint_type = DFBEndpointType::CONSUMER,
                },
            },
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "dst"}},
        .compile_time_args = {{"write_size", tile_bytes}, {"batch", batches.write_batch}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_pages", "start_id"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    });

    spec.work_units.push_back(WorkUnitSpec{
        .name = "main",
        .kernels = {READER, WRITER},
        .target_nodes = split.all_cores,
    });

    KernelRunArgs reader_run_args{.kernel = READER};
    KernelRunArgs writer_run_args{.kernel = WRITER};
    reader_run_args.common_runtime_arg_values = {
        {"Wt_in", in_tiles.w},
        {"Ht_in", in_tiles.h},
        {"C_in", in_tiles.c},
        {"N_in", in_tiles.n},
        {"Wt_out", out_tiles.w},
        {"Ht_out", out_tiles.h},
        {"C_out", out_tiles.c},
        {"N_out", out_tiles.n},
        {"tile_bytes", tile_bytes},
        {"packed_pad_val", attrs.packed_pad_value},
        {"front_wt", front_tiles.w},
        {"front_ht", front_tiles.h},
        {"front_c", front_tiles.c},
        {"front_n", front_tiles.n},
    };

    uint32_t start = 0;
    for (const auto& core : split.cores_in_order) {
        const uint32_t n = work_for_core(split, core);
        const Coord4 p = unflatten(start, out_tiles.c, out_tiles.h, out_tiles.w);
        const uint32_t src_start = source_index_before(p, front_tiles, in_tiles);
        AddRuntimeArgsForNode(
            reader_run_args.runtime_arg_values,
            core,
            {{"num_pages", n},
             {"start_id", src_start},
             {"start_wt", p.w},
             {"start_ht", p.h},
             {"start_c", p.c},
             {"start_n", p.n}});
        AddRuntimeArgsForNode(writer_run_args.runtime_arg_values, core, {{"num_pages", n}, {"start_id", start}});
        start += n;
    }

    ProgramRunArgs run_args;
    run_args.kernel_run_args.push_back(std::move(reader_run_args));
    run_args.kernel_run_args.push_back(std::move(writer_run_args));
    run_args.tensor_args = {
        {INPUT, input_mesh_tensor},
        {OUTPUT, output_mesh_tensor},
    };

    return ttnn::device_operation::ProgramArtifacts{
        .spec = std::move(spec),
        .run_params = std::move(run_args),
    };
}

}  // namespace

// The batching follows the L1 free right now, sampled after the output is allocated; compute_program_hash keys the
// same plan so a cached program never outlives the L1 it was sized for. Auto routing already declined when the live
// budget had no room, but forced codegen only checked the static window, so reaching here without room is an error.
ttnn::device_operation::ProgramArtifacts PadCodegenProgramFactory::create_program_artifacts(
    const PadCodegenParams& operation_attributes, const PadCodegenInputs& tensor_args, Tensor& tensor_return_value) {
    namespace pc = operations::data_movement::pad_codegen;
    const Tensor& input = tensor_args.input;

    const auto batches = pc::plan_batches_live(input, operation_attributes);
    if (!batches.has_value()) {
        TT_THROW(
            "ttnn.pad: codegen path needs {} B of L1 per core for its circular buffers but only {} B is free",
            pc::cb_footprint_bytes(input, operation_attributes, pc::BatchPlan{}),
            operations::data_movement::get_max_l1_space(input));
    }

    const tt::DataFormat format = datatype_to_dataformat_converter(input.dtype());
    return build_pad_tiled(operation_attributes, *batches, input, tensor_return_value, format);
}

}  // namespace ttnn::prim
