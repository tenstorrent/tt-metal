// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/data_movement/reshape_view/codegen/reshape_codegen_program_factory.hpp"

#include <algorithm>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt_stl/assert.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/operations/data_movement/reshape_view/codegen/reshape_codegen_plan.hpp"
#include "ttnn/operations/data_movement/reshape_view/codegen/reshape_codegen_tile_mapped_plan.hpp"
#include "ttnn/operations/data_movement/reshape_view/codegen/reshape_codegen_tile_rows_plan.hpp"

namespace ttnn::prim {

using namespace tt::tt_metal;
namespace rcg = ttnn::operations::data_movement::reshape_codegen;
using ttnn::device_operation::ProgramArtifacts;

namespace {

constexpr const char* kCommonKernelDir = "ttnn/cpp/ttnn/operations/data_movement/common/kernels/codegen";
constexpr const char* kKernelDir = "ttnn/cpp/ttnn/operations/data_movement/reshape_view/codegen/kernels";
constexpr const char* kSeqIdentity = "0";  // common/kernels/codegen/sequencers.h SEQ_IDENTITY
// The LCM reader pushes one tile per barrier. A larger batch must divide chunk_tiles so a read never crosses the DFB
// wrap.
constexpr uint32_t kLcmReadBatch = 1;

const KernelSpecName READER{"reader"};
const KernelSpecName WRITER{"writer"};
const KernelSpecName COMPUTE{"compute"};
const TensorParamName INPUT{"input"};
const TensorParamName OUTPUT{"output"};
const TensorParamName TABLE{"table"};

std::string common_kernel(const char* name) { return std::string(kCommonKernelDir) + "/" + name; }
std::string op_kernel(const char* name) { return std::string(kKernelDir) + "/" + name; }

DataflowBufferSpec make_dfb(const char* name, tt::DataFormat fmt, uint32_t entry_size, uint32_t num_entries) {
    return DataflowBufferSpec{
        .unique_id = DFBSpecName{name},
        .entry_size = entry_size,
        .num_entries = num_entries,
        .data_format_metadata = fmt,
    };
}

DFBBinding dfb_binding(const char* dfb, const char* accessor, DFBEndpointType endpoint) {
    return DFBBinding{.dfb_spec_name = DFBSpecName{dfb}, .accessor_name = accessor, .endpoint_type = endpoint};
}

// The spec's input and output parameters, plus the work unit every kernel of the program runs on.
ProgramSpec make_spec(
    const char* name, const Tensor& input, const Tensor& output, const CoreRangeSet& cores, bool has_compute) {
    ProgramSpec spec;
    spec.name = name;
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = INPUT, .spec = input.mesh_tensor().tensor_spec()});
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = OUTPUT, .spec = output.mesh_tensor().tensor_spec()});
    WorkUnitSpec work_unit{.name = "main", .kernels = {READER, WRITER}, .target_nodes = cores};
    if (has_compute) {
        work_unit.kernels.push_back(COMPUTE);
    }
    spec.work_units.push_back(std::move(work_unit));
    return spec;
}

ProgramArtifacts make_artifacts(
    ProgramSpec spec,
    std::vector<KernelRunArgs> kernel_run_args,
    const Tensor& input,
    const Tensor& output,
    std::vector<MeshTensor> op_owned = {}) {
    ProgramRunArgs run_args;
    for (auto& kra : kernel_run_args) {
        run_args.kernel_run_args.push_back(std::move(kra));
    }
    run_args.tensor_args = {{INPUT, input.mesh_tensor()}, {OUTPUT, output.mesh_tensor()}};
    if (!op_owned.empty()) {
        run_args.tensor_args.insert({TABLE, TensorArgument{op_owned.front()}});
    }
    return ProgramArtifacts{
        .spec = std::move(spec), .run_params = std::move(run_args), .op_owned_tensors = std::move(op_owned)};
}

struct RmCoreWork {
    uint32_t num_old_reads = 0;
    uint32_t old_per_read = 0;
    uint32_t old_per_push = 0;
    uint32_t num_new_reads = 0;
    uint32_t new_per_read = 0;
    uint32_t new_per_push = 0;
    uint32_t curr_old = 0;
    uint32_t curr_new = 0;
};

RmCoreWork rm_core_work(const rcg::RmPlan& p, uint32_t start, uint32_t n_split) {
    RmCoreWork w;
    const auto reads_for = [&](uint32_t n, uint32_t stick_bytes) {
        return p.push_sticks != 0 ? n / p.push_sticks : merge_num_sticks_to_read(n, stick_bytes, rcg::kMaxReadSize);
    };
    uint32_t n_old = 0;
    uint32_t n_new = 0;
    if (p.split_by_old) {
        n_old = n_split;
        n_new = n_old * p.ratio;
        w.curr_old = start;
        w.curr_new = start * p.ratio;
    } else {
        n_new = n_split;
        n_old = n_new * p.ratio;
        w.curr_new = start;
        w.curr_old = start * p.ratio;
    }

    if (!p.can_coalesce) {
        w.new_per_read = 1;
        w.new_per_push = 1;
        w.num_new_reads = n_new;
        if (p.split_by_old) {
            w.num_old_reads = n_old;
            w.old_per_read = 1;
            w.old_per_push = p.ratio;
        } else {
            w.num_old_reads = n_new;
            w.old_per_read = p.ratio;
            w.old_per_push = 1;
        }
    } else if (p.split_by_old) {
        if (n_old != 0) {
            w.num_old_reads = reads_for(n_old, p.old_stick);
            w.old_per_read = n_old / w.num_old_reads;
            w.old_per_push = w.old_per_read * p.ratio;
            w.new_per_push = w.old_per_push;
            w.new_per_read = w.old_per_push;
            w.num_new_reads = n_new / w.new_per_read;
        }
    } else if (n_new != 0) {
        w.num_new_reads = reads_for(n_new, p.new_stick);
        w.new_per_read = n_new / w.num_new_reads;
        w.new_per_push = w.new_per_read;
        w.old_per_push = w.new_per_push;
        w.old_per_read = w.old_per_push * p.ratio;
        w.num_old_reads = n_old / w.old_per_read;
    }
    return w;
}

ProgramArtifacts build_rm(const rcg::RmPlan& p, const Tensor& input, Tensor& output, const rcg::WorkSplit& split) {
    const CoreRangeSet& all_cores = split.all_cores;
    const auto fmt = datatype_to_dataformat_converter(input.dtype());
    const bool nonaligned = !p.can_coalesce;

    ProgramSpec spec = make_spec("reshape_codegen_rm", input, output, all_cores, /*has_compute=*/false);
    spec.dataflow_buffers.push_back(make_dfb("sticks", fmt, p.cb_page, p.cb_depth));
    if (nonaligned) {
        spec.scratchpads.push_back(
            ScratchpadSpec{.unique_id = ScratchpadSpecName{"scratch"}, .size_per_node = p.scratch_bytes});
    }

    // The scratch layout and the repacked page pitch come from the plan, so the reader fills exactly the buffers sized
    // for it.
    KernelSpec reader{
        .unique_id = READER,
        .source = op_kernel("reader_reshape_rm.cpp"),
        .dfb_bindings = {dfb_binding("sticks", "out", DFBEndpointType::PRODUCER)},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "src"}},
        .compile_time_args =
            {
                {"stick_bytes", p.old_stick},
                {"chunks_per_stick", p.chunks_per_stick},
                {"aligned_page_size", p.old_aligned},
                {"nonaligned_batch", rcg::kRmScratchSticks},
                {"cb_page_bytes", p.cb_page},
                {"read_alignment", rcg::kRmScratchSlackBytes},
            },
        .runtime_arg_schema =
            {.runtime_arg_names = {"num_reads", "sticks_per_read", "sticks_per_cb_push", "start_stick"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };
    if (nonaligned) {
        reader.compiler_options.defines.insert({"NONALIGNED", "1"});
        reader.scratchpad_bindings.push_back(
            ScratchpadBinding{.scratchpad_spec_name = ScratchpadSpecName{"scratch"}, .accessor_name = "scratch"});
        reader.runtime_arg_schema.common_runtime_arg_names = {"old_stick_size", "new_stick_size", "ratio", "split"};
    }
    spec.kernels.push_back(std::move(reader));

    spec.kernels.push_back(KernelSpec{
        .unique_id = WRITER,
        .source = op_kernel("writer_reshape_rm.cpp"),
        .dfb_bindings = {dfb_binding("sticks", "in", DFBEndpointType::CONSUMER)},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "dst"}},
        .compile_time_args = {{"new_stick_size", p.new_stick}},
        .runtime_arg_schema =
            {.runtime_arg_names = {"num_reads", "sticks_per_read", "sticks_per_cb_push", "start_stick"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    });

    KernelRunArgs reader_args{.kernel = READER};
    KernelRunArgs writer_args{.kernel = WRITER};
    if (nonaligned) {
        reader_args.common_runtime_arg_values = {
            {"old_stick_size", p.old_stick},
            {"new_stick_size", p.new_stick},
            {"ratio", p.ratio},
            {"split", p.split_nonaligned ? 1u : 0u}};
    }
    const auto cores = corerange_to_cores(split.all_cores, split.num_cores, false);
    uint32_t start = 0;
    for (const auto& core : cores) {
        const uint32_t n = split.group1.contains(core) ? split.units_group1 : split.units_group2;
        const RmCoreWork w = rm_core_work(p, start, n);
        AddRuntimeArgsForNode(
            reader_args.runtime_arg_values,
            core,
            {{"num_reads", w.num_old_reads},
             {"sticks_per_read", w.old_per_read},
             {"sticks_per_cb_push", w.old_per_push},
             {"start_stick", w.curr_old}});
        AddRuntimeArgsForNode(
            writer_args.runtime_arg_values,
            core,
            {{"num_reads", w.num_new_reads},
             {"sticks_per_read", w.new_per_read},
             {"sticks_per_cb_push", w.new_per_push},
             {"start_stick", w.curr_new}});
        start += n;
    }
    return make_artifacts(std::move(spec), {std::move(reader_args), std::move(writer_args)}, input, output);
}

ProgramArtifacts build_rm_arbitrary(
    const rcg::RmArbitraryPlan& p, const Tensor& input, Tensor& output, const rcg::WorkSplit& split) {
    const auto fmt = datatype_to_dataformat_converter(input.dtype());
    const CoreRangeSet& all_cores = split.all_cores;

    ProgramSpec spec = make_spec("reshape_codegen_rm_arbitrary", input, output, all_cores, /*has_compute=*/false);
    spec.dataflow_buffers.push_back(make_dfb("slabs", fmt, p.slot, 2 * p.batch));
    spec.scratchpads.push_back(
        ScratchpadSpec{.unique_id = ScratchpadSpecName{"scratch"}, .size_per_node = p.scratch_bytes});

    spec.kernels.push_back(KernelSpec{
        .unique_id = READER,
        .source = op_kernel("reader_reshape_rm_arbitrary.cpp"),
        .dfb_bindings = {dfb_binding("slabs", "out", DFBEndpointType::PRODUCER)},
        .scratchpad_bindings = {ScratchpadBinding{
            .scratchpad_spec_name = ScratchpadSpecName{"scratch"}, .accessor_name = "scratch"}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "src"}},
        .compile_time_args =
            {
                {"old_stick_bytes", p.old_stick},
                {"new_stick_bytes", p.new_stick},
                {"slab_bytes", p.slab},
                {"slot_bytes", p.slot},
                {"slabs_per_stick", p.slabs_per_stick},
                {"input_alignment", p.in_alignment},
                {"noc_max_burst_bytes", tt::tt_metal::hal::get_noc_max_burst_size_bytes()},
                {"batch", p.batch},
                {"region_stride", p.region_stride},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"start_unit", "num_units"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    });

    spec.kernels.push_back(KernelSpec{
        .unique_id = WRITER,
        .source = op_kernel("writer_reshape_rm_arbitrary.cpp"),
        .dfb_bindings = {dfb_binding("slabs", "in", DFBEndpointType::CONSUMER)},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "dst"}},
        .compile_time_args =
            {
                {"new_stick_bytes", p.new_stick},
                {"slab_bytes", p.slab},
                {"slot_bytes", p.slot},
                {"slabs_per_stick", p.slabs_per_stick},
                {"batch", p.batch},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"start_unit", "num_units"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    });

    KernelRunArgs reader_args{.kernel = READER};
    KernelRunArgs writer_args{.kernel = WRITER};
    const auto cores = corerange_to_cores(all_cores, split.num_cores, false);
    uint32_t start = 0;
    for (const auto& core : cores) {
        const uint32_t n = split.group1.contains(core) ? split.units_group1 : split.units_group2;
        AddRuntimeArgsForNode(reader_args.runtime_arg_values, core, {{"start_unit", start}, {"num_units", n}});
        AddRuntimeArgsForNode(writer_args.runtime_arg_values, core, {{"start_unit", start}, {"num_units", n}});
        start += n;
    }
    return make_artifacts(std::move(spec), {std::move(reader_args), std::move(writer_args)}, input, output);
}

ProgramArtifacts build_lcm(const rcg::LcmPlan& p, const Tensor& input, Tensor& output, const rcg::WorkSplit& split) {
    const CoreRangeSet& all_cores = split.all_cores;
    // 16-bit data runs as UInt16 through a 16-bit DEST: unpack, MOVA2D and pack then copy the bits, where as bf16 or
    // through fp32 DEST they would convert them. UInt16 also keeps both phases off their fast paths.
    const bool is_16bit = input.element_size() == 2;
    const auto fmt = rcg::lcm_dfb_format(input.dtype());
    TT_FATAL(
        rcg::lcm_bit_exact(input.dtype()),
        "ReshapeCodegen: the LCM program takes only bfloat16, uint16, float32, int32 and uint32");

    ProgramSpec spec = make_spec("reshape_codegen_lcm", input, output, all_cores, /*has_compute=*/true);
    spec.dataflow_buffers.push_back(make_dfb("in", fmt, p.tile_bytes, p.chunk_tiles));
    spec.dataflow_buffers.push_back(make_dfb("mid", fmt, p.tile_bytes, p.chunk_tiles));
    spec.dataflow_buffers.push_back(make_dfb("out", fmt, p.tile_bytes, p.out_cb_depth));

    spec.kernels.push_back(KernelSpec{
        .unique_id = READER,
        .source = common_kernel("reader_tile_interleaved_unified.cpp"),
        .compiler_options = {.defines = {{"SEQ_ID", kSeqIdentity}}},
        .dfb_bindings = {dfb_binding("in", "out", DFBEndpointType::PRODUCER)},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "src"}},
        .compile_time_args = {{"batch", kLcmReadBatch}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_pages", "start_id"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    });

    spec.kernels.push_back(KernelSpec{
        .unique_id = WRITER,
        .source = common_kernel("writer_interleaved.cpp"),
        .dfb_bindings = {dfb_binding("out", "in", DFBEndpointType::CONSUMER)},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "dst"}},
        .compile_time_args = {{"write_size", p.tile_bytes}, {"batch", p.write_batch}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_pages", "start_id"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    });

    ComputeHardwareConfig compute_config{.enable_32_bit_dest = !is_16bit};
    // Untilize reads dfb::in and tilize reads dfb::mid; both must unpack 32-bit data straight to DEST. On Wormhole
    // UInt16 through fp32 DEST with UnpackToDest comes back as zeros, so 16-bit keeps the default.
    if (!is_16bit) {
        compute_config.unpack_modes.insert({DFBSpecName{"in"}, UnpackMode::UnpackToDest});
        compute_config.unpack_modes.insert({DFBSpecName{"mid"}, UnpackMode::UnpackToDest});
    }
    KernelSpec compute{
        .unique_id = COMPUTE,
        .source = op_kernel("compute_reshape_lcm.cpp"),
        .dfb_bindings =
            {
                dfb_binding("in", "in", DFBEndpointType::CONSUMER),
                dfb_binding("mid", "mid", DFBEndpointType::PRODUCER),
                dfb_binding("mid", "mid", DFBEndpointType::CONSUMER),
                dfb_binding("out", "out", DFBEndpointType::PRODUCER),
            },
        .compile_time_args =
            {
                {"wt_in", p.wt_in},
                {"wt_out", p.wt_out},
                {"in_tile_rows", p.in_tile_rows},
                {"out_tile_rows", p.out_tile_rows},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"num_chunks"}},
        .hw_config = std::move(compute_config),
    };
    compute.compiler_options.opt_level = KernelBuildOptLevel::O3;  // the legacy compute config's default
    spec.kernels.push_back(std::move(compute));

    KernelRunArgs reader_args{.kernel = READER};
    KernelRunArgs writer_args{.kernel = WRITER};
    KernelRunArgs compute_args{.kernel = COMPUTE};
    const auto cores = corerange_to_cores(split.all_cores, split.num_cores, false);
    uint32_t tile_offset = 0;
    for (const auto& core : cores) {
        const uint32_t n_chunks = split.group1.contains(core) ? split.units_group1 : split.units_group2;
        const uint32_t n_tiles = n_chunks * p.chunk_tiles;
        AddRuntimeArgsForNode(
            reader_args.runtime_arg_values, core, {{"num_pages", n_tiles}, {"start_id", tile_offset}});
        AddRuntimeArgsForNode(
            writer_args.runtime_arg_values, core, {{"num_pages", n_tiles}, {"start_id", tile_offset}});
        AddRuntimeArgsForNode(compute_args.runtime_arg_values, core, {{"num_chunks", n_chunks}});
        tile_offset += n_tiles;
    }
    return make_artifacts(
        std::move(spec), {std::move(reader_args), std::move(writer_args), std::move(compute_args)}, input, output);
}

// The table is raw 32-bit words only the data movement kernels read. Quasar has no UInt32 device format, so it is
// described as RawUInt32 there, which has the same datum size.
tt::DataFormat table_format(const Tensor& input) {
    return input.device()->arch() == tt::ARCH::QUASAR ? tt::DataFormat::RawUInt32 : tt::DataFormat::UInt32;
}

ProgramArtifacts build_tile_rows(
    const rcg::TileRowsLayout& layout,
    uint32_t staged_batches,
    uint32_t tile_bytes,
    const Tensor& input,
    std::vector<MeshTensor> plan_owner,
    Tensor& output,
    const CoreRangeSet& grid) {
    const auto fmt = datatype_to_dataformat_converter(input.dtype());
    const auto [num_cores, all_cores, group1, group2, batches1, batches2] =
        split_work_to_cores(grid, layout.num_batches, false);

    ProgramSpec spec = make_spec("reshape_codegen_tile_rows", input, output, all_cores, /*has_compute=*/false);
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = TABLE, .spec = plan_owner.front().tensor_spec()});
    spec.dataflow_buffers.push_back(make_dfb("plan", table_format(input), layout.page_bytes(), 2));
    spec.dataflow_buffers.push_back(make_dfb("staged", fmt, tile_bytes, staged_batches * layout.in_slots));
    spec.scratchpads.push_back(ScratchpadSpec{
        .unique_id = ScratchpadSpecName{"ring"}, .size_per_node = tile_bytes * rcg::kTileRowsWriteGroup});
    spec.scratchpads.push_back(ScratchpadSpec{.unique_id = ScratchpadSpecName{"zero"}, .size_per_node = tile_bytes});

    spec.kernels.push_back(KernelSpec{
        .unique_id = READER,
        .source = op_kernel("reader_reshape_tile_rows.cpp"),
        .dfb_bindings =
            {
                dfb_binding("plan", "plan", DFBEndpointType::PRODUCER),
                dfb_binding("staged", "input", DFBEndpointType::PRODUCER),
            },
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = TABLE, .accessor_name = "plan"},
                TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"},
            },
        .compile_time_args =
            {
                {"plan_page_bytes", layout.page_bytes()},
                {"tile_bytes", tile_bytes},
                {"in_slots", layout.in_slots},
                {"header_words", rcg::kTileRowsHeaderWords},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"start_batch", "end_batch"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    });

    spec.kernels.push_back(KernelSpec{
        .unique_id = WRITER,
        .source = op_kernel("writer_reshape_tile_rows.cpp"),
        .dfb_bindings =
            {
                dfb_binding("plan", "plan", DFBEndpointType::CONSUMER),
                dfb_binding("staged", "input", DFBEndpointType::CONSUMER),
            },
        .scratchpad_bindings =
            {
                ScratchpadBinding{.scratchpad_spec_name = ScratchpadSpecName{"ring"}, .accessor_name = "ring"},
                ScratchpadBinding{.scratchpad_spec_name = ScratchpadSpecName{"zero"}, .accessor_name = "zero"},
            },
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
        .compile_time_args =
            {
                {"tile_bytes", tile_bytes},
                {"face_row_bytes", tt::constants::FACE_WIDTH * static_cast<uint32_t>(input.element_size())},
                {"in_slots", layout.in_slots},
                {"entry_words", layout.entry_words()},
                {"write_group", rcg::kTileRowsWriteGroup},
                {"header_words", rcg::kTileRowsHeaderWords},
                {"entry_header_words", rcg::kTileRowsEntryHeaderWords},
                {"zero_slot", rcg::kZeroSlot},
                {"slot_shift", rcg::kRunSlotShift},
                {"src_row_shift", rcg::kRunSrcRowShift},
                {"dst_row_shift", rcg::kRunDstRowShift},
                {"row_mask", rcg::kRunRowMask},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"start_batch", "end_batch"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    });

    KernelRunArgs reader_args{.kernel = READER};
    KernelRunArgs writer_args{.kernel = WRITER};
    const auto cores = corerange_to_cores(all_cores, num_cores, false);
    uint32_t start = 0;
    for (const auto& core : cores) {
        const uint32_t end = start + (group1.contains(core) ? batches1 : batches2);
        AddRuntimeArgsForNode(reader_args.runtime_arg_values, core, {{"start_batch", start}, {"end_batch", end}});
        AddRuntimeArgsForNode(writer_args.runtime_arg_values, core, {{"start_batch", start}, {"end_batch", end}});
        start = end;
    }
    return make_artifacts(
        std::move(spec), {std::move(reader_args), std::move(writer_args)}, input, output, std::move(plan_owner));
}

ProgramArtifacts build_tile_mapped(
    const rcg::TileMappedLayout& layout,
    uint32_t input_depth,
    uint32_t tile_bytes,
    const Tensor& input,
    std::vector<MeshTensor> map_owner,
    Tensor& output,
    const CoreRangeSet& grid) {
    const auto fmt = datatype_to_dataformat_converter(input.dtype());
    const auto [num_cores, all_cores, group1, group2, rows1, rows2] = split_work_to_cores(grid, layout.num_rows, false);

    ProgramSpec spec = make_spec("reshape_codegen_tile_mapped", input, output, all_cores, /*has_compute=*/false);
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = TABLE, .spec = map_owner.front().tensor_spec()});
    spec.dataflow_buffers.push_back(make_dfb("map", table_format(input), layout.page_bytes(), 1));
    spec.dataflow_buffers.push_back(make_dfb("mapped_input", fmt, tile_bytes, input_depth));
    spec.scratchpads.push_back(ScratchpadSpec{.unique_id = ScratchpadSpecName{"output"}, .size_per_node = tile_bytes});

    spec.kernels.push_back(KernelSpec{
        .unique_id = READER,
        .source = op_kernel("reader_reshape_tile_mapped_pipelined.cpp"),
        .dfb_bindings =
            {
                dfb_binding("map", "map", DFBEndpointType::PRODUCER),
                dfb_binding("mapped_input", "input", DFBEndpointType::PRODUCER),
            },
        .tensor_bindings =
            {
                TensorBinding{.tensor_parameter_name = TABLE, .accessor_name = "map"},
                TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "input"},
            },
        .compile_time_args =
            {
                {"map_page_bytes", layout.page_bytes()},
                {"tile_bytes", tile_bytes},
                // Half-depth batches keep an entry free for the tile the writer still holds across rows.
                {"read_batch", std::max<uint32_t>(1, input_depth / 2)},
                {"input_cb_depth", input_depth},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"start_row", "end_row"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    });

    spec.kernels.push_back(KernelSpec{
        .unique_id = WRITER,
        .source = op_kernel("writer_reshape_tile_mapped.cpp"),
        .dfb_bindings =
            {
                dfb_binding("map", "map", DFBEndpointType::CONSUMER),
                dfb_binding("mapped_input", "input", DFBEndpointType::CONSUMER),
            },
        .scratchpad_bindings = {ScratchpadBinding{
            .scratchpad_spec_name = ScratchpadSpecName{"output"}, .accessor_name = "output"}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "output"}},
        .compile_time_args =
            {
                {"tile_bytes", tile_bytes},
                {"max_entries", layout.entries_per_page},
                {"element_bytes", static_cast<uint32_t>(input.element_size())},
                {"sliced", static_cast<uint32_t>(layout.sliced)},
            },
        .runtime_arg_schema = {.runtime_arg_names = {"start_row", "end_row"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    });

    KernelRunArgs reader_args{.kernel = READER};
    KernelRunArgs writer_args{.kernel = WRITER};
    const auto cores = corerange_to_cores(all_cores, num_cores, false);
    uint32_t start = 0;
    for (const auto& core : cores) {
        const uint32_t end = start + (group1.contains(core) ? rows1 : rows2);
        AddRuntimeArgsForNode(reader_args.runtime_arg_values, core, {{"start_row", start}, {"end_row", end}});
        AddRuntimeArgsForNode(writer_args.runtime_arg_values, core, {{"start_row", start}, {"end_row", end}});
        start = end;
    }
    return make_artifacts(
        std::move(spec), {std::move(reader_args), std::move(writer_args)}, input, output, std::move(map_owner));
}

// ~Tensor force-frees its device buffer, so the owning MeshTensor moves out of the Tensor into the artifact's
// op_owned_tensors. It lives in interleaved DRAM, one table row per page.
std::vector<MeshTensor> upload_table(
    std::vector<uint32_t> table, uint32_t rows, uint32_t row_words, const Tensor& input) {
    const TensorSpec spec(
        ttnn::Shape{rows, row_words}, TensorLayout(DataType::UINT32, PageConfig(Layout::ROW_MAJOR), MemoryConfig{}));
    Tensor device_table = Tensor::from_vector(std::move(table), spec).to_device(input.device());
    std::vector<MeshTensor> owner;
    owner.push_back(device_table.device_storage().release_mesh_tensor());
    return owner;
}

}  // namespace

ProgramArtifacts ReshapeCodegenRMProgramFactory::create_program_artifacts(
    const ReshapeCodegenParams& operation_attributes,
    const ReshapeCodegenInputs& tensor_args,
    Tensor& tensor_return_value) {
    const Tensor& input = tensor_args.input;
    const auto& plan = operation_attributes.plan;
    const auto grid = rcg::reshape_core_grid(input, operation_attributes.sub_core_grids);
    TT_ASSERT(input.layout() == Layout::ROW_MAJOR);
    TT_ASSERT(tensor_return_value.buffer()->aligned_page_size() == plan.out_aligned_page);

    const auto chosen = rcg::live_rm_choice(
        input,
        operation_attributes.logical_output_shape,
        operation_attributes.output_mem_config.buffer_type(),
        grid.num_cores(),
        plan);
    TT_FATAL(
        chosen.has_value(),
        "ReshapeCodegen: no row-major program fits the {} B of L1 free per core below the lowest L1 allocation; free "
        "L1 tensors or use the native reshape",
        ttnn::operations::data_movement::get_max_l1_space(input));
    if (const auto* stick = std::get_if<rcg::RmPlan>(&*chosen)) {
        return build_rm(*stick, input, tensor_return_value, rcg::split_units(grid, stick->split.units));
    }
    const auto& slab = std::get<rcg::RmArbitraryPlan>(*chosen);
    return build_rm_arbitrary(slab, input, tensor_return_value, rcg::split_units(grid, slab.split.units));
}

ProgramArtifacts ReshapeCodegenLcmProgramFactory::create_program_artifacts(
    const ReshapeCodegenParams& operation_attributes,
    const ReshapeCodegenInputs& tensor_args,
    Tensor& tensor_return_value) {
    const Tensor& input = tensor_args.input;
    const auto grid = rcg::reshape_core_grid(input, operation_attributes.sub_core_grids);
    // Selection sends a call here unless the segment map is the live choice, so a call nothing fits reaches the error.
    const auto chosen = rcg::live_tile_choice(
        input, operation_attributes.logical_output_shape, grid.num_cores(), operation_attributes.plan);
    const auto* lcm = chosen.has_value() ? std::get_if<rcg::LcmPlan>(&*chosen) : nullptr;
    TT_FATAL(
        lcm != nullptr,
        "ReshapeCodegen: neither the LCM tile plan nor the segment map fits the {} B of L1 free per core below the "
        "lowest L1 allocation; free L1 tensors or use the native reshape",
        ttnn::operations::data_movement::get_max_l1_space(input));
    return build_lcm(*lcm, input, tensor_return_value, rcg::split_units(grid, lcm->split.units));
}

ProgramArtifacts ReshapeCodegenTileRowsProgramFactory::create_program_artifacts(
    const ReshapeCodegenParams& operation_attributes,
    const ReshapeCodegenInputs& tensor_args,
    Tensor& tensor_return_value) {
    const Tensor& input = tensor_args.input;
    const auto& in_shape = input.logical_shape();
    const auto& out_shape = operation_attributes.logical_output_shape;
    const auto grid = rcg::reshape_core_grid(input, operation_attributes.sub_core_grids);
    const uint32_t tile_bytes =
        input.tensor_spec().tile().get_tile_size(datatype_to_dataformat_converter(input.dtype()));

    // Selection sends a call here unless the segment map is the live choice, so a call nothing fits reaches the error.
    const auto chosen = rcg::live_tile_rows_choice(input, out_shape, operation_attributes.plan.tile_rows);
    TT_FATAL(
        chosen.has_value(),
        "ReshapeCodegen: neither a tile-row plan nor the segment map fits the {} B of L1 free per core below the "
        "lowest L1 allocation; free L1 tensors or use the native reshape",
        ttnn::operations::data_movement::get_max_l1_space(input));
    auto plan = rcg::build_tile_rows_plan(
        in_shape,
        out_shape,
        *chosen,
        tt::tt_metal::experimental::get_device_properties(*input.device()).dram_alignment());
    const rcg::TileRowsLayout layout = plan.layout;
    TT_ASSERT(tensor_return_value.mesh_buffer().num_pages() == layout.num_output_pages);

    return build_tile_rows(
        layout,
        chosen->staged_batches,
        tile_bytes,
        input,
        upload_table(std::move(plan.table), layout.num_batches, layout.page_words, input),
        tensor_return_value,
        grid);
}

ProgramArtifacts ReshapeCodegenTileMappedProgramFactory::create_program_artifacts(
    const ReshapeCodegenParams& operation_attributes,
    const ReshapeCodegenInputs& tensor_args,
    Tensor& tensor_return_value) {
    const Tensor& input = tensor_args.input;
    const auto grid = rcg::reshape_core_grid(input, operation_attributes.sub_core_grids);
    const auto num_cores = static_cast<uint32_t>(grid.num_cores());
    const uint32_t tile_bytes =
        input.tensor_spec().tile().get_tile_size(datatype_to_dataformat_converter(input.dtype()));

    // Serves the segment-map route and the fallback for tile-rows and LCM plans that do not fit live L1.
    const auto chosen =
        rcg::live_tile_choice(input, operation_attributes.logical_output_shape, num_cores, operation_attributes.plan);
    const auto* mapped = chosen.has_value() ? std::get_if<rcg::TileMappedChoice>(&*chosen) : nullptr;
    TT_FATAL(
        mapped != nullptr,
        "ReshapeCodegen: no segment map fits the {} B of L1 free per core below the lowest L1 allocation; free L1 "
        "tensors or use the native reshape",
        ttnn::operations::data_movement::get_max_l1_space(input));
    const rcg::TileMappedLayout& layout = mapped->layout;
    TT_ASSERT(tensor_return_value.mesh_buffer().num_pages() == layout.num_output_pages);

    auto plan = rcg::build_tile_mapped_plan(
        input.logical_shape(),
        operation_attributes.logical_output_shape,
        static_cast<uint32_t>(input.element_size()),
        tile_bytes,
        num_cores,
        layout.sliced,
        tt::tt_metal::experimental::get_device_properties(*input.device()).dram_alignment());
    return build_tile_mapped(
        layout,
        mapped->input_depth,
        tile_bytes,
        input,
        upload_table(std::move(plan.table), layout.num_rows, layout.page_words(), input),
        tensor_return_value,
        grid);
}

}  // namespace ttnn::prim
