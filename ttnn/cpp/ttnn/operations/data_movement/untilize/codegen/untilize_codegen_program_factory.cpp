// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "untilize_codegen_program_factory.hpp"

#include <algorithm>
#include <optional>
#include <string>
#include <utility>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/experimental/mesh_device_properties.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/utils/work_split.hpp>
#include <tt_stl/assert.hpp>

#include "ttnn/operations/core/data_movement_kernel/datamovement_kernel_config.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "untilize_codegen_cb_plan.hpp"
#include "untilize_codegen_device_operation.hpp"
#include "untilize_codegen_supported.hpp"

using namespace tt::constants;
using namespace tt::tt_metal;

namespace ttnn::prim {

namespace {

constexpr const char* kKernelDir = "ttnn/cpp/ttnn/operations/data_movement/untilize/codegen/kernels";
constexpr const char* kSharedReader =
    "ttnn/cpp/ttnn/operations/data_movement/common/kernels/codegen/reader_tile_interleaved_unified.cpp";
constexpr const char* kSeqIdentity = "0";  // SEQ_IDENTITY in common/kernels/codegen/sequencers.h

const KernelSpecName READER{"reader"};
const KernelSpecName WRITER{"writer"};
const KernelSpecName COMPUTE{"compute"};
const KernelSpecName COMPUTE_CLIFF{"compute_cliff"};
const DFBSpecName IN_DFB{"in"};
const DFBSpecName OUT_DFB{"out"};
const TensorParamName INPUT{"input"};
const TensorParamName OUTPUT{"output"};

std::string kernel_path(const char* name) { return std::string(kKernelDir) + "/" + name; }

using untilize_codegen_detail::CbPlan;
using untilize_codegen_detail::choose_2d_ncol;
using untilize_codegen_detail::compute_block_ct_dim;
using untilize_codegen_detail::max_block_ct;
using untilize_codegen_detail::needs_dst_accum;
using untilize_codegen_detail::plan_cb_depths;
using untilize_codegen_detail::planning_tile_size;

// DRAM-interleaved tile DFBs must step at the device's real DRAM page pitch, not the raw tile
// byte size (a no-op for every in-scope tile size, each already a multiple of every supported
// arch's DRAM alignment, but computed from the real device rather than a hardcoded arch
// constant).
uint32_t aligned_tile_page_size(uint32_t tile_bytes, uint32_t align) {
    return ((tile_bytes + align - 1) / align) * align;
}

DataflowBufferSpec make_tile_dfb(
    const DFBSpecName& name, tt::DataFormat fmt, uint32_t depth, uint32_t tile_bytes, uint32_t dram_alignment) {
    return DataflowBufferSpec{
        .unique_id = name,
        .entry_size = aligned_tile_page_size(tile_bytes, dram_alignment),
        .num_entries = depth,
        .data_format_metadata = fmt,
    };
}

KernelSpec make_reader(uint32_t read_batch) {
    return KernelSpec{
        .unique_id = READER,
        .source = kSharedReader,
        .compiler_options = {.defines = {{"SEQ_ID", kSeqIdentity}}},
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = IN_DFB, .accessor_name = "out", .endpoint_type = DFBEndpointType::PRODUCER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = INPUT, .accessor_name = "src"}},
        .compile_time_args = {{"batch", read_batch}},
        .runtime_arg_schema = {.runtime_arg_names = {"num_pages", "start_id"}},
        .hw_config = ttnn::create_reader_datamovement_config(),
    };
}

KernelSpec make_compute(
    const KernelSpecName& name,
    uint32_t per_core_block_cnt,
    uint32_t wt,
    uint32_t max_bct,
    bool fp32,
    bool unpack_to_dest) {
    ComputeHardwareConfig compute_cfg{.enable_32_bit_dest = fp32};
    if (unpack_to_dest) {
        compute_cfg.unpack_modes.insert({IN_DFB, UnpackMode::UnpackToDest});
    }
    return KernelSpec{
        .unique_id = name,
        .source = kernel_path("compute_untilize.cpp"),
        .compiler_options = {.opt_level = KernelBuildOptLevel::O3},
        .dfb_bindings =
            {DFBBinding{.dfb_spec_name = IN_DFB, .accessor_name = "in", .endpoint_type = DFBEndpointType::CONSUMER},
             DFBBinding{.dfb_spec_name = OUT_DFB, .accessor_name = "out", .endpoint_type = DFBEndpointType::PRODUCER}},
        .compile_time_args =
            {{"per_core_block_cnt", per_core_block_cnt}, {"per_core_block_tile_cnt", wt}, {"max_bct", max_bct}},
        .hw_config = compute_cfg,
    };
}

KernelSpec make_writer(const char* source) {
    return KernelSpec{
        .unique_id = WRITER,
        .source = kernel_path(source),
        .dfb_bindings = {DFBBinding{
            .dfb_spec_name = OUT_DFB, .accessor_name = "out", .endpoint_type = DFBEndpointType::CONSUMER}},
        .tensor_bindings = {TensorBinding{.tensor_parameter_name = OUTPUT, .accessor_name = "dst"}},
        .hw_config = ttnn::create_writer_datamovement_config(),
    };
}

struct CommonArgs {
    MeshDevice* device;
    const Tensor* input;
    const Tensor* output;
    tt::DataFormat in_fmt;
    tt::DataFormat out_fmt;
    uint32_t in_tile_size;
    uint32_t out_tile_size;
    uint32_t tile_size_for_planning;
    uint32_t out_elem_size;
    bool fp32;
    // Quasar cannot unpack 32-bit data into SrcA. WH/BH keep SrcA: exact for these dtypes and faster on small calls.
    bool unpack_to_dest;
    uint32_t max_bct;
    uint32_t dram_alignment;
    // Live L1 headroom, sampled once in create_program_artifacts -- see kUsableL1Note.
    uint64_t usable_l1;
};

// The in/out DFBs every builder allocates, with both tensors as parameters.
ProgramSpec make_spec(
    const CommonArgs& a, const CbPlan& plan, tt::DataFormat out_fmt, uint32_t out_tile_size, const char* name) {
    ProgramSpec spec;
    spec.name = name;
    spec.dataflow_buffers.push_back(
        make_tile_dfb(IN_DFB, a.in_fmt, plan.cb_in_depth, a.in_tile_size, a.dram_alignment));
    spec.dataflow_buffers.push_back(
        make_tile_dfb(OUT_DFB, out_fmt, plan.cb_out_depth, out_tile_size, a.dram_alignment));
    spec.tensor_parameters.push_back(TensorParameter{.unique_id = INPUT, .spec = a.input->mesh_tensor().tensor_spec()});
    spec.tensor_parameters.push_back(
        TensorParameter{.unique_id = OUTPUT, .spec = a.output->mesh_tensor().tensor_spec()});
    return spec;
}

// A cliff group (uneven split) runs its own compute kernel, so it is its own work unit.
void add_compute_groups(
    ProgramSpec& spec,
    const CommonArgs& a,
    const CoreRangeSet& cg1,
    uint32_t block_cnt_1,
    uint32_t wt_1,
    const CoreRangeSet& cg2,
    uint32_t block_cnt_2,
    uint32_t wt_2) {
    spec.kernels.push_back(make_compute(COMPUTE, block_cnt_1, wt_1, a.max_bct, a.fp32, a.unpack_to_dest));
    spec.work_units.push_back(WorkUnitSpec{.name = "main", .kernels = {READER, WRITER, COMPUTE}, .target_nodes = cg1});
    if (!cg2.empty()) {
        spec.kernels.push_back(make_compute(COMPUTE_CLIFF, block_cnt_2, wt_2, a.max_bct, a.fp32, a.unpack_to_dest));
        spec.work_units.push_back(
            WorkUnitSpec{.name = "cliff", .kernels = {READER, WRITER, COMPUTE_CLIFF}, .target_nodes = cg2});
    }
}

ttnn::device_operation::ProgramArtifacts make_artifacts(
    const CommonArgs& a, ProgramSpec spec, KernelRunArgs reader_run, KernelRunArgs writer_run) {
    ProgramRunArgs run_args;
    run_args.kernel_run_args.push_back(std::move(reader_run));
    run_args.kernel_run_args.push_back(std::move(writer_run));
    run_args.tensor_args = {{INPUT, a.input->mesh_tensor()}, {OUTPUT, a.output->mesh_tensor()}};
    return ttnn::device_operation::ProgramArtifacts{.spec = std::move(spec), .run_params = std::move(run_args)};
}

// Per-tile-row split (build_untilize_tile's default path / _build_untilize_tile_cliff).
// Splits total_tile_rows across up to the device's core grid; an uneven split produces a
// second ("cliff") compute-kernel core group with its own per-core tile-row count.
std::optional<ttnn::device_operation::ProgramArtifacts> build_main_split(
    const CommonArgs& a, uint32_t wt, uint32_t total_tile_rows) {
    auto grid = a.device->compute_with_storage_grid_size();
    auto [_num_cores, core_range, cg1, cg2, tpc1, tpc2] =
        tt::tt_metal::split_work_to_cores(grid, total_tile_rows, /*row_wise=*/true);

    uint32_t block_ct_dim = compute_block_ct_dim(wt, a.fp32);
    auto maybe_plan = plan_cb_depths(a.usable_l1, wt, a.tile_size_for_planning, block_ct_dim);
    if (!maybe_plan.has_value()) {
        return std::nullopt;
    }
    const CbPlan& plan = *maybe_plan;

    // Row stride used both as the writer's TensorAccessor page pitch and the DFB byte stride
    // between physical tile-rows: the FULL padded row (Wt tiles wide), never the logical
    // width. This lets the same writer template handle non-tile-aligned logical shapes
    // correctly by preserving column padding in the physical output buffer -- exactly the
    // scheme native UntilizeDeviceOperation::compute_output_specs uses (padded_shape carried
    // through unchanged; only the tensor's logical_shape metadata crops it on read).
    uint32_t row_size_bytes = wt * TILE_WIDTH * a.out_elem_size;

    ProgramSpec spec = make_spec(a, plan, a.out_fmt, a.out_tile_size, "untilize_codegen_main_split");
    spec.kernels.push_back(make_reader(plan.read_batch));

    KernelSpec writer = make_writer("writer_untilize_interleaved.cpp");
    writer.compile_time_args = {{"unpadded_row_size_bytes", row_size_bytes}, {"num_tiles_per_row", wt}};
    writer.runtime_arg_schema = {
        .runtime_arg_names = {"num_tile_rows", "start_stick_id", "out_page_start"},
        .common_runtime_arg_names = {"padded_row_size_bytes", "H_unpadded", "padded_batch_h"}};
    spec.kernels.push_back(std::move(writer));
    add_compute_groups(spec, a, cg1, tpc1, wt, cg2, tpc2, wt);

    KernelRunArgs reader_run{.kernel = READER};
    KernelRunArgs writer_run{.kernel = WRITER};
    writer_run.common_runtime_arg_values = {
        {"padded_row_size_bytes", row_size_bytes}, {"H_unpadded", 0u}, {"padded_batch_h", 0u}};
    uint32_t assigned = 0;
    auto emit_group = [&](const CoreRangeSet& group, uint32_t wpc) {
        if (group.empty()) {
            return;
        }
        for (const auto& core : corerange_to_cores(group, std::nullopt, true)) {
            uint32_t n = std::min(wpc, total_tile_rows - assigned);
            AddRuntimeArgsForNode(
                reader_run.runtime_arg_values, core, {{"num_pages", n * wt}, {"start_id", assigned * wt}});
            AddRuntimeArgsForNode(
                writer_run.runtime_arg_values,
                core,
                {{"num_tile_rows", n}, {"start_stick_id", assigned * TILE_HEIGHT}, {"out_page_start", 0u}});
            assigned += n;
        }
    };
    emit_group(cg1, tpc1);
    emit_group(cg2, tpc2);

    return make_artifacts(a, std::move(spec), std::move(reader_run), std::move(writer_run));
}

// Column-parallel split (_build_untilize_column_parallel): single tile-row, Wt>1 -- splits
// tile-COLUMNS across cores instead of tile-rows.
std::optional<ttnn::device_operation::ProgramArtifacts> build_column_parallel(const CommonArgs& a, uint32_t wt) {
    auto grid = a.device->compute_with_storage_grid_size();
    auto [_num_cores, core_range, cg1, cg2, tpc1, tpc2] =
        tt::tt_metal::split_work_to_cores(grid, wt, /*row_wise=*/true);

    uint32_t max_tpc = std::max(tpc1, cg2.empty() ? 0u : tpc2);
    uint32_t block_ct_dim = compute_block_ct_dim(max_tpc, a.fp32);
    auto maybe_plan = plan_cb_depths(a.usable_l1, max_tpc, a.tile_size_for_planning, block_ct_dim);
    if (!maybe_plan.has_value()) {
        return std::nullopt;
    }
    const CbPlan& plan = *maybe_plan;

    ProgramSpec spec = make_spec(a, plan, a.out_fmt, a.out_tile_size, "untilize_codegen_column_parallel");
    spec.kernels.push_back(make_reader(plan.read_batch));

    KernelSpec writer = make_writer("writer_untilize_col_parallel.cpp");
    writer.runtime_arg_schema = {
        .runtime_arg_names = {"offset_bytes", "chunk_size", "tiles_per_core", "start_stick"},
        .common_runtime_arg_names = {"num_sticks"}};
    spec.kernels.push_back(std::move(writer));
    add_compute_groups(spec, a, cg1, 1, tpc1, cg2, 1, tpc2);

    KernelRunArgs reader_run{.kernel = READER};
    KernelRunArgs writer_run{.kernel = WRITER};
    writer_run.common_runtime_arg_values = {{"num_sticks", TILE_HEIGHT}};
    uint32_t assigned = 0;
    auto emit_group = [&](const CoreRangeSet& group, uint32_t wpc) {
        if (group.empty()) {
            return;
        }
        for (const auto& core : corerange_to_cores(group, std::nullopt, true)) {
            uint32_t n = std::min(wpc, wt - assigned);
            AddRuntimeArgsForNode(reader_run.runtime_arg_values, core, {{"num_pages", n}, {"start_id", assigned}});
            AddRuntimeArgsForNode(
                writer_run.runtime_arg_values,
                core,
                {{"offset_bytes", assigned * TILE_WIDTH * a.out_elem_size},
                 {"chunk_size", n * TILE_WIDTH * a.out_elem_size},
                 {"tiles_per_core", n},
                 {"start_stick", 0u}});
            assigned += n;
        }
    };
    emit_group(cg1, tpc1);
    emit_group(cg2, tpc2);

    return make_artifacts(a, std::move(spec), std::move(reader_run), std::move(writer_run));
}

// 2D (tile-row x column-block) split (_build_untilize_2d_column): raises core utilization
// when total_tile_rows alone would leave cores idle. Every one of total_tile_rows*ncol cores
// owns exactly one (tile-row, column-block) unit of tpc = Wt/ncol tiles.
std::optional<ttnn::device_operation::ProgramArtifacts> build_2d_column(
    const CommonArgs& a, uint32_t wt, uint32_t total_tile_rows, uint32_t ncol) {
    uint32_t tpc = wt / ncol;
    uint32_t num_units = total_tile_rows * ncol;

    auto grid = a.device->compute_with_storage_grid_size();
    auto [_num_cores, core_range, _cg1, _cg2, _tpc1, _tpc2] =
        tt::tt_metal::split_work_to_cores(grid, num_units, /*row_wise=*/true);

    uint32_t block_ct_dim = compute_block_ct_dim(tpc, a.fp32);
    auto maybe_plan = plan_cb_depths(a.usable_l1, tpc, a.tile_size_for_planning, block_ct_dim);
    if (!maybe_plan.has_value()) {
        return std::nullopt;
    }
    const CbPlan& plan = *maybe_plan;

    uint32_t col_chunk_bytes = tpc * TILE_WIDTH * a.out_elem_size;

    ProgramSpec spec = make_spec(a, plan, a.out_fmt, a.out_tile_size, "untilize_codegen_2d_column");
    spec.kernels.push_back(make_reader(plan.read_batch));

    KernelSpec writer = make_writer("writer_untilize_col_parallel.cpp");
    writer.runtime_arg_schema = {
        .runtime_arg_names = {"offset_bytes", "start_stick"},
        .common_runtime_arg_names = {"num_sticks", "chunk_size", "tiles_per_core"}};
    spec.kernels.push_back(std::move(writer));
    add_compute_groups(spec, a, core_range, 1, tpc, CoreRangeSet{}, 0, 0);

    KernelRunArgs reader_run{.kernel = READER};
    KernelRunArgs writer_run{.kernel = WRITER};
    writer_run.common_runtime_arg_values = {
        {"num_sticks", TILE_HEIGHT}, {"chunk_size", col_chunk_bytes}, {"tiles_per_core", tpc}};
    auto cores = corerange_to_cores(core_range, std::nullopt, true);
    for (uint32_t i = 0; i < cores.size(); ++i) {
        const auto& core = cores[i];
        uint32_t tile_row = i / ncol;
        uint32_t col_block = i % ncol;
        uint32_t start_tile = tile_row * wt + col_block * tpc;
        AddRuntimeArgsForNode(reader_run.runtime_arg_values, core, {{"num_pages", tpc}, {"start_id", start_tile}});
        AddRuntimeArgsForNode(
            writer_run.runtime_arg_values,
            core,
            {{"offset_bytes", col_block * col_chunk_bytes}, {"start_stick", tile_row * TILE_HEIGHT}});
    }

    return make_artifacts(a, std::move(spec), std::move(reader_run), std::move(writer_run));
}

// Mirrors spec.py's _count_valid_sticks: counts sticks in [start, start+count) whose position
// within a `batch_h`-sized physical batch falls below `valid_per_batch`. The with-unpadding
// writer's running out_page_offset needs this to skip padding rows and land on the same compact
// stick numbering the reference (build_untilize_with_unpadding) produces.
uint32_t count_valid_sticks(uint32_t start, uint32_t count, uint32_t batch_h, uint32_t valid_per_batch) {
    if (valid_per_batch == 0 || batch_h == 0) {
        return count;
    }
    uint32_t full_batches = count / batch_h;
    uint32_t remainder = count % batch_h;
    uint32_t pos = start % batch_h;
    uint32_t n = full_batches * valid_per_batch;
    for (uint32_t i = 0; i < remainder; ++i) {
        if ((pos + i) % batch_h < valid_per_batch) {
            ++n;
        }
    }
    return n;
}

// Interleaved TILE -> RM + unpadding (build_untilize_with_unpadding): the reference's path for any
// non-tile-aligned logical shape of an RM-representable dtype. Same reader/compute as the aligned per-tile-row split;
// the writer additionally skips physical pad sticks and writes only the unpadded row width, producing the compact
// output UntilizeCodegenDeviceOperation::compute_output_specs's non-aligned branch declares. Cliff-capable (two compute
// kernels), same as build_main_split.
std::optional<ttnn::device_operation::ProgramArtifacts> build_with_unpadding(
    const CommonArgs& a,
    uint32_t wt,
    uint32_t total_tile_rows,
    uint32_t h_unpadded_per_batch,
    uint32_t w_unpadded,
    uint32_t padded_batch_h) {
    auto grid = a.device->compute_with_storage_grid_size();
    auto [_num_cores, core_range, cg1, cg2, tpc1, tpc2] =
        tt::tt_metal::split_work_to_cores(grid, total_tile_rows, /*row_wise=*/true);

    uint32_t block_ct_dim = compute_block_ct_dim(wt, a.fp32);
    auto maybe_plan = plan_cb_depths(a.usable_l1, wt, a.tile_size_for_planning, block_ct_dim);
    if (!maybe_plan.has_value()) {
        return std::nullopt;
    }
    const CbPlan& plan = *maybe_plan;

    uint32_t unpadded_row_bytes = w_unpadded * a.out_elem_size;
    uint32_t padded_row_bytes = wt * TILE_WIDTH * a.out_elem_size;

    // Both DFBs use the input format/tile size: build_untilize_with_unpadding only ever runs on a
    // dtype that is already RM-representable (bf16, int32, uint32; bf8_b has no RM form and is
    // cast to bf16 before it could reach this builder), so in and out DFBs are the same dtype here,
    // unlike build_untilize_tile's bf8_b->bf16 repack.
    ProgramSpec spec = make_spec(a, plan, a.in_fmt, a.in_tile_size, "untilize_codegen_with_unpadding");
    spec.kernels.push_back(make_reader(plan.read_batch));

    KernelSpec writer = make_writer("writer_untilize_interleaved.cpp");
    writer.compile_time_args = {{"unpadded_row_size_bytes", unpadded_row_bytes}, {"num_tiles_per_row", wt}};
    writer.runtime_arg_schema = {
        .runtime_arg_names = {"num_tile_rows", "start_stick_id", "out_page_start"},
        .common_runtime_arg_names = {"padded_row_size_bytes", "H_unpadded", "padded_batch_h"}};
    spec.kernels.push_back(std::move(writer));
    add_compute_groups(spec, a, cg1, tpc1, wt, cg2, tpc2, wt);

    KernelRunArgs reader_run{.kernel = READER};
    KernelRunArgs writer_run{.kernel = WRITER};
    writer_run.common_runtime_arg_values = {
        {"padded_row_size_bytes", padded_row_bytes},
        {"H_unpadded", h_unpadded_per_batch},
        {"padded_batch_h", padded_batch_h}};
    // out_page_offset is a running accumulator carried across cores in ascending order (mirrors
    // spec.py's stateful `_state["off"]` closure, invoked once per core by emit_per_core_rt).
    uint32_t assigned = 0;
    uint32_t out_page_offset = 0;
    auto emit_group = [&](const CoreRangeSet& group, uint32_t wpc) {
        if (group.empty()) {
            return;
        }
        for (const auto& core : corerange_to_cores(group, std::nullopt, true)) {
            uint32_t n = std::min(wpc, total_tile_rows - assigned);
            uint32_t start_stick = assigned * TILE_HEIGHT;
            AddRuntimeArgsForNode(
                reader_run.runtime_arg_values, core, {{"num_pages", n * wt}, {"start_id", assigned * wt}});
            AddRuntimeArgsForNode(
                writer_run.runtime_arg_values,
                core,
                {{"num_tile_rows", n}, {"start_stick_id", start_stick}, {"out_page_start", out_page_offset}});
            out_page_offset += count_valid_sticks(start_stick, n * TILE_HEIGHT, padded_batch_h, h_unpadded_per_batch);
            assigned += n;
        }
    };
    emit_group(cg1, tpc1);
    emit_group(cg2, tpc2);

    return make_artifacts(a, std::move(spec), std::move(reader_run), std::move(writer_run));
}

// No codegen CB plan fits the L1 that is free right now. ttnn::untilize runs the same chooser
// (codegen_cb_plan_fits_live_l1) before dispatching and routes such a case to the native prim as a
// whole, so this factory never builds anything but a codegen program; reaching here means L1
// occupancy moved between routing and program build, or the codegen prim was forced
// (untilize_force_codegen, which by design never falls back to native).
[[noreturn]] void throw_no_codegen_cb_plan(uint64_t usable_l1) {
    TT_THROW(
        "untilize codegen: no codegen CB plan fits the {} B of L1 free on this device right now; ttnn::untilize "
        "routes such a case to the native untilize prim before dispatch",
        usable_l1);
}

}  // namespace

ttnn::device_operation::ProgramArtifacts UntilizeCodegenProgramFactory::create_program_artifacts(
    const UntilizeCodegenOperationAttributes& operation_attributes,
    const UntilizeCodegenTensorArgs& tensor_args,
    const Tensor& tensor_return_value) {
    const Tensor& input = tensor_args.input;
    const Tensor& output = tensor_return_value;

    CommonArgs a{};
    a.device = input.device();
    a.dram_alignment = tt::tt_metal::experimental::get_device_properties(*a.device).dram_alignment();
    DataType in_dtype = input.dtype();
    DataType out_dtype = output.dtype();
    a.fp32 = needs_dst_accum(in_dtype);
    a.unpack_to_dest = a.fp32 && a.device->arch() == tt::ARCH::QUASAR;
    a.max_bct = max_block_ct(a.fp32);
    a.in_fmt = tt::tt_metal::cb_dataformat_for(in_dtype);
    a.out_fmt = tt::tt_metal::cb_dataformat_for(out_dtype);
    a.in_tile_size = tt::tile_size(a.in_fmt);
    a.out_tile_size = tt::tile_size(a.out_fmt);
    a.tile_size_for_planning = planning_tile_size(in_dtype, out_dtype);
    a.out_elem_size = output.element_size();
    a.input = &input;
    a.output = &output;
    // kUsableL1Note: live-L1 is sampled here on a cache MISS so every builder plans against one
    // snapshot (get_max_l1_space: lowest_occupied_compute_l1_address ?: l1_size_per_core, minus
    // allocator base). The SAME chooser (choose_codegen_cb_plan) also runs on every dispatch from
    // compute_program_hash, so a later occupancy change that crosses a CB tier is a new cache key
    // rather than a hit with a frozen plan. Both of those run after the output tensor has been
    // allocated; ttnn::untilize ran the chooser once more before that, with the output's pending
    // L1 footprint reserved, and only dispatched here because some codegen tier fit.
    //
    // get_max_l1_space is therefore on the untilize-codegen hot path (hash), not miss-only: it
    // takes the allocator mutex and walks the L1 free list per sub-device. create_program_artifacts
    // itself still runs only on a miss; cache hits take the new addresses from the tensor bindings.
    a.usable_l1 = ttnn::operations::data_movement::get_max_l1_space(input);

    auto chosen = untilize_codegen_detail::choose_codegen_cb_plan(operation_attributes, tensor_args);
    if (chosen.tier == untilize_codegen_detail::CodegenCbPlan::Native) {
        throw_no_codegen_cb_plan(a.usable_l1);
    }

    // Wt/Ht/NC are derived from the PADDED (physical, tile-aligned) shape, which the reader/
    // compute stages need regardless of dispatch branch below (even the with-unpadding path
    // reads/untilizes the full physical tile grid; only the writer differs).
    const auto& padded_shape = input.padded_shape();
    uint32_t rank = padded_shape.rank();
    uint32_t w = padded_shape[-1];
    uint32_t h = padded_shape[-2];
    uint32_t nc = 1;
    for (uint32_t i = 0; i + 2 < rank; ++i) {
        nc *= padded_shape[i];
    }
    uint32_t wt = w / TILE_WIDTH;
    uint32_t ht = h / TILE_HEIGHT;
    uint32_t total_tile_rows = nc * ht;

    // Each branch below picks the codegen builder this shape belongs to. A builder declines
    // (nullopt) when its CB plan does not fit the L1 that is free right now; choose_codegen_cb_plan
    // above mirrors each builder's plan against the same snapshot, so a decline here is the same
    // hard error as the Native tier above.

    // Non-tile-aligned logical shapes (every in-scope dtype but bf8_b -- see supported_by_codegen)
    // route through the with-unpadding builder instead of build_untilize_tile's variants. h == ht * TILE_HEIGHT
    // already (padded_shape is always tile-rounded), so it doubles as the physical per-batch
    // stick count the writer's pad-skip logic needs.
    const auto& logical_shape = input.logical_shape();
    bool tile_aligned = logical_shape[-2] % TILE_HEIGHT == 0 && logical_shape[-1] % TILE_WIDTH == 0;
    if (!tile_aligned) {
        if (auto artifacts = build_with_unpadding(a, wt, total_tile_rows, logical_shape[-2], logical_shape[-1], h)) {
            return std::move(*artifacts);
        }
        throw_no_codegen_cb_plan(a.usable_l1);
    }

    if (total_tile_rows == 1 && wt > 1) {
        if (auto artifacts = build_column_parallel(a, wt)) {
            return std::move(*artifacts);
        }
        throw_no_codegen_cb_plan(a.usable_l1);
    }

    auto grid = a.device->compute_with_storage_grid_size();
    uint32_t valid_cores = static_cast<uint32_t>(grid.x) * static_cast<uint32_t>(grid.y);
    if (wt > 1) {
        uint32_t ncol = choose_2d_ncol(total_tile_rows, wt, valid_cores);
        if (ncol >= 2) {
            if (auto artifacts = build_2d_column(a, wt, total_tile_rows, ncol)) {
                return std::move(*artifacts);
            }
            throw_no_codegen_cb_plan(a.usable_l1);
        }
    }
    if (auto artifacts = build_main_split(a, wt, total_tile_rows)) {
        return std::move(*artifacts);
    }
    throw_no_codegen_cb_plan(a.usable_l1);
}

}  // namespace ttnn::prim
