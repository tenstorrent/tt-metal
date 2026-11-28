// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/scratch_off.hpp"
#include "untilize_codegen_program_factory.hpp"

#include <algorithm>
#include <optional>
#include <utility>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/work_split.hpp>
#include <tt_stl/assert.hpp>
#include <tt_stl/small_vector.hpp>

#include "ttnn/operations/data_movement/common/common.hpp"
#include "untilize_codegen_cb_plan.hpp"
#include "untilize_codegen_device_operation.hpp"
#include "untilize_codegen_supported.hpp"

using namespace tt::constants;
using namespace tt::tt_metal;

namespace ttnn::prim {

namespace {

// Copies of the codegen builder's kernel templates, except compute_untilize.cpp: it takes the
// tile-row count as runtime arg 0 instead of compile-time arg 0, so its compile-time args are one
// index lower than the template's. Keep that when resyncing from the builder.
constexpr const char* kKernelDir = "ttnn/cpp/ttnn/operations/data_movement/untilize/codegen/kernels";
constexpr uint32_t kCbIn = tt::CBIndex::c_0;
constexpr uint32_t kCbOut = tt::CBIndex::c_16;
constexpr uint32_t kSeqIdentity = 0;  // mirrors common/templates/sequencers.h SEQ_IDENTITY

std::string kernel_path(const char* name) { return std::string(kKernelDir) + "/" + name; }

using untilize_codegen_detail::CbPlan;
using untilize_codegen_detail::choose_2d_ncol;
using untilize_codegen_detail::compute_block_ct_dim;
using untilize_codegen_detail::max_block_ct;
using untilize_codegen_detail::needs_dst_accum;
using untilize_codegen_detail::plan_cb_depths;
using untilize_codegen_detail::planning_tile_size;

// DRAM-interleaved tile CBs must step at the device's real DRAM page pitch, not the raw tile
// byte size (a no-op for every in-scope tile size, each already a multiple of every supported
// arch's DRAM alignment, but computed from the real device rather than a hardcoded arch
// constant).
uint32_t aligned_tile_page_size(uint32_t tile_bytes) {
    uint32_t align = tt::tt_metal::hal::get_dram_alignment();
    return ((tile_bytes + align - 1) / align) * align;
}

CBDescriptor make_tile_cb(
    uint32_t cb_id, tt::DataFormat fmt, uint32_t depth, uint32_t tile_bytes, const CoreRangeSet& cores) {
    uint32_t page = aligned_tile_page_size(tile_bytes);
    return CBDescriptor{
        .total_size = depth * page,
        .core_ranges = cores,
        .format_descriptors = {{CBFormatDescriptor{
            .buffer_index = static_cast<uint8_t>(cb_id),
            .data_format = fmt,
            .page_size = page,
        }}},
    };
}

KernelDescriptor make_reader(const CoreRangeSet& cores, Buffer* in_buf, uint32_t read_batch) {
    KernelDescriptor reader;
    reader.kernel_source = kernel_path("reader_tile_interleaved_unified.cpp");
    reader.source_type = KernelDescriptor::SourceType::FILE_PATH;
    reader.core_ranges = cores;
    TensorAccessorArgs(*in_buf).append_to(reader.compile_time_args);
    reader.named_compile_time_args = {
        {"seq_id", kSeqIdentity},
        {"cb_id", kCbIn},
        {"batch", read_batch},
        // reader_tile_interleaved_unified reads get_named_compile_time_arg_val("src_page_pitch");
        // builder_utils injects it (0 = use the accessor's page size). Absent -> JIT compile fails.
        {"src_page_pitch", 0},
    };
    reader.config = ReaderConfigDescriptor{};
    return reader;
}

// The tile-row count per core is runtime arg 0 (set per core by the caller), so the binary depends
// only on Wt and a new height reuses it.
KernelDescriptor make_compute(const CoreRangeSet& cores, uint32_t wt, uint32_t max_bct, bool fp32) {
    KernelDescriptor compute;
    compute.kernel_source = kernel_path("compute_untilize.cpp");
    compute.source_type = KernelDescriptor::SourceType::FILE_PATH;
    compute.core_ranges = cores;
    compute.compile_time_args = {wt, kCbIn, kCbOut, max_bct};
    compute.config = ComputeConfigDescriptor{.fp32_dest_acc_en = fp32};
    return compute;
}

// Scratch: KLEIN_OFF=rt_tilize_untilize restores one compute kernel per core group with the tile-row count as a
// compile-time arg (before 764cbdb14628); the key holds the full shapes.
bool scratch_ct_block_cnt() { return ttnn::scratch::off("rt_tilize_untilize"); }

KernelDescriptor make_ct_compute(const CoreRangeSet& cores, uint32_t per_core_block_cnt, uint32_t wt, uint32_t max_bct, bool fp32) {
    KernelDescriptor compute = make_compute(cores, wt, max_bct, fp32);
    compute.compile_time_args.push_back(per_core_block_cnt);
    compute.defines.emplace_back("SCRATCH_CT_BLOCK_CNT", "1");
    return compute;
}

void push_compute(
    ProgramDescriptor& desc,
    KernelDescriptor&& compute,
    const CoreRangeSet& cg1,
    uint32_t tpc1,
    const CoreRangeSet& cg2,
    uint32_t tpc2,
    uint32_t wt,
    uint32_t max_bct,
    bool fp32) {
    if (!scratch_ct_block_cnt()) {
        desc.kernels.push_back(std::move(compute));
        return;
    }
    if (!cg1.empty()) {
        desc.kernels.push_back(make_ct_compute(cg1, tpc1, wt, max_bct, fp32));
    }
    if (!cg2.empty()) {
        desc.kernels.push_back(make_ct_compute(cg2, tpc2, wt, max_bct, fp32));
    }
}

struct CommonArgs {
    MeshDevice* device;
    Buffer* in_buf;
    Buffer* out_buf;
    tt::DataFormat in_fmt;
    tt::DataFormat out_fmt;
    uint32_t in_tile_size;
    uint32_t out_tile_size;
    uint32_t tile_size_for_planning;
    uint32_t out_elem_size;
    bool fp32;
    uint32_t max_bct;
    // Live L1 headroom, sampled once in create_descriptor -- see kUsableL1Note.
    uint64_t usable_l1;
};

// Per-tile-row split (build_untilize_tile's default path / _build_untilize_tile_cliff).
// Splits total_tile_rows across up to the device's core grid; an uneven split produces a
// second ("cliff") core group whose per-core tile-row count differs only in its runtime args.
std::optional<ProgramDescriptor> build_main_split(const CommonArgs& a, uint32_t wt, uint32_t total_tile_rows) {
    auto grid = a.device->compute_with_storage_grid_size();
    auto [_num_cores, core_range, cg1, cg2, tpc1, tpc2] =
        tt::tt_metal::split_work_to_cores(grid, total_tile_rows, /*row_wise=*/true);

    uint32_t block_ct_dim = compute_block_ct_dim(wt, a.fp32);
    auto maybe_plan = plan_cb_depths(a.usable_l1, wt, a.tile_size_for_planning, block_ct_dim);
    if (!maybe_plan.has_value()) {
        return std::nullopt;
    }
    const CbPlan& plan = *maybe_plan;

    // Row stride used both as the writer's TensorAccessor page pitch and the CB byte stride
    // between physical tile-rows: the FULL padded row (Wt tiles wide), never the logical
    // width. This lets the same writer template handle non-tile-aligned logical shapes
    // correctly by preserving column padding in the physical output buffer -- exactly the
    // scheme native UntilizeDeviceOperation::compute_output_specs uses (padded_shape carried
    // through unchanged; only the tensor's logical_shape metadata crops it on read).
    uint32_t row_size_bytes = wt * TILE_WIDTH * a.out_elem_size;

    ProgramDescriptor desc;
    desc.cbs.push_back(make_tile_cb(kCbIn, a.in_fmt, plan.cb_in_depth, a.in_tile_size, core_range));
    desc.cbs.push_back(make_tile_cb(kCbOut, a.out_fmt, plan.cb_out_depth, a.out_tile_size, core_range));

    KernelDescriptor reader = make_reader(core_range, a.in_buf, plan.read_batch);

    KernelDescriptor writer;
    writer.kernel_source = kernel_path("writer_untilize_interleaved.cpp");
    writer.source_type = KernelDescriptor::SourceType::FILE_PATH;
    writer.core_ranges = core_range;
    writer.compile_time_args = {kCbOut, row_size_bytes};
    TensorAccessorArgs(*a.out_buf).append_to(writer.compile_time_args);
    writer.compile_time_args.push_back(wt);
    writer.config = WriterConfigDescriptor{};

    // One compute kernel on all cores: the cliff cores differ only in their tile-row count.
    KernelDescriptor compute = make_compute(core_range, wt, a.max_bct, a.fp32);

    uint32_t assigned = 0;
    auto emit_group = [&](const CoreRangeSet& group, uint32_t wpc) {
        if (group.empty()) {
            return;
        }
        for (const auto& core : corerange_to_cores(group, std::nullopt, true)) {
            uint32_t n = std::min(wpc, total_tile_rows - assigned);
            reader.emplace_runtime_args(core, {a.in_buf, n * wt, assigned * wt});
            writer.emplace_runtime_args(core, {a.out_buf, n, assigned * TILE_HEIGHT, row_size_bytes, 0u, 0u, 0u});
            compute.emplace_runtime_args(core, {n});
            assigned += n;
        }
    };
    emit_group(cg1, tpc1);
    emit_group(cg2, tpc2);

    // Kernel order [reader, writer, compute] mirrors spec.py's build_untilize_tile. Its cliff
    // variant emits a second compute kernel; here one kernel covers both core groups.
    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    push_compute(desc, std::move(compute), cg1, tpc1, cg2, tpc2, wt, a.max_bct, a.fp32);
    return desc;
}

// Column-parallel split (_build_untilize_column_parallel): single tile-row, Wt>1 -- splits
// tile-COLUMNS across cores instead of tile-rows.
std::optional<ProgramDescriptor> build_column_parallel(const CommonArgs& a, uint32_t wt) {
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

    uint32_t full_stick_size = wt * TILE_WIDTH * a.out_elem_size;

    ProgramDescriptor desc;
    desc.cbs.push_back(make_tile_cb(kCbIn, a.in_fmt, plan.cb_in_depth, a.in_tile_size, core_range));
    desc.cbs.push_back(make_tile_cb(kCbOut, a.out_fmt, plan.cb_out_depth, a.out_tile_size, core_range));

    KernelDescriptor reader = make_reader(core_range, a.in_buf, plan.read_batch);

    KernelDescriptor writer;
    writer.kernel_source = kernel_path("writer_untilize_col_parallel.cpp");
    writer.source_type = KernelDescriptor::SourceType::FILE_PATH;
    writer.core_ranges = core_range;
    writer.compile_time_args = {kCbOut, full_stick_size};
    TensorAccessorArgs(*a.out_buf).append_to(writer.compile_time_args);
    writer.config = WriterConfigDescriptor{};

    uint32_t assigned = 0;
    auto emit_group = [&](const CoreRangeSet& group, uint32_t wpc) {
        if (group.empty()) {
            return;
        }
        for (const auto& core : corerange_to_cores(group, std::nullopt, true)) {
            uint32_t n = std::min(wpc, wt - assigned);
            reader.emplace_runtime_args(core, {a.in_buf, n, assigned});
            writer.emplace_runtime_args(
                core,
                {a.out_buf,
                 TILE_HEIGHT,
                 assigned * TILE_WIDTH * a.out_elem_size,
                 n * TILE_WIDTH * a.out_elem_size,
                 n,
                 0u});
            assigned += n;
        }
    };
    emit_group(cg1, tpc1);
    emit_group(cg2, tpc2);

    // Kernel order [reader, writer, compute...] mirrors _build_untilize_column_parallel's
    // kernels list, built directly in that order for assemble_custom.
    // Each core untilizes one tile-row of its column block; Wt is that block's width.
    auto make_column_compute = [&](const CoreRangeSet& group, uint32_t block_wt) {
        KernelDescriptor compute = make_compute(group, block_wt, a.max_bct, a.fp32);
        for (const auto& core : corerange_to_cores(group, std::nullopt, true)) {
            compute.emplace_runtime_args(core, {1u});
        }
        return compute;
    };
    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    if (cg2.empty()) {
        desc.kernels.push_back(make_column_compute(core_range, tpc1));
    } else {
        desc.kernels.push_back(make_column_compute(cg1, tpc1));
        desc.kernels.push_back(make_column_compute(cg2, tpc2));
    }
    return desc;
}

// 2D (tile-row x column-block) split (_build_untilize_2d_column): raises core utilization
// when total_tile_rows alone would leave cores idle. Every one of total_tile_rows*ncol cores
// owns exactly one (tile-row, column-block) unit of tpc = Wt/ncol tiles.
std::optional<ProgramDescriptor> build_2d_column(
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

    uint32_t full_stick_size = wt * TILE_WIDTH * a.out_elem_size;
    uint32_t col_chunk_bytes = tpc * TILE_WIDTH * a.out_elem_size;

    ProgramDescriptor desc;
    desc.cbs.push_back(make_tile_cb(kCbIn, a.in_fmt, plan.cb_in_depth, a.in_tile_size, core_range));
    desc.cbs.push_back(make_tile_cb(kCbOut, a.out_fmt, plan.cb_out_depth, a.out_tile_size, core_range));

    KernelDescriptor reader = make_reader(core_range, a.in_buf, plan.read_batch);

    KernelDescriptor writer;
    writer.kernel_source = kernel_path("writer_untilize_col_parallel.cpp");
    writer.source_type = KernelDescriptor::SourceType::FILE_PATH;
    writer.core_ranges = core_range;
    writer.compile_time_args = {kCbOut, full_stick_size};
    TensorAccessorArgs(*a.out_buf).append_to(writer.compile_time_args);
    writer.config = WriterConfigDescriptor{};

    KernelDescriptor compute = make_compute(core_range, tpc, a.max_bct, a.fp32);

    auto cores = corerange_to_cores(core_range, std::nullopt, true);
    for (uint32_t i = 0; i < cores.size(); ++i) {
        const auto& core = cores[i];
        uint32_t tile_row = i / ncol;
        uint32_t col_block = i % ncol;
        uint32_t start_tile = tile_row * wt + col_block * tpc;
        compute.emplace_runtime_args(core, {1u});
        reader.emplace_runtime_args(core, {a.in_buf, tpc, start_tile});
        writer.emplace_runtime_args(
            core, {a.out_buf, TILE_HEIGHT, col_block * col_chunk_bytes, col_chunk_bytes, tpc, tile_row * TILE_HEIGHT});
    }

    // Kernel order [reader, writer, compute] mirrors _build_untilize_2d_column's kernels list.
    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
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
// output UntilizeCodegenDeviceOperation::compute_output_specs's non-aligned branch declares. Cliff-capable (one compute
// kernel, per-core tile-row counts), same as build_main_split.
std::optional<ProgramDescriptor> build_with_unpadding(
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

    ProgramDescriptor desc;
    // Both CBs use the input format/tile size: build_untilize_with_unpadding only ever runs on a
    // dtype that is already RM-representable (bf16, int32, uint32; bf8_b has no RM form and is
    // cast to bf16 before it could reach this builder), so in and out CBs are the same dtype here,
    // unlike build_untilize_tile's bf8_b->bf16 repack.
    desc.cbs.push_back(make_tile_cb(kCbIn, a.in_fmt, plan.cb_in_depth, a.in_tile_size, core_range));
    desc.cbs.push_back(make_tile_cb(kCbOut, a.in_fmt, plan.cb_out_depth, a.in_tile_size, core_range));

    KernelDescriptor reader = make_reader(core_range, a.in_buf, plan.read_batch);

    KernelDescriptor writer;
    writer.kernel_source = kernel_path("writer_untilize_interleaved.cpp");
    writer.source_type = KernelDescriptor::SourceType::FILE_PATH;
    writer.core_ranges = core_range;
    writer.compile_time_args = {kCbOut, unpadded_row_bytes};
    TensorAccessorArgs(*a.out_buf).append_to(writer.compile_time_args);
    writer.compile_time_args.push_back(wt);
    writer.config = WriterConfigDescriptor{};

    // One compute kernel on all cores: the cliff cores differ only in their tile-row count.
    KernelDescriptor compute = make_compute(core_range, wt, a.max_bct, a.fp32);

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
            compute.emplace_runtime_args(core, {n});
            reader.emplace_runtime_args(core, {a.in_buf, n * wt, assigned * wt});
            writer.emplace_runtime_args(
                core,
                {a.out_buf, n, start_stick, padded_row_bytes, h_unpadded_per_batch, padded_batch_h, out_page_offset});
            out_page_offset += count_valid_sticks(start_stick, n * TILE_HEIGHT, padded_batch_h, h_unpadded_per_batch);
            assigned += n;
        }
    };
    emit_group(cg1, tpc1);
    emit_group(cg2, tpc2);

    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    push_compute(desc, std::move(compute), cg1, tpc1, cg2, tpc2, wt, a.max_bct, a.fp32);
    return desc;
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

ProgramDescriptor UntilizeCodegenProgramFactory::create_descriptor(
    const UntilizeCodegenOperationAttributes& operation_attributes,
    const UntilizeCodegenTensorArgs& tensor_args,
    const Tensor& tensor_return_value) {
    const Tensor& input = tensor_args.input;
    const Tensor& output = tensor_return_value;

    CommonArgs a{};
    a.device = input.device();
    DataType in_dtype = input.dtype();
    DataType out_dtype = output.dtype();
    a.fp32 = needs_dst_accum(in_dtype);
    a.max_bct = max_block_ct(a.fp32);
    a.in_fmt = tt::tt_metal::datatype_to_dataformat_converter(in_dtype);
    a.out_fmt = tt::tt_metal::datatype_to_dataformat_converter(out_dtype);
    a.in_tile_size = tt::tile_size(a.in_fmt);
    a.out_tile_size = tt::tile_size(a.out_fmt);
    a.tile_size_for_planning = planning_tile_size(in_dtype, out_dtype);
    a.out_elem_size = output.element_size();
    a.in_buf = input.buffer();
    a.out_buf = output.buffer();
    // kUsableL1Note: live-L1 is sampled here on a cache MISS so every builder plans against one
    // snapshot (get_max_l1_space: lowest_occupied_compute_l1_address ?: l1_size_per_core, minus
    // allocator base). The SAME chooser (choose_codegen_cb_plan) also runs on every dispatch from
    // compute_program_hash, so a later occupancy change that crosses a CB tier is a new cache key
    // rather than a hit with a frozen plan. Both of those run after the output tensor has been
    // allocated; ttnn::untilize ran the chooser once more before that, with the output's pending
    // L1 footprint reserved, and only dispatched here because some codegen tier fit.
    //
    // get_max_l1_space is therefore on the untilize-codegen hot path (hash), not miss-only: it
    // takes the allocator mutex and walks the L1 free list per sub-device. create_descriptor
    // itself still runs only on a miss; cache hits patch addresses via apply_resolved_bindings
    // (except ENABLE_DESCRIPTOR_PATCHING_PARITY_CHECK, OFF by default).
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
    // hard error as the Native tier above. Under the opt-in ENABLE_DESCRIPTOR_PATCHING_PARITY_CHECK
    // build this function is re-invoked on cache hits and diffed against the cached descriptor; if
    // L1 occupancy has changed enough since the miss to flip a tier, that check can report a
    // spurious mismatch. That build is a debug aid (OFF by default) and never runs in production
    // dispatch.

    // Non-tile-aligned logical shapes (every in-scope dtype but bf8_b -- see supported_by_codegen)
    // route through the with-unpadding builder instead of build_untilize_tile's variants. h == ht * TILE_HEIGHT
    // already (padded_shape is always tile-rounded), so it doubles as the physical per-batch
    // stick count the writer's pad-skip logic needs.
    const auto& logical_shape = input.logical_shape();
    bool tile_aligned = logical_shape[-2] % TILE_HEIGHT == 0 && logical_shape[-1] % TILE_WIDTH == 0;
    if (!tile_aligned) {
        if (auto desc = build_with_unpadding(a, wt, total_tile_rows, logical_shape[-2], logical_shape[-1], h)) {
            return std::move(*desc);
        }
        throw_no_codegen_cb_plan(a.usable_l1);
    }

    if (total_tile_rows == 1 && wt > 1) {
        if (auto desc = build_column_parallel(a, wt)) {
            return std::move(*desc);
        }
        throw_no_codegen_cb_plan(a.usable_l1);
    }

    auto grid = a.device->compute_with_storage_grid_size();
    uint32_t valid_cores = static_cast<uint32_t>(grid.x) * static_cast<uint32_t>(grid.y);
    if (wt > 1) {
        uint32_t ncol = choose_2d_ncol(total_tile_rows, wt, valid_cores);
        if (ncol >= 2) {
            if (auto desc = build_2d_column(a, wt, total_tile_rows, ncol)) {
                return std::move(*desc);
            }
            throw_no_codegen_cb_plan(a.usable_l1);
        }
    }
    if (auto desc = build_main_split(a, wt, total_tile_rows)) {
        return std::move(*desc);
    }
    throw_no_codegen_cb_plan(a.usable_l1);
}

}  // namespace ttnn::prim
