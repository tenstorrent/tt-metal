// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_binary_program_factory.hpp"

#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>

#include "kernels/aten_binary_args.hpp"

namespace ttnn::operations::aten_binary {

using namespace tt::tt_metal;
using namespace ::aten_binary;

namespace {

constexpr const char* kAtenBinaryKernelDir = "ttnn/cpp/ttnn/operations/aten_binary/device/kernels/";

std::string aten_binary_kernel_path(const char* name) { return std::string(kAtenBinaryKernelDir) + name; }

planner::Dims factory_shape_dims(const ttnn::Shape& shape) {
    planner::Dims dims(shape.rank());
    for (size_t i = 0; i < dims.size(); ++i) {
        dims[i] = shape[static_cast<int32_t>(i)];
    }
    return dims;
}

Buffer* b_buffer(const AtenBinaryInputs& t) { return t.b.has_value() ? t.b->buffer() : nullptr; }

// Writes a slot only when its value changed: a hit that repeats the last one writes nothing.
void write_if_changed(RuntimeArgsData& args, uint32_t slot, uint32_t value) {
    if (args[slot] != value) {
        args[slot] = value;
    }
}

}  // namespace

planner::PlanInputs plan_inputs(const AtenBinaryParams& attrs, const AtenBinaryInputs& t) {
    planner::PlanInputs in;
    in.a_shape = factory_shape_dims(t.a.logical_shape());
    if (t.b.has_value()) {
        in.b_shape = factory_shape_dims(t.b->logical_shape());
        in.b_num_pages = static_cast<uint32_t>(t.b->buffer()->num_pages());
    }
    in.a_num_pages = static_cast<uint32_t>(t.a.buffer()->num_pages());
    in.page_size = static_cast<uint32_t>(t.a.buffer()->page_size());
    in.dtype = t.a.dtype();
    in.op = attrs.op;
    in.has_alpha = attrs.has_alpha;
    in.grid = t.a.device()->compute_with_storage_grid_size();
    return in;
}

ProgramDescriptor AtenBinaryProgramFactory::create_descriptor(
    const AtenBinaryParams& attrs, const AtenBinaryInputs& t, Tensor& output) {
    const planner::Plan& plan = planner::solve_plan(plan_inputs(attrs, t));

    TT_FATAL(
        cb::OUT_TILES < hal::get_num_dataflow_buffers(),
        "aten_binary: circular-buffer id {} exceeds the {} circular buffers of this architecture",
        cb::OUT_TILES,
        hal::get_num_dataflow_buffers());
    TT_FATAL(
        output.buffer()->num_pages() == plan.tensor_flat_tiles, "aten_binary: output pages disagree with a's tiles");
    TT_FATAL(
        static_cast<uint32_t>(output.buffer()->page_size()) == plan.page_size &&
            (!t.b.has_value() || static_cast<uint32_t>(t.b->buffer()->page_size()) == plan.page_size),
        "aten_binary: a, b and the output must share one page size");

    const CoreRangeSet& all_cores = plan.all_cores;
    const tt::DataFormat data_format = datatype_to_dataformat_converter(t.a.dtype());
    const TileDescriptor tile(t.a.tensor_spec().tile());

    ProgramDescriptor desc;
    auto make_cb = [&](uint32_t index) {
        return CBDescriptor{
            .total_size = plan.cb_pages * plan.page_size,
            .core_ranges = all_cores,
            .format_descriptors = {CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(index),
                .data_format = data_format,
                .page_size = plan.page_size,
                .tile = tile,
            }},
        };
    };
    desc.cbs.push_back(make_cb(cb::A_TILES));
    desc.cbs.push_back(make_cb(cb::OUT_TILES));
    if (plan.b_is_tensor) {
        desc.cbs.push_back(make_cb(cb::B_TILES));
    }

    // Writer -> reader done flag (kernel-assert builds only): a free id on every core of the program.
    TT_FATAL(!plan.cores.empty(), "aten_binary: the work split placed no cores");
    const auto sem_id = desc.find_available_semaphore_id(plan.cores.front(), tt::CoreType::WORKER);
    TT_FATAL(sem_id.has_value(), "aten_binary: no free semaphore id");
    desc.semaphores.push_back(SemaphoreDescriptor{
        .id = *sem_id, .core_type = tt::CoreType::WORKER, .core_ranges = all_cores, .initial_value = 0});
    const KernelDescriptor::Defines shared_noc_defines = {
        {"DEDICATED_NOC_SHARED", "1"}, {"ATEN_BINARY_DONE_SEM", std::to_string(*sem_id)}};

    const uint32_t expand_mode = plan.regime.expand_mode;

    // ---- Reader ----
    KernelDescriptor reader;
    reader.kernel_source = aten_binary_kernel_path("aten_binary_reader.cpp");
    reader.core_ranges = all_cores;
    reader.compile_time_args.assign(reader_ct::COUNT, 0u);
    reader.compile_time_args[reader_ct::CB_A] = cb::A_TILES;
    reader.compile_time_args[reader_ct::CB_B] = cb::B_TILES;
    reader.compile_time_args[reader_ct::BLOCK_TILES] = plan.block_tiles;
    reader.compile_time_args[reader_ct::MAX_LEAD_GROUPS] = MAX_B_LEAD_GROUPS;
    reader.compile_time_args[reader_ct::B_SOURCE] = plan.b_source;
    reader.compile_time_args[reader_ct::B_BCAST] = expand_mode;
    reader.compile_time_args[reader_ct::ELEM_BYTES] = plan.elem_bytes;
    reader.compile_time_args[reader_ct::SUBBLOCK_TILES] = plan.subblock_tiles;
    reader.compile_time_args[reader_ct::TRIM_ROWS] = plan.trim_rows;
    reader.compile_time_args[reader_ct::RING_PAGES] = plan.cb_pages;
    reader.compile_time_args[reader_ct::COL_WALK] = static_cast<uint32_t>(plan.col_walk);
    reader.compile_time_args[reader_ct::NOC_SPLIT] = static_cast<uint32_t>(plan.noc_split);
    TensorAccessorArgs(*t.a.buffer()).append_to(reader.compile_time_args);
    // A Python-number b: a's accessor args hold the layout (the reader never builds a b address).
    TensorAccessorArgs(plan.b_is_tensor ? *t.b->buffer() : *t.a.buffer()).append_to(reader.compile_time_args);
    {
        // Pushed in reader_common slot order (A_ADDR, B_ADDR, TILE_COLS, TILE_ROWS, B_COL_STEP, B_ROW_STEP,
        // B_TILE_COLS); the size check below ties it to the header.
        KernelDescriptor::RTArgList common;
        common.push_back(t.a.buffer());
        common.push_back(b_buffer(t));
        common.push_back(plan.tile_cols);
        common.push_back(plan.tile_rows);
        common.push_back(plan.b_col_step);
        common.push_back(plan.b_row_step);
        common.push_back(plan.b_tile_cols);
        reader.emplace_common_runtime_args(common);
        TT_FATAL(
            reader.common_runtime_args.size() == reader_common::COUNT,
            "aten_binary: reader common args out of sync with aten_binary_args.hpp");
    }
    reader.defines = shared_noc_defines;
    reader.config = ReaderConfigDescriptor{};

    // ---- Writer ----
    KernelDescriptor writer;
    writer.kernel_source = aten_binary_kernel_path("aten_binary_writer.cpp");
    writer.core_ranges = all_cores;
    writer.compile_time_args.assign(writer_ct::COUNT, 0u);
    writer.compile_time_args[writer_ct::CB_OUT] = cb::OUT_TILES;
    writer.compile_time_args[writer_ct::BLOCK_TILES] = plan.block_tiles;
    writer.compile_time_args[writer_ct::SUBBLOCK_TILES] = plan.subblock_tiles;
    writer.compile_time_args[writer_ct::COL_WALK] = static_cast<uint32_t>(plan.col_walk);
    writer.compile_time_args[writer_ct::NOC_SPLIT] = static_cast<uint32_t>(plan.noc_split);
    TensorAccessorArgs(*output.buffer()).append_to(writer.compile_time_args);
    {
        // writer_common slot order: OUT_ADDR, TILE_COLS, TILE_ROWS.
        KernelDescriptor::RTArgList common;
        common.push_back(output.buffer());
        common.push_back(plan.tile_cols);
        common.push_back(plan.tile_rows);
        writer.emplace_common_runtime_args(common);
        TT_FATAL(
            writer.common_runtime_args.size() == writer_common::COUNT,
            "aten_binary: writer common args out of sync with aten_binary_args.hpp");
    }
    writer.defines = shared_noc_defines;
    writer.config = WriterConfigDescriptor{};

    // ---- Compute ----
    KernelDescriptor compute;
    compute.kernel_source = aten_binary_kernel_path("aten_binary_compute.cpp");
    compute.core_ranges = all_cores;
    compute.compile_time_args.assign(compute_ct::COUNT, 0u);
    compute.compile_time_args[compute_ct::CB_A] = cb::A_TILES;
    compute.compile_time_args[compute_ct::CB_B] = cb::B_TILES;
    compute.compile_time_args[compute_ct::CB_OUT] = cb::OUT_TILES;
    compute.compile_time_args[compute_ct::BLOCK_TILES] = plan.subblock_tiles;
    compute.compile_time_args[compute_ct::OP_CODE] = static_cast<uint32_t>(attrs.op);
    compute.compile_time_args[compute_ct::SYNC_QUANTUM] = plan.sync_quantum;
    compute.compile_time_args[compute_ct::HAS_ALPHA] = static_cast<uint32_t>(attrs.has_alpha);
    compute.compile_time_args[compute_ct::B_IS_SCALAR] = static_cast<uint32_t>(!plan.b_is_tensor);
    compute.compile_time_args[compute_ct::USE_FPU] = 0u;
    compute.compile_time_args[compute_ct::FUSED_RNE] = static_cast<uint32_t>(plan.use_fused_rne);
    compute.compile_time_args[compute_ct::B_BCAST] = expand_mode;
    compute.compile_time_args[compute_ct::B_HELD] = static_cast<uint32_t>(plan.b_held);
    compute.compile_time_args[compute_ct::RING_PAGES] = plan.cb_pages;
    {
        std::vector<uint32_t> common(compute_common::COUNT, 0u);
        // Per-call words: left out of the key, rewritten by override_runtime_arguments.
        common[compute_common::ALPHA_BITS] = attrs.alpha_word;
        common[compute_common::B_SCALAR_BITS] = attrs.b_word;
        compute.common_runtime_args = std::move(common);
    }
    ComputeConfigDescriptor compute_cfg{
        .math_fidelity = MathFidelity::HiFi4,
        .fp32_dest_acc_en = true,
        .math_approx_mode = false,
    };
    if (t.a.dtype() == DataType::FLOAT32 || t.a.dtype() == DataType::INT32) {
        // srcA/srcB hold 19 bits: 32-bit operands go straight to DEST to stay exact.
        std::vector<UnpackToDestMode> modes(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
        modes[cb::A_TILES] = UnpackToDestMode::UnpackToDestFp32;
        modes[cb::B_TILES] = UnpackToDestMode::UnpackToDestFp32;
        compute_cfg.unpack_to_dest_mode = std::move(modes);
    }
    compute.config = compute_cfg;

    // ---- Per-core args: the work split and each core's walker start ----
    const size_t num_cores = plan.cores.size();
    reader.runtime_args.reserve(num_cores);
    writer.runtime_args.reserve(num_cores);
    compute.runtime_args.reserve(num_cores);
    uint32_t start_tile = 0;
    for (size_t i = 0; i < num_cores; ++i) {
        const CoreCoord& core = plan.cores[i];
        const uint32_t per_core = plan.counts[i];
        const planner::CoreStart cs = planner::core_start(plan, start_tile);

        std::vector<uint32_t> r(reader_rt::COUNT, 0u);
        r[reader_rt::CORE_START_TILE] = start_tile;
        r[reader_rt::CORE_FLAT_TILES] = per_core;
        r[reader_rt::C0] = cs.c0;
        r[reader_rt::R0] = cs.r0;
        r[reader_rt::B_PAGE0] = cs.b_page0;
        for (uint32_t k = 0; k < MAX_B_LEAD_GROUPS; ++k) {
            r[reader_rt::LEADS + (3 * k)] = plan.lead_ext[k];
            r[reader_rt::LEADS + (3 * k) + 1] = plan.lead_stride[k];
            r[reader_rt::LEADS + (3 * k) + 2] = cs.lead_idx0[k];
        }
        r[reader_rt::RUN_POS0] = cs.run_pos0;
        r[reader_rt::RUN_LEN] = cs.run_len;
        r[reader_rt::A_PAGE0] = cs.a_page0;
        reader.runtime_args.emplace_back(core, std::move(r));

        std::vector<uint32_t> w(writer_rt::COUNT, 0u);
        w[writer_rt::CORE_START_TILE] = start_tile;
        w[writer_rt::CORE_FLAT_TILES] = per_core;
        w[writer_rt::R0] = cs.r0;
        w[writer_rt::C0] = cs.c0;
        w[writer_rt::A_PAGE0] = cs.a_page0;
        writer.runtime_args.emplace_back(core, std::move(w));

        std::vector<uint32_t> c(compute_rt::COUNT, 0u);
        c[compute_rt::CORE_FLAT_TILES] = per_core;
        c[compute_rt::RUN_POS0] = cs.run_pos0;
        c[compute_rt::RUN_LEN] = cs.run_len;
        compute.runtime_args.emplace_back(core, std::move(c));

        start_tile += per_core;
    }
    TT_FATAL(start_tile == plan.tensor_flat_tiles, "aten_binary: the work split does not cover a's tiles");

    desc.kernels.resize(kernel_index::COUNT);
    desc.kernels[kernel_index::READER] = std::move(reader);
    desc.kernels[kernel_index::WRITER] = std::move(writer);
    desc.kernels[kernel_index::COMPUTE] = std::move(compute);
    return desc;
}

void AtenBinaryProgramFactory::override_runtime_arguments(
    Program& program,
    const AtenBinaryParams& attrs,
    const AtenBinaryInputs& t,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // The key pins shapes, dtype, op, has_alpha and b's presence, hence every CT arg, CB and per-core slot.
    // What it leaves out is rewritten here: the a / b / out addresses and the alpha / b scalar words.
    auto& reader = GetCommonRuntimeArgs(program, kernel_index::READER);
    write_if_changed(reader, reader_common::A_ADDR, t.a.buffer()->address());
    write_if_changed(reader, reader_common::B_ADDR, t.b.has_value() ? t.b->buffer()->address() : 0u);
    auto& writer = GetCommonRuntimeArgs(program, kernel_index::WRITER);
    write_if_changed(writer, writer_common::OUT_ADDR, output.buffer()->address());
    auto& compute = GetCommonRuntimeArgs(program, kernel_index::COMPUTE);
    write_if_changed(compute, compute_common::ALPHA_BITS, attrs.alpha_word);
    write_if_changed(compute, compute_common::B_SCALAR_BITS, attrs.b_word);
}

}  // namespace ttnn::operations::aten_binary
