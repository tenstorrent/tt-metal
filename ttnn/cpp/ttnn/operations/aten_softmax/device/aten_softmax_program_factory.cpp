// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "aten_softmax_program_factory.hpp"

#include <array>
#include <functional>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/constants.hpp>
#include <tt-metalium/hal.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tensor_accessor_args.hpp>
#include <tt-metalium/tile.hpp>

#include "kernels/aten_softmax_args.hpp"
#include "ttnn/kernel_lib/mcast/host/mcast.hpp"

namespace ttnn::operations::aten_softmax {

using namespace tt::tt_metal;

namespace {

constexpr const char* kAtenSoftmaxKernelDir = "ttnn/cpp/ttnn/operations/aten_softmax/device/kernels/";

std::string aten_softmax_kernel_path(const char* name) { return std::string(kAtenSoftmaxKernelDir) + name; }

tt::DataFormat cb_format_of(planner::CbFormat format, const Tensor& x, const Tensor& output) {
    switch (format) {
        case planner::CbFormat::X: return cb_dataformat_for(x.dtype());
        case planner::CbFormat::OUT: return cb_dataformat_for(output.dtype());
        case planner::CbFormat::FLOAT32: return tt::DataFormat::Float32;
        case planner::CbFormat::SCALER: return tt::DataFormat::Float16_b;
    }
    return tt::DataFormat::Float32;
}

// The positional block every kernel shares after its own leading slots (Python `shared`): row_tiles ...
// SEM_GATHER, the regime table, the exchange CB ids. `first` is the kernel's SHARED slot.
void fill_shared_ct(std::vector<uint32_t>& args, uint32_t first, const planner::Plan& plan, uint32_t sem_gather) {
    namespace s = ::aten_softmax::shared_ct;
    args[first + s::ROW_TILES] = plan.row_tiles;
    args[first + s::BLOCK_ROW_TILES] = plan.block_row_tiles;
    args[first + s::BLOCK_TILE_ROWS] = plan.block_tile_rows;
    args[first + s::GROUP_SIZE] = plan.group_size;
    args[first + s::GATHER_TILES] = plan.gather_tiles;
    args[first + s::SEM_GATHER] = sem_gather;
    args[first + s::REGIME_ID] = static_cast<uint32_t>(plan.regime);
    args[first + s::REGIME_RESIDENT] = ::aten_softmax::regime_id::LAST_RESIDENT;
    args[first + s::REGIME_SPLIT_ROW] = ::aten_softmax::regime_id::LAST_SPLIT_ROW;
    args[first + s::REGIME_STREAMING] = ::aten_softmax::regime_id::LAST_STREAMING;
    for (uint32_t i = 0; i < ::aten_softmax::NUM_EXCHANGE_CBS; ++i) {
        args[first + s::EXCHANGE_CBS + i] = ::aten_softmax::EXCHANGE_CB_IDS[i];
    }
}

KernelDescriptor::NamedCompileTimeArgs shared_named_ct(const planner::Plan& plan) {
    namespace n = ::aten_softmax::named_ct;
    namespace r = ::aten_softmax::regime_id;
    return {
        {n::REGIME_SECOND_LAST_RESIDENT, r::SECOND_LAST_RESIDENT},
        {n::REGIME_SECOND_LAST_STREAMING, r::SECOND_LAST_STREAMING},
        {n::REGIME_OUTER_RESIDENT, r::OUTER_RESIDENT},
        {n::REGIME_OUTER_STREAMING, r::OUTER_STREAMING},
        {n::SPLIT_ROWS_PER_GROUP, plan.rows_per_group},
        {n::CB_INPUT_TAIL, ::aten_softmax::cb::INPUT_TAIL},
        {n::CB_ROW_MAX_TAIL, ::aten_softmax::cb::ROW_MAX_TAIL},
        {n::OUT_RING_TILES, plan.out_ring_tiles},
        {n::READ_BATCH_TILES, plan.read_batch_tiles},
        {n::READ_WINDOW_BATCHES, plan.read_window_batches},
        {n::MAX_ON_ARRIVAL, static_cast<uint32_t>(plan.max_on_arrival)},
        {n::READ_NOCS, plan.read_nocs},
        {n::PREZERO, static_cast<uint32_t>(plan.prezero)},
    };
}

}  // namespace

planner::PlanInputs plan_inputs(const AtenSoftmaxParams& attrs, const AtenSoftmaxInputs& t) {
    const Tensor& x = t.input;
    planner::PlanInputs in;
    const auto& shape = x.logical_shape();
    in.shape.reserve(shape.rank());
    for (size_t i = 0; i < shape.rank(); ++i) {
        in.shape.push_back(shape[static_cast<int32_t>(i)]);
    }
    in.dim = attrs.dim;
    in.mode = attrs.mode;
    in.x_is_float32 = x.dtype() == DataType::FLOAT32;
    const uint32_t x_tile_bytes = x.tensor_spec().tile().get_tile_size(datatype_to_dataformat_converter(x.dtype()));
    in.x_tile_bytes = x_tile_bytes;
    in.out_tile_bytes = x_tile_bytes;  // the output takes x's dtype and tile
    in.scaler_tile_bytes = tt::tile_size(tt::DataFormat::Float16_b);
    const CoreCoord grid = x.device()->compute_with_storage_grid_size();
    in.grid_x = static_cast<uint32_t>(grid.x);
    in.grid_y = static_cast<uint32_t>(grid.y);
    in.l1_budget = static_cast<uint32_t>(hal::get_max_worker_l1_unreserved_size());
    return in;
}

ProgramDescriptor AtenSoftmaxProgramFactory::create_descriptor(
    const AtenSoftmaxParams& attrs, const AtenSoftmaxInputs& t, Tensor& output) {
    namespace as = ::aten_softmax;
    TT_FATAL(
        as::cb::MAX_ID < hal::get_num_dataflow_buffers(),
        "aten_softmax: circular-buffer id {} exceeds the {} circular buffers of this architecture",
        as::cb::MAX_ID,
        hal::get_num_dataflow_buffers());

    const Tensor& x = t.input;
    const planner::Plan& plan = planner::solve_plan(plan_inputs(attrs, t));
    auto* device = x.device();
    const CoreRangeSet& all_cores = plan.all_cores;

    ProgramDescriptor desc;
    for (const planner::CbPlan& cb : plan.cbs) {
        desc.cbs.push_back(CBDescriptor{
            .total_size = cb.num_pages * cb.page_size,
            .core_ranges = all_cores,
            .format_descriptors = {CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(cb.id),
                .data_format = cb_format_of(cb.format, x, output),
                .page_size = cb.page_size,
            }},
        });
    }

    // The gather semaphore (exchange regimes): an id free on every core of the program.
    uint32_t sem_gather = 0;
    if (plan.exchange()) {
        const CoreCoord first_core = all_cores.ranges().front().start_coord;
        const auto id = desc.find_available_semaphore_id(first_core, tt::CoreType::WORKER);
        TT_FATAL(id.has_value(), "aten_softmax: no free semaphore id");
        sem_gather = *id;
        desc.semaphores.push_back(SemaphoreDescriptor{
            .id = sem_gather, .core_type = tt::CoreType::WORKER, .core_ranges = all_cores, .initial_value = 0});
    }

    // ---- compile-time args ----
    std::vector<uint32_t> reader_ct(as::reader_ct::COUNT);
    reader_ct[as::reader_ct::CB_INPUT_TILES] = as::cb::INPUT_TILES;
    reader_ct[as::reader_ct::CB_REDUCE_SCALER] = as::cb::REDUCE_SCALER;
    fill_shared_ct(reader_ct, as::reader_ct::SHARED, plan, sem_gather);
    TensorAccessorArgs(*x.buffer()).append_to(reader_ct);

    std::vector<uint32_t> writer_ct(as::writer_ct::COUNT);
    writer_ct[as::writer_ct::CB_OUTPUT_TILES] = as::cb::OUTPUT_TILES;
    writer_ct[as::writer_ct::OUT_BATCH_TILES] = plan.out_batch_tiles;
    fill_shared_ct(writer_ct, as::writer_ct::SHARED, plan, sem_gather);
    TensorAccessorArgs(*output.buffer()).append_to(writer_ct);

    std::vector<uint32_t> compute_ct(as::compute_ct::COUNT);
    compute_ct[as::compute_ct::CB_INPUT_TILES] = as::cb::INPUT_TILES;
    compute_ct[as::compute_ct::CB_REDUCE_SCALER] = as::cb::REDUCE_SCALER;
    compute_ct[as::compute_ct::CB_ROW_MAX] = as::cb::ROW_MAX;
    compute_ct[as::compute_ct::CB_EXP_TILES] = as::cb::EXP_TILES;
    compute_ct[as::compute_ct::CB_ROW_NORM] = as::cb::ROW_NORM;
    compute_ct[as::compute_ct::CB_OUTPUT_TILES] = as::cb::OUTPUT_TILES;
    compute_ct[as::compute_ct::EXP_BLOCK_LANES] = plan.exp_block_lanes;
    compute_ct[as::compute_ct::EMIT_LANES] = plan.emit_lanes;
    fill_shared_ct(compute_ct, as::compute_ct::SHARED, plan, sem_gather);
    compute_ct[as::compute_ct::MODE_ID] = static_cast<uint32_t>(attrs.mode);
    compute_ct[as::compute_ct::MODE_SOFTMAX] = as::mode_id::SOFTMAX;
    compute_ct[as::compute_ct::MODE_SAFE_SOFTMAX] = as::mode_id::SAFE_SOFTMAX;
    compute_ct[as::compute_ct::MODE_LOG_SOFTMAX] = as::mode_id::LOG_SOFTMAX;

    const KernelDescriptor::NamedCompileTimeArgs named = shared_named_ct(plan);
    KernelDescriptor::NamedCompileTimeArgs dataflow_named = named;
    dataflow_named.emplace_back(
        as::named_ct::PAD_ROWS, static_cast<uint32_t>(plan.h_last < tt::constants::TILE_HEIGHT));
    dataflow_named.emplace_back(as::named_ct::PAD_COLS, static_cast<uint32_t>(plan.w_last < tt::constants::TILE_WIDTH));
    dataflow_named.emplace_back(as::named_ct::CB_PAD_ZEROS, as::cb::PAD_ZEROS);
    KernelDescriptor::NamedCompileTimeArgs compute_named = named;
    compute_named.emplace_back(as::named_ct::ROWS_VALID, plan.h_last);
    compute_named.emplace_back(as::named_ct::IMAGE_TILE_ROWS, plan.ht);

    KernelDescriptor reader;
    reader.kernel_source = aten_softmax_kernel_path("aten_softmax_reader.cpp");
    reader.core_ranges = all_cores;
    reader.compile_time_args = std::move(reader_ct);
    reader.named_compile_time_args = dataflow_named;
    // Pushed in reader_common order (HT, WT, H_LAST, W_LAST, X_ADDR); the count is checked below.
    KernelDescriptor::RTArgList reader_common_args;
    reader_common_args.push_back(plan.ht);
    reader_common_args.push_back(plan.wt);
    reader_common_args.push_back(plan.h_last);
    reader_common_args.push_back(plan.w_last);
    reader_common_args.push_back(x.buffer());
    reader.emplace_common_runtime_args(reader_common_args);
    TT_FATAL(
        reader.common_runtime_args.size() == as::reader_common::COUNT,
        "aten_softmax: reader common args out of sync with aten_softmax_args.hpp");
    reader.config = ReaderConfigDescriptor{};

    KernelDescriptor writer;
    writer.kernel_source = aten_softmax_kernel_path("aten_softmax_writer.cpp");
    writer.core_ranges = all_cores;
    writer.compile_time_args = std::move(writer_ct);
    writer.named_compile_time_args = std::move(dataflow_named);
    // Pushed in writer_common order (HT, WT, H_LAST, W_LAST, OUT_ADDR).
    KernelDescriptor::RTArgList writer_common_args;
    writer_common_args.push_back(plan.ht);
    writer_common_args.push_back(plan.wt);
    writer_common_args.push_back(plan.h_last);
    writer_common_args.push_back(plan.w_last);
    writer_common_args.push_back(output.buffer());
    writer.emplace_common_runtime_args(writer_common_args);
    TT_FATAL(
        writer.common_runtime_args.size() == as::writer_common::COUNT,
        "aten_softmax: writer common args out of sync with aten_softmax_args.hpp");
    writer.config = WriterConfigDescriptor{};

    ComputeConfigDescriptor compute_config{
        .math_fidelity = MathFidelity::HiFi4,
        .fp32_dest_acc_en = true,
        .dst_full_sync_en = false,
        .math_approx_mode = false,
    };
    compute_config.unpack_to_dest_mode.assign(hal::get_num_dataflow_buffers(), UnpackToDestMode::Default);
    for (const uint32_t id : plan.fp32_cbs) {
        compute_config.unpack_to_dest_mode[id] = UnpackToDestMode::UnpackToDestFp32;
    }

    KernelDescriptor compute;
    compute.kernel_source = aten_softmax_kernel_path("aten_softmax_compute.cpp");
    compute.core_ranges = all_cores;
    compute.compile_time_args = std::move(compute_ct);
    compute.named_compile_time_args = std::move(compute_named);
    if (plan.exp_sfpi) {
        compute.defines = {{as::EXP_SFPI_DEFINE, "1"}};
    }
    compute.config = std::move(compute_config);

    // ---- per-core runtime args (the planner's lists; the tensor addresses are common args) ----
    for (auto* kernel : {&reader, &writer, &compute}) {
        kernel->runtime_args.reserve(plan.cores.size());
    }
    for (const planner::CoreArgs& c : plan.cores) {
        reader.runtime_args.emplace_back(c.core, c.reader);

        std::vector<uint32_t> w = c.writer;
        if (c.root.has_value()) {
            const CoreCoord root = device->worker_core_from_logical_core(*c.root);
            w[as::writer_rt::ROOT_X] = static_cast<uint32_t>(root.x);
            w[as::writer_rt::ROOT_Y] = static_cast<uint32_t>(root.y);
        }
        writer.runtime_args.emplace_back(c.core, std::move(w));

        compute.runtime_args.emplace_back(c.core, c.compute);
    }

    // ---- the exchange's multicast: one group per G consecutive row-major cores, the root (G - 1) the sender ----
    if (plan.exchange()) {
        namespace host = ttnn::kernel_lib::host;
        const host::Mcast mcast(
            *device,
            host::McastConfig{},
            all_cores,
            plan.group_size,
            host::McastFixedSenderConfig{.sender_index = plan.group_size - 1});
        const CoreCoord first_core = all_cores.ranges().front().start_coord;
        const auto first_mcast_sem = desc.find_available_semaphore_id(first_core, tt::CoreType::WORKER);
        TT_FATAL(first_mcast_sem.has_value(), "aten_softmax: no free semaphore id for the multicast");
        const std::array kernels{std::ref(reader)};
        mcast.attach(desc, as::named_ct::MCAST_PREFIX, kernels, *first_mcast_sem);
    } else {
        ttnn::kernel_lib::host::attach_absent_mcast(reader, as::named_ct::MCAST_PREFIX);
    }

    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

void AtenSoftmaxProgramFactory::override_runtime_arguments(
    Program& program,
    const AtenSoftmaxParams& /*attrs*/,
    const AtenSoftmaxInputs& t,
    Tensor& output,
    const std::optional<ttnn::MeshCoordinate>& /*mesh_dispatch_coordinate*/) {
    // The key pins every other slot (work split, segments, root coordinates, padding); a hit rewrites only the two
    // tensor addresses, common args of the reader and the writer. The program's slots hold what the last completed
    // update wrote: when both already match, the hit writes nothing.
    namespace as = ::aten_softmax;
    const uint32_t x_addr = t.input.buffer()->address();
    const uint32_t out_addr = output.buffer()->address();
    auto& reader_args = GetCommonRuntimeArgs(program, as::kernel::READER);
    auto& writer_args = GetCommonRuntimeArgs(program, as::kernel::WRITER);
    if (reader_args[as::reader_common::X_ADDR] == x_addr && writer_args[as::writer_common::OUT_ADDR] == out_addr) {
        return;
    }
    reader_args[as::reader_common::X_ADDR] = x_addr;
    writer_args[as::writer_common::OUT_ADDR] = out_addr;
}

}  // namespace ttnn::operations::aten_softmax
