// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "per_core_routed_expert_ffn_program_factory.hpp"

#include <algorithm>
#include <cstdlib>
#include <optional>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include <tt-metalium/data_formats/tile_constants.hpp>
#include <tt-metalium/workload/legacy/circular_buffer_constants.h>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/tensor_accessor_args.hpp>
#include <tt-metalium/utils/math.hpp>


namespace ttnn::operations::experimental::moe_block::per_core_routed_expert {

using namespace tt::tt_metal;

namespace {

constexpr uint32_t TILE = tt::constants::TILE_HEIGHT;
constexpr uint32_t BF16_TILE_BYTES = TILE * TILE * 2;
constexpr uint32_t FP32_TILE_BYTES = TILE * TILE * 4;
// Row tiles a core runs per weight pass, at most (the L1 sets the actual count): every unit reads its expert's weights
// once, so the larger the units the fewer weight bytes per call (the DRAM reads pace the op).
constexpr uint32_t MAX_UNIT_TILES = 32;
constexpr uint32_t L1_MARGIN = 16 * 1024;

constexpr uint32_t CB_X_RM = tt::CBIndex::c_0;
constexpr uint32_t CB_GATE_UP = tt::CBIndex::c_1;
constexpr uint32_t CB_DOWN = tt::CBIndex::c_2;
constexpr uint32_t CB_X = tt::CBIndex::c_3;
constexpr uint32_t CB_HIDDEN = tt::CBIndex::c_4;
constexpr uint32_t CB_PARTIAL = tt::CBIndex::c_5;
constexpr uint32_t CB_PLAN = tt::CBIndex::c_6;
constexpr uint32_t CB_ROUTING = tt::CBIndex::c_7;
constexpr uint32_t CB_ROW_IDS = tt::CBIndex::c_8;
constexpr uint32_t CB_PLAN_WRITER = tt::CBIndex::c_9;
constexpr uint32_t CB_QUEUE = tt::CBIndex::c_10;
constexpr uint32_t CB_OUT = tt::CBIndex::c_16;

// The reader's unit pages for the compute and writer kernels (work_queue.hpp): local expert, first row, row tiles,
// valid rows.
constexpr uint32_t UNIT_PAGE_BYTES = 64;
constexpr uint32_t UNIT_PAGES = 4;
// The work queue's records (work_queue.hpp): the dealer's slots (a request and a reply per core), then a counter
// record per batch.
constexpr uint32_t QUEUE_RECORD_BYTES = 16;
uint32_t queue_bytes(uint32_t num_cores, uint32_t batches) {
    return tt::round_up((2 * num_cores + batches) * QUEUE_RECORD_BYTES, 64);
}

// The reader reads a unit's row ids from a 64-byte aligned start.
uint32_t row_ids_bytes(uint32_t unit_tiles) { return tt::round_up(unit_tiles * TILE * 4 + 128, 64); }

// MOE_EXPERT_OPTS bits (experimental_options)
constexpr uint32_t OPT_PROF = 1;      // per-core cycle counters (expert_prof.hpp)
// The reader takes the next unit early and gathers its x rows meanwhile (default; bit 1, the former switch, is the
// default now): bit 6 turns it off (A/B).
constexpr uint32_t OPT_NO_PREFETCH = 64;
constexpr uint32_t OPT_PROF_FINE = 4;  // with OPT_PROF: per dest acquire matmul / activation / pack times (pipe drains)
constexpr uint32_t OPT_GLU_PAIRS = 8;  // SwiGLU constants loaded and slice recorded once per dest acquire
constexpr uint32_t OPT_UNIT_CAP_SHIFT = 8;  // bits 8-15: row tiles per unit at most (0: as many as L1 holds)
constexpr uint32_t OPT_RESERVE_ROWS_SHIFT = 16;  // bits 16-19: grid rows left out (from the last), for other work
constexpr uint32_t OPT_BATCHES_SHIFT = 24;  // bits 24-27: units dealt in batches of global experts (work_queue.hpp)
constexpr uint32_t OPT_GROUP_RING_SHIFT = 28;  // bits 28-31: with batches, group order for this ring size (no consumers)

}  // namespace

uint32_t PerCoreRoutedExpertFfnProgramFactory::experimental_options() {
    const char* v = std::getenv("MOE_EXPERT_OPTS");
    return v == nullptr ? 0u : static_cast<uint32_t>(std::strtoul(v, nullptr, 0));
}

uint32_t PerCoreRoutedExpertFfnProgramFactory::l1_free_bytes(const PerCoreRoutedExpertFfnInputs& t) {
    auto* device = t.x.device();
    const uint32_t base = device->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1);
    const std::optional<tt::tt_metal::DeviceAddr> lowest = device->lowest_occupied_compute_l1_address();
    const uint32_t ceiling = lowest.has_value() ? static_cast<uint32_t>(*lowest) : device->l1_size_per_core();
    return ceiling > base ? ceiling - base : 0;
}

tt::tt_metal::ProgramDescriptor PerCoreRoutedExpertFfnProgramFactory::create_descriptor_beside(
    const PerCoreRoutedExpertFfnParams& op,
    const PerCoreRoutedExpertFfnInputs& t,
    ttnn::Tensor& output,
    const std::optional<ExpertConsumerSignal>& consumer) {
    return create_descriptor(op, t, output, std::nullopt, consumer);
}

tt::tt_metal::ProgramDescriptor PerCoreRoutedExpertFfnProgramFactory::create_descriptor(
    const PerCoreRoutedExpertFfnParams& op,
    const PerCoreRoutedExpertFfnInputs& t,
    ttnn::Tensor& output,
    const std::optional<PerCoreRoutedExpertFfnGroupSignal>& group_signal,
    const std::optional<ExpertConsumerSignal>& consumer,
    const std::optional<ExpertTailGate>& tail_gate) {
    TT_FATAL(
        !(group_signal.has_value() && consumer.has_value()),
        "per_core_routed_expert_moe: a group signal or an all-done consumer signal, not both");
    tt::tt_metal::ProgramDescriptor desc;
    auto* device = t.x.device();
    const uint32_t options = experimental_options();

    const auto& gate_shape = t.gate_proj.padded_shape();
    const bool blocked = gate_shape.rank() == 4;
    const uint32_t num_experts = gate_shape[0];
    const uint32_t d = gate_shape[-2];
    const uint32_t hidden = t.down_proj.padded_shape()[1];
    const uint32_t d_tiles = d / TILE;
    const uint32_t hidden_tiles = hidden / TILE;
    const uint32_t num_global_experts = t.counts.logical_shape()[-1];
    const uint32_t x_head_rows = t.x.logical_shape().volume() / d;  // rows in x; the rest are x_tail's
    const uint32_t x_rows = x_head_rows + (t.x_tail.has_value() ? t.x_tail->logical_shape().volume() / d : 0);
    const uint32_t out_rows = t.output.logical_shape().volume() / d;
    // rows per page of x: one (ROW_MAJOR), or moe_pack_rows's 2 KB pages of 1024 / d rows (TILE)
    const uint32_t x_page_rows = t.x.layout() == Layout::TILE ? 1024 / d : 1;
    const uint32_t row_index_bytes = op.x_indexed ? t.x_row_index->logical_shape()[-1] * 4 : 4;

    // Hidden tiles per weight block: an even count (the gate / up matmul fills dest with two hidden tiles' gate and up
    // tiles at a time), 4 where it divides. Down output tiles per dest acquire: up to 4 (fp32 dest, half sync).
    const uint32_t offset_tiles = op.hidden_offset / TILE;
    const uint32_t slice_tiles = op.hidden_size / TILE;
    const uint32_t block_tiles =
        blocked ? gate_shape[3] / TILE : (slice_tiles % 4 == 0 && offset_tiles % 4 == 0 ? 4 : 2);
    const uint32_t down_pack_tiles = d_tiles % 4 == 0 ? 4 : (d_tiles % 2 == 0 ? 2 : 1);

    const tt::DataFormat weight_format = tt::tt_metal::datatype_to_dataformat_converter(t.gate_proj.dtype());
    const uint32_t weight_tile_bytes = tt::tile_size(weight_format);

    // Routing scratch: counts [G], offsets [G], ids [E], then per local expert rows, first row, row tiles, batch; then
    // the core's work queue box (2 records).
    const uint32_t routing_stride = tt::round_up(std::max(num_global_experts, num_experts) * 4, 64);
    const uint32_t routing_bytes = 7 * routing_stride + 64;

    // batches / group order: from group_signal, else (study) from MOE_EXPERT_OPTS without consumers, ring position 0
    const uint32_t batches = group_signal ? group_signal->batches
                             : tail_gate  ? tail_gate->batches
                                          : (options >> OPT_BATCHES_SHIFT) & 0xF;
    const uint32_t group_ring = group_signal ? group_signal->ring_size : (options >> OPT_GROUP_RING_SHIFT) & 0xF;
    const uint32_t ring_index = group_signal ? group_signal->ring_index : 0;
    TT_FATAL(
        batches == 0 || num_global_experts % batches == 0,
        "per_core_routed_expert_moe: batches {} must divide the {} global experts",
        batches,
        num_global_experts);
    const auto full_grid = device->compute_with_storage_grid_size();
    const uint32_t reserve_rows = (options >> OPT_RESERVE_ROWS_SHIFT) & 0xF;
    TT_FATAL(reserve_rows < full_grid.y, "MOE_EXPERT_OPTS leaves out {} of {} grid rows", reserve_rows, full_grid.y);
    const CoreCoord grid = group_signal ? group_signal->grid
                           : consumer   ? consumer->grid
                           : tail_gate  ? tail_gate->grid
                                        : CoreCoord(full_grid.x, full_grid.y - reserve_rows);
    TT_FATAL(
        grid.x >= 1 && grid.y >= 1 && grid.x <= full_grid.x && grid.y <= full_grid.y,
        "per_core_routed_expert_moe: expert grid {} outside the device's {}",
        grid.str(),
        full_grid.str());
    const uint32_t num_cores = grid.x * grid.y;
    const uint32_t groups = group_ring > 0 ? (batches - 1) + (group_ring / 2 + 1) : batches;
    const uint32_t rows_per_batch = batches > 0 ? x_rows / batches : 0;
    if (group_ring > 0) {
        TT_FATAL(
            op.x_indexed && batches >= 1 && num_cores > 1 && group_ring >= 2 && group_ring % 2 == 0 &&
                x_rows % batches == 0 && rows_per_batch % group_ring == 0,
            "per_core_routed_expert_moe group order needs x_row_index, >= 1 batch, > 1 core, an even ring size and x "
            "rows ({}) split evenly over batches ({}) and ring slices ({})",
            x_rows,
            batches,
            group_ring);
    }

    // Row tiles per unit: the most (up to MAX_UNIT_TILES) whose circular buffers fit in L1.
    const auto footprint = [&](uint32_t unit_tiles) -> uint64_t {
        const uint32_t plan_bytes = 2 * UNIT_PAGES * UNIT_PAGE_BYTES;
        return std::max(2u, unit_tiles) * uint64_t{d_tiles} * BF16_TILE_BYTES  // x rows, a whole unit
               + 2ull * 2 * block_tiles * d_tiles * weight_tile_bytes  // gate / up, two blocks
               + 2ull * block_tiles * d_tiles * weight_tile_bytes      // down, two blocks
               + 1ull * unit_tiles * d_tiles * BF16_TILE_BYTES         // x tiles
               + 1ull * unit_tiles * block_tiles * BF16_TILE_BYTES     // hidden
               + 1ull * unit_tiles * d_tiles * FP32_TILE_BYTES         // partials
               + 2ull * d_tiles * BF16_TILE_BYTES                      // output rows
               + plan_bytes + routing_bytes + row_ids_bytes(unit_tiles) + queue_bytes(num_cores, groups);
    };
    const uint32_t l1_free = l1_free_bytes(t);
    const uint64_t l1_budget = l1_free > L1_MARGIN ? l1_free - L1_MARGIN : 0;
    const uint32_t unit_cap = (options >> OPT_UNIT_CAP_SHIFT) & 0xFF;
    uint32_t unit_tiles = unit_cap != 0 ? std::min(unit_cap, MAX_UNIT_TILES) : MAX_UNIT_TILES;
    while (unit_tiles > 0 && footprint(unit_tiles) > l1_budget) {
        --unit_tiles;
    }
    TT_FATAL(
        unit_tiles > 0,
        "per_core_routed_expert_moe: one expert's blocks (d {}, hidden block {} tiles) do not fit in a core's L1 ({} "
        "B); "
        "use unified_routed_expert_moe (all cores on one expert) for experts this large",
        d,
        block_tiles,
        l1_budget);

    const CoreRangeSet cores(CoreRange(CoreCoord(0, 0), CoreCoord(grid.x - 1, grid.y - 1)));
    const auto add_cb = [&](uint32_t index, uint32_t pages, tt::DataFormat format, uint32_t page_size) {
        desc.cbs.push_back(CBDescriptor{
            .total_size = pages * page_size,
            .core_ranges = cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(index), .data_format = format, .page_size = page_size}}},
        });
    };
    // x rows for a whole unit: the reader reads the next unit's rows (gathered, latency-bound) while this unit computes
    // (on the dealer, which computes none: its lists in group order)
    const uint32_t x_rm_bytes = std::max(2u, unit_tiles) * d_tiles * BF16_TILE_BYTES;
    if (group_ring > 0) {
        const uint32_t list_bytes = x_rm_bytes - 4096 - tt::round_up(num_experts * (group_ring + 1) * 4, 64);
        TT_FATAL(
            x_rm_bytes > 4096 + tt::round_up(num_experts * (group_ring + 1) * 4, 64) && list_bytes / 12 >= 2048,
            "per_core_routed_expert_moe group order: the dealer's x row buffer ({} B) is too small for its lists",
            x_rm_bytes);
    }
    add_cb(CB_X_RM, std::max(2u, unit_tiles) * d_tiles, tt::DataFormat::Float16_b, BF16_TILE_BYTES);
    add_cb(CB_GATE_UP, 2 * 2 * block_tiles * d_tiles, weight_format, weight_tile_bytes);
    add_cb(CB_DOWN, 2 * block_tiles * d_tiles, weight_format, weight_tile_bytes);
    add_cb(CB_X, unit_tiles * d_tiles, tt::DataFormat::Float16_b, BF16_TILE_BYTES);
    add_cb(CB_HIDDEN, unit_tiles * block_tiles, tt::DataFormat::Float16_b, BF16_TILE_BYTES);
    add_cb(CB_PARTIAL, unit_tiles * d_tiles, tt::DataFormat::Float32, FP32_TILE_BYTES);
    add_cb(CB_OUT, 2 * d_tiles, tt::DataFormat::Float16_b, BF16_TILE_BYTES);
    add_cb(CB_PLAN, UNIT_PAGES, tt::DataFormat::UInt32, UNIT_PAGE_BYTES);
    add_cb(CB_PLAN_WRITER, UNIT_PAGES, tt::DataFormat::UInt32, UNIT_PAGE_BYTES);
    add_cb(CB_QUEUE, 1, tt::DataFormat::UInt32, queue_bytes(num_cores, groups));
    const CoreCoord dealer_core = device->worker_core_from_logical_core(CoreCoord(0, 0));
    add_cb(CB_ROUTING, 1, tt::DataFormat::UInt32, routing_bytes);
    add_cb(CB_ROW_IDS, 1, tt::DataFormat::UInt32, row_ids_bytes(unit_tiles));

    const KernelDescriptor::NamedCompileTimeArgs named_args = {
        {"cb_x_rm", CB_X_RM},
        {"cb_gate_up", CB_GATE_UP},
        {"cb_down", CB_DOWN},
        {"cb_x", CB_X},
        {"cb_hidden", CB_HIDDEN},
        {"cb_partial", CB_PARTIAL},
        {"cb_out", CB_OUT},
        {"cb_plan", CB_PLAN},
        {"cb_plan_writer", CB_PLAN_WRITER},
        {"cb_routing", CB_ROUTING},
        {"cb_row_ids", CB_ROW_IDS},
        {"num_experts", num_experts},
        {"num_global_experts", num_global_experts},
        {"d_tiles", d_tiles},
        {"hidden_tiles", hidden_tiles},
        {"block_tiles", block_tiles},
        {"blocked_gate_up", blocked ? 1u : 0u},
        {"first_block", offset_tiles / block_tiles},
        {"num_blocks", slice_tiles / block_tiles},
        {"unit_tiles", unit_tiles},
        {"down_pack_tiles", down_pack_tiles},
        {"cb_queue", CB_QUEUE},
        {"dealer_x", static_cast<uint32_t>(dealer_core.x)},
        {"dealer_y", static_cast<uint32_t>(dealer_core.y)},
        {"grid_x", static_cast<uint32_t>(grid.x)},
        {"num_cores", num_cores},
        {"max_rows", op.max_rows_per_expert},
        {"x_rows", x_rows},
        {"out_rows", out_rows},
        {"x_head_rows", x_head_rows},
        {"x_page_rows", x_page_rows},
        {"x_indexed", op.x_indexed ? 1u : 0u},
        {"row_index_bytes", row_index_bytes},
        {"weight_tile_bytes", weight_tile_bytes},
        {"routing_stride", routing_stride},
        {"swiglu_oai", op.activation == RoutedExpertActivation::SwiGluOai ? 1u : 0u},
        {"consumer_signal", consumer.has_value() ? 1u : 0u},
        {"consumer_sem", consumer.has_value() ? consumer->semaphore : 0u},
        {"num_consumer_cores", consumer.has_value() ? static_cast<uint32_t>(consumer->cores.size()) : 0u},
        {"prof", (options & OPT_PROF) != 0 ? 1u : 0u},
        {"prefetch", (options & OPT_NO_PREFETCH) == 0 ? 1u : 0u},
        {"prof_fine", (options & OPT_PROF_FINE) != 0 ? 1u : 0u},
        {"glu_pairs", (options & OPT_GLU_PAIRS) != 0 ? 1u : 0u},
        {"batches", batches},
        {"group_ring", group_ring},
        {"ring_index", ring_index},
        {"rows_per_batch", rows_per_batch},
        {"num_signal_cores",
         group_signal ? static_cast<uint32_t>(group_signal->consumer_cores.size()) : 0u},
        {"signal_semaphore", group_signal ? group_signal->semaphore_id : 0u},
        {"x_rm_bytes", x_rm_bytes},
        {"tail_gate_count", tail_gate ? tail_gate->count : 0u},
        {"tail_gate_sem", tail_gate ? tail_gate->semaphore_id : 0u},
    };

    // Without x_row_index its accessor slot holds x's args and its address 0 (never read).
    auto* row_index_buffer = op.x_indexed ? t.x_row_index->buffer() : nullptr;

    KernelDescriptor reader;
    reader.kernel_source =
        "ttnn/cpp/ttnn/operations/experimental/moe_block/per_core_routed_expert/device/kernels/"
        "reader_per_core_expert.cpp";
    reader.core_ranges = cores;
    reader.named_compile_time_args = named_args;
    for (auto* buffer :
         {t.x.buffer(),
          t.counts.buffer(),
          t.global_expert_idx_table.buffer(),
          t.expert_region_offsets.buffer(),
          t.gate_proj.buffer(),
          t.up_proj.buffer(),
          op.x_indexed ? row_index_buffer : t.x.buffer(),
          t.x_tail.has_value() ? t.x_tail->buffer() : t.x.buffer()}) {
        tt::tt_metal::TensorAccessorArgs(buffer).append_to(reader.compile_time_args);
    }
    KernelDescriptor::RTArgList reader_args;
    reader_args.push_back(t.x.buffer());
    reader_args.push_back(t.counts.buffer());
    reader_args.push_back(t.global_expert_idx_table.buffer());
    reader_args.push_back(t.expert_region_offsets.buffer());
    reader_args.push_back(t.gate_proj.buffer());
    reader_args.push_back(t.up_proj.buffer());
    if (op.x_indexed) {
        reader_args.push_back(row_index_buffer);
    } else {
        reader_args.push_back(0u);
    }
    // without x_tail its slot holds x (never read past x's rows)
    reader_args.push_back(t.x_tail.has_value() ? t.x_tail->buffer() : t.x.buffer());
    if (group_signal) {
        // common args 8 ...: the consumer cores (NoC x | y << 16) the dealer signals per group
        for (const auto& c : group_signal->consumer_cores) {
            const CoreCoord w = device->worker_core_from_logical_core(c);
            reader_args.push_back(static_cast<uint32_t>(w.x) | (static_cast<uint32_t>(w.y) << 16));
        }
    }
    reader.emplace_common_runtime_args(reader_args);
    reader.config = tt::tt_metal::ReaderConfigDescriptor{};

    KernelDescriptor writer;
    writer.kernel_source =
        "ttnn/cpp/ttnn/operations/experimental/moe_block/per_core_routed_expert/device/kernels/"
        "writer_per_core_expert.cpp";
    writer.core_ranges = cores;
    writer.named_compile_time_args = named_args;
    tt::tt_metal::TensorAccessorArgs(t.down_proj.buffer()).append_to(writer.compile_time_args);
    tt::tt_metal::TensorAccessorArgs(output.buffer()).append_to(writer.compile_time_args);
    KernelDescriptor::RTArgList writer_args;
    writer_args.push_back(t.down_proj.buffer());
    writer_args.push_back(output.buffer());
    if (consumer.has_value()) {
        for (const uint32_t xy : consumer->cores) {
            writer_args.push_back(xy);
        }
    }
    writer.emplace_common_runtime_args(writer_args);
    writer.config = tt::tt_metal::WriterConfigDescriptor{};

    std::vector<UnpackToDestMode> unpack_modes(NUM_CIRCULAR_BUFFERS, UnpackToDestMode::Default);
    unpack_modes[CB_PARTIAL] = UnpackToDestMode::UnpackToDestFp32;  // the fp32 partials straight to dest
    KernelDescriptor compute;
    compute.kernel_source =
        "ttnn/cpp/ttnn/operations/experimental/moe_block/per_core_routed_expert/device/kernels/"
        "compute_per_core_expert.cpp";
    compute.core_ranges = cores;
    compute.named_compile_time_args = named_args;
    compute.config = tt::tt_metal::ComputeConfigDescriptor{
        .math_fidelity = op.math_fidelity,
        .fp32_dest_acc_en = true,
        .dst_full_sync_en = false,
        .unpack_to_dest_mode = {unpack_modes.begin(), unpack_modes.end()},
    };

    desc.kernels.push_back(std::move(reader));
    desc.kernels.push_back(std::move(writer));
    desc.kernels.push_back(std::move(compute));
    return desc;
}

}  // namespace ttnn::operations::experimental::moe_block::per_core_routed_expert
