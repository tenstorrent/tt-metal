// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "per_core_routed_expert_ffn_program_factory.hpp"

#include <algorithm>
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

#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/operations/experimental/moe_block/common/args_table.hpp"
#include "ttnn/operations/experimental/moe_block/routed_experts_combine/device/kernels/dataflow/expert_handoff.hpp"

namespace ttnn::operations::experimental::moe_block::per_core_routed_expert {

using namespace tt::tt_metal;

namespace {

constexpr uint32_t TILE = tt::constants::TILE_HEIGHT;
constexpr uint32_t BF16_TILE_BYTES = TILE * TILE * 2;
constexpr uint32_t FP32_TILE_BYTES = TILE * TILE * 4;
// Row tiles a core runs per weight pass, at most: past ~12 the weight reads are amortized and the L1 is better spent
// on fewer, larger units elsewhere.
constexpr uint32_t MAX_UNIT_TILES = 12;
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
constexpr uint32_t CB_OUT = tt::CBIndex::c_16;

constexpr uint32_t PLAN_UNIT_WORDS = 4;  // expert_plan::kUnitWords
// The deal's cost of one weight pass (a unit), in row tiles (expert_plan.hpp): the per-unit time beyond its row tiles'
// matmuls (the first weight block's latency, x's tilize, the output's untilize), measured on Blackhole at HiFi2.
constexpr uint32_t PLAN_WEIGHT_COST = 3;

// Units one core can get, at most (the plan page's capacity). The deal's budget B is at most the cost of all row tiles
// and weight passes (one more per split, ncores at most) over the cores plus one piece's cost; a core holds at most
// min(E, B / (w + 1)) pieces and B row tiles, so at most min(E, B / (w + 1)) + B / unit_tiles + 1 units.
uint32_t plan_capacity(uint32_t experts, uint32_t max_tiles_per_expert, uint32_t unit_tiles, uint32_t ncores) {
    const uint64_t w = PLAN_WEIGHT_COST;
    const uint64_t tiles = static_cast<uint64_t>(experts) * max_tiles_per_expert;
    const uint64_t passes = experts + (tiles + unit_tiles - 1) / unit_tiles + ncores;
    const uint64_t budget = (tiles + w * passes + ncores - 1) / ncores + 2 * (w + 1) + unit_tiles;
    return static_cast<uint32_t>(
        std::min<uint64_t>(experts, budget / (w + 1)) + (budget + unit_tiles - 1) / unit_tiles + 1);
}

uint32_t plan_page_bytes(uint32_t capacity) { return tt::round_up(4 * (1 + PLAN_UNIT_WORDS * capacity), 64); }

// The reader reads a unit's row ids from a 64-byte aligned start.
uint32_t row_ids_bytes(uint32_t unit_tiles) { return tt::round_up(unit_tiles * TILE * 4 + 128, 64); }

}  // namespace

uint64_t PerCoreExpertShape::footprint(uint32_t unit_tiles) const {
    const uint32_t routing_bytes = 6 * tt::round_up(std::max(num_global_experts, num_experts) * 4, 64);
    const uint32_t plan_bytes =
        plan_page_bytes(plan_capacity(num_experts, max_tiles_per_expert, unit_tiles, num_cores));
    return 2ull * d_tiles * BF16_TILE_BYTES                        // x rows, two tile-rows
           + 2ull * 2 * block_tiles * d_tiles * weight_tile_bytes  // gate / up, two blocks
           + 2ull * block_tiles * d_tiles * weight_tile_bytes      // down, two blocks
           + 1ull * unit_tiles * d_tiles * BF16_TILE_BYTES         // x tiles
           + 1ull * unit_tiles * block_tiles * BF16_TILE_BYTES     // hidden
           + 1ull * unit_tiles * d_tiles * FP32_TILE_BYTES         // partials
           + 2ull * d_tiles * BF16_TILE_BYTES                      // output rows
           + plan_bytes + routing_bytes + row_ids_bytes(unit_tiles);
}

uint32_t PerCoreExpertShape::fit_unit_tiles(uint64_t budget) const {
    uint32_t unit_tiles = MAX_UNIT_TILES;
    while (unit_tiles > 0 && footprint(unit_tiles) > budget) {
        --unit_tiles;
    }
    return unit_tiles;
}

PerCoreExpertKernels add_per_core_expert_program(
    tt::tt_metal::ProgramDescriptor& desc,
    const PerCoreRoutedExpertFfnParams& op,
    const PerCoreRoutedExpertFfnInputs& t,
    const std::optional<PerCoreExpertFragment>& fragment) {
    auto* device = t.x.device();
    const bool handoff = fragment.has_value();

    const auto& gate_shape = t.gate_proj.padded_shape();
    const bool blocked = gate_shape.rank() == 4;
    const uint32_t num_experts = gate_shape[0];
    const uint32_t d = gate_shape[-2];
    const uint32_t hidden = t.down_proj.padded_shape()[1];
    const uint32_t d_tiles = d / TILE;
    const uint32_t hidden_tiles = hidden / TILE;
    const uint32_t num_global_experts = t.counts.logical_shape()[-1];
    const uint32_t x_rows = t.x.logical_shape().volume() / d;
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

    // Routing scratch: counts [G], offsets [G], ids [E], then per local expert rows, first row, row tiles.
    const uint32_t routing_stride = tt::round_up(std::max(num_global_experts, num_experts) * 4, 64);
    const uint32_t routing_bytes = 6 * routing_stride;

    const auto grid = device->compute_with_storage_grid_size();
    const uint32_t num_cores = handoff ? static_cast<uint32_t>(fragment->cores.size()) : grid.x * grid.y;
    const PerCoreExpertShape shape{
        .num_experts = num_experts,
        .num_global_experts = num_global_experts,
        .d_tiles = d_tiles,
        .hidden_tiles = hidden_tiles,
        .block_tiles = block_tiles,
        .weight_tile_bytes = weight_tile_bytes,
        .max_tiles_per_expert = (op.max_rows_per_expert + TILE - 1) / TILE,
        .num_cores = num_cores};

    // Row tiles per unit: the most (up to MAX_UNIT_TILES) whose circular buffers fit in L1 (the backend's: its arena).
    const uint32_t unit_tiles =
        handoff ? fragment->unit_tiles
                : shape.fit_unit_tiles(ttnn::operations::data_movement::get_static_l1_space(t.x) - L1_MARGIN);
    TT_FATAL(
        unit_tiles > 0 && unit_tiles <= MAX_UNIT_TILES,
        "per_core_routed_expert_moe: one expert's blocks (d {}, hidden block {} tiles) do not fit in a core's L1; "
        "use unified_routed_expert_moe (all cores on one expert) for experts this large",
        d,
        block_tiles);
    const uint32_t capacity = plan_capacity(num_experts, shape.max_tiles_per_expert, unit_tiles, num_cores);

    CoreRangeSet cores(CoreRange(CoreCoord(0, 0), CoreCoord(grid.x - 1, grid.y - 1)));
    if (handoff) {
        std::vector<CoreRange> ranges;
        for (const auto& c : fragment->cores) {
            ranges.emplace_back(c, c);
        }
        cores = CoreRangeSet(ranges);
    }
    uint32_t arena_offset = 0;
    const auto add_cb = [&](uint32_t index, uint32_t pages, tt::DataFormat format, uint32_t page_size) {
        CBDescriptor cb{
            .total_size = pages * page_size,
            .core_ranges = cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(index), .data_format = format, .page_size = page_size}}},
        };
        if (handoff) {  // (in the arena, one after another)
            cb.buffer = const_cast<Buffer*>(fragment->arena);
            cb.address_offset = arena_offset;
            arena_offset = tt::round_up(arena_offset + cb.total_size, 64);
        }
        desc.cbs.push_back(std::move(cb));
    };
    add_cb(CB_X_RM, 2 * d_tiles, tt::DataFormat::Float16_b, BF16_TILE_BYTES);
    add_cb(CB_GATE_UP, 2 * 2 * block_tiles * d_tiles, weight_format, weight_tile_bytes);
    add_cb(CB_DOWN, 2 * block_tiles * d_tiles, weight_format, weight_tile_bytes);
    add_cb(CB_X, unit_tiles * d_tiles, tt::DataFormat::Float16_b, BF16_TILE_BYTES);
    add_cb(CB_HIDDEN, unit_tiles * block_tiles, tt::DataFormat::Float16_b, BF16_TILE_BYTES);
    add_cb(CB_PARTIAL, unit_tiles * d_tiles, tt::DataFormat::Float32, FP32_TILE_BYTES);
    add_cb(CB_OUT, 2 * d_tiles, tt::DataFormat::Float16_b, BF16_TILE_BYTES);
    add_cb(CB_PLAN, 1, tt::DataFormat::UInt32, plan_page_bytes(capacity));
    add_cb(CB_ROUTING, 1, tt::DataFormat::UInt32, routing_bytes);
    add_cb(CB_ROW_IDS, 1, tt::DataFormat::UInt32, row_ids_bytes(unit_tiles));
    TT_FATAL(
        !handoff || arena_offset <= shape.footprint(unit_tiles),
        "per_core_routed_expert: CBs of {} B over the planned {} B",
        arena_offset,
        shape.footprint(unit_tiles));

    const KernelDescriptor::NamedCompileTimeArgs named_args = {
        {"cb_x_rm", CB_X_RM},
        {"cb_gate_up", CB_GATE_UP},
        {"cb_down", CB_DOWN},
        {"cb_x", CB_X},
        {"cb_hidden", CB_HIDDEN},
        {"cb_partial", CB_PARTIAL},
        {"cb_out", CB_OUT},
        {"cb_plan", CB_PLAN},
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
        {"num_cores", num_cores},
        {"grid_y", static_cast<uint32_t>(grid.y)},
        {"plan_capacity", capacity},
        {"max_rows", op.max_rows_per_expert},
        {"x_rows", x_rows},
        {"x_page_rows", x_page_rows},
        {"x_indexed", op.x_indexed ? 1u : 0u},
        {"row_index_bytes", row_index_bytes},
        {"weight_tile_bytes", weight_tile_bytes},
        {"routing_stride", routing_stride},
        {"weight_cost", PLAN_WEIGHT_COST},
        {"swiglu_oai", op.activation == RoutedExpertActivation::SwiGluOai ? 1u : 0u},
        {"combine_handoff", handoff ? 1u : 0u},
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
          op.x_indexed ? row_index_buffer : t.x.buffer()}) {
        tt::tt_metal::TensorAccessorArgs(buffer).append_to(reader.compile_time_args);
    }
    KernelDescriptor writer;
    writer.kernel_source =
        "ttnn/cpp/ttnn/operations/experimental/moe_block/per_core_routed_expert/device/kernels/"
        "writer_per_core_expert.cpp";
    writer.core_ranges = cores;
    writer.named_compile_time_args = named_args;
    tt::tt_metal::TensorAccessorArgs(t.down_proj.buffer()).append_to(writer.compile_time_args);
    tt::tt_metal::TensorAccessorArgs(t.output.buffer()).append_to(writer.compile_time_args);
    if (handoff) {  // (per-core args, addresses 0: the caller patches them and moves them to its args table)
        for (uint32_t i = 0; i < num_cores; ++i) {
            std::vector<uint32_t> ra(kPerCoreReaderArgs, 0u);
            ra[kPerCoreReaderArgs - 1] = i;
            reader.runtime_args.emplace_back(fragment->cores[i], std::move(ra));
            writer.runtime_args.emplace_back(
                fragment->cores[i],
                std::vector<uint32_t>(
                    kPerCoreWriterReportArg + combine_handoff::kReportArgs + combine_handoff::kL1Args, 0u));
        }
    } else {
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
        reader.emplace_common_runtime_args(reader_args);
        KernelDescriptor::RTArgList writer_args;
        writer_args.push_back(t.down_proj.buffer());
        writer_args.push_back(t.output.buffer());
        writer.emplace_common_runtime_args(writer_args);
    }
    reader.config = tt::tt_metal::ReaderConfigDescriptor{};
    writer.config = tt::tt_metal::WriterConfigDescriptor{};
    fill_args_table_named_args(reader);
    fill_args_table_named_args(writer);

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

    PerCoreExpertKernels k;
    k.reader = static_cast<uint32_t>(desc.kernels.size());
    desc.kernels.push_back(std::move(reader));
    k.writer = static_cast<uint32_t>(desc.kernels.size());
    desc.kernels.push_back(std::move(writer));
    k.compute = static_cast<uint32_t>(desc.kernels.size());
    desc.kernels.push_back(std::move(compute));
    return k;
}

tt::tt_metal::ProgramDescriptor PerCoreRoutedExpertFfnProgramFactory::create_descriptor(
    const PerCoreRoutedExpertFfnParams& op, const PerCoreRoutedExpertFfnInputs& t, ttnn::Tensor& output) {
    tt::tt_metal::ProgramDescriptor desc;
    PerCoreRoutedExpertFfnInputs io = t;
    io.output = output;
    add_per_core_expert_program(desc, op, io, std::nullopt);
    return desc;
}

}  // namespace ttnn::operations::experimental::moe_block::per_core_routed_expert
