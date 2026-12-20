// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "per_core_routed_expert_ffn_program_factory.hpp"

#include <algorithm>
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

#include "ttnn/operations/ccl/ccl_op_fusion.hpp"
#include "ttnn/operations/experimental/moe_block/common/moe_block_config.hpp"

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
// L1 left (at the top, below the device's L1_SMALL region) for other ops' long-lived L1 buffers (global semaphores,
// counters): the circular buffers are planned for the L1 above the allocator's base less the L1_SMALL region (its size
// is fixed when the device opens) and this (a fixed budget), or for the L1 free at the call where a caller keeps more
// than this in L1. Small L1 allocations elsewhere then change neither the program nor its hash. (With a 24 KiB L1_SMALL
// region this plans the same L1 as the earlier flat 32 KiB reserve.)
constexpr uint32_t L1_RESERVE = 8 * 1024;
// Cores per team (kernels/expert_team.hpp): only a team's leader reads the weights from DRAM, the other members read
// them from its L1, so the weight bytes per call fall by about this factor. Teams pay off where the weight reads pace
// the op: 2 KB (bf16) weight tiles, not bfloat8_b's (MAGI-2's experts at 14,528 rows a device: bf16 4.56 -> 3.87 ms
// with teams of 2, the same with 3 or 4, 4.14 with 8; bfloat8_b 3.35 -> 3.47 ms, the team coupling costing more than
// the halved reads save).
constexpr uint32_t TEAM_SIZE = 2;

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
// The work queue's records (work_queue.hpp): the dealer's slots (a request and a reply per core) and each core's box.
constexpr uint32_t QUEUE_RECORD_BYTES = 16;
uint32_t queue_bytes(uint32_t num_cores) { return tt::round_up(2 * num_cores * QUEUE_RECORD_BYTES, 64); }

// The reader reads a unit's row ids from a 64-byte aligned start.
uint32_t row_ids_bytes(uint32_t unit_tiles) { return tt::round_up(unit_tiles * TILE * 4 + 128, 64); }

}  // namespace

namespace {

struct UnitPlan {
    uint32_t unit_tiles = 0;
    uint64_t cb_bytes = 0;
    uint64_t budget = 0;
};

// The largest unit (row tiles per weight pass, up to MAX_UNIT_TILES) whose circular buffers fit the budget: the
// caller's (op.l1_budget), at most the pinned one; never the allocator's live state.
UnitPlan plan_units(const PerCoreRoutedExpertFfnParams& op, const PerCoreRoutedExpertFfnInputs& t) {
    auto* device = t.x.device();
    const auto& gate_shape = t.gate_proj.padded_shape();
    const uint32_t num_experts = gate_shape[0];
    const uint32_t d_tiles = gate_shape[-2] / TILE;
    const uint32_t block_tiles = gate_shape[3] / TILE;
    const uint32_t num_global_experts = t.counts.logical_shape()[-1];
    const uint32_t weight_tile_bytes =
        tt::tile_size(tt::tt_metal::datatype_to_dataformat_converter(t.gate_proj.dtype()));
    const uint32_t routing_bytes = 6 * tt::round_up(std::max(num_global_experts, num_experts) * 4, 64) + 256;
    const auto grid = device->compute_with_storage_grid_size();
    const uint32_t num_cores = grid.x * grid.y;
    const auto footprint = [&](uint32_t unit_tiles) -> uint64_t {
        const uint32_t plan_bytes = 2 * UNIT_PAGES * UNIT_PAGE_BYTES;
        return std::max(2u, unit_tiles) * uint64_t{d_tiles} * BF16_TILE_BYTES  // x rows, a whole unit
               + 2ull * 2 * block_tiles * d_tiles * weight_tile_bytes          // gate / up, two blocks
               + 2ull * block_tiles * d_tiles * weight_tile_bytes              // down, two blocks
               + 1ull * unit_tiles * d_tiles * BF16_TILE_BYTES                 // x tiles
               + 1ull * unit_tiles * block_tiles * BF16_TILE_BYTES             // hidden
               + 1ull * unit_tiles * d_tiles * FP32_TILE_BYTES                 // partials
               + 2ull * d_tiles * BF16_TILE_BYTES                              // output rows
               + plan_bytes + routing_bytes + row_ids_bytes(unit_tiles) + queue_bytes(num_cores);
    };
    const uint32_t base = device->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1);
    const uint32_t size = device->l1_size_per_core();
    const uint64_t top = device->allocator()->get_bank_size(tt::tt_metal::BufferType::L1_SMALL) + L1_RESERVE;
    const uint64_t pinned = size > base + top ? size - base - top : 0;
    const uint64_t usable = op.l1_budget > 0 ? std::min<uint64_t>(pinned, op.l1_budget) : pinned;
    UnitPlan plan;
    plan.budget = usable > L1_MARGIN ? usable - L1_MARGIN : 0;
    plan.unit_tiles = MAX_UNIT_TILES;
    while (plan.unit_tiles > 0 && footprint(plan.unit_tiles) > plan.budget) {
        --plan.unit_tiles;
    }
    plan.cb_bytes = plan.unit_tiles > 0 ? footprint(plan.unit_tiles) : 0;
    return plan;
}

}  // namespace

uint32_t PerCoreRoutedExpertFfnProgramFactory::cb_bytes(
    const PerCoreRoutedExpertFfnParams& op, const PerCoreRoutedExpertFfnInputs& t) {
    return static_cast<uint32_t>(plan_units(op, t).cb_bytes);
}

uint32_t PerCoreRoutedExpertFfnProgramFactory::unit_tiles(
    const PerCoreRoutedExpertFfnParams& op, const PerCoreRoutedExpertFfnInputs& t) {
    return plan_units(op, t).unit_tiles;
}

uint32_t PerCoreRoutedExpertFfnProgramFactory::l1_free_bytes(const PerCoreRoutedExpertFfnInputs& t) {
    auto* device = t.x.device();
    const uint32_t base = device->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1);
    const std::optional<tt::tt_metal::DeviceAddr> lowest = device->lowest_occupied_compute_l1_address();
    const uint32_t ceiling = lowest.has_value() ? static_cast<uint32_t>(*lowest) : device->l1_size_per_core();
    return ceiling > base ? ceiling - base : 0;
}

tt::tt_metal::ProgramDescriptor PerCoreRoutedExpertFfnProgramFactory::create_descriptor(
    const PerCoreRoutedExpertFfnParams& op, const PerCoreRoutedExpertFfnInputs& t, ttnn::Tensor& output) {
    tt::tt_metal::ProgramDescriptor desc;
    auto* device = t.x.device();

    const auto& gate_shape = t.gate_proj.padded_shape();
    const uint32_t num_experts = gate_shape[0];
    const uint32_t d = gate_shape[-2];
    const uint32_t hidden = t.down_proj.padded_shape()[1];
    const uint32_t d_tiles = d / TILE;
    const uint32_t hidden_tiles = hidden / TILE;
    const uint32_t num_global_experts = t.counts.logical_shape()[-1];
    const uint32_t x_head_rows = t.x.logical_shape().volume() / d;  // rows in x; the rest are x_tail's
    const uint32_t x_rows = x_head_rows + (t.x_tail.has_value() ? t.x_tail->logical_shape().volume() / d : 0);
    const uint32_t out_rows = output.logical_shape().volume() / d;
    const uint32_t row_index_bytes = t.x_row_index.logical_shape()[-1] * 4;

    // Hidden tiles per weight block (even: the gate / up matmul fills dest with two hidden tiles' gate and up tiles at
    // a time). Down output tiles per dest acquire: up to 4 (fp32 dest, half sync).
    const uint32_t block_tiles = gate_shape[3] / TILE;
    const uint32_t down_pack_tiles = d_tiles % 4 == 0 ? 4 : (d_tiles % 2 == 0 ? 2 : 1);

    const tt::DataFormat weight_format = tt::tt_metal::datatype_to_dataformat_converter(t.gate_proj.dtype());
    const uint32_t weight_tile_bytes = tt::tile_size(weight_format);

    // Routing scratch: counts [G], offsets [G], ids [E], then per local expert rows, first row, row tiles; then the
    // core's work queue box (2 records) and team scratch (kernels/expert_team.hpp: inbox, forward source, done words).
    const uint32_t routing_stride = tt::round_up(std::max(num_global_experts, num_experts) * 4, 64);
    const uint32_t routing_bytes = 6 * routing_stride + 256;

    const auto grid = device->compute_with_storage_grid_size();
    const uint32_t num_cores = grid.x * grid.y;
    // teams of the cores past the dealer (core 0); one core alone: no dealer, a team of one
    const uint32_t team_size = num_cores > TEAM_SIZE && weight_tile_bytes >= BF16_TILE_BYTES ? TEAM_SIZE : 1;
    const uint32_t num_teams = num_cores > 1 ? (num_cores - 1) / team_size : 1;

    // Row tiles per unit: the most (up to MAX_UNIT_TILES) whose circular buffers fit the pinned L1 budget.
    const UnitPlan plan = plan_units(op, t);
    const uint32_t unit_tiles = plan.unit_tiles;
    const uint64_t l1_budget = plan.budget;
    TT_FATAL(
        unit_tiles > 0,
        "per_core_routed_expert_moe: one expert's blocks (d {}, hidden block {} tiles) do not fit in a core's L1 ({} "
        "B); "
        "use unified_routed_expert_moe (all cores on one expert) for experts this large",
        d,
        block_tiles,
        l1_budget);

    const CoreRangeSet cores(CoreRange(CoreCoord(0, 0), CoreCoord(grid.x - 1, grid.y - 1)));
    const uint32_t sem_gu_ready = ttnn::experimental::ccl::add_semaphore_descriptor(desc, cores);
    const uint32_t sem_dn_ready = ttnn::experimental::ccl::add_semaphore_descriptor(desc, cores);
    const uint32_t sem_fwd = ttnn::experimental::ccl::add_semaphore_descriptor(desc, cores);
    const uint32_t sem_ack = ttnn::experimental::ccl::add_semaphore_descriptor(desc, cores);
    // every core's NoC x | y << 16 in the kernels' row-major order (logical index y * grid.x + x)
    std::vector<uint32_t> core_xy;
    for (uint32_t y = 0; y < grid.y; ++y) {
        for (uint32_t x = 0; x < grid.x; ++x) {
            const CoreCoord w = device->worker_core_from_logical_core(CoreCoord(x, y));
            core_xy.push_back(static_cast<uint32_t>(w.x) | (static_cast<uint32_t>(w.y) << 16));
        }
    }
    const auto add_cb = [&](uint32_t index, uint32_t pages, tt::DataFormat format, uint32_t page_size) {
        desc.cbs.push_back(CBDescriptor{
            .total_size = pages * page_size,
            .core_ranges = cores,
            .format_descriptors = {{CBFormatDescriptor{
                .buffer_index = static_cast<uint8_t>(index), .data_format = format, .page_size = page_size}}},
        });
    };
    // x rows for a whole unit: the reader reads the next unit's rows (gathered, latency-bound) while this unit computes
    add_cb(CB_X_RM, std::max(2u, unit_tiles) * d_tiles, tt::DataFormat::Float16_b, BF16_TILE_BYTES);
    add_cb(CB_GATE_UP, 2 * 2 * block_tiles * d_tiles, weight_format, weight_tile_bytes);
    add_cb(CB_DOWN, 2 * block_tiles * d_tiles, weight_format, weight_tile_bytes);
    add_cb(CB_X, unit_tiles * d_tiles, tt::DataFormat::Float16_b, BF16_TILE_BYTES);
    add_cb(CB_HIDDEN, unit_tiles * block_tiles, tt::DataFormat::Float16_b, BF16_TILE_BYTES);
    add_cb(CB_PARTIAL, unit_tiles * d_tiles, tt::DataFormat::Float32, FP32_TILE_BYTES);
    add_cb(CB_OUT, 2 * d_tiles, tt::DataFormat::Float16_b, BF16_TILE_BYTES);
    add_cb(CB_PLAN, UNIT_PAGES, tt::DataFormat::UInt32, UNIT_PAGE_BYTES);
    add_cb(CB_PLAN_WRITER, UNIT_PAGES, tt::DataFormat::UInt32, UNIT_PAGE_BYTES);
    add_cb(CB_QUEUE, 1, tt::DataFormat::UInt32, queue_bytes(num_cores));
    const CoreCoord dealer_core = device->worker_core_from_logical_core(CoreCoord(0, 0));
    add_cb(CB_ROUTING, 1, tt::DataFormat::UInt32, routing_bytes);
    add_cb(CB_ROW_IDS, 1, tt::DataFormat::UInt32, row_ids_bytes(unit_tiles));

    KernelDescriptor::NamedCompileTimeArgs named_args = {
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
        {"row_index_bytes", row_index_bytes},
        {"weight_tile_bytes", weight_tile_bytes},
        {"routing_stride", routing_stride},
        {"team_size", team_size},
        {"num_teams", num_teams},
        {"sem_gu_ready", sem_gu_ready},
        {"sem_dn_ready", sem_dn_ready},
        {"sem_fwd", sem_fwd},
        {"sem_ack", sem_ack},
    };
    // the activation (common/kernels/expert_activation.hpp; RoutedExpertActivation's codes are its kinds) with its
    // default constants
    const uint32_t activation = static_cast<uint32_t>(op.activation);
    named_args.emplace_back(kExpertActivationArgName, activation);
    named_args.emplace_back("glu_approx", op.approx_activation ? 1u : 0u);
    for (const auto& arg : expert_activation_constant_args(default_expert_activation(activation))) {
        named_args.push_back(arg);
    }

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
          t.x_row_index.buffer(),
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
    reader_args.push_back(t.x_row_index.buffer());
    // without x_tail its slot holds x (never read past x's rows)
    reader_args.push_back(t.x_tail.has_value() ? t.x_tail->buffer() : t.x.buffer());
    for (const uint32_t xy : core_xy) {
        reader_args.push_back(xy);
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
    for (const uint32_t xy : core_xy) {
        writer_args.push_back(xy);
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
