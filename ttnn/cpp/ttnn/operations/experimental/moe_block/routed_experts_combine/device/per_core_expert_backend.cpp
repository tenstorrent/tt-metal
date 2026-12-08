// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "per_core_expert_backend.hpp"

#include <algorithm>

#include <fmt/format.h>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt_stl/assert.hpp>

#include "routed_experts_combine_device_operation_types.hpp"
#include "ttnn/operations/experimental/moe_block/common/moe_block_config.hpp"
#include "ttnn/operations/experimental/moe_block/common/moe_block_resources.hpp"

namespace ttnn::operations::experimental::moe_block::routed_experts_combine {

namespace pc = per_core_routed_expert;
using tt::tt_metal::CoreCoord;

namespace {
// its address sources (source_addresses' order): the reader's 7 address args, then the writer's down weights
enum PerCoreSource : uint32_t { X, Counts, Gids, Regions, Gate, Up, TokenIndex, Down, Count };
}  // namespace

PerCoreExpertBackend::PerCoreExpertBackend(
    MoEBlockResources& resources, uint32_t max_tokens_per_expert, const PerCoreBackendOptions& o) :
    options_(o) {
    const auto& dims = resources.dims();
    const uint32_t N = resources.topology().num_chips();
    const uint32_t d = dims.routed_width(), hidden = dims.routed_expert_hidden_dim;
    TT_FATAL(dims.num_experts % N == 0, "routed_experts_combine: {} experts over {} chips", dims.num_experts, N);
    TT_FATAL(d % 32 == 0 && hidden % 64 == 0, "routed_experts_combine per-core: d {}, hidden {}", d, hidden);
    TT_FATAL(o.ring_slots > 0, "routed_experts_combine per-core: ring_slots 0");
    const auto& act = dims.routed_expert_activation;
    const bool oai = act.kind == ExpertActivationKind::SwigluOai;
    TT_FATAL(
        act.kind == ExpertActivationKind::Silu ||
            (oai && act.limit.value_or(7.0f) == 7.0f && act.alpha.value_or(1.702f) == 1.702f),
        "routed_experts_combine per-core: the per-core expert runs SiLU or swiglu_oai (limit 7, alpha 1.702)");
    op_.max_rows_per_expert = (max_tokens_per_expert + 31) / 32 * 32;
    op_.activation = oai ? pc::RoutedExpertActivation::SwiGluOai : pc::RoutedExpertActivation::Silu;
    op_.x_indexed = true;  // (x row of output row r: token_index[r])
    op_.math_fidelity = tt::tt_metal::MathFidelity::HiFi2;
    op_.hidden_offset = 0;
    op_.hidden_size = hidden;

    // the cores: the grid less every chip's port cores and combine_cores more (row-major), left to the combine
    const auto grid = resources.mesh_device().compute_with_storage_grid_size();
    const auto& ports = resources.ports();
    auto is_port = [&](uint32_t x, uint32_t y) {
        return std::any_of(
            ports.begin(), ports.end(), [&](const auto& kv) { return kv.second.x == x && kv.second.y == y; });
    };
    uint32_t left = o.combine_cores ? o.combine_cores : 16;
    for (uint32_t y = 0; y < grid.y; ++y) {
        for (uint32_t x = 0; x < grid.x; ++x) {
            if (is_port(x, y)) {
                continue;
            }
            if (left > 0) {
                --left;
            } else {
                cores_.emplace_back(x, y);
            }
        }
    }
    TT_FATAL(!cores_.empty(), "routed_experts_combine per-core: no core left for the experts");
    shape_ = pc::PerCoreExpertShape{
        .num_experts = dims.num_experts / N,
        .num_global_experts = dims.num_experts,
        .d_tiles = d / 32,
        .hidden_tiles = hidden / 32,
        .block_tiles = (hidden / 32) % 4 == 0 ? 4u : 2u,
        .weight_tile_bytes = 32 * 32 * 2,
        .max_tiles_per_expert = op_.max_rows_per_expert / 32,
        .num_cores = static_cast<uint32_t>(cores_.size())};
    unit_tiles_ = shape_.fit_unit_tiles(UINT64_MAX);
}

uint32_t PerCoreExpertBackend::arena_bytes() const {
    return static_cast<uint32_t>((shape_.footprint(unit_tiles_) + 63) / 64 * 64);
}

bool PerCoreExpertBackend::fit_arena(tt::tt_metal::distributed::MeshDevice& /*mesh_device*/, uint32_t arena_bytes) {
    const uint32_t u = shape_.fit_unit_tiles(arena_bytes);
    TT_FATAL(u > 0, "routed_experts_combine per-core: one unit does not fit the arena ({} KB)", arena_bytes >> 10);
    unit_tiles_ = u;
    return true;
}

std::shared_ptr<const ExpertBackend> PerCoreExpertBackend::with_combine(MoEBlockResources& /*resources*/) const {
    return std::make_shared<PerCoreExpertBackend>(*this);
}

uint32_t PerCoreExpertBackend::num_sources() const { return PerCoreSource::Count; }

std::vector<uint32_t> PerCoreExpertBackend::source_addresses(const RoutedExpertsCombineInputs& t) const {
    auto a = [](const Tensor& x) { return static_cast<uint32_t>(x.buffer()->address()); };
    const auto& f = t.flat;
    const auto& w = t.per_core;
    return {
        a(f.x), a(f.counts), a(f.global_expert_ids), a(f.regions), a(*w.gate), a(*w.up), a(*f.token_index), a(*w.down)};
}

BackendProgramHandles PerCoreExpertBackend::add_program(
    tt::tt_metal::ProgramDescriptor& program,
    tt::tt_metal::distributed::MeshDevice& /*mesh_device*/,
    const RoutedExpertsCombineInputs& t) const {
    const auto& f = t.flat;
    const pc::PerCoreRoutedExpertFfnInputs io{
        .x = f.x,
        .gate_proj = *t.per_core.gate,
        .up_proj = *t.per_core.up,
        .down_proj = *t.per_core.down,
        .counts = f.counts,
        .global_expert_idx_table = f.global_expert_ids,
        .expert_region_offsets = f.regions,
        .output = t.table,  // (the writer's accessor: the hand-off table)
        .x_row_index = f.token_index};
    const auto k = pc::add_per_core_expert_program(
        program,
        op_,
        io,
        pc::PerCoreExpertFragment{.cores = cores_, .unit_tiles = unit_tiles_, .arena = f.arena.buffer()});
    BackendProgramHandles h;
    for (const auto& c : cores_) {
        for (uint32_t s = X; s <= TokenIndex; ++s) {
            h.patches.push_back({k.reader, c, s, s, 0});
        }
        h.patches.push_back({k.writer, c, 0, Down, 0});
        h.y_writers.emplace_back(k.writer, c);
    }
    h.y_widx_arg = 1;
    h.y_report_arg = pc::kPerCoreWriterReportArg;
    return h;
}

void PerCoreExpertBackend::set_report(
    tt::tt_metal::ProgramDescriptor& program, const BackendProgramHandles& handles, const HandoffReport& report) const {
    TT_FATAL(report.l1_args.size() <= combine_handoff::kL1Args, "routed_experts_combine per-core: hand-off args");
    for (uint32_t i = 0; i < handles.y_writers.size(); ++i) {
        const auto& [kernel, core] = handles.y_writers[i];
        for (auto& [c, a] : program.kernels[kernel].runtime_args) {
            if (c != core) {
                continue;
            }
            a[handles.y_widx_arg] = i;
            const uint32_t r = handles.y_report_arg;
            a[r + combine_handoff::kReportCollectorX] = report.collector.x;
            a[r + combine_handoff::kReportCollectorY] = report.collector.y;
            a[r + combine_handoff::kReportCounts] = report.counts_addr;
            std::copy(report.l1_args.begin(), report.l1_args.end(), a.begin() + r + combine_handoff::kReportArgs);
            a[r + combine_handoff::kReportArgs + combine_handoff::kArgTrailerWriters] =
                static_cast<uint32_t>(handles.y_writers.size());
        }
    }
}

void PerCoreExpertBackend::check_inputs(const RoutedExpertsCombineInputs& t) const {
    const auto& w = t.per_core;
    TT_FATAL(
        w.gate && w.up && w.down && t.flat.token_index,
        "routed_experts_combine per-core: weights / token_index missing");
    const uint32_t E = shape_.num_experts, d = shape_.d_tiles * 32, H = op_.hidden_size;
    for (const auto* x : {&*w.gate, &*w.up, &*w.down}) {
        TT_FATAL(
            x->dtype() == DataType::BFLOAT16 && x->layout() == Layout::TILE,
            "routed_experts_combine per-core: bf16 tile weights");
    }
    TT_FATAL(
        w.gate->logical_shape() == ttnn::Shape({E, d, H}) && w.up->logical_shape() == ttnn::Shape({E, d, H}) &&
            w.down->logical_shape() == ttnn::Shape({E, H, d}),
        "routed_experts_combine per-core: gate / up [{}, {}, {}], down [{}, {}, {}]",
        E,
        d,
        H,
        E,
        H,
        d);
}

ttsl::hash::hash_t PerCoreExpertBackend::hash(const RoutedExpertsCombineInputs& t) const {
    const auto& f = t.flat;
    const auto& w = t.per_core;
    return ttsl::hash::hash_objects_with_default_seed(
        op_.max_rows_per_expert,
        options_.ring_slots,
        options_.combine_cores,
        unit_tiles_,
        static_cast<uint32_t>(op_.activation),
        f.x.tensor_spec(),
        f.counts.tensor_spec(),
        f.regions.tensor_spec(),
        f.global_expert_ids.tensor_spec(),
        f.token_index->tensor_spec(),
        f.arena.tensor_spec(),
        w.gate->tensor_spec(),
        w.up->tensor_spec(),
        w.down->tensor_spec());
}

std::vector<uint32_t> PerCoreExpertBackend::request_key(
    uint32_t max_tokens_per_expert, const PerCoreBackendOptions& o) {
    return {0xC07Eu, (max_tokens_per_expert + 31) / 32 * 32, o.ring_slots, o.combine_cores};
}

std::vector<uint32_t> PerCoreExpertBackend::request_key() const {
    return request_key(op_.max_rows_per_expert, options_);
}

std::string PerCoreExpertBackend::str() const {
    return fmt::format(
        "per-core (m {}, {} cores, {} row tiles a unit, rings of {})",
        op_.max_rows_per_expert,
        cores_.size(),
        unit_tiles_,
        options_.ring_slots);
}

}  // namespace ttnn::operations::experimental::moe_block::routed_experts_combine
