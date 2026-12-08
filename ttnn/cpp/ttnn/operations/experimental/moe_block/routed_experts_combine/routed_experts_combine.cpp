// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "routed_experts_combine.hpp"
#include <tracy/Tracy.hpp>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt_stl/assert.hpp>

#include "device/flat_expert_backend.hpp"
#include "device/per_core_expert_backend.hpp"
#include "device/routed_experts_combine_device_operation.hpp"
#include "ttnn/operations/experimental/moe_block/common/l1_budget.hpp"
#include "ttnn/operations/experimental/moe_block/common/moe_block_resources.hpp"
#include "ttnn/operations/experimental/moe_block/flat_routed_expert/flat_routed_expert.hpp"
#include "ttnn/operations/experimental/moe_block/sparse_dispatch_2d/device/sparse_dispatch_2d_plan.hpp"
#include "ttnn/operations/experimental/moe_block/sparse_dispatch_2d/sparse_dispatch_2d.hpp"
#include "ttnn/tensor/tensor_ops.hpp"

namespace ttnn::operations::experimental::moe_block::routed_experts_combine {

namespace routed_experts_combine_detail {

using tt::tt_metal::CoreCoord;
namespace fre = flat_routed_expert;

// What one resources object keeps for the combine across calls: the plans, the persistent tensors, the arena's spec.
struct CombineState {
    std::vector<uint32_t> request;  // what the caller asked of the backend (ExpertBackend::request_key)
    CombineConfig combine;
    std::shared_ptr<const ExpertBackend> backend;  // the program's (with the combine overlap)
    std::vector<CoreCoord> free_cores;
    ExpertHandoff handoff;
    std::shared_ptr<const CombinePlan> plan;
    ttnn::Tensor out, bar, hcache;
    std::optional<ttnn::Tensor> lut;
    std::optional<tt::tt_metal::TensorSpec> arena_spec;
    std::optional<ttnn::Tensor> y;  // the backend's y (never written with the L1 hand-off)
    uint32_t rows_cap = 0;
};

tt::tt_metal::TensorSpec rm_spec(const ttnn::Shape& shape, DataType dt, const MemoryConfig& mc) {
    return tt::tt_metal::TensorSpec(
        shape, tt::tt_metal::TensorLayout(dt, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), mc));
}

// L1 a core the block's own programs that run while its arena is allocated take for static circular buffers: the
// expert backend's only (the head's and the dispatch's CBs are in the arena - MoEBlock passes it to both; the row group
// sizes the dispatch's arena region, not a static CB).
uint32_t static_cb_bytes(MoEBlockResources& /*res*/, const ExpertBackend& backend, uint32_t /*group*/) {
    return align64(backend.static_l1_bytes());
}

// The cores the expert backend leaves free, row-major.
std::vector<CoreCoord> free_cores_of(MoEBlockResources& res, const ExpertBackend& backend) {
    const auto grid = res.mesh_device().compute_with_storage_grid_size();
    const auto taken = backend.cores();
    std::vector<CoreCoord> out;
    for (uint32_t y = 0; y < grid.y; ++y) {
        for (uint32_t x = 0; x < grid.x; ++x) {
            if (std::none_of(taken.begin(), taken.end(), [&](const CoreCoord& c) { return c.x == x && c.y == y; })) {
                out.emplace_back(x, y);
            }
        }
    }
    return out;
}

// The block's L1 plan's group and head ports when the resources hold one, else the dispatch's own default and none.
std::pair<uint32_t, uint32_t> block_group_and_head_port(const MoEBlockResources& res) {
    const auto l1 = block_l1_plan(res);
    return {sparse_dispatch_2d::dispatch_group(res), l1 ? l1->head_port_cb : 0u};
}

std::shared_ptr<FlatExpertBackend> flat_backend(
    MoEBlockResources& res, uint32_t m, const fre::FlatLayoutOptions& layout) {
    return std::make_shared<FlatExpertBackend>(res, res.mesh_device(), m, layout);
}

}  // namespace routed_experts_combine_detail

CombineL1Plan plan_combine_l1_for_backend(
    MoEBlockResources& res,
    std::shared_ptr<ExpertBackend> backend,
    const CombineConfig& combine,
    uint32_t group,
    uint32_t head_port_cb) {
    using namespace routed_experts_combine_detail;
    auto& mesh = res.mesh_device();
    const auto& cfg = res.config();
    const uint32_t N = res.topology().num_chips();
    TT_FATAL(cfg.split_tokens() % N == 0, "routed_experts_combine: chunk {} over {} chips", cfg.split_tokens(), N);
    // The backend as the caller gave it when its plan fits the arena the combine gets, else with that arena as its
    // budget (ExpertBackend::fit_arena: the plan fits it) - a smaller plan leaves the arena at least as large, so the
    // fitted plan still fits.
    CombineL1Plan out;
    out.arena_bytes = combine.arena_bytes;
    for (uint32_t i = 0; i < 4; ++i) {
        out.static_bytes = static_cb_bytes(res, *backend, group);
        if (combine.arena_bytes == 0) {  // (the largest free L1 block less what stays below the arena)
            const uint32_t reserve = exchange_arena_reserve(std::max(out.static_bytes, head_port_cb));
            const auto stats = mesh.allocator()->get_statistics(tt::tt_metal::BufferType::L1);
            out.arena_bytes = exchange_arena_bytes(static_cast<uint32_t>(stats.largest_free_block_bytes), reserve);
        }
        if (backend->arena_bytes() <= out.arena_bytes || i + 1 == 4 || !backend->fit_arena(mesh, out.arena_bytes)) {
            break;  // (a caller's own budget is kept: checked below)
        }
    }
    TT_FATAL(
        out.arena_bytes >= backend->arena_bytes(),
        "routed_experts_combine: the arena {} KB < the expert backend's ({}) {} KB",
        out.arena_bytes >> 10,
        backend->str(),
        backend->arena_bytes() >> 10);
    out.free_cores = free_cores_of(res, *backend);
    CombinePlanInputs in;
    in.home_tokens = cfg.split_tokens() / N;
    in.row_elements = res.dims().routed_width();
    in.free_cores = out.free_cores;
    in.accumulator_count = combine.accumulator_count;
    in.mode = combine.mode;
    in.depth = combine.depth;
    in.landing = combine.landing;
    in.credit_batch = combine.credit_batch;
    in.arena_bytes = out.arena_bytes;
    if ((in.writer_ring_slots = backend->writer_ring_slots()) > 0) {
        in.ring_writers = static_cast<uint32_t>(backend->y_writers().size());
    }
    if (!combine.landing || landing_on_flat(*combine.landing)) {  // (the expert backend cores' free L1)
        in.backend_free = backend->free_l1(out.arena_bytes);
    }
    out.plan = make_combine_plan(mesh, res, in);
    out.backend = std::move(backend);
    return out;
}

CombineL1Plan plan_routed_experts_combine_l1(
    MoEBlockResources& res,
    uint32_t m,
    const flat_routed_expert::FlatLayoutOptions& layout,
    const CombineConfig& combine,
    uint32_t group,
    uint32_t head_port_cb) {
    auto backend = routed_experts_combine_detail::flat_backend(res, m, layout);
    auto out = plan_combine_l1_for_backend(res, backend, combine, group, head_port_cb);
    out.flat = backend->config();
    return out;
}

namespace routed_experts_combine_detail {

CombineState make_state(
    MoEBlockResources& res,
    std::shared_ptr<ExpertBackend> request,
    const CombineConfig& combine,
    uint32_t rows_cap,
    const std::string& tag = "routed_experts_combine") {
    auto& mesh = res.mesh_device();
    const uint32_t N = res.topology().num_chips();
    CombineState s;
    s.request = request->request_key();
    s.combine = combine;
    // (in the block: its L1 plan's dispatch group and the head's ports below the shared arena)
    const auto [group, head_port] = block_group_and_head_port(res);
    const CombineL1Plan l1 = plan_combine_l1_for_backend(res, std::move(request), combine, group, head_port);
    s.backend = l1.backend->with_combine(res);
    s.free_cores = l1.free_cores;
    s.handoff.writers = s.backend->y_writers();
    s.handoff.writer_ring_slots = s.backend->writer_ring_slots();
    s.plan = l1.plan;
    // (the program's backend leaves the same L1 free as the one the pool was carved from)
    TT_FATAL(
        !s.plan->landing_on_flat_expert_cores || s.backend->arena_layout() == l1.backend->arena_layout(),
        "routed_experts_combine: the expert backend's arena differs from the one the landing pool was planned on");
    const uint32_t S = s.plan->home_tokens, W = s.plan->row_elements;

    // the call's arena: every worker core, the combine's bytes, the writers' words, the kernels' args blocks (64 B
    // rows)
    const auto grid = mesh.compute_with_storage_grid_size();
    const uint32_t rows = l1.arena_bytes / 64 + kWriterWordsRows + kArgsRows;  // (+ the kernels' args blocks)
    const CoreRangeSet all(CoreRange({0, 0}, {grid.x - 1, grid.y - 1}));
    s.arena_spec = tt::tt_metal::TensorSpec(
        ttnn::Shape({static_cast<uint32_t>(grid.x * grid.y) * rows, 32}),
        tt::tt_metal::TensorLayout(
            DataType::BFLOAT16,
            tt::tt_metal::PageConfig(Layout::TILE),
            MemoryConfig(
                TensorMemoryLayout::HEIGHT_SHARDED,
                BufferType::L1,
                tt::tt_metal::ShardSpec(all, {rows, 32}, tt::tt_metal::ShardOrientation::ROW_MAJOR))));
    s.bar = res.persistent_words(tag + "/bar", all, 16);
    s.hcache = res.persistent_tensor(
        tag + "/hcache", rm_spec(ttnn::Shape({8, hcache_page_bytes(N) / 4}), DataType::UINT32, DRAM_MEMORY_CONFIG));
    s.out =
        res.persistent_tensor(tag + "/out", rm_spec(ttnn::Shape({1, 1, S, W}), DataType::BFLOAT16, DRAM_MEMORY_CONFIG));
    s.rows_cap = rows_cap;
    s.y =
        res.persistent_tensor(tag + "/y", rm_spec(ttnn::Shape({rows_cap, W}), DataType::BFLOAT16, DRAM_MEMORY_CONFIG));
    if (s.plan->per_chip_accumulator_table) {
        const auto& lut16 = s.plan->accumulator_table;
        std::vector<uint32_t> words((lut16.size() + 1) / 2, 0);
        for (size_t i = 0; i < lut16.size(); ++i) {
            words[i / 2] |= static_cast<uint32_t>(lut16[i]) << (16 * (i % 2));
        }
        const auto spec =
            rm_spec(ttnn::Shape({1, static_cast<uint32_t>(words.size())}), DataType::UINT32, DRAM_MEMORY_CONFIG);
        s.lut = res.plan<ttnn::Tensor>(tag + "/lut", [&] { return ttnn::Tensor::from_vector(words, spec, &mesh); });
    }
    return s;
}

// (the per-core backend's state apart from the flat one's: its own persistent tensors)
const CombineState& per_core_state(
    MoEBlockResources& res,
    uint32_t rows_cap,
    uint32_t m,
    const PerCoreBackendOptions& o,
    const CombineConfig& combine) {
    const auto& st = res.plan<CombineState>("routed_experts_combine/per_core_state", [&] {
        return make_state(
            res,
            std::make_shared<PerCoreExpertBackend>(res, m, o),
            combine,
            rows_cap,
            "routed_experts_combine/per_core");
    });
    TT_FATAL(
        st.combine == combine && st.request == PerCoreExpertBackend::request_key(m, o) && st.rows_cap == rows_cap,
        "routed_experts_combine: the resources' per-core combine was planned for another config");
    return st;
}

const CombineState& state(
    MoEBlockResources& res,
    uint32_t rows_cap,
    uint32_t m,
    const fre::FlatLayoutOptions& layout,
    const CombineConfig& combine) {
    // (planned once per resources: a cache hit does a lookup, the hash and the address patches)
    const auto& st = res.plan<CombineState>("routed_experts_combine/state", [&] {
        return make_state(res, flat_backend(res, m, layout), combine, rows_cap);
    });
    const auto key = FlatExpertBackend::request_key(m, layout);
    TT_FATAL(
        st.combine == combine && st.request == key && st.rows_cap == rows_cap,
        "routed_experts_combine: the resources' combine was planned for another config");
    return st;
}

ttnn::Tensor run(
    const CombineState& st,
    MoEBlockResources& resources,
    const CombineConfig& combine,
    const ttnn::Tensor& plan,
    const ttnn::Tensor& table,
    const std::optional<ttnn::Tensor>& arena,
    flat_routed_expert::FlatRoutedExpertInputs flat_inputs,
    PerCoreExpertWeights per_core) {
    auto& mesh = resources.mesh_device();
    // the call's arena: the block's shared one (the MoE head ran in it first), else one of our own for the call
    std::optional<ttnn::Tensor> own;
    if (arena) {
        const auto& mc = arena->memory_config();
        const auto& want = *st.arena_spec->memory_config().shard_spec();
        TT_FATAL(
            mc.buffer_type() == BufferType::L1 && mc.memory_layout() == TensorMemoryLayout::HEIGHT_SHARDED &&
                mc.shard_spec().has_value() && mc.shard_spec()->grid.contains(want.grid),
            "routed_experts_combine: the arena must be an L1 tensor height-sharded over every worker core");
        TT_FATAL(
            arena->buffer()->aligned_size_per_bank() >= want.shape[0] * 64,
            "routed_experts_combine: the arena holds {} B a core, the combine needs {} B",
            arena->buffer()->aligned_size_per_bank(),
            want.shape[0] * 64);
    } else {
        own = create_device_tensor(*st.arena_spec, &mesh);
    }
    flat_inputs.arena = arena ? *arena : *own;
    RoutedExpertsCombineParams params;
    params.combine = combine;
    params.S = st.plan->home_tokens;
    params.W = st.plan->row_elements;
    params.free_cores = st.free_cores;
    params.experts = st.handoff;
    params.plan_key = resources.plan_key();
    params.plan = st.plan;
    params.backend = st.backend;
    auto out = ttnn::prim::moe_block_routed_experts_combine(
        params,
        RoutedExpertsCombineInputs{
            .plan = plan,
            .table = table,
            .out = st.out,
            .bar = st.bar,
            .hcache = st.hcache,
            .lut = st.lut,
            .flat = std::move(flat_inputs),
            .per_core = std::move(per_core)});
    if (own) {
        own->deallocate(true);
    }
    return out;
}

}  // namespace routed_experts_combine_detail

tt::tt_metal::TensorSpec routed_experts_combine_arena_spec(
    MoEBlockResources& resources,
    uint32_t rows_cap,
    uint32_t max_tokens_per_expert,
    const flat_routed_expert::FlatLayoutOptions& layout,
    const CombineConfig& combine,
    uint32_t other_bytes) {
    using namespace routed_experts_combine_detail;
    const auto& st = state(resources, rows_cap, max_tokens_per_expert, layout, combine);
    const auto& sh = *st.arena_spec->memory_config().shard_spec();
    const uint32_t need = sh.shape[0] * 64;
    if (other_bytes <= need) {
        return *st.arena_spec;
    }
    const uint32_t rows = (other_bytes / 64 + 31) / 32 * 32;
    return tt::tt_metal::TensorSpec(
        ttnn::Shape({static_cast<uint32_t>(sh.grid.num_cores()) * rows, 32}),
        tt::tt_metal::TensorLayout(
            DataType::BFLOAT16,
            tt::tt_metal::PageConfig(Layout::TILE),
            MemoryConfig(
                TensorMemoryLayout::HEIGHT_SHARDED,
                BufferType::L1,
                tt::tt_metal::ShardSpec(sh.grid, {rows, 32}, tt::tt_metal::ShardOrientation::ROW_MAJOR))));
}

ttnn::Tensor routed_experts_combine(
    const ttnn::Tensor& dispatched,
    const ttnn::Tensor& counts,
    const ttnn::Tensor& regions,
    const ttnn::Tensor& token_index,
    const ttnn::Tensor& table,
    const ttnn::Tensor& plan,
    const ttnn::Tensor& global_expert_ids,
    const ttnn::Tensor& gate_up_weights,
    const ttnn::Tensor& down_weights,
    MoEBlockResources& resources,
    uint32_t max_tokens_per_expert,
    const std::optional<ttnn::Tensor>& arena,
    const flat_routed_expert::FlatLayoutOptions& layout,
    const CombineConfig& combine) {
    ZoneScopedN("routed_experts_combine: entry");
    using namespace routed_experts_combine_detail;
    const uint32_t rows_cap = table.logical_shape()[-2] * 32;
    const auto& st = state(resources, rows_cap, max_tokens_per_expert, layout, combine);
    const auto& flat = dynamic_cast<const FlatExpertBackend&>(*st.backend);
    return run(
        st,
        resources,
        combine,
        plan,
        table,
        arena,
        flat_routed_expert::FlatRoutedExpertInputs{
            .x = dispatched,
            .counts = counts,
            .regions = regions,
            .global_expert_ids = global_expert_ids,
            .gate_up_weights = gate_up_weights,
            .down_weights = down_weights,
            .done_words = flat.resources()->done_words,
            .arena = dispatched,  // (run: the call's arena)
            .words = flat.resources()->relay_words,
            .output = *st.y,
            .token_index = token_index},
        {});
}

ttnn::Tensor routed_experts_combine_per_core(
    const ttnn::Tensor& dispatched,
    const ttnn::Tensor& counts,
    const ttnn::Tensor& regions,
    const ttnn::Tensor& token_index,
    const ttnn::Tensor& table,
    const ttnn::Tensor& plan,
    const ttnn::Tensor& global_expert_ids,
    const ttnn::Tensor& gate_weights,
    const ttnn::Tensor& up_weights,
    const ttnn::Tensor& down_weights,
    MoEBlockResources& resources,
    uint32_t max_tokens_per_expert,
    const std::optional<ttnn::Tensor>& arena,
    const PerCoreBackendOptions& options,
    const CombineConfig& combine) {
    ZoneScopedN("routed_experts_combine_per_core: entry");
    using namespace routed_experts_combine_detail;
    const uint32_t rows_cap = table.logical_shape()[-2] * 32;
    // (the accumulators the MoE head planned: that many cores left to them by default)
    PerCoreBackendOptions o = options;
    if (o.combine_cores == 0 && combine.accumulator_count) {
        o.combine_cores = *combine.accumulator_count;
    }
    const auto& st = per_core_state(resources, rows_cap, max_tokens_per_expert, o, combine);
    // (flat carries the inputs both backends read; its flat-only tensors hold placeholders the per-core one never
    // reads)
    return run(
        st,
        resources,
        combine,
        plan,
        table,
        arena,
        flat_routed_expert::FlatRoutedExpertInputs{
            .x = dispatched,
            .counts = counts,
            .regions = regions,
            .global_expert_ids = global_expert_ids,
            .gate_up_weights = gate_weights,
            .down_weights = down_weights,
            .done_words = st.bar,
            .arena = dispatched,  // (run: the call's arena)
            .words = st.bar,
            .output = *st.y,
            .token_index = token_index},
        PerCoreExpertWeights{.gate = gate_weights, .up = up_weights, .down = down_weights});
}

}  // namespace ttnn::operations::experimental::moe_block::routed_experts_combine
