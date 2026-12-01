// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sparse_dispatch_2d.hpp"
#include <tracy/Tracy.hpp>

#include <algorithm>
#include <cstdlib>
#include <set>
#include <memory>
#include <string>
#include <vector>

#include "device/sparse_dispatch_2d_device_operation.hpp"
#include "device/sparse_dispatch_2d_plan.hpp"
#include "ttnn/operations/experimental/moe_block/common/l1_budget.hpp"

namespace ttnn::operations::experimental::moe_block::sparse_dispatch_2d {

namespace sparse_dispatch_2d_detail {

// What every call needs from the resources, computed once: the plan and port cores (shared with the cached program's
// attributes) and the port cores' semaphore words.
struct State {
    std::shared_ptr<const SparseDispatch2dPorts> ports;
    Tensor sems;
};

const State& state_of(MoEBlockResources& resources) {
    return resources.plan<State>("sparse_dispatch_2d/ports", [&] {
        auto ports = std::make_shared<const SparseDispatch2dPorts>(
            SparseDispatch2dPorts{.plan = resources.mesh_plan(), .cores = resources.ports()});
        // (every chip's port cells: the words sit at one address on all of them, so a port addresses its peer's)
        const Tensor& sems = resources.persistent_words(
            "sparse_dispatch_2d/ports/sems", CoreRangeSet(port_cell_ranges(ports->cores)), SEM_WORDS);
        return State{.ports = std::move(ports), .sems = sems};
    });
}

// The ports on the cores a flat plan leaves free (a preload's dispatch), keyed by those cores.
const State& state_off_flat(MoEBlockResources& resources, const flat_routed_expert::FlatRoutedExpertPlan& fp) {
    const auto grid = resources.mesh_device().compute_with_storage_grid_size();
    const auto taken = fp.arena_cores();
    std::vector<tt::tt_metal::CoreCoord> free;
    std::string key = "sparse_dispatch_2d/ports_off_flat";
    for (uint32_t y = 0; y < grid.y; ++y) {
        for (uint32_t x = 0; x < grid.x; ++x) {
            if (std::none_of(taken.begin(), taken.end(), [&](const auto& c) { return c.x == x && c.y == y; })) {
                free.emplace_back(x, y);
                key += "/" + std::to_string(x) + "," + std::to_string(y);
            }
        }
    }
    return resources.plan<State>(key, [&] {
        auto ports = std::make_shared<const SparseDispatch2dPorts>(
            SparseDispatch2dPorts{.plan = resources.mesh_plan(), .cores = resources.ports(free)});
        const Tensor& sems =
            resources.persistent_words(key + "/sems", CoreRangeSet(port_cell_ranges(ports->cores)), SEM_WORDS);
        return State{.ports = std::move(ports), .sems = sems};
    });
}

}  // namespace sparse_dispatch_2d_detail

std::vector<uint32_t> preload_skip_cores(MoEBlockResources& resources) {
    if (const char* e = std::getenv("SPARSE_DISPATCH_PRELOAD_OFF_FLAT"); e && *e && *e != '0') {
        return {};
    }
    std::set<uint32_t> cores;
    for (const auto& [key, core] : sparse_dispatch_2d_detail::state_of(resources).ports->cores) {
        cores.insert((static_cast<uint32_t>(core.x) << 8) | static_cast<uint32_t>(core.y));
    }
    return {cores.begin(), cores.end()};
}

uint32_t dispatch_group(const MoEBlockResources& resources) {
    const auto l1 = block_l1_plan(resources);
    return l1 ? l1->dispatch_group : kGroups.back();
}

Tensor sparse_dispatch_2d(
    const Tensor& xbuf,
    const Tensor& route,
    MoEBlockResources& resources,
    const std::optional<Tensor>& arena) {
    ZoneScopedN("sparse_dispatch_2d: entry");
    using namespace sparse_dispatch_2d_detail;
    const State& state = state_of(resources);
    const uint32_t row_bytes = xbuf.buffer()->aligned_page_size();
    const SparseDispatch2dParams params{
        .plan_key = resources.plan_key(),
        .group = dispatch_group(resources),
        .manifest_batch = kManifestBatch,
        .pack = default_pack(row_bytes, resources.fabric_max_payload_bytes()),
        .ports = state.ports,
    };
    return ttnn::prim::moe_block_sparse_dispatch_2d(xbuf, route, state.sems, params, arena);
}

Tensor sparse_dispatch_2d_with_preload(
    const Tensor& xbuf,
    const Tensor& route,
    MoEBlockResources& resources,
    const Tensor& arena,
    const flat_routed_expert::FlatRoutedExpertConfig& preload_config,
    const std::shared_ptr<const flat_routed_expert::FlatRoutedExpertPlan>& preload_plan,
    const flat_routed_expert::FlatRoutedExpertInputs& preload) {
    ZoneScopedN("sparse_dispatch_2d: entry (preload)");
    using namespace sparse_dispatch_2d_detail;
    TT_FATAL(preload_config.layout.preload_only, "sparse_dispatch_2d: the preload config must be preload_only");
    // (ports on their own cores when the preload skips them, else on the cores the flat plan leaves free)
    const State& state =
        preload_config.layout.preload_skip.empty() ? state_off_flat(resources, *preload_plan) : state_of(resources);
    const uint32_t row_bytes = xbuf.buffer()->aligned_page_size();
    SparseDispatch2dParams params{
        .plan_key = resources.plan_key(),
        .group = dispatch_group(resources),
        .manifest_batch = kManifestBatch,
        .pack = default_pack(row_bytes, resources.fabric_max_payload_bytes()),
        .ports = state.ports,
    };
    params.preload_config = preload_config;
    params.preload_plan = preload_plan;
    return ttnn::prim::moe_block_sparse_dispatch_2d(xbuf, route, state.sems, params, arena, preload);
}

}  // namespace ttnn::operations::experimental::moe_block::sparse_dispatch_2d
