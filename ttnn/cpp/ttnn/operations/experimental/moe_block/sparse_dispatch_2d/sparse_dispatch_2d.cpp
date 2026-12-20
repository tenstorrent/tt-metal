// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sparse_dispatch_2d.hpp"
#include <tracy/Tracy.hpp>

#include <memory>

#include "device/sparse_dispatch_2d_device_operation.hpp"
#include "device/sparse_dispatch_2d_plan.hpp"
#include "ttnn/operations/experimental/moe_block/common/l1_budget.hpp"

namespace ttnn::operations::experimental::moe_block::sparse_dispatch_2d {

namespace sparse_dispatch_2d_detail {

// The cached program shares the port plan. The resources own the semaphores and packed pages.
struct State {
    std::shared_ptr<const SparseDispatch2dPorts> ports;
    Tensor sems;
    Tensor packed;
};

const State& state_of(MoEBlockResources& resources) {
    return resources.plan<State>("sparse_dispatch_2d/ports", [&] {
        auto ports = std::make_shared<const SparseDispatch2dPorts>(
            SparseDispatch2dPorts{.plan = resources.mesh_plan(), .cores = resources.ports()});
        // (every chip's port cells: the words sit at one address on all of them, so a port addresses its peer's)
        const Tensor& sems = resources.persistent_words(
            "sparse_dispatch_2d/ports/sems", CoreRangeSet(port_cell_ranges(ports->cores)), SEM_WORDS);
        // One word-aligned page per global slot, shared across layers and trace replays.
        const uint32_t words = packed_expert_rows::row_bytes(resources.dims().routed_width()) / sizeof(uint32_t);
        const tt::tt_metal::TensorSpec spec(
            ttnn::Shape({1, 1, resources.config().split_tokens(), words}),
            tt::tt_metal::TensorLayout(
                DataType::UINT32, tt::tt_metal::PageConfig(Layout::ROW_MAJOR), DRAM_MEMORY_CONFIG));
        const Tensor& packed = resources.persistent_tensor("sparse_dispatch_2d/packed", spec);
        return State{.ports = std::move(ports), .sems = sems, .packed = packed};
    });
}

}  // namespace sparse_dispatch_2d_detail

uint32_t dispatch_group(const MoEBlockResources& resources) {
    const auto l1 = block_l1_plan(resources);
    return l1 ? l1->dispatch_group : kGroups.back();
}

PackedExpertRows sparse_dispatch_2d(
    const Tensor& xbuf, const Tensor& route, MoEBlockResources& resources, const Tensor& arena) {
    ZoneScopedN("sparse_dispatch_2d: entry");
    using namespace sparse_dispatch_2d_detail;
    const State& state = state_of(resources);
    SparseDispatch2dParams params{
        .plan_key = resources.plan_key(),
        .group = dispatch_group(resources),
        .ports = state.ports,
    };
    const auto chips = state.ports->plan.topo.num_chips();
    const uint32_t rows = resources.config().split_tokens() / chips;
    // Each launch drains its relays before the next one reuses the same L1 pages.
    // All passes populate disjoint rows of the same resource-owned DRAM tensor.
    do {
        ttnn::prim::moe_block_sparse_dispatch_2d(xbuf, route, state.sems, state.packed, params, arena);
        params.row_offset += sparse_dispatch_2d_layout::codec::rows_per_pass(chips, rows - params.row_offset);
    } while (params.row_offset < rows);
    return {state.packed};
}

}  // namespace ttnn::operations::experimental::moe_block::sparse_dispatch_2d
