// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "moe_block_nanobind.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include "block/moe_block_arena.hpp"
#include "common/common_nanobind.hpp"
#include "common/moe_block_config.hpp"
#include "common/moe_block_resources.hpp"
#include "common/pinned_limit.hpp"
#include "flat_routed_expert/flat_routed_expert_nanobind.hpp"
#include "moe_head/moe_head_nanobind.hpp"
#include "moe_tail/moe_tail_nanobind.hpp"
#include "routed_experts_combine/routed_experts_combine_nanobind.hpp"
#include "sparse_dispatch_2d/sparse_dispatch_2d_nanobind.hpp"

namespace ttnn::operations::bringup::ds41::moe_block {

void bind_moe_block(nb::module_& experimental) {
    auto mod = experimental.def_submodule(
        "moe_block", "The MoE block's ops (prefill): head, dispatch, experts, combine, tail");
    bind_common(mod);
    moe_head::bind_moe_head(mod);
    sparse_dispatch_2d::bind_sparse_dispatch_2d(mod);
    flat_routed_expert::bind_flat_routed_expert(mod);
    routed_experts_combine::bind_routed_experts_combine(mod);
    moe_tail::bind_moe_tail(mod);

    // the routed-expert upload's pinned host memory limit (ttnn/ttnn/bringup/ds41/host/expert_upload.py)
    mod.def(
        "pinned_memory_limit",
        [](tt::tt_metal::distributed::MeshDevice* device) { return pinned_memory_limit(device); },
        nb::arg("device"),
        "tt-metal's pinned host memory cache limit (bytes) of this mesh device's environment (default 4 GiB, "
        "TT_METAL_PINNED_MEMORY_CACHE_LIMIT_BYTES).");
    mod.def(
        "set_pinned_memory_limit",
        [](tt::tt_metal::distributed::MeshDevice* device, size_t limit_bytes) {
            return set_pinned_memory_limit(device, limit_bytes);
        },
        nb::arg("device"),
        nb::arg("limit_bytes"),
        "Sets tt-metal's pinned host memory cache limit (read at every pin request) and returns the previous one.");

    nb::class_<BlockL1Plan>(mod, "BlockL1Plan", "The block's L1 plan (moe_block_plan).")
        .def_ro("dispatch_group", &BlockL1Plan::dispatch_group)
        .def_ro("head_cb_floor", &BlockL1Plan::head_cb_floor)
        .def_ro("head_port_cb", &BlockL1Plan::head_port_cb);
    nb::class_<MoEBlockPlan>(mod, "MoEBlockPlan", "The block's plan (moe_block_plan).")
        .def_ro("accumulators", &MoEBlockPlan::accumulators)
        .def_ro("l1", &MoEBlockPlan::l1)
        .def_ro("note", &MoEBlockPlan::note);
    mod.def(
        "moe_block_plan",
        [](MoEBlockResources& resources,
           const MoEDtypes& dtypes,
           std::optional<uint32_t> accumulators,
           uint32_t max_tokens_per_expert,
           const flat_routed_expert::FlatLayoutOptions& layout,
           const routed_experts_combine::CombineConfig& combine,
           std::optional<int64_t> l1_free) {
            return moe_block_plan(resources, dtypes, accumulators, max_tokens_per_expert, layout, combine, l1_free);
        },
        nb::arg("resources"),
        nb::kw_only(),
        nb::arg("dtypes"),
        nb::arg("accumulators") = nb::none(),
        nb::arg("max_tokens_per_expert"),
        nb::arg("layout") = flat_routed_expert::FlatLayoutOptions{},
        nb::arg("combine") = routed_experts_combine::CombineConfig{},
        nb::arg("l1_free") = nb::none(),
        R"doc(
        The block's plan, made once per resources (before its arena spec and its ops): the combine's accumulators
        (accumulators, else what the combine planner gives) and the dispatch's row group (the largest supported group
        that leaves the block's plan as the smallest group does), which the block's ops then take by default.
        Arguments as moe_block_arena_spec's.
        )doc");

    mod.def(
        "moe_block_arena_spec",
        &moe_block_arena_spec,
        nb::arg("resources"),
        nb::kw_only(),
        nb::arg("dtypes"),
        nb::arg("accumulators"),
        nb::arg("max_tokens_per_expert"),
        nb::arg("layout") = flat_routed_expert::FlatLayoutOptions{},
        nb::arg("combine") = routed_experts_combine::CombineConfig{},
        nb::arg("l1_free") = nb::none(),
        R"doc(
        The TensorSpec of the block's one L1 arena a call (ttnn.allocate_tensor_on_device): passed to
        moe_head(..., arena=) and routed_experts_combine(..., arena=), freed after the combine. The combine's arena
        (every worker core, height-sharded L1) at max(the combine's need, the MoE head's arena bytes) a core.

        Args:
            resources: the block's MoEBlockResources.
            dtypes, accumulators, l1_free: as moe_head's (plans the head on first use).
            max_tokens_per_expert, layout, combine: as routed_experts_combine's (plans it on first use;
                combine.accumulator_count, when set, must equal accumulators).
        )doc");
}

}  // namespace ttnn::operations::bringup::ds41::moe_block
