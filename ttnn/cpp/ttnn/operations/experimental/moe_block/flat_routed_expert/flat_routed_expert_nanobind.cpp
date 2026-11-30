// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "flat_routed_expert_nanobind.hpp"

#include <map>
#include <memory>
#include <string>
#include <tuple>

#include <nanobind/nanobind.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>

#include <tt-metalium/mesh/mesh_device.hpp>

#include "device/flat_program.hpp"
#include "device/flat_routed_expert_plan.hpp"
#include "flat_routed_expert.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::experimental::moe_block::flat_routed_expert {

namespace nanobind_detail {

using tt::tt_metal::CoreCoord;
using tt::tt_metal::distributed::MeshDevice;

// A plan as Python holds it (plans are shared and immutable).
struct PlanHandle {
    std::shared_ptr<const FlatRoutedExpertPlan> plan;
};

nb::list cores(const std::vector<CoreCoord>& cs) {
    nb::list l;
    for (const auto& c : cs) {
        l.append(nb::make_tuple(c.x, c.y));
    }
    return l;
}

// The plan's layout facts the weight preparation and callers' checks need.
nb::dict plan_dict(const FlatRoutedExpertPlan& p) {
    nb::dict d;
    d["gate_up_weight_slots"] = p.gate_up_weight_slots;
    d["gate_up_pairs_per_core"] = p.gate_up_pairs_per_core;
    d["row_tiles_per_sub_block"] = p.row_tiles_per_sub_block;
    // (the ring's capacity in blocks of row_tiles_per_sub_block row tiles; with row passes the kernels move x in
    // smaller blocks, a row pass's rows each, MT / pass rows times as many)
    d["x_ring_blocks"] = p.x_ring_blocks;
    // (with row passes - and not a full-sync DST - the kernels move x in a row pass's rows: see x_ring_blocks)
    d["gate_up_row_passes"] = p.gate_up_row_passes && !p.gate_up_full_sync;
    d["column_groups_per_weight_slot"] = p.column_groups_per_weight_slot;
    d["units_per_core"] = p.units_per_core;
    d["gate_up_k_blocks"] = p.gate_up_k_blocks;
    d["down_core_count"] = p.down_cores.size();
    d["down_columns_per_core"] = p.down_columns_per_core;
    d["down_first_columns"] = p.down_first_columns;
    d["dram_banks"] = p.dram_banks;
    d["down_weight_region_tiles"] = p.weight_tile_bytes ? p.down_weight_region_bytes / p.weight_tile_bytes : 0;
    {  // per down core: its bank pattern as a list (entry j: the bank of its blocks k with k % dram_banks == j)
        nb::list pats;
        for (const uint32_t v : p.down_bank_pattern) {
            nb::list l;
            for (uint32_t j = 0; j < p.dram_banks; ++j) {
                l.append((v >> (4 * j)) & 0xF);
            }
            pats.append(l);
        }
        d["down_bank_patterns"] = pats;
    }
    d["down_weight_region_bases"] = p.down_weight_region_base;
    d["down_weight_regions_per_bank"] = p.down_weight_regions_per_bank;
    d["down_h_buffers"] = p.down_h_buffers;
    d["gate_up_block_pieces"] = p.gate_up_block_pieces;
    d["down_chains"] = p.down_chains;
    d["arena_bytes"] = p.arena_tiles * 2048;
    d["static_l1_bytes"] = p.static_l1_bytes;
    d["coordinator_cores"] = cores(p.coordinator_cores);
    d["gate_up_cores"] = cores(p.gate_up_cores);
    d["relay_cores"] = cores(p.relay_cores);
    d["down_cores"] = cores(p.down_cores);
    return d;
}

}  // namespace nanobind_detail

void bind_flat_routed_expert(nb::module_& mod) {
    using namespace nanobind_detail;

    nb::class_<FlatLayoutOptions>(mod, "FlatLayoutOptions", R"doc(
        The flat routed expert's layout / program choices (part of the plan key and of the program hash). Unset
        fields keep the plan's own choice.

        Keyword Args:
            arena_bytes (int): the arena's L1 budget, bytes a core (-1: the L1 bank); the plan fits it (3 down-core
                h buffers, then 2, then fewer sub-block rows).
            x_bf16 (bool): x in bf16 after the tilize (else bfp8, the default).
            h_bf16 (bool): h in bf16 after gate/up (else bfp8, the default).
            x_ring_fill (bool): let the planner grow the gate/up cores' x ring into the arena's spare L1 (plans with
                row passes and whole-tile gate/up only; default on); off keeps that L1 free (the combine's landing
                pool uses it).
            preload_loads (int): preload: the first this-many expert loads' weights are already in the arena's rings
                (put there by a preload_only launch on the same arena); not read again. 0: none.
            preload_only (bool): only read the first preload_loads loads' weights into the arena's rings.
            pin_min_ratio (int): the hot expert is time-sliced (pinned) only at this many times the others' mean
                sub-blocks (default 8; 4 is better on zipf routings, see the layout options' header).
            pin_cold_sub_blocks (int): an expert of at most this many sub-blocks is cold (default 2; 0: chosen per call,
                1 or 2 - best measured with pin_min_ratio 4).
            pin_hot_experts (int): how many hot experts may be sliced, 1 (default) or 2.
    )doc")
        .def(
            "__init__",
            [](FlatLayoutOptions* self,
               int32_t arena_bytes,
               bool x_bf16,
               bool h_bf16,
               bool x_ring_fill,
               uint32_t preload_loads,
               bool preload_only,
               uint32_t pin_min_ratio,
               uint32_t pin_cold_sub_blocks,
               uint32_t pin_hot_experts) {
                new (self) FlatLayoutOptions{
                    .arena_bytes = arena_bytes,
                    .x_bf16 = x_bf16,
                    .h_bf16 = h_bf16,
                    .x_ring_fill = x_ring_fill,
                    .preload_loads = preload_loads,
                    .preload_only = preload_only,
                    .pin_min_ratio = pin_min_ratio,
                    .pin_cold_sub_blocks = pin_cold_sub_blocks,
                    .pin_hot_experts = pin_hot_experts};
            },
            nb::kw_only(),
            nb::arg("arena_bytes") = -1,
            nb::arg("x_bf16") = false,
            nb::arg("h_bf16") = false,
            nb::arg("x_ring_fill") = true,
            nb::arg("preload_loads") = 0,
            nb::arg("preload_only") = false,
            nb::arg("pin_min_ratio") = 8,
            nb::arg("pin_cold_sub_blocks") = 2,
            nb::arg("pin_hot_experts") = 1)
        .def_rw("arena_bytes", &FlatLayoutOptions::arena_bytes)
        .def_rw("x_ring_fill", &FlatLayoutOptions::x_ring_fill)
        .def_rw("preload_loads", &FlatLayoutOptions::preload_loads)
        .def_rw("preload_only", &FlatLayoutOptions::preload_only)
        .def_rw("pin_min_ratio", &FlatLayoutOptions::pin_min_ratio)
        .def_rw("pin_cold_sub_blocks", &FlatLayoutOptions::pin_cold_sub_blocks)
        .def_rw("pin_hot_experts", &FlatLayoutOptions::pin_hot_experts)
        .def_rw("x_bf16", &FlatLayoutOptions::x_bf16)
        .def_rw("h_bf16", &FlatLayoutOptions::h_bf16)
        .def("key", &FlatLayoutOptions::key)
        .def("__repr__", [](const FlatLayoutOptions& o) { return "FlatLayoutOptions(" + o.str() + ")"; })
        .def("__eq__", [](const FlatLayoutOptions& a, const FlatLayoutOptions& b) { return a == b; });

    nb::class_<PlanHandle>(mod, "FlatRoutedExpertPlan", R"doc(
        The flat routed expert's plan for a mesh device and shape: role cores, work split, arena layout, weight bank
        layout. ``as_dict()`` gives its layout facts (what the weight preparation needs).
    )doc")
        .def("as_dict", [](const PlanHandle& h) { return plan_dict(*h.plan); });

    mod.def(
        "flat_routed_expert_plan",
        [](MeshDevice& mesh_device,
           uint32_t hidden,
           uint32_t intermediate,
           uint32_t experts_per_chip,
           uint32_t num_global_experts,
           uint32_t max_tokens_per_expert,
           bool weights_bf8,
           uint32_t pin,
           const FlatLayoutOptions& layout) {
            return PlanHandle{flat_routed_expert_plan(
                mesh_device,
                make_flat_routed_expert_config(
                    hidden,
                    intermediate,
                    experts_per_chip,
                    num_global_experts,
                    max_tokens_per_expert,
                    weights_bf8,
                    pin,
                    layout))};
        },
        nb::arg("mesh_device"),
        nb::arg("hidden"),
        nb::arg("intermediate"),
        nb::arg("experts_per_chip"),
        nb::arg("num_global_experts"),
        nb::arg("max_tokens_per_expert"),
        nb::kw_only(),
        nb::arg("weights_bf8") = false,
        nb::arg("pin") = 1,
        nb::arg("layout") = FlatLayoutOptions{},
        R"doc(
        The flat routed expert's plan (cached per mesh device and shape) for hidden H, intermediate I (per device),
        experts_per_chip local experts, num_global_experts (the counts' length) and the per-expert capacity.
        )doc");

    mod.def(
        "create_flat_routed_expert_done_words",
        [](MeshDevice& mesh_device, const PlanHandle& plan, std::optional<tt::tt_metal::BufferType> buffer_type) {
            return create_flat_routed_expert_done_words(
                mesh_device, *plan.plan, buffer_type.value_or(tt::tt_metal::BufferType::L1));
        },
        nb::arg("mesh_device"),
        nb::arg("plan"),
        nb::arg("buffer_type") = nb::none(),
        R"doc(
        The down coordinators' done words for ``plan``: a zeroed persistent uint32 tensor sharded over the plan's
        coordinator cores in L1 (or L1_SMALL). Keep it for every call of the op; the op leaves it zero.
        )doc");

    mod.def(
        "create_flat_routed_expert_arena",
        [](MeshDevice& mesh_device, const PlanHandle& plan) {
            return create_flat_routed_expert_arena(mesh_device, *plan.plan);
        },
        nb::arg("mesh_device"),
        nb::arg("plan"),
        R"doc(
        The flat routed expert's L1 arena for ``plan``, as a persistent tensor: pass it to every launch of a preload
        (``preload_only`` then ``preload_loads``) so the second launch finds what the first put in the rings. The op
        allocates and frees its own arena per launch when none is given. Free it (``deallocate``) when done.
        )doc");

    ttnn::bind_function<"flat_routed_expert", "ttnn.experimental.moe_block.">(
        mod,
        R"doc(
        Flat spatially pipelined routed experts (Blackhole): every local expert's GLU FFN of a chip in ONE program
        that streams each expert's weights once through a spatial pipeline (the gate/up cores read their weight
        blocks from DRAM, x relays read / tilize the row-major dispatch buffer and feed it along unicast snakes, down
        cores write y at each expert's region). The routing's counts / regions rows are read on device, so one cached
        program serves every routing.

            y_e = act(x_e @ Wg_e, x_e @ Wu_e) @ Wd_e   for every local expert e

        Args:
            dispatched_buffer (ttnn.Tensor): [rows * P, H / P] bf16 ROW_MAJOR, DRAM interleaved (P: x_pages_per_row).
            expert_token_counts (ttnn.Tensor): [1, num_global_experts] uint32 ROW_MAJOR, DRAM interleaved.
            expert_region_offsets (ttnn.Tensor): [1, num_global_experts] uint32 ROW_MAJOR: each expert's first row.
            global_expert_ids (ttnn.Tensor): [experts_per_chip] uint32 ROW_MAJOR, DRAM (per device).
            gate_up_weights (ttnn.Tensor): the plan's gate/up bank layout (bfloat4_b or bfloat8_b).
            down_weights (ttnn.Tensor): the plan's down bank layout.
            done_words (ttnn.Tensor): create_flat_routed_expert_done_words(mesh_device, plan).
            intermediate (int): the expert intermediate size (per device).
            max_tokens_per_expert (int): the dispatch capacity per expert (>= 256).

        Keyword Args:
            activation (int): 0 SiLU, 1 SwiGLU-OAI, 2 SiTU, 3 clamped SiLU.
            pin (int): pin the largest expert's weights in chunks of >= pin sub-blocks (0: off).
            token_index (ttnn.Tensor, optional): [1, rows] uint32 ROW_MAJOR DRAM; flat row r reads x row
                token_index[r] (x is then e.g. the all-gathered tokens); y has token_index's rows.
            x_pages_per_row (int): x stores each token row as this many consecutive pages.
            y_row_major (bool): y as row-major bf16 [rows, H], pack-untilized on the down cores.
            down_fp32 (bool): accumulate the down projection in fp32 DEST.
            math_fidelity (int): the expert matmuls' fidelity (0 LoFi: exact for bfp4 weights; 2 HiFi2 for bfp8).
            layout (FlatLayoutOptions): the layout / program choices; must match the plan the weights were laid out
                with.
            output (ttnn.Tensor, optional): a preallocated y.
            arena (ttnn.Tensor, optional): a persistent arena (create_flat_routed_expert_arena); needed to preload.

        Returns:
            ttnn.Tensor: y [rows, H] bfp8 TILE (bf16 ROW_MAJOR with y_row_major), written at the active experts'
            rows.
        )doc",
        &flat_routed_expert,
        nb::arg("dispatched_buffer").noconvert(),
        nb::arg("expert_token_counts").noconvert(),
        nb::arg("expert_region_offsets").noconvert(),
        nb::arg("global_expert_ids").noconvert(),
        nb::arg("gate_up_weights").noconvert(),
        nb::arg("down_weights").noconvert(),
        nb::arg("done_words").noconvert(),
        nb::arg("intermediate"),
        nb::arg("max_tokens_per_expert"),
        nb::kw_only(),
        nb::arg("activation") = 0,
        nb::arg("pin") = 1,
        nb::arg("token_index") = nb::none(),
        nb::arg("x_pages_per_row") = 1,
        nb::arg("y_row_major") = false,
        nb::arg("down_fp32") = false,
        nb::arg("math_fidelity") = 0,
        nb::arg("layout") = FlatLayoutOptions{},
        nb::arg("output") = nb::none(),
        nb::arg("arena") = nb::none());
}

}  // namespace ttnn::operations::experimental::moe_block::flat_routed_expert
