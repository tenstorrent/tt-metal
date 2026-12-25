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
    d["nongated"] = p.nongated;
    d["gate_up_pairs_per_core"] = p.gate_up_pairs_per_core;
    d["row_tiles_per_sub_block"] = p.row_tiles_per_sub_block;
    // (the ring's capacity in blocks of row_tiles_per_sub_block row tiles; with row passes the kernels move x in
    // smaller blocks, a row pass's rows each, MT / pass rows times as many)
    d["x_ring_blocks"] = p.x_ring_blocks;
    // (with row passes - and not a full-sync DST - the kernels move x in a row pass's rows: see x_ring_blocks)
    d["gate_up_row_passes"] = p.gate_up_row_passes && !p.gate_up_full_sync;
    d["column_groups_per_weight_slot"] = p.column_groups_per_weight_slot;
    d["units_per_core"] = p.units_per_core;
    d["down_ksplit"] = p.down_ksplit;
    d["down_k_tiles"] = p.down_k_tiles;
    d["down_k_first"] = p.down_k_first;
    d["down_out_first"] = p.down_out_first;
    d["gate_up_k_blocks"] = p.gate_up_k_blocks;
    d["gate_up_weight_ring_blocks"] = p.gate_up_weight_ring_blocks;
    d["pin_chunk_sub_blocks"] = p.pin;
    d["pin_two_experts"] = p.pin_two_experts;
    d["up_residual_experts"] = p.up_residual_experts;
    d["up_residual_k_blocks"] = p.up_residual_k_blocks;
    d["down_residual_k_blocks"] = p.down_residual_k_blocks;
    d["down_weight_ring_experts"] = p.down_weight_ring_experts;
    d["down_weights_per_load"] = p.down_weights_per_load();
    d["gate_up_col_pass_units"] = p.gate_up_col_pass_units;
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
                l.append((v >> (kBankPatternEntryBits * j)) & ((1u << kBankPatternEntryBits) - 1));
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
    d["arena_bytes"] = p.arena_tiles * kArenaUnitBytes;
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
            relu2_softcap (bool): use two weights and squared ReLU with a tanh cap of 16.
            split_down_k (bool): split a 1,536 x 7,168 two-matrix down projection eight ways. Requires row-major Y.
            pin_two_experts (bool): use small loads during two long runs in succession. Requires split_down_k and pin=1.
            up_residual_experts (int): leading local experts with an additional BFP4_B up matrix. Requires split_down_k.
            up_residual_k_blocks (int): leading blocks of 256 inputs to correct. Zero uses the full input.
            down_residual_k_blocks (int): leading blocks per split-down slice with a second BFP4_B term.
    )doc")
        .def(
            "__init__",
            [](FlatLayoutOptions* self,
               int32_t arena_bytes,
               bool x_bf16,
               bool h_bf16,
               bool relu2_softcap,
               bool split_down_k,
               bool pin_two_experts,
               uint32_t up_residual_experts,
               uint32_t up_residual_k_blocks,
               uint32_t down_residual_k_blocks) {
                new (self) FlatLayoutOptions{
                    .arena_bytes = arena_bytes,
                    .x_bf16 = x_bf16,
                    .h_bf16 = h_bf16,
                    .relu2_softcap = relu2_softcap,
                    .split_down_k = split_down_k,
                    .pin_two_experts = pin_two_experts,
                    .up_residual_experts = up_residual_experts,
                    .up_residual_k_blocks = up_residual_k_blocks,
                    .down_residual_k_blocks = down_residual_k_blocks};
            },
            nb::kw_only(),
            nb::arg("arena_bytes") = -1,
            nb::arg("x_bf16") = false,
            nb::arg("h_bf16") = false,
            nb::arg("relu2_softcap") = false,
            nb::arg("split_down_k") = false,
            nb::arg("pin_two_experts") = false,
            nb::arg("up_residual_experts") = 0,
            nb::arg("up_residual_k_blocks") = 0,
            nb::arg("down_residual_k_blocks") = 0)
        .def_rw("arena_bytes", &FlatLayoutOptions::arena_bytes)
        .def_rw("x_bf16", &FlatLayoutOptions::x_bf16)
        .def_rw("h_bf16", &FlatLayoutOptions::h_bf16)
        .def_rw("relu2_softcap", &FlatLayoutOptions::relu2_softcap)
        .def_rw("split_down_k", &FlatLayoutOptions::split_down_k)
        .def_rw("pin_two_experts", &FlatLayoutOptions::pin_two_experts)
        .def_rw("up_residual_experts", &FlatLayoutOptions::up_residual_experts)
        .def_rw("up_residual_k_blocks", &FlatLayoutOptions::up_residual_k_blocks)
        .def_rw("down_residual_k_blocks", &FlatLayoutOptions::down_residual_k_blocks)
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
            activation (int): 0 SiLU, 1 SwiGLU-OAI, 2 SiTU, 3 clamped SiLU, 4 softcapped ReLU squared.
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
        nb::arg("output") = nb::none());
}

}  // namespace ttnn::operations::experimental::moe_block::flat_routed_expert
