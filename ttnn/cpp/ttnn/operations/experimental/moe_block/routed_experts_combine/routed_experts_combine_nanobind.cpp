// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/moe_block/routed_experts_combine/device/combine_program.hpp"
#include "routed_experts_combine_nanobind.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/operators.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>
#include <nanobind/stl/pair.h>

#include <internal/service/service_core_manager.hpp>
#include <internal/mesh_device.hpp>
#include <tt-metalium/mesh_device.hpp>

#include "ttnn-nanobind/bind_function.hpp"
#include "ttnn-nanobind/export_enum.hpp"

#include "device/combine_host.hpp"
#include "routed_experts_combine.hpp"
#include "ttnn/operations/experimental/moe_block/common/moe_block_resources.hpp"

namespace ttnn::operations::experimental::moe_block::routed_experts_combine {

namespace routed_experts_combine_nanobind_detail {

nb::dict layout_dict(const CombineLayout& l) {
    nb::dict d;
    d["slot"] = l.slot;
    d["acc_fp32"] = l.acc_fp32;
    d["acc_cbs"] = l.acc_cbs;
    d["rings"] = l.rings;
    d["fits"] = l.fits;
    d["why"] = l.why;
    if (l.has_PSL) {
        d["PSL"] = l.PSL;
        d["D"] = l.D;
    }
    if (l.has_rings) {
        d["QP"] = l.QP;
        d["QL"] = l.QL;
        d["acc_used"] = l.acc_used;
        d["port_used"] = l.port_used;
    }
    return d;
}

nb::dict choice_dict(const CombineAutoChoice& c) {
    nb::dict d;
    d["acc_on_ports"] = c.acc_on_ports;
    d["n_acc"] = c.n_acc;
    d["inj_slots"] = c.inj_slots;
    d["depth"] = c.depth;
    d["local_keep"] = c.local_keep;
    d["shared"] = c.shared;
    d["layout"] = layout_dict(c.layout);
    return d;
}

}  // namespace routed_experts_combine_nanobind_detail

void bind_routed_experts_combine(nb::module_& mod) {
    // LAB (Ergo): the per-route output RMSNorm (flat_routed_expert_plan.hpp LabRouteNormDn) - the g tiles table's
    // address (0: off) and eps; set before the block is planned
    // LAB (E9): the dispatch-column service cores (tt_metal/api/internal/service/service_core_manager.hpp) - list,
    // claim, allocate L1 on, release. Cores are logical (x, y); the lists also give the virtual NoC (x, y).
    using MeshDev = tt::tt_metal::distributed::MeshDevice;
    using tt::tt_metal::distributed::MeshCoordinate;
    auto lab_dev = [](MeshDev& mesh, uint32_t r, uint32_t c) {
        return tt::tt_metal::internal::get_device(mesh, MeshCoordinate(r, c));
    };
    mod.def(
        "_lab_svc_cores",
        [lab_dev](MeshDev& mesh, uint32_t r, uint32_t c) {
            auto* d = lab_dev(mesh, r, c);
            auto& svc = tt::tt_metal::internal::service_core_manager(mesh);
            auto v = [d](CoreCoord l) { return d->virtual_core_from_logical_core(l, tt::CoreType::WORKER); };
            std::vector<std::array<uint64_t, 5>> claimable, claimed;
            std::vector<CoreCoord> cl;
            try {
                cl = svc.get_claimable_cores(d);  // TT_FATALs when none is left
            } catch (const std::exception&) {
            }
            for (const auto& l : cl) {
                const auto p = v(l);
                claimable.push_back({l.x, l.y, p.x, p.y, 0});
            }
            for (const auto& l : svc.claimed_cores(d->id())) {
                const auto p = v(l);
                claimed.push_back({l.x, l.y, p.x, p.y, svc.bytes_available(d, l)});
            }
            return std::make_pair(claimable, claimed);
        },
        nb::arg("mesh"), nb::arg("row") = 0, nb::arg("col") = 0);
    mod.def(
        "_lab_svc_claim",
        [lab_dev](MeshDev& mesh, uint32_t r, uint32_t c, const std::vector<std::array<uint32_t, 2>>& cores) {
            std::vector<CoreCoord> v;
            for (auto [x, y] : cores) {
                v.emplace_back(x, y);
            }
            tt::tt_metal::internal::service_core_manager(mesh).claim(lab_dev(mesh, r, c), v);
        },
        nb::arg("mesh"), nb::arg("row"), nb::arg("col"), nb::arg("cores"));
    mod.def(
        "_lab_svc_alloc",
        [lab_dev](MeshDev& mesh, uint32_t r, uint32_t c, uint32_t x, uint32_t y, uint64_t size) {
            return (uint64_t)tt::tt_metal::internal::service_core_manager(mesh).allocate_l1(
                lab_dev(mesh, r, c), CoreCoord(x, y), size);
        },
        nb::arg("mesh"), nb::arg("row"), nb::arg("col"), nb::arg("x"), nb::arg("y"), nb::arg("size"));
    mod.def(
        "_lab_svc_release",
        [lab_dev](MeshDev& mesh, uint32_t r, uint32_t c, const std::vector<std::array<uint32_t, 2>>& cores) {
            std::vector<CoreCoord> v;
            for (auto [x, y] : cores) {
                v.emplace_back(x, y);
            }
            tt::tt_metal::internal::service_core_manager(mesh).release(lab_dev(mesh, r, c), v);
        },
        nb::arg("mesh"), nb::arg("row"), nb::arg("col"), nb::arg("cores"));

    mod.def(
        "_lab_set_route_norm",
        [](uint32_t addr, float eps) {
            auto& rn = flat_routed_expert::lab_route_norm_dn();
            rn.addr = addr;
            rn.eps = eps;
        },
        nb::arg("addr"),
        nb::arg("eps") = 1e-6f);
    using namespace routed_experts_combine_nanobind_detail;

    export_enum<CombineMode>(mod, "CombineMode");
    export_enum<CombineLanding>(mod, "CombineLanding");

    nb::class_<CombineConfig> cfg(mod, "CombineConfig", R"doc(
        The combine's op-specific configuration (combine_snap comes from MoEBlockConfig). n_acc / mode pin the
        accumulator count and mode the MoE head planned; arena_bytes is the combine's L1 budget a core (0: the
        exchange's sizing from the largest free L1 block at the first call, less the flat program's static CBs and the
        dispatch's); depth is the landing pool's slots per source chip; landing: a CombineLanding (Rings: one ring a
        source chip; Shared: slot grants from one free list; FlatCores: rings in the
        flat expert cells' free L1; SharedFlatCores: Shared's grants on FlatCores' slots), None the planner's (rings in
        the accumulators' L1 or on the flat cells, ranked by combine_choice_key). A row travels as one fabric packet with
        its 32 B trailer.
    )doc");
    cfg.def(nb::init<>())
        .def_rw("n_acc", &CombineConfig::n_acc)
        .def_rw("mode", &CombineConfig::mode)
        .def_rw("arena_bytes", &CombineConfig::arena_bytes)
        .def_rw("depth", &CombineConfig::depth)
        .def_rw("landing", &CombineConfig::landing)
        .def_rw("credit_batch", &CombineConfig::credit_batch)
        .def(nb::self == nb::self);

    ttnn::bind_function<"routed_experts_combine", "ttnn.experimental.moe_block.">(
        mod,
        R"doc(
        The flat routed experts and the sparse combine in one program per chip: every expert output row goes from the
        flat expert's y writers through L1 into a fabric port's injection ring (or a local accumulator's ring), home
        over the 2D fabric (Y first, then X) into an accumulator's landing ring, and is summed there in fp32 (gate
        weight x row, snapped to multiples of combine_snap when set: bit-identical in any landing order).

        Args:
            dispatched: the gathered rows [N S, Hr] bf16 row-major (the dispatch's output).
            counts, regions, token_index, table, plan: the MoE head's planner outputs (per-expert counts and first
                rows, the flat rows' token index, the L1 hand-off table, the combine's per-call plan).
            global_expert_ids, gate_up_weights, down_weights: the layer's flat expert, laid out for the flat plan
                (flat_routed_expert_plan with this op's capacity and layout).
            resources: the block's MoEBlockResources (config, placement, persistent words).
            max_tokens_per_expert: the flat expert's capacity m.
            arena: the block's shared L1 arena (routed_experts_combine_arena_spec; the MoE head ran in it first);
                None: the op allocates one for the call.
            layout: FlatLayoutOptions.
            combine: CombineConfig.

        Returns:
            y_own [1, 1, S, Hr] bf16 row-major (persistent: one buffer for every call).
        )doc",
        &routed_experts_combine,
        nb::arg("dispatched").noconvert(),
        nb::arg("counts").noconvert(),
        nb::arg("regions").noconvert(),
        nb::arg("token_index").noconvert(),
        nb::arg("table").noconvert(),
        nb::arg("plan").noconvert(),
        nb::arg("global_expert_ids").noconvert(),
        nb::arg("gate_up_weights").noconvert(),
        nb::arg("down_weights").noconvert(),
        nb::arg("resources"),
        nb::kw_only(),
        nb::arg("max_tokens_per_expert"),
        nb::arg("arena") = nb::none(),
        nb::arg("layout") = flat_routed_expert::FlatLayoutOptions{},
        nb::arg("combine") = CombineConfig{});

    mod.def(
        "routed_experts_combine_arena_spec",
        &routed_experts_combine_arena_spec,
        nb::arg("resources"),
        nb::kw_only(),
        nb::arg("rows_cap"),
        nb::arg("max_tokens_per_expert"),
        nb::arg("layout") = flat_routed_expert::FlatLayoutOptions{},
        nb::arg("combine") = CombineConfig{},
        nb::arg("other_bytes") = 0,
        R"doc(
        The TensorSpec of the L1 arena the block allocates once a call (ttnn.allocate_tensor_on_device) and passes to
        moe_head(..., arena=) and routed_experts_combine(..., arena=): height-sharded over every worker core,
        max(this op's need, other_bytes) a core - other_bytes: the head's arena bytes. rows_cap: the hand-off table's
        rows. Plans the op on first use (the same arguments as the op's).
        )doc");

    // ---- host math (no device)
    mod.def(
        "combine_state_layout",
        [](uint32_t N, uint32_t A) {
            const auto s = state_layout(N, A);
            return nb::make_tuple(s.CRED, s.USED, s.RET, s.LAYR, s.LAYO, s.U0, s.CNT, s.MISC, s.HDRS, s.RINGS);
        },
        nb::arg("N"),
        nb::arg("A"),
        "The per-core state layout: (CRED, USED, RET, LAYR, LAYO, U0, CNT, MISC, HDRS, RINGS).");
    mod.def(
        "combine_auto",
        [](uint32_t N,
           uint32_t S,
           uint32_t W,
           uint32_t n_cells,
           uint32_t port_cells,
           uint32_t arena_bytes,
           uint32_t depth,
           uint32_t a_max,
           std::optional<CombineMode> mode,
           CombineLanding landing,
           uint32_t pool_slots) {
            const auto r =
                combine_auto(N, S, W, n_cells, port_cells, arena_bytes, depth, a_max, mode, landing, pool_slots);
            nb::dict modes;
            if (r.ports_apart) {
                modes["ports apart"] = choice_dict(*r.ports_apart);
            }
            if (r.acc_on_ports) {
                modes["acc_on_ports"] = choice_dict(*r.acc_on_ports);
            }
            nb::dict d = r.best ? choice_dict(*r.best) : nb::dict();
            d["fits"] = r.fits;
            if (!r.fits) {
                d["why"] = r.why;
            }
            d["modes"] = modes;
            return d;
        },
        nb::arg("N"),
        nb::arg("S"),
        nb::arg("W"),
        nb::arg("n_cells"),
        nb::arg("port_cells"),
        nb::kw_only(),
        nb::arg("arena_bytes"),
        nb::arg("depth") = 8,
        nb::arg("a_max") = kAccMax,
        nb::arg("mode").none() = nb::none(),
        nb::arg("landing") = CombineLanding::Rings,
        nb::arg("pool_slots") = 0,
        "The combine's automatic configuration as a dict (mode: a CombineMode, or none for the best; pool_slots: "
        "CombineLanding.FlatCores' slots on the flat cells a chip).");
    mod.def(
        "combine_credit_policy",
        [](uint32_t N, uint32_t D, bool shared, std::optional<uint32_t> batch) {
            const auto p = credit_policy(N, D, shared, batch);
            return nb::make_tuple(p.cred_thr, p.cred_idle, p.cred_age);
        },
        nb::arg("N") = 32,
        nb::arg("D") = 16,
        nb::arg("shared") = false,
        nb::arg("batch").none() = nb::none(),
        "The combine's credit policy at D landing slots a source chip (and the shared landing): (CRED_THR, CRED_IDLE, "
        "CRED_AGE).");
    mod.def(
        "routed_experts_combine_l1_plan",
        [](MoEBlockResources& resources,
           uint32_t max_tokens_per_expert,
           const flat_routed_expert::FlatLayoutOptions& layout,
           const CombineConfig& combine,
           uint32_t dispatch_group,
           uint32_t head_port_cb) {
            const auto l1 = plan_routed_experts_combine_l1(
                resources, max_tokens_per_expert, layout, combine, dispatch_group, head_port_cb);
            nb::dict d;
            d["layout"] = l1.flat.layout;
            d["static_bytes"] = l1.static_bytes;
            d["arena_bytes"] = l1.arena_bytes;
            d["A"] = l1.plan->A;
            d["D"] = l1.plan->D;
            d["QP"] = l1.plan->QP;
            d["QL"] = l1.plan->QL;
            d["acc_on_ports"] = l1.plan->acc_on_ports;
            d["shared"] = l1.plan->shared;
            d["PSL"] = l1.plan->PSL;
            d["flat_pool"] = l1.plan->flat_pool;
            d["pool_slots"] = l1.plan->pool_slots;
            return d;
        },
        nb::arg("resources"),
        nb::kw_only(),
        nb::arg("max_tokens_per_expert"),
        nb::arg("layout") = flat_routed_expert::FlatLayoutOptions{},
        nb::arg("combine") = CombineConfig{},
        nb::arg("dispatch_group"),
        nb::arg("head_port_cb") = 0,
        "Host-only what-if: the combine's L1 plan at a dispatch group as a dict (the flat layout fitted into its "
        "arena, "
        "static CB bytes, arena bytes, accumulators A, landing depth D, QP, QL, acc_on_ports).");
}

}  // namespace ttnn::operations::experimental::moe_block::routed_experts_combine
