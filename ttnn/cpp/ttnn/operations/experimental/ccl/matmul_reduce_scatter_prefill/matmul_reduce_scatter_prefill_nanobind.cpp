// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "matmul_reduce_scatter_prefill_nanobind.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/vector.h>

#include "ttnn/operations/experimental/ccl/matmul_reduce_scatter_prefill/device/matmul_reduce_scatter_prefill_program_factory.hpp"
#include "ttnn/operations/experimental/ccl/matmul_reduce_scatter_prefill/matmul_reduce_scatter_prefill.hpp"
#include "ttnn-nanobind/bind_function.hpp"
#include <tt_stl/assert.hpp>

namespace ttnn::operations::experimental::ccl::matmul_reduce_scatter_prefill {

namespace {

const char* schedule_name(detail::ScheduleKind kind) {
    switch (kind) {
        case detail::ScheduleKind::Line: return "line";
        case detail::ScheduleKind::RingUnbalanced: return "ring_unbalanced";
        case detail::ScheduleKind::RingBalanced: return "ring_balanced";
    }
    TT_THROW("Unknown schedule kind");
}

const char* half_split_name(detail::HalfSplit split) {
    switch (split) {
        case detail::HalfSplit::K: return "k";
        case detail::HalfSplit::N: return "n";
        case detail::HalfSplit::M: return "m";
    }
    TT_THROW("Unknown half split");
}

// The regime / schedule / grid the last call used ({} before any call); a debugging aid, not part of the op's API.
nb::dict last_plan_dict() {
    nb::dict out;
    const auto& recorded = last_plan();
    if (!recorded.has_value()) {
        return out;
    }
    const detail::Plan& plan = recorded->plan();
    out["xblock"] = plan.resident ? "resident" : "stream";
    out["schedule"] = schedule_name(recorded->kind);
    out["kb"] = plan.kb;
    out["depths"] = nb::make_tuple(plan.depths[0], plan.depths[1]);
    out["super_block"] = plan.super_block;
    out["hold_depth"] = plan.depth_hold;
    out["grid"] = nb::make_tuple(plan.grid.grid_m, plan.grid.grid_n);
    out["strip"] = plan.grid.strip == detail::Strip::Row ? "row" : "col";
    out["orient"] = plan.grid.orient == detail::Orient::MOnX ? "m_on_x" : "m_on_y";
    out["half_split"] = half_split_name(plan.half_split);
    out["waves"] = plan.waves.n;
    out["chunks"] = nb::make_tuple(plan.n_m, plan.n_n);
    out["chunk_tiles"] = nb::make_tuple(plan.chunk_m, plan.chunk_n);
    out["zone_sets"] = plan.zone_sets;
    out["P"] = plan.P;
    out["footprint_kib"] = plan.footprint / 1024;
    out["staging_tiles"] = detail::staging_tiles(plan);
    return out;
}

}  // namespace

}  // namespace ttnn::operations::experimental::ccl::matmul_reduce_scatter_prefill

namespace ttnn::operations::experimental::ccl {

void bind_matmul_reduce_scatter_prefill(nb::module_& mod) {
    using Config = ttnn::experimental::MatmulReduceScatterPrefillProgramConfig;
    nb::class_<Config>(mod, "MatmulReduceScatterPrefillProgramConfig", R"doc(
        Planning options shared by both matmul reduce-scatter prefill variants.

        Keyword Args:
            k_block (int, optional): Fix only the local K block, in tiles. Must divide K / 32. Defaults to automatic.
            deterministic (bool, optional): Solve using the L1 bank size minus ``l1_headroom``, independently of live
                allocations. For the same inputs and mesh this fixes blocking, super-blocks, chunking and reduction
                schedule. If the program and any new outputs do not fit, raise before launch. Defaults to False,
                allowing the planner to adapt to available L1 even when ``k_block`` is set.
    )doc")
        .def(
            nb::init<std::optional<uint32_t>, bool>(),
            nb::kw_only(),
            nb::arg("k_block") = nb::none(),
            nb::arg("deterministic") = false)
        .def_ro("k_block", &Config::k_block)
        .def_ro("deterministic", &Config::deterministic);

    ttnn::bind_function<"matmul_reduce_scatter_prefill", "ttnn.experimental.">(
        mod,
        R"doc(
        Fused multi-device matmul + reduce-scatter (SUM) over one mesh axis.

        Every device of a group along ``cluster_axis`` holds a K-slice A[g] (..., M, K) and W[g] (K, N). The op
        computes each device's partial A[g] @ W[g] on a 2D multicast matmul grid and reduce-scatters the partials
        along ``scatter_dim``: the partial of each output block travels to its owner (the shorter way on a ring, along
        the line otherwise), each hop adding its own partial in fp32.

        Args:
            input_tensor (ttnn.Tensor): A, rank 2-4 with leading dims 1, bfloat16 or bfloat8_b, TILE, DRAM or L1
                interleaved.
            weight (ttnn.Tensor): W (K, N), bfloat16, bfloat8_b or bfloat4_b, TILE, DRAM or L1 interleaved.

        Keyword Args:
            cluster_axis (int): the mesh axis of the group (0 or 1).
            scatter_dim (int, optional): -2 (M) or -1 (N). Defaults to -2.
            topology (ttnn.Topology, optional): Linear or Ring. Defaults to Linear.
            num_links (int, optional): fabric links per hop (1 or 2); None uses every usable link, up to 2.
            compute_kernel_config (ttnn.ComputeConfigDescriptor, optional): math fidelity / approx mode; fp32 DEST
                and full sync are always on. Defaults to HiFi2.
            memory_config (ttnn.MemoryConfig, optional): DRAM or L1 interleaved output placement. Defaults to DRAM.
            output_tensor (ttnn.Tensor, optional): preallocated output matching the spec the op would allocate.
            l1_headroom (int, optional): bytes of each core's L1 the plan always leaves free. Defaults to 64 KiB.
                The plan also stays below every L1 tensor live at the call (L1 operands, resident tensors) and leaves
                room for an L1 output it allocates.
            use_column_major_ccl (bool, optional): put the CCL port cores in the last grid column instead of the first
                row, so the matmul keeps every row. Defaults to False.
            program_config (ttnn.MatmulReduceScatterPrefillProgramConfig, optional): K blocking and deterministic
                planning. Defaults to adapting the whole plan to available L1.

        Returns:
            ttnn.Tensor: bfloat16 TILE output, the scattered dim divided by the group size.

        Raises:
            RuntimeError: an unsupported input (dtype, layout, shape, placement, links, sharded output) or a shape
                for which no plan fits L1.
        )doc",
        &ttnn::experimental::matmul_reduce_scatter_prefill,
        nb::arg("input_tensor"),
        nb::arg("weight"),
        nb::kw_only(),
        nb::arg("cluster_axis"),
        nb::arg("scatter_dim") = -2,
        nb::arg("topology") = ttnn::ccl::Topology::Linear,
        nb::arg("num_links") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("output_tensor") = nb::none(),
        nb::arg("l1_headroom") = nb::none(),
        nb::arg("use_column_major_ccl") = false,
        nb::arg("program_config") = nb::none());

    ttnn::bind_function<"matmul_reduce_scatter_prefill_split", "ttnn.experimental.">(
        mod,
        R"doc(
        ``matmul_reduce_scatter_prefill`` with the output split by columns: returns two tensors, the output's columns
        [0, split_width) and the rest of each device's output, written directly by the op (no slice). With
        scatter_dim=-2, two projections of the same input (weights concatenated along N) run as one call.

        Args:
            input_tensor (ttnn.Tensor): A, as for ``matmul_reduce_scatter_prefill``.
            weight (ttnn.Tensor): W (K, N), as for ``matmul_reduce_scatter_prefill``.
            split_width (int): the first output's width, a positive multiple of 32 below the per-device output
                width (N, or N / group with scatter_dim=-1).

        Keyword Args:
            As for ``matmul_reduce_scatter_prefill``, without ``output_tensor``; ``memory_config`` places the first
            output.
            split_memory_config (ttnn.MemoryConfig, optional): DRAM or L1 interleaved placement of the second output.
                Defaults to ``memory_config``.

        Returns:
            list[ttnn.Tensor]: the two bfloat16 TILE outputs.
        )doc",
        &ttnn::experimental::matmul_reduce_scatter_prefill_split,
        nb::arg("input_tensor"),
        nb::arg("weight"),
        nb::arg("split_width"),
        nb::kw_only(),
        nb::arg("cluster_axis"),
        nb::arg("scatter_dim") = -2,
        nb::arg("topology") = ttnn::ccl::Topology::Linear,
        nb::arg("num_links") = nb::none(),
        nb::arg("compute_kernel_config") = nb::none(),
        nb::arg("memory_config") = nb::none(),
        nb::arg("split_memory_config") = nb::none(),
        nb::arg("l1_headroom") = nb::none(),
        nb::arg("use_column_major_ccl") = false,
        nb::arg("program_config") = nb::none());

    mod.def(
        "_matmul_reduce_scatter_prefill_last_plan",
        &matmul_reduce_scatter_prefill::last_plan_dict,
        "The plan the last matmul_reduce_scatter_prefill call used (debugging aid).");
}

}  // namespace ttnn::operations::experimental::ccl
