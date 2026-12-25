// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "sparse_dispatch_2d_nanobind.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>

#include "sparse_dispatch_2d.hpp"
#include "device/sparse_dispatch_2d_plan.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::experimental::moe_block::sparse_dispatch_2d {

void bind_sparse_dispatch_2d(nb::module_& mod) {
    nb::class_<PackedExpertRows>(mod, "PackedExpertRows", "Dispatch result for routed_experts_combine.")
        .def_ro(
            "storage",
            &PackedExpertRows::storage,
            "Packed BFP8 UINT32 pages or BF16 rows, overwritten by the next dispatch.");
    ttnn::bind_function<"sparse_dispatch_2d", "ttnn.experimental.moe_block.">(
        mod,
        R"doc(
            The MoE block's sparse 2D dispatch: every chip's own rows to the chips that hold one of their experts.

            Each chip (r, c) of the R x C mesh supplies S local rows in ``xbuf``. Global row
            ``(r * C + c) * S + t`` comes from local row t. ``route`` holds a route word per own row (1 word up to 16 chips: destination mask
            | order << 16 | link << 17; 2 words beyond: the mask, then order | link << 1). Each row travels a
            dimension-ordered tree (X then Y, or Y then X by its order bit) one fabric hop at a time through port cores
            (one per direction and link, next to its Ethernet core), and lands in the same slot of every destination's
            packed storage. Neighbours fence each call, and END markers make the op a barrier: when it returns on a chip,
            every row sent to that chip has landed. Port placement, links and torus wrap come from ``resources``.

            Args:
                xbuf: [1, 1, S, W] ROW_MAJOR, DRAM interleaved BF16 owner rows.
                route: [1, 1, 1, RW * S] uint32 ROW_MAJOR, DRAM interleaved: the own rows' route words.
                resources: the block's MoEBlockResources (port cores, semaphore words, plan key).

            Keyword Args:
                arena: the block's L1 arena, height-sharded over the worker grid.

            Returns:
                PackedExpertRows for routed_experts_combine. Only routed and owner slots are valid.
                Storage is reused across calls on the same resources.
        )doc",
        &sparse_dispatch_2d,
        nb::arg("xbuf").noconvert(),
        nb::arg("route").noconvert(),
        nb::arg("resources"),
        nb::kw_only(),
        nb::arg("arena").noconvert());

    mod.def(
        "sparse_dispatch_2d_wiring",
        [](uint32_t R, uint32_t C, bool torus_x, bool torus_y, uint32_t num_links) {
            const auto topo = MeshTopology::of(R, C, torus_x, torus_y);
            validate_dispatch_axes(topo);
            const auto plan = mesh_plan_uniform(topo, num_links);
            nb::dict out;
            for (const auto& [chip, ports] : plan.chips) {
                nb::dict per;
                for (Dir d : kDirs) {
                    if (!ports[static_cast<size_t>(d)]) {
                        continue;
                    }
                    const auto w = wiring(plan, chip, d);
                    nb::list streams;
                    for (const auto& s : w.streams) {
                        streams.append(nb::make_tuple(s.on, std::string(dir_name(s.target)), s.ring));
                    }
                    per[nb::str(std::string(dir_name(d)).c_str())] = nb::make_tuple(w.ring_mask, streams);
                }
                out[nb::make_tuple(chip.r, chip.c)] = per;
            }
            return out;
        },
        nb::arg("R"),
        nb::arg("C"),
        nb::arg("torus_x"),
        nb::arg("torus_y"),
        nb::arg("num_links"),
        R"doc(
            Host-only: each port's wiring on mesh_plan_uniform, {(r, c): {dir: (ring_mask, [(on, target, ring)] x 3)}}
            (see PortWiring).
        )doc");
}

}  // namespace ttnn::operations::experimental::moe_block::sparse_dispatch_2d
