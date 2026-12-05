// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "gather_engine_nanobind.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/map.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "gather_engine.hpp"
#include "../common/mesh_program.hpp"
#include "ttnn-nanobind/bind_function.hpp"

namespace ttnn::operations::bringup::ds41::gather_engine {

void bind_gather_engine(nb::module_& mod) {
    nb::class_<EnginePlan>(mod, "GatherEnginePlan", "The structural plan of one gather engine instance (opaque).")
        .def_prop_ro("kind", [](const EnginePlan& p) { return static_cast<uint32_t>(p.kind); })
        .def_prop_ro("hash", [](const EnginePlan& p) { return p.hash; });

    mod.def(
        "gather_engine_plan",
        &gather_engine_plan,
        nb::arg("kind"),
        nb::arg("rows"),
        nb::arg("cols"),
        nb::arg("consts"),
        nb::arg("groups"),
        nb::arg("sems"),
        R"doc(The plan of one gather engine instance (deepseek_v41_flash_d_p GE.1), made once: kind 0 the engine (a home
        core and one port core a fabric direction and link), 1 its signal (one core writes the engine's control word), 2 its
        table derive (DT.1: one core a chip writes the table from a template and the chunk header).)doc");

    mod.def(
        "mesh_program_stats",
        &ttnn::operations::bringup::ds41::mesh_program::stats_snapshot,
        R"doc(OP.1: the ds41 fabric ops' program builds so far, a name (op, kind) -> [builds, chips, programs, builds with
        mesh_program]: with mesh_program a build's chips merged into ``programs`` mesh programs (1 = the whole mesh);
        without, a program a chip (common/mesh_program.hpp). Cache misses only.)doc");

    ttnn::bind_function<"gather_engine", "ttnn.bringup.ds41.">(
        mod,
        R"doc(
        One launch of the gather engine (deepseek_v41_flash_d_p GE.1): ENGINE walks a static piece table (a DRAM
        buffer the host writes at a packed chunk's start) and sends each piece's rows over the 2D fabric to the chips
        its destination map names, in quanta, paced by its control word (run / back-off / stop); a drain sends every
        piece before ``upto`` and waits for the drained deadline slots' arrivals (a mask). SIGNAL writes the control word.
        In place; returns io[0].

        Args:
            io (List[ttnn.Tensor]): ENGINE [table]; SIGNAL [any tensor on the mesh]; DERIVE [table, template, (chunk
                header)].
            plan (ttnn.bringup.ds41.GatherEnginePlan): from gather_engine_plan.
            values (List[int]): ENGINE [mode, gen, ready mask, upto, drained slots (mask), tag, pieces, oob]; SIGNAL [value];
                DERIVE [header byte offset, start].
            mesh_program (bool): OP.1: ENGINE as one program over the mesh, the chips' differing runtime-arg words
                per-device runtime args (the same kernels and bytes); False (default): a program a chip.
        )doc",
        &gather_engine,
        nb::arg("io"),
        nb::arg("plan"),
        nb::arg("values"),
        nb::kw_only(),
        nb::arg("mesh_program") = false);
}

}  // namespace ttnn::operations::bringup::ds41::gather_engine
