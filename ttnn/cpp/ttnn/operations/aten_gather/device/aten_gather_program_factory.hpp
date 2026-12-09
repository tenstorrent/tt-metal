// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <variant>

#include <tt-metalium/program.hpp>
#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/distributed/types.hpp"
#include "aten_gather_device_operation_types.hpp"

namespace ttnn::operations::aten_gather {

// The op's kernels (root-relative); CMakeLists.txt installs them at this path.
constexpr const char* kKernelDir = "ttnn/cpp/ttnn/operations/aten_gather/device/kernels/";

// One factory per realization (planner::Realization). Each create_descriptor reads planner::solve_plan (const&) and
// builds the Python descriptor of that realization; each override_runtime_arguments writes only the tensor
// addresses (common-arg address slots), skipping the writes when they repeat the last hit. The kernel indices are
// those of the args header.
#define ATEN_GATHER_DECLARE_FACTORY(Name)                                                        \
    struct Name {                                                                                \
        static tt::tt_metal::ProgramDescriptor create_descriptor(                                \
            const AtenGatherParams& attrs, const AtenGatherInputs& t, Tensor& output);           \
        static void override_runtime_arguments(                                                  \
            tt::tt_metal::Program& program,                                                      \
            const AtenGatherParams& attrs,                                                       \
            const AtenGatherInputs& t,                                                           \
            Tensor& output,                                                                      \
            const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt); \
    }

ATEN_GATHER_DECLARE_FACTORY(RowGatherSpanProgramFactory);
ATEN_GATHER_DECLARE_FACTORY(RowGatherColumnProgramFactory);
ATEN_GATHER_DECLARE_FACTORY(TileGatherProgramFactory);
ATEN_GATHER_DECLARE_FACTORY(ColSelectProgramFactory);
ATEN_GATHER_DECLARE_FACTORY(GatherStagedProgramFactory);
ATEN_GATHER_DECLARE_FACTORY(GatherDirectProgramFactory);
// The span realization with the NoC read split (the east reader / writer pair after the west one). The same descriptor
// as RowGatherSpanProgramFactory; the alternative records the split, so a hit knows the kernels without the planner.
ATEN_GATHER_DECLARE_FACTORY(RowGatherSpanSplitProgramFactory);

#undef ATEN_GATHER_DECLARE_FACTORY

// The device operation's program_factory_t: planner::Realization order, then the span realization's split form
// (select_program_factory maps solve_plan(...).realization, and for the span realization its split_read_nocs).
using AtenGatherProgramFactories = std::variant<
    RowGatherSpanProgramFactory,
    RowGatherColumnProgramFactory,
    TileGatherProgramFactory,
    ColSelectProgramFactory,
    GatherStagedProgramFactory,
    GatherDirectProgramFactory,
    RowGatherSpanSplitProgramFactory>;

}  // namespace ttnn::operations::aten_gather
