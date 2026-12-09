// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/program.hpp>
#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/distributed/types.hpp"
#include "aten_scatter_device_operation_types.hpp"

namespace ttnn::operations::aten_scatter {

// One factory for every variant (index_copy rows / outer / cols, index_copy with a reduce, scatter): the variant
// follows from the attributes (aten_scatter_planner.hpp::variant_of), so the cached program's kernel order is
// known on a hit without re-planning (kernels/aten_scatter_args.hpp::kernel_index).
//
//   create_descriptor          (miss) plans the call (plan_aten_scatter) and builds the descriptor; `output` is x.
//   override_runtime_arguments (hit) rewrites every tensor-address common-arg slot (index, src, x, including the
//                              copy of the rows writer's args behind the split reader's) and value_bits, which the
//                              key leaves out; nothing else changes (no tensor-backed CB, every per-core arg is
//                              fixed by the shapes in the key).
struct AtenScatterProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const AtenScatterParams& attrs, const AtenScatterInputs& tensors, Tensor& output);

    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const AtenScatterParams& attrs,
        const AtenScatterInputs& tensors,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::operations::aten_scatter
