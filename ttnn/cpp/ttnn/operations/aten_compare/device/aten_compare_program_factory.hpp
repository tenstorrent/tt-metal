// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/program.hpp>
#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/distributed/types.hpp"
#include "aten_compare_device_operation_types.hpp"

namespace ttnn::operations::aten_compare {

// One program for both regimes (tile_stream, row1_gather): reader / writer / compute in the order of
// aten_compare::kernel (kernels/aten_compare_args.hpp).
//   create_descriptor          cache miss: looks up the memoized plan (aten_compare_planner.hpp) and emits CBs,
//                              kernels and every argument;
//   override_runtime_arguments cache hit: writes the tensor addresses (reader / writer common args) and the
//                              compute NUMBER_BITS / NUMBER_CLASS (common args); everything else is fixed by the key.
struct AtenCompareProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const AtenCompareParams& attrs, const AtenCompareInputs& t, Tensor& output);

    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const AtenCompareParams& attrs,
        const AtenCompareInputs& t,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::operations::aten_compare
