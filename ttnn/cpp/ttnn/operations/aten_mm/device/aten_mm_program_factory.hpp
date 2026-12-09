// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/program.hpp>
#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/distributed/types.hpp"
#include "aten_mm_device_operation_types.hpp"

namespace ttnn::operations::aten_mm {

// One program per call (reader, writer, compute; kernel indices in kernels/aten_mm_args.hpp, kernel::*).
//   create_descriptor          cache miss: looks up the memoized plan (aten_mm_planner.hpp, solve_plan), lays out the
//                              work split, CBs, multicast channels, semaphores and every kernel argument.
//   override_runtime_arguments cache hit: writes only the tensor addresses — reader common A / B, writer common OUT /
//   A,
//                              and the reader's per-core BIAS_ADDR slot on every core that has args. The key
//                              (attributes
//                              + tensor specs) pins everything else.
struct AtenMmProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const AtenMmParams& attrs, const AtenMmInputs& t, Tensor& output);

    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const AtenMmParams& attrs,
        const AtenMmInputs& t,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::operations::aten_mm
