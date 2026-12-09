// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/program.hpp>
#include <tt-metalium/program_descriptors.hpp>

#include "ttnn/distributed/types.hpp"
#include "aten_strided_copy_device_operation_types.hpp"

namespace ttnn::operations::aten_strided_copy {

// One factory for every program kind: create_descriptor builds the solved plan (aten_strided_copy_planner.hpp)
// into a descriptor on a miss; override_runtime_arguments looks the call's plan up (memoized) and writes every
// common-arg and per-core arg value it holds, with the src / output addresses in its address_slots. The rest
// (compile-time args, CBs, core sets, arg counts, the share group) is fixed by the program key.
struct AtenStridedCopyProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const AtenStridedCopyParams& params, const AtenStridedCopyInputs& inputs, Tensor& output);

    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const AtenStridedCopyParams& params,
        const AtenStridedCopyInputs& inputs,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate = std::nullopt);
};

}  // namespace ttnn::operations::aten_strided_copy
