// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "move_expert_slot_device_operation_types.hpp"

namespace ttnn::experimental::prim {

struct MoveExpertSlotProgramFactory {
    // Empty off the source and destination chips.
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const MoveExpertSlotParams& operation_attributes,
        const MoveExpertSlotInputs& tensor_args,
        Tensor& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate);
};

}  // namespace ttnn::experimental::prim
