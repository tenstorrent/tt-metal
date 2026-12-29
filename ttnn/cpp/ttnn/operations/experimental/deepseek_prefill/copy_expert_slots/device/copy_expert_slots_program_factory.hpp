// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "copy_expert_slots_device_operation_types.hpp"

namespace ttnn::experimental::prim {

// Lanes run toward the next and the previous chip.
constexpr uint32_t kDirections = 2;

// Chips a lane reaches in one direction from `row` of a column of `rows` chips.
uint32_t copy_expert_slots_reach(uint32_t rows, uint32_t row, bool forward, ttnn::ccl::Topology topology);

struct CopyExpertSlotsProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const CopyExpertSlotsParams& operation_attributes,
        const CopyExpertSlotsInputs& tensor_args,
        Tensor& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate);
};

}  // namespace ttnn::experimental::prim
