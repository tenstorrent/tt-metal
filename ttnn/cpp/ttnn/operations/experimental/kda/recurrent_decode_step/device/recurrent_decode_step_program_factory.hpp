// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>

#include "recurrent_decode_step_device_operation_types.hpp"
#include "ttnn/device_operation.hpp"
#include <tt-metalium/vocabulary/mesh_coord.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

namespace ttnn::experimental::prim {

struct RecurrentDecodeStepProgramFactory {
    using tensor_return_value_t = Tensor;

    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const RecurrentDecodeStepParams& operation_attributes,
        const RecurrentDecodeStepTensorArgs& tensor_args,
        tensor_return_value_t& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate);
};

}  // namespace ttnn::experimental::prim
