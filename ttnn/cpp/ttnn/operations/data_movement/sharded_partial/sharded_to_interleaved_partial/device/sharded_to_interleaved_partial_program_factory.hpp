// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/operations/data_movement/sharded_partial/sharded_to_interleaved_partial/device/sharded_to_interleaved_partial_device_operation_types.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::prim {

struct ShardedToInterleavedPartialProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const ShardedToInterleavedPartialParams& operation_attributes,
        const ShardedToInterleavedPartialInputs& tensor_args,
        Tensor& output_tensor);
};

}  // namespace ttnn::prim
