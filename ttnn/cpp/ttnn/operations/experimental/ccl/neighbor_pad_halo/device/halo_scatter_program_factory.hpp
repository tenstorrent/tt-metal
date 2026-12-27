// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "halo_scatter_device_operation_types.hpp"
#include "ttnn/device_operation.hpp"
#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::experimental::prim {

// No fabric: every device runs the same program on its own shard.
struct NpHaloScatterProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const NpHaloScatterParams& operation_attributes,
        const NpHaloScatterInputs& tensor_args,
        Tensor& tensor_return_value);
};

}  // namespace ttnn::experimental::prim
