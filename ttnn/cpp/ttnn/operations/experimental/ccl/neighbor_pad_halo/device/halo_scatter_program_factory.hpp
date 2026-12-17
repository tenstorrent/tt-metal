// SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "halo_scatter_device_operation_types.hpp"
#include "ttnn/device_operation.hpp"

#include <tt-metalium/workload/legacy/program_descriptors.hpp>

namespace ttnn::experimental::prim {

// No fabric: every device runs the same program on its own shard.
struct NpHaloScatterProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const NpHaloScatterParams& operation_attributes,
        const NpHaloScatterInputs& tensor_args,
        Tensor& tensor_return_value);
};

}  // namespace ttnn::experimental::prim
