// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/metal_v2_artifacts.hpp"

#include "prefix_scan_device_operation_types.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::prim {

struct PrefixScanProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const PrefixScanParams& operation_attributes, const PrefixScanInputs& tensor_args, Tensor& tensor_return_value);
};

}  // namespace ttnn::experimental::prim
