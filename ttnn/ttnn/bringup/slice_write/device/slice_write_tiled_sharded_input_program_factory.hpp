// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "slice_write_device_operation_types.hpp"
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

namespace ttnn::experimental::bringup::prim::bringup {

struct SliceWriteTiledShardedInputProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const SliceWriteParams& operation_attributes, const SliceWriteInputs& tensor_args, Tensor& tensor_return_value);
};

}  // namespace ttnn::experimental::bringup::prim::bringup
