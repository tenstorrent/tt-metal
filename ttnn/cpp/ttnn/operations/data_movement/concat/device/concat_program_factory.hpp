// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "concat_device_operation_types.hpp"

#include "ttnn/metal_v2_artifacts.hpp"

namespace ttnn::prim {

struct ConcatProgramFactory {
    // Sticks the Quasar ROW_MAJOR interleaved path reads per barrier, or 0 where the program keeps one stick per
    // barrier. The answer depends on the L1 that is free when it is asked, so it is part of the program hash.
    static uint32_t quasar_sticks_per_batch(const ConcatParams& operation_attributes, const ConcatInputs& tensor_args);

    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const ConcatParams& operation_attributes, const ConcatInputs& tensor_args, Tensor& tensor_return_value);
};

}  // namespace ttnn::prim
