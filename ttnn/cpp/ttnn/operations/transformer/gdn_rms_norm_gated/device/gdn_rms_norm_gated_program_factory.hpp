// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/program_descriptors.hpp>

#include "gdn_rms_norm_gated_device_operation_types.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim {

struct GdnRmsNormGatedProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const GdnRmsNormGatedParams& attrs, const GdnRmsNormGatedInputs& in, Tensor& output);
};

}  // namespace ttnn::prim
