// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tt-metalium/program_descriptors.hpp>

#include "gdn_conv_decode_device_operation_types.hpp"
#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim {

struct GdnConvDecodeProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const GdnConvDecodeParams& attrs, const GdnConvDecodeInputs& in, Tensor& output);
};

}  // namespace ttnn::prim
