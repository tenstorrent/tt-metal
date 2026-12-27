// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <vector>

#include "ttnn/metal_v2_artifacts.hpp"

#include "attn_res_block_mix_device_operation_types.hpp"

namespace ttnn::experimental::prim::qsr {

struct AttnResBlockMixProgramFactory {
    using tensor_return_value_t = std::vector<Tensor>;

    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const AttnResBlockMixParams& operation_attributes,
        const AttnResBlockMixInputs& tensor_args,
        tensor_return_value_t& tensor_return_value);
};

}  // namespace ttnn::experimental::prim::qsr
