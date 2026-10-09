// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <tuple>

#include "ttnn/device_operation.hpp"
#include "ttnn/metal_v2_artifacts.hpp"
#include "ttnn/operations/experimental/quasar/transformer/nlp_create_qkv_heads/device/nlp_create_qkv_heads_device_operation_types.hpp"

namespace ttnn::prim::qsr {

struct NlpCreateQkvHeadsProgramFactory {
    static ttnn::device_operation::ProgramArtifacts create_program_artifacts(
        const NlpCreateQkvHeadsParams& operation_attributes,
        const Tensor& input,
        std::tuple<Tensor, Tensor, Tensor>& output);
};

}  // namespace ttnn::prim::qsr
