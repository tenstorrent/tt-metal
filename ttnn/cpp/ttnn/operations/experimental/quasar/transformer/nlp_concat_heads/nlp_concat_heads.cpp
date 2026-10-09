// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "ttnn/operations/experimental/quasar/transformer/nlp_concat_heads/nlp_concat_heads.hpp"
#include "ttnn/operations/experimental/quasar/transformer/nlp_concat_heads/device/nlp_concat_heads_device_operation.hpp"

namespace ttnn::operations::experimental::quasar {

ttnn::Tensor nlp_concat_heads(const Tensor& input_tensor, const std::optional<MemoryConfig>& memory_config) {
    return ttnn::prim::qsr::nlp_concat_heads(input_tensor, memory_config);
}

}  // namespace ttnn::operations::experimental::quasar
