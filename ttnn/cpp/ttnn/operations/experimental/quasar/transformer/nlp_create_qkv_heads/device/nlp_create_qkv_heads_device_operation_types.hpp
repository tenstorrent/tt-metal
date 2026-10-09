// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim::qsr {

struct NlpCreateQkvHeadsParams {
    std::uint32_t num_q_heads;
    std::uint32_t num_kv_heads;
    std::uint32_t head_dim;
    tt::tt_metal::MemoryConfig output_mem_config;
};

}  // namespace ttnn::prim::qsr
