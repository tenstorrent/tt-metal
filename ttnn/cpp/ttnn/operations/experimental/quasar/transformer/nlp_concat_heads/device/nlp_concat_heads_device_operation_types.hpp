// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/tensor/tensor.hpp"

namespace ttnn::prim::qsr {

struct NlpConcatHeadsParams {
    tt::tt_metal::MemoryConfig output_mem_config;
};

}  // namespace ttnn::prim::qsr
