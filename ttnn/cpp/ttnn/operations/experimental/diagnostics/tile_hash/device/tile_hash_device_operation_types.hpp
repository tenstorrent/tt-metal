// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::prim {

struct TileHashParams {
    const tt::tt_metal::MemoryConfig output_memory_config;
};

}  // namespace ttnn::experimental::prim
