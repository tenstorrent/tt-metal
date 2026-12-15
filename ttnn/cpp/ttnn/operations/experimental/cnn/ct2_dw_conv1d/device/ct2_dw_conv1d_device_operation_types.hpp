// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::prim {

struct Ct2DwConv1dParams {
    uint32_t batch_size = 4;
    uint32_t seq_len = 448;
    uint32_t kernel_size = 9;
    bool apply_silu = true;
    bool out_bfp8 = false;
    tt::tt_metal::MemoryConfig output_mem_config;
};

struct Ct2DwConv1dInputs {
    Tensor input;
    Tensor weight_packed;
};

}  // namespace ttnn::experimental::prim
