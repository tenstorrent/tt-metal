// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "ttnn/tensor/tensor.hpp"

namespace ttnn::experimental::prim {

struct Ct2SubConv0Dw0Params {
    uint32_t batch_size = 4;
    uint32_t input_height = 3584;
    uint32_t input_width = 128;
    tt::tt_metal::MemoryConfig output_mem_config;
};

struct Ct2SubConv0Dw0Inputs {
    Tensor input;       // [1, 1, B*H0, W0] BF16 ROW_MAJOR DRAM
    Tensor lengths;     // [1, 1, 1, 2*B] INT32 ROW_MAJOR DRAM: [L1_0..L1_{B-1}, L2_0..L2_{B-1}]
    Tensor w0_mat;      // [1, 1, 32, C] BF16 TILE DRAM (rows 0..8 = conv0_w, row 9 = conv0_b)
    Tensor w1_packed;   // [1, 1, 10*32, C] BF16 TILE DRAM (rows 0..8 = dw0_w bcast, row 9 = dw0_b bcast)
    Tensor e_sel;       // [1, 1, 3*32, 64] BF16 TILE DRAM (3 stride-2 [32, 64] selection matrices)
    Tensor pw0_w;       // [1, 1, 256, 256] BF16 TILE DRAM (64 tiles)
    Tensor pw0_b;       // [1, 1, 32, 256] BF16 TILE DRAM (8 tiles, bias broadcast across all 32 rows)
};

}  // namespace ttnn::experimental::prim
