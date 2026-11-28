// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Operands are L1-resident (sharded CBs): publish every K-block at once.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t cb_in0 = get_compile_time_arg_val(0);
    constexpr uint32_t cb_in1 = get_compile_time_arg_val(1);
    constexpr uint32_t in0_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t in1_tiles = get_compile_time_arg_val(3);
    cb_reserve_back(cb_in0, in0_tiles);
    cb_push_back(cb_in0, in0_tiles);
    cb_reserve_back(cb_in1, in1_tiles);
    cb_push_back(cb_in1, in1_tiles);
}
