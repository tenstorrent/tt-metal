// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// This RISC's share of the q block (qtail_split.hpp). On NCRISC it first publishes the L1-resident operands.
#include <cstdint>

#define QTAIL_DATAFLOW
#include "api/dataflow/dataflow_api.h"
#include "qtail_split.hpp"

void kernel_main() {
    constexpr uint32_t cb = get_compile_time_arg_val(0);
    constexpr uint32_t Rb = get_compile_time_arg_val(1);
    constexpr uint32_t C = get_compile_time_arg_val(2);
    constexpr uint32_t sb_h = get_compile_time_arg_val(3);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(4);
    constexpr uint32_t col_stride = get_compile_time_arg_val(5);
    constexpr uint32_t num0 = get_compile_time_arg_val(6);
    constexpr uint32_t den = get_compile_time_arg_val(7);
    constexpr bool noc0 = get_compile_time_arg_val(8) != 0;
    constexpr uint32_t cb_in0 = get_compile_time_arg_val(9);
    constexpr uint32_t cb_in1 = get_compile_time_arg_val(10);
    constexpr uint32_t in0_tiles = get_compile_time_arg_val(11);
    constexpr uint32_t in1_tiles = get_compile_time_arg_val(12);
    constexpr auto q_args = TensorAccessorArgs<13>();
    const auto q = TensorAccessor(q_args, get_common_arg_val<uint32_t>(0), tile_bytes);
    if constexpr (noc0) {
        cb_reserve_back(cb_in0, in0_tiles);
        cb_push_back(cb_in0, in0_tiles);
        cb_reserve_back(cb_in1, in1_tiles);
        cb_push_back(cb_in1, in1_tiles);
    }
    qtail::write_share<Rb, C, sb_h, num0, den, noc0, col_stride, tile_bytes>(cb, q, get_arg_val<uint32_t>(0));
}
