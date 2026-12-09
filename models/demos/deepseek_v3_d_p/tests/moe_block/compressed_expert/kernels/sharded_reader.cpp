// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Hands the compute the sharded activations (in_cb, in_tiles) and weights (w_cb, w_tiles): no data moves.
#include <cstdint>

#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t in_cb = get_named_compile_time_arg_val("in_cb");
    constexpr uint32_t in_tiles = get_named_compile_time_arg_val("in_tiles");
    constexpr uint32_t w_cb = get_named_compile_time_arg_val("w_cb");
    constexpr uint32_t w_tiles = get_named_compile_time_arg_val("w_tiles");

    cb_reserve_back(w_cb, w_tiles);
    cb_push_back(w_cb, w_tiles);
    cb_reserve_back(in_cb, in_tiles);
    cb_push_back(in_cb, in_tiles);
}
