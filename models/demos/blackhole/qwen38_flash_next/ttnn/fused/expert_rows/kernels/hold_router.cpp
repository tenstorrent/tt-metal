// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// expert_rows.Prediction: this core's router columns into its L1 in the program before the one that predicts with them,
// behind that program's own reads.  Both data-movement RISCs run this, each for every other column.  Compile-time args:
// 0 cycles to wait, 1 bytes of a router tile.  Common runtime args: 0 router address, 1 L1 address, 2.. the router's
// pieces as expert_reader.cpp's.  Runtime args: 0 core.
#include "predict.h"

void kernel_main() {
    const uint32_t start = get_timestamp_32b();
    constexpr uint32_t tile = get_compile_time_arg_val(1);
    while (get_timestamp_32b() - start < get_compile_time_arg_val(0)) {
    }
    const uint32_t to = get_common_arg_val<uint32_t>(1);
    for (uint32_t i = noc_index, c = get_arg_val<uint32_t>(0) + i * PREDICT_CORES; c < COLUMNS;
         i += 2, c += 2 * PREDICT_CORES) {
        router_column<tile>(c, get_common_arg_val<uint32_t>(0), 2, to + i * K_TILES * tile);
    }
    noc_async_read_barrier();
}
