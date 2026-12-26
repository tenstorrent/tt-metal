// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// vocab_argmax scan core, reader: faces 0 and 1 of this core's run of logits tiles. The tiles stay in CB_TILES for the
// writer's id search. Compile-time args: 0 chunks, then TensorAccessorArgs (one layout for every chunk).
// Runtime args: 0 core, 1 first tile, 2 tiles. Common runtime args: per chunk its first tile and its address.
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t cb_tiles = 0, half_bytes = 1024;
constexpr uint32_t chunks = get_compile_time_arg_val(0);

void kernel_main() {
    const uint32_t first = get_arg_val<uint32_t>(1), count = get_arg_val<uint32_t>(2);
    constexpr auto args = TensorAccessorArgs<1>();
    cb_reserve_back(cb_tiles, count);
    uint32_t to = get_write_ptr(cb_tiles);
    uint32_t chunk = 0;
    for (uint32_t tile = first; tile < first + count; ++tile, to += half_bytes) {
        while (chunk + 1 < chunks && tile >= get_common_arg_val<uint32_t>(2 * (chunk + 1))) {
            ++chunk;
        }
        const auto logits = TensorAccessor(args, get_common_arg_val<uint32_t>(2 * chunk + 1));
        noc_async_read(logits.get_noc_addr(tile - get_common_arg_val<uint32_t>(2 * chunk)), to, half_bytes);
    }
    noc_async_read_barrier();
    cb_push_back(cb_tiles, count);
}
