// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Injector schedule shared by the qr and [wk | wp] injectors: the staging CB (same index, size and address as the
// receivers' landing CB) is used as `depth` fixed slots; block b is multicast from slot b % depth to the same
// address on every receiver while block b + 1 is read from DRAM into the next slot.
#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"

template <typename Pipe, typename ReadBlock>
FORCE_INLINE void multicast_blocks(
    uint32_t cb,
    uint32_t depth,
    uint32_t block_tiles,
    uint32_t block_bytes,
    uint32_t num_blocks,
    Pipe& pipe,
    ReadBlock&& read_block) {
    cb_reserve_back(cb, depth * block_tiles);
    const uint32_t base = get_write_ptr(cb);
    read_block(0, base);
    for (uint32_t b = 0; b < num_blocks; ++b) {
        noc_async_read_barrier();
        const uint32_t slot = base + (b % depth) * block_bytes;
        const bool prefetch = depth > 1 && b + 1 < num_blocks;
        if (prefetch) {
            read_block(b + 1, base + ((b + 1) % depth) * block_bytes);
        }
        pipe.send(slot, slot, block_bytes);
        if (!prefetch && b + 1 < num_blocks) {
            read_block(b + 1, base + ((b + 1) % depth) * block_bytes);
        }
    }
}
