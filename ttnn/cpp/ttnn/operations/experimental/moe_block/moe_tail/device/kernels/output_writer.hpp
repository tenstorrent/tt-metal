// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/dataflow/dataflow_api.h"
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/tile_bytes.hpp"

namespace moe_tail_output {
constexpr uint32_t tile_bytes = moe_block_tiles::kBf16TileBytes;

FORCE_INLINE void zero_tile(uint32_t address) {
    static_assert(tile_bytes % MEM_ZEROS_SIZE == 0);
    for (uint32_t offset = 0; offset < tile_bytes; offset += MEM_ZEROS_SIZE) {
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), address + offset, MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
}

// Avoid DRAM write acknowledgments while the same NoC is reading shared expert tiles.
// The output is interleaved and each block starts on a bank boundary.
struct Writer {
    uint32_t words;
    uint64_t addresses[NUM_DRAM_BANKS]{};
    static_assert(NUM_DRAM_BANKS <= 16);

    template <typename Accessor>
    FORCE_INLINE void write(const Accessor& output, uint32_t tile, uint32_t source) {
        const uint64_t address = output.get_noc_addr(tile);
        noc_async_write<NOC_MAX_BURST_SIZE + 1, true, true>(source, address, tile_bytes);
        const uint32_t bank = tile % NUM_DRAM_BANKS;
        invalidate_l1_cache();
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(words + bank * 16) =
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(source);
        addresses[bank] = address;
    }

    FORCE_INLINE void finish() {
        // Same VC as the posted tiles. Each bank's last word rewrite fences all its preceding writes.
        noc_async_posted_writes_flushed();
        for (uint32_t bank = 0; bank < NUM_DRAM_BANKS; ++bank) {
            if (addresses[bank]) {
                noc_async_write(words + bank * 16, addresses[bank], sizeof(uint32_t));
            }
        }
        noc_async_write_barrier();
    }
};
}  // namespace moe_tail_output
