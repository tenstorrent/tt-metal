// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"

#ifdef TILED_INDEX_CACHE
namespace index_cache {
static_assert(NUM_DRAM_BANKS == 8);

// Keep the external [slots,128] BF16 allocation. A 32-token page has
// 4 x 256 B contiguous bytes per bank. A bank stores two adjacent
// faces of one tile, with positions 0..15 or 16..31 down the face.
template <class Cache>
inline void store(const Cache& keys, uint32_t slot, uint32_t source, uint32_t scratch) {
    const uint32_t page = slot & ~31u;
    const uint32_t half = (slot >> 4) & 1;
    const uint32_t offset = (slot & 15) * 32;
    // Keep the low six address bits equal across each 32-byte write.
    noc_async_read(get_noc_addr(source), scratch + 32, 256);
    noc_async_read_barrier();
    for (uint32_t i = 0; i < 4; ++i) {
        const auto dst = keys.get_noc_addr(page + 2 * i + half) + offset;
        const uint32_t left = slot & 1 ? scratch + 32 : source;
        const uint32_t right = slot & 1 ? source : scratch + 32;
        noc_async_write(left + 64 * i, dst, 32);
        noc_async_write(right + 64 * i + 32, dst + 512, 32);
    }
}

template <class Cache>
inline void read_page(const Cache& keys, uint32_t page, uint32_t n, uint32_t dst, uint32_t id) {
    for (uint32_t j = 0; j < 8; ++j) {
        const auto bank = (id + j) & 7;
        const auto src = keys.get_noc_addr(page + bank);
        const auto target = dst + bank * 1024;
        const auto first = (bank % 2) * 16;
        if (n >= first + 16) {
            noc_async_read(src, target, 1024);
        } else {
            // The last partial tile never reads beyond the causal end.
            const uint32_t bytes = n > first ? (n - first) * 32 : 0;
            for (uint32_t face = 0; face < 1024; face += 512) {
                if (bytes) {
                    noc_async_read(src + face, target + face, bytes);
                }
                for (uint32_t z = bytes; z < 512; z += MEM_ZEROS_SIZE) {
                    const uint32_t left = 512 - z;
                    noc_async_read(
                        get_noc_addr(MEM_ZEROS_BASE), target + face + z, left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
                }
            }
        }
    }
}

// Refinement needs a single row. Every DRAM source and L1 destination
// starts on a 64-byte boundary. For odd positions also read the preceding
// row and select the upper half of every 64-byte slot.
template <class Cache>
inline uint32_t read_key(const Cache& keys, uint32_t slot, uint32_t scratch) {
    const uint32_t base = (slot & ~31u) + ((slot >> 4) & 1);
    const uint32_t offset = (slot & 14) * 32;
    const uint32_t skip = (slot & 1) * 32;
    for (uint32_t d = 0; d < 4; ++d) {
        const auto src = keys.get_noc_addr(base + 2 * d) + offset;
        noc_async_read(src, scratch + 128 * d, skip + 32);
        noc_async_read(src + 512, scratch + 128 * d + 64, skip + 32);
    }
    return scratch + skip;
}
}  // namespace index_cache
#endif
