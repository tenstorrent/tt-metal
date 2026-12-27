// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "attention_common.hpp"

namespace cascade_attention {
// Sixteen tiles per K or V block, two per DRAM bank. V runs on
// the opposite NoC for long histories and starts four banks away.
template <bool value>
constexpr uint32_t tile_order(uint32_t j, uint32_t core, bool split) {
    if (!split) {
        return j;
    }
    const uint32_t start = core + (value ? 4 : 0);
    return ((start + j / 2) & 7) + (j & 1) * 8;
}

// Only move the V stream to a second NoC if there is enough time to
// recover the initial wait for the Q projection on the writer.
#ifdef GQA_B1_STREAM
static_assert(BATCH_SIZE == 1 && GQA_B1_STREAM > 0 && GQA_B1_STREAM <= 8);
constexpr bool split_kv(uint32_t pages, uint32_t slots) { return pages > slots * GQA_B1_STREAM; }
#elif defined(GQA_MULTI_STREAM)
static_assert(BATCH_SIZE > 1 && GQA_MULTI_STREAM > 0 && GQA_MULTI_STREAM <= 8);
constexpr bool split_kv(uint32_t pages, uint32_t slots) { return pages > slots * GQA_MULTI_STREAM; }
#else
constexpr bool split_kv(uint32_t pages, uint32_t slots) { return pages > slots * 8; }
#endif

// Do not read any uninitialized cache values, even with a score mask. A NaN
// in an unused V row would otherwise poison P @ V even with probability zero.
inline void read_tail(const InterleavedAddrGen<true>& src, uint32_t id, uint32_t dst, uint32_t rows) {
    for (uint32_t face = 0; face < 4; ++face) {
        const uint32_t start = face / 2 * 16;
        const uint32_t bytes = rows <= start ? 0 : rows >= start + 16 ? 512 : (rows - start) * 32;
        if (bytes) {
            noc_async_read(src.get_noc_addr(id, face * 512), dst + face * 512, bytes);
        }
        for (uint32_t i = bytes; i < 512; i += MEM_ZEROS_SIZE) {
            const uint32_t remaining = 512 - i;
            noc_async_read(
                get_noc_addr(MEM_ZEROS_BASE),
                dst + face * 512 + i,
                remaining < MEM_ZEROS_SIZE ? remaining : MEM_ZEROS_SIZE);
        }
    }
}
}  // namespace cascade_attention
