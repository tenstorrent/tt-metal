// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// The head of each wave lists up to six expert shards and up to 32
// original rows. A dense BF16 gate per (expert, packed row) follows.
namespace prompt_moe {
#ifdef LONG_PROMPT
constexpr uint32_t blocks = LONG_PROMPT;
static_assert(blocks == 8 || blocks == 16 || blocks == 32);
#else
constexpr uint32_t blocks = 4;
#endif
constexpr uint32_t stride = 136;
constexpr uint32_t header = 16;
using Words = volatile tt_l1_ptr uint32_t*;
using Halves = volatile tt_l1_ptr uint16_t*;
inline Words words(uint32_t p) { return reinterpret_cast<Words>(p); }
inline Halves halves(uint32_t p) { return reinterpret_cast<Halves>(p); }
inline void clear(uint32_t p, uint32_t size) {
    for (uint32_t i = 0; i < size; i += MEM_ZEROS_SIZE) {
        uint32_t left = size - i;
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), p + i, left < MEM_ZEROS_SIZE ? left : MEM_ZEROS_SIZE);
    }
    noc_async_read_barrier();
}
inline uint32_t offset(uint32_t t) { return (t >> 5) * 1024 + ((t >> 4) & 1) * 512 + (t & 15) * 16; }
}  // namespace prompt_moe
