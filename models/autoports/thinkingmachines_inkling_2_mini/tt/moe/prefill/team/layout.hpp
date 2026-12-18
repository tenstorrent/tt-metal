// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../layout.hpp"

namespace ink::moe::prefill::resident {
// 108 workers. W13 uses 12 groups of 9 stripes. W2 uses groups of three
// workers sharing two output stripes, each worker owning every third tile row.
constexpr uint32_t teams = 12;
constexpr uint32_t workers = 108;
constexpr uint32_t partitions = 3;
constexpr uint32_t max_span = 116;
constexpr uint32_t max_slots = teams * max_span;
constexpr uint32_t max_partition = 480;
constexpr uint32_t factors_flags = 768;
constexpr uint32_t x_pages = 88;
constexpr uint32_t output_pages = x_pages / 2;
constexpr uint32_t compact_pages = 15;
constexpr uint32_t flags_base = 896;
static_assert(max_slots * 16 >= 2048 * 8 + 3 * 128 * 15);
static_assert(max_partition * 16 >= 22 * 32 * 8 + 128 * 15);
static_assert(19 * 9216 <= x_pages * 2048);
static_assert(flags_base + max_partition / 4 <= 1024);

template <uint32_t WeightBlocks>
struct Layout {
    uint32_t waves;
    uint32_t count[partitions];
    uint32_t pad[20];
#ifdef INK_MOE_SHARE_W2
    uint32_t destinations[128];
#endif
    uint8_t expert[max_slots];
    uint8_t length[max_slots];
    uint16_t list[partitions][max_partition];
    uint16_t token[max_slots][16];
    uint32_t weight[WeightBlocks][16];
};
using Full = Layout<max_slots>;
using Compact = Layout<max_span>;
#ifdef INK_MOE_SHARE_W2
constexpr uint32_t destination_bytes = 512;
#else
constexpr uint32_t destination_bytes = 0;
#endif
constexpr uint32_t header = 96 + 2 * max_slots + 2 * partitions * max_partition + destination_bytes;
constexpr uint32_t prefix = header + 32 * max_slots;
static_assert(sizeof(Full) == prefix + max_slots * 64 && sizeof(Full) <= plan_pages * 4096);
static_assert(sizeof(Compact) <= compact_pages * 4096);
static_assert(header % 64 == 0);

inline uint32_t partition(uint32_t b, [[maybe_unused]] uint32_t blocks) {
#ifdef INK_MOE_CONTIGUOUS
    return uint32_t(b >= (blocks + 2) / 3) + uint32_t(b >= (2 * blocks + 2) / 3);
#else
    return b % 3;
#endif
}

inline uint32_t global_block(uint32_t b, uint32_t part, [[maybe_unused]] uint32_t blocks) {
#ifdef INK_MOE_CONTIGUOUS
    return b + (part * blocks + 2) / 3;
#else
    return b * 3 + part;
#endif
}

inline uint32_t local_block(uint32_t token, [[maybe_unused]] uint32_t part, [[maybe_unused]] uint32_t blocks) {
#ifdef INK_MOE_CONTIGUOUS
    return token / 32 - (part * blocks + 2) / 3;
#else
    return token / 96;
#endif
}

inline uint32_t local_pages(uint32_t blocks, uint32_t part) { return 2 * ((blocks + 2 - part) / 3); }
}  // namespace ink::moe::prefill::resident
