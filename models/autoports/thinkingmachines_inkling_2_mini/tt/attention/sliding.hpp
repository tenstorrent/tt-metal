// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shape.hpp"

#if !defined(INK_FUSED_SLIDING) || !defined(INK_BYTE_KV) || !defined(INK_SAT_BYTES) || !defined(INK_HEAD_CACHE) || \
    !defined(INKLING_FIXED_SPLITS) || !defined(INKLING_DUAL_KV) || !defined(INKLING_FAST_DECODE) ||                \
    defined(INK_WIDE_CACHE_ROWS)
#error "The sliding helper needs the B1 SAT layout and unpacked prologue rows"
#endif

namespace ink::attn::sliding {
constexpr unsigned high_bytes = 32768;
constexpr unsigned page_bytes = 2 * high_bytes;
constexpr unsigned updated = 1;
constexpr unsigned is_value = 2;

// K swaps the tile axes, V keeps the ordinary order. Within tiles
// the original four faces stay in order for both operands.
inline unsigned tile(unsigned index, bool value) { return value ? index : index % 4 * 4 + index / 4; }

inline unsigned lane(unsigned row, unsigned j, bool value) {
    return tile(row / 32 * 4 + j / 2, value) * 1024 + tile_offset(row, j % 2);
}
}  // namespace ink::attn::sliding
