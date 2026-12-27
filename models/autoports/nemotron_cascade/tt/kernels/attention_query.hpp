// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace cascade_query {
#ifdef SPLIT_QUERY
constexpr uint32_t tiles = 8;
#else
constexpr uint32_t tiles = 4;
#endif
#ifdef SPLIT_KEY
// An extra 128-channel low K. Pad to full Blackhole DRAM stripes.
// The V low column is not part of the KV cache or the calculation.
constexpr uint32_t stride = 80, key_tiles = 32;
#else
constexpr uint32_t stride = tiles * 8 + 8, key_tiles = 16;
#endif
constexpr uint32_t low_columns = stride - 40;
}  // namespace cascade_query
