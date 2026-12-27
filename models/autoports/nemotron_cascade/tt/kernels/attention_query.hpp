// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#if defined(GQA_KEY_BITS) && (!defined(SPLIT_QUERY) || !defined(SPLIT_KEY))
#error "A shared K grid requires both K and Q residuals"
#endif

namespace cascade_query {
#ifdef SPLIT_VALUE
#ifndef SPLIT_KEY
#error "Split values occupy the remaining low projection columns and require split keys"
#endif
constexpr uint32_t value_tiles = 32;
#else
constexpr uint32_t value_tiles = 16;
#endif
#ifdef SPLIT_QUERY
constexpr uint32_t tiles = 8;
#else
constexpr uint32_t tiles = 4;
#endif
#ifdef SPLIT_KEY
// An extra 128-channel low K. Pad to full Blackhole DRAM stripes.
// The final four columns also hold the optional low value plane.
constexpr uint32_t stride = 80, key_tiles = 32;
#else
constexpr uint32_t stride = tiles * 8 + 8, key_tiles = 16;
#endif
constexpr uint32_t low_columns = stride - 40;
}  // namespace cascade_query
