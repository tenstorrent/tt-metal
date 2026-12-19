// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#ifdef INK_BURST_PAIR
#if !defined(INK_FLOAT_ATTN) || !defined(INK_TYPED_PLANES) || !defined(INK_BURST_KV)
#error "Paired 4 KiB reads require paired control and grouped K steps"
#endif
#endif

namespace ink::attn::burst {
// On an eight-bank interleaved tensor, tile j and tile j+8 are
// contiguous in DRAM. Keep that order within each 4 KiB read.
inline constexpr bool keys([[maybe_unused]] bool full) {
#if (defined(INK_BURST_KV) && !defined(INK_PAIRED_ATTN)) || defined(INK_BURST_PAIR)
    return full;
#else
    return false;
#endif
}
inline constexpr bool values(bool full, unsigned pos, unsigned page) { return keys(full) && page < pos / 128; }
// K arrives by transposed 4x4 tile column, with key rows 0,2,1,3.
// Packing QK with this self-inverse permutation restores page order.
inline constexpr unsigned key_pair(unsigned j) { return (j % 4) * 4 + j / 4 * 2; }
inline constexpr unsigned score(unsigned j) { return (j % 2) * 2 + j / 2; }
// V arrives by row pair, two tiles per column. Unpack restores the
// original reduction order by streaming columns with tile stride two.
inline constexpr unsigned value_row(unsigned k) { return k % 2 * 8 + k / 2; }
}  // namespace ink::attn::burst
