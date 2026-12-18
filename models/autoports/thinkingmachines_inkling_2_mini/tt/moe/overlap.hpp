// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace ink::moe {
#if defined(INK_MOE_TANDEM) || defined(INK_MOE_TWIN)
#if !defined(INK_MOE_EARLY) || !defined(INK_MOE_WRITER_ROWS)
#error "A split gate and up projection needs the writer weight stream"
#endif
// The first reader row (TANDEM), or the first two (TWIN), splits
// one W13 stripe between BRISC and NCRISC. All rows use the same
// channel order and FP32 accumulation as the unsplit projection.
inline bool split_w13(uint32_t worker) {
#ifdef INK_MOE_TWIN
    constexpr uint32_t split = 2;
#else
    constexpr uint32_t split = 1;
#endif
    return worker >= 9 * INK_MOE_WRITER_ROWS && worker < 9 * (INK_MOE_WRITER_ROWS + split);
}
#endif

#ifdef INK_MOE_SIX
constexpr uint32_t pushed = 6 * 9;
#else
constexpr uint32_t pushed = 5 * 9;
#endif

#ifdef INK_MOE_SEVEN
// Pull rows 5 and 4 while the last physical row (3) computes SiTU.
constexpr uint32_t prefix = 7 * 9;
#elif defined(INK_MOE_SPLIT)
// Row 5 signals availability instead of writing 72 destinations.
// Its 9 stripes can be pulled before the last two physical rows arrive.
constexpr uint32_t prefix = 6 * 9;
#else
constexpr uint32_t prefix = pushed;
#endif

#ifdef INK_MOE_SEVEN
// (0, 1, 2, 7, 6, 5, 4, 3) is also an involution.
inline uint32_t exchange_rows(uint32_t i) { return i < 27 ? i : 9 * (10 - i / 9) + i % 9; }
#else
// In B1 with three writer rows, physical rows 3 and 4 are last to finish
// reading W13. Swap these rows with 6 and 7. The permutation is its own
// inverse, so it also maps a sorted expert stripe to its physical worker.
// Down weights and the matmul keep the original sorted expert order.
inline uint32_t exchange_rows(uint32_t i) { return i < 27 || (i >= 45 && i < 54) ? i : i < 45 ? i + 27 : i - 27; }
#endif
}  // namespace ink::moe
