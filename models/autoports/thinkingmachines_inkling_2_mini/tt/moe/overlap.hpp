// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace ink::moe {
#ifdef INK_MOE_SIX
constexpr uint32_t pushed = 6 * 9;
#else
constexpr uint32_t pushed = 5 * 9;
#endif

#ifdef INK_MOE_SPLIT
// Row 5 signals availability instead of writing 72 destinations.
// Its 9 stripes can be pulled before the last two physical rows arrive.
constexpr uint32_t prefix = 6 * 9;
#else
constexpr uint32_t prefix = pushed;
#endif

// In B1 with three writer rows, physical rows 3 and 4 are last to finish
// reading W13. Swap these rows with 6 and 7. The permutation is its own
// inverse, so it also maps a sorted expert stripe to its physical worker.
// Down weights and the matmul keep the original sorted expert order.
inline uint32_t exchange_rows(uint32_t i) { return i < 27 || (i >= 45 && i < 54) ? i : i < 45 ? i + 27 : i - 27; }
}  // namespace ink::moe
