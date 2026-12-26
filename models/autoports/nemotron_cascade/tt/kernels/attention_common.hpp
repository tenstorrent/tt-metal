// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace cascade_attention {
static_assert(BATCH_SIZE > 0 && BATCH_SIZE <= 16);
// Keep the same logical reduction tree for all continuous batch sizes.
// Each physical worker owns a power of two contiguous logical leaves.
constexpr uint32_t group = BATCH_SIZE == 1   ? 96
                           : BATCH_SIZE == 2 ? 48
                           : BATCH_SIZE <= 4 ? 24
                           : BATCH_SIZE <= 8 ? 12
                                             : 6;
constexpr uint32_t pages_for(uint32_t position) { return position == 0xffffffffu ? 0 : position / 128 + 1; }
constexpr uint32_t leaves(uint32_t pages) { return pages < 96 ? pages : 96; }
constexpr uint32_t span(uint32_t pages) {
    uint32_t s = 1;
    while (group * s < leaves(pages)) {
        s *= 2;
    }
    return s;
}
constexpr uint32_t workers(uint32_t pages) { return (leaves(pages) + span(pages) - 1) / span(pages); }
constexpr uint32_t stop(uint32_t pages, uint32_t lane) {
    const uint32_t limit = (lane + 1) * span(pages);
    return limit < leaves(pages) ? limit : leaves(pages);
}
// Byte offset into a 32x32 bfloat16 tile of one 16-element half-row.
constexpr uint32_t half_row(uint32_t row, uint32_t half) { return (row / 16) * 1024 + half * 512 + (row % 16) * 32; }
}  // namespace cascade_attention
