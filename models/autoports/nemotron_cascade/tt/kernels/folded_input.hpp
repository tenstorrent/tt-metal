// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

// The 64 vocabulary shards hold 2048 rows of 81 FP32 sticks per rank.
// Deposit the two faces directly into the consumer's FP32 tile.
template <uint32_t first>
inline void folded_column(uint32_t tokens, uint32_t col, uint32_t rows, uint32_t dst) {
    const auto* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tokens);
    for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t id = ids[row];
        const InterleavedAddrGen<true> table = {
            .bank_base_address = get_arg_val<uint32_t>(first + (id >> 11)), .page_size = 128};
        const auto src = table.get_noc_addr((id & 2047) * 81 + col);
        const uint32_t face = dst + (row / 16) * 2048 + (row % 16) * 64;
        noc_async_read(src, face, 64);
        noc_async_read(src + 64, face + 1024, 64);
    }
}
