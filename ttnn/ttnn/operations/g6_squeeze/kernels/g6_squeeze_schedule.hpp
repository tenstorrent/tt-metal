// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Shared block schedule of g6_squeeze (reader and writer walk the identical schedule,
// so CB push count == wait count by construction).
//
// Pages are enumerated in bank-major order q: bank 0's pages (bank-local j = 0..L_0-1),
// then bank 1's, ...  With base = P / NB and rem = P % NB, bank b holds
// L_b = base + (b < rem) pages and its first q is qb_b = b*base + min(b, rem);
// q in bank b has j = q - qb_b and page id p = b + NB*j.  Pages with consecutive j in
// one bank are contiguous at stride aligned_page_size, so a run of n is one NoC transfer.
#pragma once

#include <cstdint>

namespace g6_squeeze {

// Calls f(page_id, n) for every block of the core's q-range [q_start, q_start + q_count):
// n <= block_pages consecutive bank-local pages of one bank, first page id page_id.
template <uint32_t num_pages, uint32_t num_banks, uint32_t block_pages, typename F>
inline void for_each_block(uint32_t q_start, uint32_t q_count, F&& f) {
    constexpr uint32_t base = num_pages / num_banks;
    constexpr uint32_t rem = num_pages % num_banks;
    constexpr uint32_t big_span = rem * (base + 1);  // q's covered by banks with base+1 pages

    uint32_t q = q_start;
    const uint32_t q_end = q_start + q_count;
    while (q < q_end) {
        // Locate (bank, j) of q.
        uint32_t bank, j, bank_len;
        if (q < big_span) {
            bank = q / (base + 1);
            j = q - bank * (base + 1);
            bank_len = base + 1;
        } else {
            // base > 0 here (q < num_pages and q >= rem*(base+1) implies base >= 1).
            const uint32_t off = q - big_span;
            bank = rem + off / base;
            j = off - (bank - rem) * base;
            bank_len = base;
        }
        // Segment: the rest of this bank, clipped to the core's range.
        uint32_t seg = bank_len - j;
        if (seg > q_end - q) {
            seg = q_end - q;
        }
        // Cut the segment into blocks.
        uint32_t page_id = bank + num_banks * j;
        uint32_t left = seg;
        while (left > 0) {
            const uint32_t n = left < block_pages ? left : block_pages;
            f(page_id, n);
            page_id += num_banks * n;
            left -= n;
        }
        q += seg;
    }
}

}  // namespace g6_squeeze
