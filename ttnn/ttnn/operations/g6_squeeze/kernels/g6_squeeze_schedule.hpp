// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Shared block schedule of g6_squeeze (reader and writer walk the identical schedule,
// so CB push count == wait count by construction).
//
// Page order q. The flat page range [0, P) is cut into superblocks of S = run_pages * NB
// consecutive page ids (the last one may be short); superblocks are visited in order and,
// inside a superblock of length Ps starting at page s0, pages are enumerated bank-major:
// bank 0's pages (bank-local j = 0..L_0-1), then bank 1's, ...  With base = Ps / NB and
// rem = Ps % NB, bank b holds L_b = base + (b < rem) pages and its first local q is
// b*base + min(b, rem); local q in bank b has j = q - qb_b and page id p = s0 + b + NB*j
// (s0 is a multiple of NB, so p stays in bank b).  Pages with consecutive j in one bank
// are contiguous at stride aligned_page_size, so a run of n is one NoC transfer.
//   run_pages = 0 (or >= ceil(P / NB)): one superblock = the whole tensor — pure bank-major
//     order, a core's range sits inside one or two banks (longest runs).
//   small run_pages: every core's range sweeps all NB banks in runs of <= run_pages pages.
#pragma once

#include <cstdint>

namespace g6_squeeze {

// Calls f(q_block, n) for every block of the core's q-range [q_start, q_start + q_count):
// consecutive q-windows of block_pages (the last may be short). One block = one CB slot.
template <uint32_t block_pages, typename F>
inline void for_each_block(uint32_t q_start, uint32_t q_count, F&& f) {
    const uint32_t q_end = q_start + q_count;
    for (uint32_t q = q_start; q < q_end; q += block_pages) {
        const uint32_t left = q_end - q;
        f(q, left < block_pages ? left : block_pages);
    }
}

// Calls g(page_id, n, slot_offset_pages) for every bank-local run inside the q-window
// [q_start, q_start + q_count): n consecutive bank-local pages of one bank, first page id
// page_id, landing at page offset slot_offset_pages of the block's CB slot.
template <uint32_t num_pages, uint32_t num_banks, uint32_t run_pages, typename G>
inline void for_each_run(uint32_t q_start, uint32_t q_count, G&& g) {
    constexpr uint32_t sb_size =
        (run_pages == 0 || run_pages * num_banks >= num_pages) ? num_pages : run_pages * num_banks;

    uint32_t q = q_start;
    const uint32_t q_end = q_start + q_count;
    while (q < q_end) {
        // Superblock of q.
        const uint32_t s0 = (q / sb_size) * sb_size;
        const uint32_t sb_len = (num_pages - s0) < sb_size ? (num_pages - s0) : sb_size;
        const uint32_t base = sb_len / num_banks;
        const uint32_t rem = sb_len % num_banks;
        const uint32_t big_span = rem * (base + 1);  // local q's covered by banks with base+1 pages
        const uint32_t lq = q - s0;

        // Locate (bank, j) of local q.
        uint32_t bank, j, bank_len;
        if (lq < big_span) {
            bank = lq / (base + 1);
            j = lq - bank * (base + 1);
            bank_len = base + 1;
        } else {
            // base > 0 here (lq < sb_len and lq >= rem*(base+1) implies base >= 1).
            const uint32_t off = lq - big_span;
            bank = rem + off / base;
            j = off - (bank - rem) * base;
            bank_len = base;
        }
        // Run: the rest of this bank in this superblock, clipped to the window.
        uint32_t n = bank_len - j;
        if (n > q_end - q) {
            n = q_end - q;
        }
        g(s0 + bank + num_banks * j, n, q - q_start);
        q += n;
    }
}

}  // namespace g6_squeeze
