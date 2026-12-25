// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// The chunk walk of this chip's own slice for one port (shared by the port reader and sender; replicated on the host
// by `_row_links`). Input tile-row r holds pages r*Wt + c; in the gathered output the slice sits at pages
// r*GWt + p*Wt + c. Interleaved pages c, c+B, c+2B, ... (B = DRAM banks) are consecutive in one bank in both, so a
// chunk is a run of up to run_pages of them: one NoC read, one fabric packet, one contiguous write on every peer.
// Chunk classes (row r, residue j < min(B, Wt)) are dealt round-robin to the L links (the class counter runs on across
// rows); this port takes the classes with class % L == link.
// f(row, in_page, out_page, n_pages, last_of_row): last_of_row = the port's last chunk of row r (its arrival
// increment).
template <typename F>
FORCE_INLINE void for_each_own_chunk(
    uint32_t rows,
    uint32_t GWt,
    uint32_t Wt,
    uint32_t p,
    uint32_t num_banks,
    uint32_t run_pages,
    uint32_t link,
    uint32_t num_links,
    F&& f) {
    const uint32_t nj = Wt < num_banks ? Wt : num_banks;
    uint32_t cls = 0;
    for (uint32_t r = 0; r < rows; ++r) {
        // last residue of this row owned by my link
        uint32_t last_j = nj;
        {
            uint32_t c = cls;
            for (uint32_t j = 0; j < nj; ++j) {
                if (c == link) {
                    last_j = j;
                }
                if (++c == num_links) {
                    c = 0;
                }
            }
        }
        const uint32_t in_base = r * Wt;
        const uint32_t out_base = r * GWt + p * Wt;
        for (uint32_t j = 0; j < nj; ++j) {
            const bool mine = cls == link;
            if (++cls == num_links) {
                cls = 0;
            }
            if (!mine) {
                continue;
            }
            const uint32_t per = (Wt - j + num_banks - 1) / num_banks;  // pages j, j+B, ... < Wt
            for (uint32_t m = 0; m < per; m += run_pages) {
                const uint32_t n = (per - m) < run_pages ? (per - m) : run_pages;
                const uint32_t off = j + m * num_banks;
                f(r, in_base + off, out_base + off, n, j == last_j && m + run_pages >= per);
            }
        }
    }
}
