// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// The chunk walk of one gathered slice for one port (shared by the port reader and the port sender, and replicated
// on the host by `_chunks_per_slice`). Slice q occupies tile-columns [q*Wt, (q+1)*Wt) of every output tile-row r
// (output page r*GWt + q*Wt + c). Interleaved pages c, c+B, c+2B, ... (B = DRAM banks) of one row sit consecutively in
// one bank, so a chunk is a run of up to run_pages of them: one NoC read, one fabric packet, one contiguous write on
// the peer. Chunk classes (row r, residue j < min(B, Wt)) are dealt round-robin to the L links; this port takes the
// classes with class index % L == link. f(first_page, n_pages, idx): idx = the chunk's index in this port's walk.
template <typename F>
FORCE_INLINE void for_each_chunk(
    uint32_t rows,
    uint32_t GWt,
    uint32_t Wt,
    uint32_t slice,
    uint32_t num_banks,
    uint32_t run_pages,
    uint32_t link,
    uint32_t num_links,
    F&& f) {
    const uint32_t nj = Wt < num_banks ? Wt : num_banks;
    uint32_t idx = 0;
    uint32_t cls = 0;  // class counter modulo num_links
    for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t base = r * GWt + slice * Wt;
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
                f(base + j + m * num_banks, n, idx++);
            }
        }
    }
}
