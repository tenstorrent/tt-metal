// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// The packet walk of this chip's own slice for one port (shared by the port reader and sender; replicated on the host
// by `_port_packets`). Input tile-row r holds pages r*Wt + c; in the gathered output the slice sits at pages
// r*GWt + p*Wt + c. Interleaved pages c, c+B, c+2B, ... (B = DRAM banks) are consecutive in one bank in both, so an
// in-bank run of them is one NoC read and one contiguous write on every peer. Classes (row r, residue j < min(B, Wt))
// are dealt round-robin to the L links (the class counter runs on across rows); this port takes the classes with
// class % L == link.
//
// The port's in-bank runs are cut into pieces and packed into packets of exactly run_pages tiles (the last may be
// short), up to 4 pieces per packet (a fabric scatter write), packets running across row ends: fewer, fuller packets
// than one packet per run. The packet holding the port's last piece of row r carries row r's arrival increment; such a
// packet holds one increment at most, and at most 2 pieces if the increment is added while it has room (fused
// scatter write + increment). If it already holds 3-4 pieces when the row ends, the sender sends the increment as a
// separate header-only flushed packet right after it.
// f(in_pages, out_pages, ns, k, tiles, inc_row): k pieces (ns[i] pages from in_pages[i] / to out_pages[i]), tiles =
// sum of ns; inc_row = the row whose increment rides on this packet, or rows (none).
template <typename F>
FORCE_INLINE void for_each_own_packet(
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
    uint32_t in_pg[4], out_pg[4], ns[4];
    uint32_t k = 0, fill = 0, inc_row = rows;
    auto emit = [&]() {
        f(in_pg, out_pg, ns, k, fill, inc_row);
        k = 0;
        fill = 0;
        inc_row = rows;
    };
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
            uint32_t n = (Wt - j + num_banks - 1) / num_banks;  // pages j, j+B, ... < Wt
            uint32_t in = in_base + j, out = out_base + j;
            while (n > 0) {
                const uint32_t room = run_pages - fill;
                const uint32_t t = n < room ? n : room;
                const bool ends_row = j == last_j && t == n;
                if (k == 4 || (inc_row < rows && (k == 2 || ends_row))) {
                    emit();
                    continue;  // recompute room for the fresh packet
                }
                in_pg[k] = in;
                out_pg[k] = out;
                ns[k] = t;
                ++k;
                fill += t;
                in += t * num_banks;
                out += t * num_banks;
                n -= t;
                if (ends_row) {
                    inc_row = r;
                }
                if (fill == run_pages) {
                    emit();
                }
            }
        }
    }
    if (k > 0) {
        emit();
    }
}
