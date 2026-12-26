// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// The chunk walk of this chip's own slice for one port (shared by the port reader and sender; replicated on the host
// by `_port_chunks` / `_group_need`). Input tile-row r holds pages r*Wt + c; in the gathered output the slice sits at
// pages r*GWt + p*Wt + c. Interleaved pages c, c+B, c+2B, ... (B = DRAM banks) are consecutive in one bank in both, so
// a chunk is a run of up to run_pages of them: one NoC read, one fabric packet, one contiguous write on every peer.
// Chunk classes (row r, residue j < min(B, Wt)) are dealt round-robin to the L links (class of (r, j) is
// (r * nj + j) % L); this port takes the classes with class % L == link.
//
// Arrival groups: rows [g*R, min((g+1)*R, rows)) form arrival group g (R = rows_per_inc). The port's last chunk of a
// group carries the group's arrival increment (a flushed atomic: the receiving router issues it after every earlier
// write of that router has landed, so one increment certifies the whole group on that link).
// f(row, in_page, out_page, n_pages, last_of_group).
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
    uint32_t rows_per_inc,
    F&& f) {
    const uint32_t nj = Wt < num_banks ? Wt : num_banks;
    uint32_t cls = 0;
    uint32_t last_r = rows, last_j = nj;  // my last (row, residue) of the current group
    for (uint32_t r = 0; r < rows; ++r) {
        if (r % rows_per_inc == 0) {
            // find my last class in rows [r, r_end): walk the group's classes (R * nj steps, once per group)
            const uint32_t r_end = (r + rows_per_inc) < rows ? (r + rows_per_inc) : rows;
            uint32_t c = cls;
            last_r = rows;
            last_j = nj;
            for (uint32_t rr = r; rr < r_end; ++rr) {
                for (uint32_t j = 0; j < nj; ++j) {
                    if (c == link) {
                        last_r = rr;
                        last_j = j;
                    }
                    if (++c == num_links) {
                        c = 0;
                    }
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
                f(r, in_base + off, out_base + off, n, r == last_r && j == last_j && m + run_pages >= per);
            }
        }
    }
}

// Packed walk (AGR_PACK): the same segments (a segment = the full in-bank run of one (row, residue) class of mine), cut
// into pieces and packed into packets of exactly run_pages tiles (the last may be short), up to 4 pieces per packet (a
// fabric scatter write), packets straddling rows. The packet holding the last piece of an arrival group carries the
// group's increment: such a packet holds at most 2 pieces when the increment rides in it (fused scatter + inc) and one
// increment at most (if it already holds 3-4 pieces when the group ends, the sender adds a header-only increment).
// f(in_pages, out_pages, ns, k, tiles, inc_row): inc_row = a row of the group whose increment rides on this packet, or
// rows (none). Replicated on the host by `_port_packets`.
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
    uint32_t rows_per_inc,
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
    uint32_t last_r = rows, last_j = nj;
    for (uint32_t r = 0; r < rows; ++r) {
        if (r % rows_per_inc == 0) {
            const uint32_t r_end = (r + rows_per_inc) < rows ? (r + rows_per_inc) : rows;
            uint32_t c = cls;
            last_r = rows;
            last_j = nj;
            for (uint32_t rr = r; rr < r_end; ++rr) {
                for (uint32_t j = 0; j < nj; ++j) {
                    if (c == link) {
                        last_r = rr;
                        last_j = j;
                    }
                    if (++c == num_links) {
                        c = 0;
                    }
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
            const bool glast = r == last_r && j == last_j;
            uint32_t n = (Wt - j + num_banks - 1) / num_banks;
            uint32_t in = in_base + j, out = out_base + j;
            while (n > 0) {
                const uint32_t room = run_pages - fill;
                const uint32_t t = n < room ? n : room;
                const bool ends_group = glast && t == n;
                if (k == 4 || (inc_row < rows && (k == 2 || ends_group))) {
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
                if (ends_group) {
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
