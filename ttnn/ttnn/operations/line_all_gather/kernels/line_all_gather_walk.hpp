// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// The chunk walk shared by the port reader, the port sender and the copy writer of line_all_gather.
//
// A shard is `rows` rows of `row_pages` consecutive input pages (dim 2: one row of every page of the shard; dim 3: one
// row per tile row). Input page i = r * row_pages + c sits in DRAM bank i % num_banks; pages c, c + B, c + 2B, ... of
// one row are consecutive in one bank, and so are their places in the output (output page = slot_base + r *
// out_row_stride + c: dim 2 slot_base = p * shard_pages, dim 3 slot_base = p * Wt and out_row_stride = G * Wt). A chunk
// is n <= run_pages such pages: one DRAM read, one fabric packet, one DRAM write.
//
// The port (link) owns input banks first_bank, first_bank + bank_stride, ... and visits them round-robin per row.
// `part` 0 = every bank of the set, 1 = its first half, 2 = its second half (a shard split between the two directions
// of a ring; Linear uses part 0). f(in_page, out_rel, n, idx): idx = the chunk's index in the full (part 0) walk.
#pragma once

#include <cstdint>
#include <api/debug/kernel_profiler.hpp>

// Permanent per-stage zones (device profiler builds only; no-ops otherwise).
#ifndef MaybeDeviceZoneScope
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#endif

// A chunk: 1..kMaxRuns runs (each run = n consecutive pages of one bank in one row), all from the same bank of
// consecutive rows, packed back to back in one CB slot and sent as one fabric packet (a scatter write when runs > 1).
constexpr uint32_t kMaxRuns = 4;  // NOC_SCATTER_WRITE_MAX_CHUNKS
struct Chunk {
    uint32_t in_page[kMaxRuns];
    uint32_t out_rel[kMaxRuns];
    uint32_t n[kMaxRuns];
    uint32_t runs;
};
// The single-run chunk of the one-row walk: runs is a compile-time 1, so that path compiles to the plain one-read /
// one-unicast-packet code (f is a generic lambda instantiated for both chunk types).
struct Chunk1 {
    uint32_t in_page[1];
    uint32_t out_rel[1];
    uint32_t n[1];
    static constexpr uint32_t runs = 1;
};

// Rows packed per chunk: several only when a whole row's run of one bank (at most max_per_bank pages) fits at least
// twice in a packet (dim 3 with a narrow shard). Host replica: rows_per_chunk() in the program descriptor.
FORCE_INLINE uint32_t rows_per_chunk(uint32_t rows, uint32_t row_pages, uint32_t num_banks, uint32_t run_pages) {
    const uint32_t max_per_bank = (row_pages + num_banks - 1) / num_banks;
    uint32_t k = run_pages / max_per_bank;
    k = k > kMaxRuns ? kMaxRuns : k;
    k = k > rows ? rows : k;
    return k < 2 ? 1 : k;
}

template <uint32_t num_banks, typename F>
FORCE_INLINE void for_each_chunk(
    uint32_t rows,
    uint32_t row_pages,
    uint32_t out_row_stride,
    uint32_t first_bank,
    uint32_t bank_stride,
    uint32_t run_pages,
    uint32_t part,
    F&& f) {
    const uint32_t nb = first_bank < num_banks ? (num_banks - first_bank + bank_stride - 1) / bank_stride : 0;
    const uint32_t half = nb / 2, lo = part == 2 ? half : 0, hi = part == 1 ? half : nb;
    const uint32_t max_per_bank = (row_pages + num_banks - 1) / num_banks;
    uint32_t idx = 0;
#if defined(LAG_MULTI_ROW)
    // Compiled only when the host's walk packs several rows per chunk (define LAG_MULTI_ROW): the one-row kernels keep
    // the plain one-read / one-unicast-packet code.
    const uint32_t k = rows_per_chunk(rows, row_pages, num_banks, run_pages);
    if (k > 1) {
        Chunk ch;
        // Multi-row chunks: every run is whole (max_per_bank * k <= run_pages).
        for (uint32_t r0 = 0; r0 < rows; r0 += k) {
            const uint32_t kk = rows - r0 < k ? rows - r0 : k;
            uint32_t b = first_bank;
            for (uint32_t slot = 0; slot < nb; ++slot, b += bank_stride) {
                ch.runs = 0;
                uint32_t s0 = r0 * row_pages, out_row = r0 * out_row_stride;
                for (uint32_t j = 0; j < kk; ++j, s0 += row_pages, out_row += out_row_stride) {
                    const uint32_t rb = s0 % num_banks;
                    const uint32_t off = (b + num_banks - rb) % num_banks;
                    const uint32_t per_bank = off < row_pages ? (row_pages - off + num_banks - 1) / num_banks : 0;
                    if (per_bank == 0) {
                        continue;
                    }
                    ch.in_page[ch.runs] = s0 + off;
                    ch.out_rel[ch.runs] = out_row + off;
                    ch.n[ch.runs] = per_bank;
                    ++ch.runs;
                }
                if (ch.runs == 0) {
                    continue;
                }
                if (slot >= lo && slot < hi) {
                    f(ch, idx);
                }
                ++idx;
            }
        }
        return;
    }
#endif
    Chunk1 ch;
    uint32_t s0 = 0, out_row = 0;
    for (uint32_t r = 0; r < rows; ++r, s0 += row_pages, out_row += out_row_stride) {
        const uint32_t rb = s0 % num_banks;  // bank of the row's first page
        for (uint32_t m = 0; m < max_per_bank; m += run_pages) {
            uint32_t b = first_bank;
            for (uint32_t slot = 0; slot < nb; ++slot, b += bank_stride) {
                const uint32_t off = (b + num_banks - rb) % num_banks;  // first column of this row in bank b
                const uint32_t per_bank = off < row_pages ? (row_pages - off + num_banks - 1) / num_banks : 0;
                if (m >= per_bank) {
                    continue;
                }
                if (slot >= lo && slot < hi) {
                    const uint32_t c = off + m * num_banks;
                    ch.in_page[0] = s0 + c;
                    ch.out_rel[0] = out_row + c;
                    ch.n[0] = (per_bank - m) < run_pages ? (per_bank - m) : run_pages;
                    f(ch, idx);
                }
                ++idx;
            }
        }
    }
}
