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
                    const uint32_t n = (per_bank - m) < run_pages ? (per_bank - m) : run_pages;
                    const uint32_t c = off + m * num_banks;
                    f(s0 + c, out_row + c, n, idx);
                }
                ++idx;
            }
        }
    }
}
