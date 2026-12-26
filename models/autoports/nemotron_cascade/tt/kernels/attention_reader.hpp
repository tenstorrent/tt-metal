// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "attention_common.hpp"

namespace cascade_attention {
// Do not read any uninitialized cache values, even with a score mask. A NaN
// in an unused V row would otherwise poison P @ V even with probability zero.
inline void read_tail(const InterleavedAddrGen<true>& src, uint32_t id, uint32_t dst, uint32_t rows) {
    for (uint32_t face = 0; face < 4; ++face) {
        const uint32_t start = face / 2 * 16;
        const uint32_t bytes = rows <= start ? 0 : rows >= start + 16 ? 512 : (rows - start) * 32;
        if (bytes) {
            noc_async_read(src.get_noc_addr(id, face * 512), dst + face * 512, bytes);
        }
        for (uint32_t i = bytes; i < 512; i += MEM_ZEROS_SIZE) {
            const uint32_t remaining = 512 - i;
            noc_async_read(
                get_noc_addr(MEM_ZEROS_BASE),
                dst + face * 512 + i,
                remaining < MEM_ZEROS_SIZE ? remaining : MEM_ZEROS_SIZE);
        }
    }
}

inline void mask_tail(uint32_t rows) {
    cb_reserve_back(15, 4);
    auto* mask = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(15));
    for (uint32_t t = 0; t < 4; ++t) {
        for (uint32_t f = 0; f < 4; ++f) {
            const uint32_t col = t * 32 + (f % 2) * 16;
            for (uint32_t i = 0; i < 128; ++i) {
                const uint32_t x = col + 2 * (i % 8);
                mask[t * 512 + f * 128 + i] = x >= rows ? 0xff80ff80u : x + 1 == rows ? 0xff800000u : 0;
            }
        }
    }
    cb_push_back(15, 4);
}
}  // namespace cascade_attention

inline void mixer(uint32_t core) {
    using namespace cascade_attention;
    const uint32_t row = core / group, lane = core % group;
    const InterleavedAddrGen<true> meta = {.bank_base_address = get_arg_val<uint32_t>(8), .page_size = 128};
    const InterleavedAddrGen<true> table = {.bank_base_address = get_arg_val<uint32_t>(9), .page_size = 32768};
    const InterleavedAddrGen<true> keys = {.bank_base_address = get_arg_val<uint32_t>(16), .page_size = 2048};
    const InterleavedAddrGen<true> values = {.bank_base_address = get_arg_val<uint32_t>(17), .page_size = 2048};
    cb_reserve_back(10, 1);
    cb_reserve_back(12, 1);
    const auto info = get_write_ptr(10);
    const auto page_base = get_write_ptr(30);
    noc_async_read_page(0, meta, info);
    noc_async_read_barrier();
    auto* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(info);
    const uint32_t pos = row < BATCH_SIZE ? words[2 * row + 1] : 0xffffffffu;
    words[0] = pos;
    cb_push_back(10, 1);
    const uint32_t pages = pages_for(pos);
    const bool live = lane < workers(pages);
    auto* map = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(page_base);
    if (live) {
#ifdef BENCHMARK_FULL_CACHE
        // The measured step appends beyond the served context limit. Leave
        // all 8192 shared prefix pages unchanged and add the private current
        // page only in L1. CB30 holds 17 tiles, so the extra index fits.
        const uint32_t listed = pages == 8193 ? 8192 : pages;
        if (pages == 8193) {
            map[8192] = 8192 + row;
        }
#else
        const uint32_t listed = pages;
#endif
        noc_async_read(table.get_noc_addr(row), page_base, ((listed + 15) / 16) * 64);
        noc_async_read_barrier();
    }
    auto* writer = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(12));
    writer[0] = pos;
    writer[1] = live ? map[pages - 1] : 0;
    cb_push_back(12, 1);

#ifdef STAGE_TIMES
    // The writer flushes this CB after attention, on the same worker.
    // Warm two banks first and omit the partially valid final page.
    auto* counters = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(36));
    uint32_t reads = 0, blocked = 0, reads_max = 0, blocked_max = 0, full = 0;
#endif
    for (uint32_t leaf = lane * span(pages); leaf < stop(pages, lane); ++leaf) {
        for (uint32_t page = leaf; page < pages; page += 96) {
            const bool tail = page == pages - 1;
            const uint32_t n = tail ? (pos % 128 + 1) : 128;
            if (tail) {
                if (n < 128) {
                    mask_tail(n);
                }
                // Writer commits the current K,V before publishing Q. Compute
                // retains Q until this last cache block has been consumed.
                cb_wait_front(11, 4);
            }
#ifdef STAGE_TIMES
            const auto begin = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
#endif
            cb_reserve_back(13, 16);
            cb_reserve_back(14, 16);
#ifdef STAGE_TIMES
            const auto issuing = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
#endif
            const uint32_t base = map[page] * 16;
            for (uint32_t i = 0; i < 16; ++i) {
                const uint32_t tr = i / 4, tc = i % 4;
                const auto k_dst = get_write_ptr(13) + (tc * 4 + tr) * 2048;
                const auto v_dst = get_write_ptr(14) + i * 2048;
                if (n >= (tr + 1) * 32) {
                    noc_async_read_page(base + i, keys, k_dst);
                    noc_async_read_page(base + i, values, v_dst);
                } else {
                    const uint32_t rows = n > tr * 32 ? n - tr * 32 : 0;
                    read_tail(keys, base + i, k_dst, rows);
                    read_tail(values, base + i, v_dst, rows);
                }
            }
            noc_async_read_barrier();
#ifdef STAGE_TIMES
            const auto done = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
            if (!tail && ++full > 2) {
                const uint32_t rd = done - issuing, stall = issuing - begin;
                reads += rd;
                blocked += stall;
                reads_max = reads_max > rd ? reads_max : rd;
                blocked_max = blocked_max > stall ? blocked_max : stall;
            }
#endif
            cb_push_back(13, 16);
            cb_push_back(14, 16);
        }
    }
#ifdef STAGE_TIMES
    counters[27] = full > 2 ? full - 2 : 0;
    counters[28] = reads;
    counters[29] = blocked;
    counters[30] = reads_max;
    counters[31] = blocked_max;
#endif
}
