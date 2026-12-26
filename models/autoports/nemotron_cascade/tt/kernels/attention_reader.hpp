// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "attention_common.hpp"

#include "attention_dataflow.hpp"

#ifndef GQA_PROBE
#define GQA_PROBE 0
#endif

namespace cascade_attention {

inline void mask_tail(uint32_t rows) {
    cb_reserve_back(15, 4);
#if (GQA_PROBE & 16)
    // A tail mask only depends on column. Write one 32-byte row
    // per face, then double the completed extent on the local NoC.
    const auto base = get_write_ptr(15);
    for (uint32_t face = 0; face < 8; ++face) {
        const auto tile = base + face / 2 * 2048 + (face % 2) * 512;
        auto* mask = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(tile);
        for (uint32_t i = 0; i < 8; ++i) {
            const uint32_t x = face * 16 + i * 2;
            mask[i] = x >= rows ? 0xff80ff80u : x + 1 == rows ? 0xff800000u : 0;
        }
    }
    for (uint32_t bytes = 32; bytes < 512; bytes *= 2) {
        for (uint32_t face = 0; face < 8; ++face) {
            const auto source = base + face / 2 * 2048 + (face % 2) * 512;
            noc_async_read(get_noc_addr(source), source + bytes, bytes);
        }
        noc_async_read_barrier();
    }
    for (uint32_t t = 0; t < 4; ++t) {
        noc_async_read(get_noc_addr(base + t * 2048), base + t * 2048 + 1024, 1024);
    }
    noc_async_read_barrier();
#else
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
#endif
    cb_push_back(15, 4);
}
#if (GQA_PROBE & 32)
inline void scatter_current(uint32_t row, uint32_t pos) {
    // CB4 stays live until compute receives both complete KV blocks.
    const auto packed = get_read_ptr(4);
    const uint32_t tr = (pos % 128) / 32;
    const auto keys = get_write_ptr(13);
    const auto vals = get_write_ptr(14);
    for (uint32_t tc = 0; tc < 4; ++tc) {
        for (uint32_t half = 0; half < 2; ++half) {
            const uint32_t src = packed + (32 + tc) * 2048 + half_row(row, half);
            const uint32_t offset = half_row(pos % 32, half);
            noc_async_read(get_noc_addr(src), keys + (tc * 4 + tr) * 2048 + offset, 32);
            noc_async_read(get_noc_addr(src + 4 * 2048), vals + (tr * 4 + tc) * 2048 + offset, 32);
        }
    }
    noc_async_read_barrier();
}
#endif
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
    const bool split = split_kv(pages);
    for (uint32_t leaf = lane * span(pages); leaf < stop(pages, lane); ++leaf) {
        for (uint32_t page = leaf; page < pages; page += 96) {
            const bool tail = page == pages - 1;
            const uint32_t n = tail ? (pos % 128 + 1) : 128;
#if (GQA_PROBE & 32)
            const bool local = tail && !split;
#else
            constexpr bool local = false;
#endif
            const uint32_t cached = n - static_cast<uint32_t>(local);
            if (tail) {
                if (n < 128) {
                    mask_tail(n);
                }
                // Writer commits the current K,V before publishing Q. Compute
                // retains Q until this last cache block has been consumed.
                if (!local) {
                    cb_wait_front(11, 4);
                }
            }
#ifdef STAGE_TIMES
            const auto begin = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
#endif
            cb_reserve_back(13, 16);
            if (!split) {
                cb_reserve_back(14, 16);
            }
#ifdef STAGE_TIMES
            const auto issuing = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
#endif
            const uint32_t base = map[page] * 16;
            for (uint32_t i = 0; i < 16; ++i) {
                const uint32_t tr = i / 4, tc = i % 4;
                const auto k_dst = get_write_ptr(13) + (tc * 4 + tr) * 2048;
                const auto v_dst = get_write_ptr(14) + i * 2048;
                if (cached >= (tr + 1) * 32) {
                    noc_async_read_page(base + i, keys, k_dst);
                    if (!split) {
                        noc_async_read_page(base + i, values, v_dst);
                    }
                } else {
                    const uint32_t rows = cached > tr * 32 ? cached - tr * 32 : 0;
                    read_tail(keys, base + i, k_dst, rows);
                    if (!split) {
                        read_tail(values, base + i, v_dst, rows);
                    }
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
#if (GQA_PROBE & 32)
            if (local) {
                cb_wait_front(11, 4);
                scatter_current(row, pos);
            }
#endif
            cb_push_back(13, 16);
            if (!split) {
                cb_push_back(14, 16);
            }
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
