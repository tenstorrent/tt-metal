// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#ifdef FOLDED_INPUT
#include "folded_input.hpp"
#endif
#include "mamba_reader.hpp"
#ifdef MAMBA_FUSED_POST
#include "prompt_read.hpp"

inline void prefetch_post(uint32_t core, uint32_t group) {
    if (!group) {
        column(3, get_arg_val<uint32_t>(2), core, 84, 32);
    }
    input(35, core, group);
}
#endif

inline void prepare_mask() {
    cb_reserve_back(19, 1);
#ifdef COMPACT_SCAN
    auto* mask = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(19));
    for (uint32_t face = 0; face < 4; ++face) {
        for (uint32_t row = 0; row < 16; ++row) {
            const uint32_t r = (face / 2) * 16 + row;
#pragma GCC unroll 8
            for (uint32_t pair = 0; pair < 8; ++pair) {
                const uint32_t c = (face % 2) * 16 + pair * 2;
                mask[128 * face + 8 * row + pair] = c > r ? 0xff80ff80 : c == r ? 0xff800000 : 0;
            }
        }
    }
#else
    auto* mask = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(19));
    for (uint32_t r = 0; r < 32; ++r) {
        for (uint32_t c = 0; c < 32; ++c) {
            const uint32_t offset = (r / 16) * 512 + (c / 16) * 256 + (r % 16) * 16 + c % 16;
            mask[offset] = c > r ? 0xff80 : 0;
        }
    }
#endif
    cb_push_back(19, 1);
}

void kernel_main() {
    const uint32_t worker = get_arg_val<uint32_t>(0);
#ifdef LOOKAHEAD_CONV
    // The normalization workers also own the X convolutions and their
    // history. Keep gate, recurrent state and mask on workers 0..31.
    const uint32_t lane = worker - scan_norm_offset;
    const uint32_t core = lane < 32 ? lane : worker;
    const bool need_history = worker >= 32 && core < 48;
#else
    const uint32_t core = worker;
    const bool need_history = core < 48;
#endif
#ifdef MAMBA_FUSED_POST
    uint32_t blocks = 4 * GROUPS;
    constexpr uint32_t projected = 3;
#else
    uint32_t blocks = get_arg_val<uint32_t>(1);
    [[maybe_unused]] constexpr uint32_t projected = 2;
#endif
#ifdef MAMBA_WIDE
    constexpr uint32_t bytes = 4;
#else
    constexpr uint32_t bytes = 2;
#endif
#ifdef FOLDED_INPUT
    const InterleavedAddrGen<true> tokens = {.bank_base_address = get_arg_val<uint32_t>(20), .page_size = 128};
#else
    const InterleavedAddrGen<true> in = {
        .bank_base_address = get_arg_val<uint32_t>(projected), .page_size = 1024 * bytes};
#endif
    const InterleavedAddrGen<true> hist = {
        .bank_base_address = get_arg_val<uint32_t>(mamba_aux + 2), .page_size = 96 * bytes};
    const uint32_t buf = get_write_ptr(24);
    mixer<true>(
        core, worker < 32, need_history);  // Existing decoder state, immutable constants and three history rows.
    const auto* meta = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
#ifdef COUNTED_SCAN
    // Every writer must observe the same loop bound for the grid barriers.
    // Workers 48..99 have no convolution state and need only the metadata.
    if (core >= 48) {
        const InterleavedAddrGen<true> labels = {.bank_base_address = get_arg_val<uint32_t>(8), .page_size = 128};
        cb_reserve_back(24, 2);
        noc_async_read_page(0, labels, buf);
        noc_async_read_barrier();
        cb_push_back(24, 2);
    }
#endif
#ifdef SHARE_SCAN_DECAY
    if (decay_worker(worker)) {
#if SHARE_SCAN_DECAY == 2
        prepare_mask();
#endif
#ifdef COUNTED_SCAN
        if (meta[6] == 1 && meta[2] >= 1 && meta[2] <= counted_tokens) {
            blocks = (meta[2] + 31) / 32;
        }
        cb_reserve_back(9, 1);
        *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(9)) = blocks;
        cb_push_back(9, 1);
#else
        const InterleavedAddrGen<true> labels = {.bank_base_address = get_arg_val<uint32_t>(8), .page_size = 128};
        cb_reserve_back(24, 2);
        noc_async_read_page(0, labels, buf);
        noc_async_read_barrier();
        cb_push_back(24, 2);
#endif
        return;
    }
#endif
    if (core > 48) {
#ifdef SPLIT_SCAN_NORM
        const uint32_t channel = core - scan_norm_offset;
        if (channel < 32) {
#ifdef COUNTED_SCAN
            if (meta[6] == 1 && meta[2] >= 1 && meta[2] <= counted_tokens) {
                blocks = (meta[2] + 31) / 32;
            }
            cb_reserve_back(9, 1);
            *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(9)) = blocks;
            cb_push_back(9, 1);
#endif
            // These workers only consume the channel gain in tile 5.
            const InterleavedAddrGen<true> gains = {
                .bank_base_address = get_arg_val<uint32_t>(mamba_aux), .page_size = 64};
            cb_reserve_back(13, 7);
            const uint32_t dst = get_write_ptr(13) + 5 * 2048;
            noc_async_read_page(channel * 7 + 5, gains, dst);
            noc_async_read_barrier();
            noc_async_read(get_noc_addr(dst + 32), dst + 512, 32);
            noc_async_read_barrier();
            cb_push_back(13, 7);
        }
#endif
#ifdef MAMBA_FUSED_POST
        if (core < 84) {
            for (uint32_t g = 0; g < GROUPS; ++g) {
                prefetch_post(worker, g);
            }
        }
#endif
        return;
    }
#ifdef COUNTED_SCAN
    if (meta[6] == 1 && meta[2] >= 1 && meta[2] <= counted_tokens) {
        blocks = (meta[2] + 31) / 32;
    }
    cb_reserve_back(9, 1);
    *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(9)) = blocks;
    cb_push_back(9, 1);
#endif
    uint32_t history = 0, slot = 0, tail = 32;
    int32_t save = -1, rows = -1;
    if (core < 48) {
#ifndef COUNTED_SCAN
        cb_wait_front(24, 2);
#endif
        history = buf + 128;
        slot = 1 + meta[0];
        save = static_cast<int32_t>(meta[4]);
        rows = static_cast<int32_t>(meta[5]);
#ifdef COUNTED_SCAN
        const uint32_t count = meta[6] == 1 ? meta[2] % 32 : meta[2];
#else
        const uint32_t count = meta[2];
#endif
        tail = count > 0 && count < 32 ? count : 32;
        if (worker < 32) {
#if SHARE_SCAN_DECAY != 2
            prepare_mask();
#endif
        }
    }
    for (uint32_t b = 0; b < blocks; ++b) {
#ifdef COMPACT_SCAN
        constexpr uint32_t tiles = 2;
        const uint32_t xbc = 1, gate = 0;
#else
        constexpr uint32_t tiles = 81;
        const uint32_t xbc = 32 + core, gate = core;
#endif
        cb_reserve_back(4, tiles);
        const uint32_t page = 32 + core;
#ifdef SCAN_ROW_OFFSET
        const uint32_t offset = get_arg_val<uint32_t>(4) + b * 81;
#else
        const uint32_t offset = b * 81;
#endif
        const uint32_t src = get_write_ptr(4) + xbc * (1024 * bytes);
#ifdef FOLDED_INPUT
        const uint32_t ids = get_write_ptr(54);
        noc_async_read_page(offset / 81, tokens, ids);
        noc_async_read_barrier();
#endif
        if (need_history || core == 48) {
#ifdef FOLDED_INPUT
            folded_column<21>(ids, page, 32, src);
#else
            noc_async_read_page(offset + page, in, src);
#endif
        }
#ifdef EARLY_GATE
        if (lane < 32) {
#else
        if (worker < 32) {
#endif
#ifdef FOLDED_INPUT
            folded_column<21>(ids, core, 32, get_write_ptr(4) + gate * (1024 * bytes));
#else
            noc_async_read_page(offset + core, in, get_write_ptr(4) + gate * (1024 * bytes));
#endif
        }
        noc_async_read_barrier();
        if (need_history) {
            cb_reserve_back(12, 3);
            for (uint32_t lag = 1; lag <= 3; ++lag) {
                const uint32_t dst = get_write_ptr(12) + (3 - lag) * (1024 * bytes);
                for (uint32_t half = 0; half < 2; ++half) {
                    const uint32_t top = src + half * (256 * bytes);
                    const uint32_t target = dst + half * (256 * bytes);
                    for (uint32_t r = 0; r < lag; ++r) {
                        noc_async_read(
                            get_noc_addr(history + (3 - lag + r) * (32 * bytes) + half * (16 * bytes)),
                            target + r * (16 * bytes),
                            (16 * bytes));
                    }
                    noc_async_read(get_noc_addr(top), target + lag * (16 * bytes), (16 - lag) * (16 * bytes));
                    noc_async_read(
                        get_noc_addr(top + (16 - lag) * (16 * bytes)), target + (512 * bytes), lag * (16 * bytes));
                    noc_async_read(
                        get_noc_addr(top + (512 * bytes)),
                        target + (512 * bytes) + lag * (16 * bytes),
                        (16 - lag) * (16 * bytes));
                }
            }
            noc_async_read_barrier();
            // The last live row of the lag-2, lag-1 and current streams
            // already carries the final three history values, even for
            // a single new token after a previous prompt.
            const uint32_t last = b + 1 == blocks ? tail - 1 : 31;
            const uint32_t row = (last / 16) * (512 * bytes) + (last % 16) * (16 * bytes);
            for (uint32_t r = 0; r < 3; ++r) {
                const uint32_t source = r < 2 ? get_write_ptr(12) + (1 + r) * (1024 * bytes) : src;
                for (uint32_t half = 0; half < 2; ++half) {
                    noc_async_read(
                        get_noc_addr(source + row + half * (256 * bytes)),
                        history + r * (32 * bytes) + half * (16 * bytes),
                        (16 * bytes));
                }
            }
            noc_async_read_barrier();
            if (save > 0 && rows == static_cast<int32_t>((b + 1) * 32) && b + 1 < blocks) {
                noc_async_write_page(static_cast<uint32_t>(save) * 48 + core, hist, history);
                noc_async_write_barrier();
                save = -1;
            }
            cb_push_back(12, 3);
        }
        cb_push_back(4, tiles);
#ifdef MAMBA_FUSED_POST
        // Allow two blocks of scan work to start before fetching the down
        // weights and the four residual rows. CB4 holds two projected blocks.
        if (b % 4 == 1 || blocks == 1) {
            prefetch_post(worker, b / 4);
        }
#endif
    }
    if (need_history) {
        noc_async_write_page(slot * 48 + core, hist, history);
        if (save > 0) {
            noc_async_write_page(static_cast<uint32_t>(save) * 48 + core, hist, history);
        }
        noc_async_write_barrier();
    }
#ifndef COUNTED_SCAN
#ifdef LOOKAHEAD_CONV
    // The state writer releases its own metadata after the final save.
    if (core < 48 && worker >= 32) {
#else
    if (core < 48) {
#endif
        cb_pop_front(24, 2);
    }
#endif
}
