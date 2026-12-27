// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "mamba_lanes.hpp"
#include "profile.hpp"

// One worker per 32 depthwise-conv channels, then one per half-head.
// Each half-head stores its SSM state as four fp32 [32,32] tiles.
template <bool prompt = false>
inline void mixer(uint32_t core, bool load_state = true, bool load_history = true) {
#if BATCH_SIZE == 16
    stamp(26);
#endif
    if (core == 48) {
        const InterleavedAddrGen<true> dt = {
            .bank_base_address = get_arg_val<uint32_t>(mamba_aux + 1), .page_size = 4096};
        cb_reserve_back(25, 2);
        noc_async_read_page(0, dt, get_write_ptr(25));
        noc_async_read_page(1, dt, get_write_ptr(25) + 4096);
        noc_async_read_barrier();
        cb_push_back(25, 2);
    }
    if (core >= 48 && core >= ssm_workers) {
        return;
    }
    const InterleavedAddrGen<true> weights = {
        .bank_base_address = get_arg_val<uint32_t>(mamba_aux + 0), .page_size = 64};
    const InterleavedAddrGen<true> meta = {.bank_base_address = get_arg_val<uint32_t>(8), .page_size = 128};
#ifdef MAMBA_WIDE
    constexpr uint32_t history_bytes = 384;
#else
    constexpr uint32_t history_bytes = 192;
#endif
    const InterleavedAddrGen<true> history = {
        .bank_base_address = get_arg_val<uint32_t>(mamba_aux + 2), .page_size = history_bytes};
    const InterleavedAddrGen<true> state = {
        .bank_base_address = get_arg_val<uint32_t>(mamba_aux + 3), .page_size = 4096};
    cb_reserve_back(24, 2);
    const uint32_t buf = get_write_ptr(24);
    auto* slots = reinterpret_cast<volatile tt_l1_ptr int32_t*>(buf);
    noc_async_read_page(0, meta, buf);
    cb_reserve_back(13, 7);
    for (uint32_t i = 0; i < 7; ++i) {
        const uint32_t dest = get_write_ptr(13) + i * 2048;
        if (core < 48 && i != 6) {
            noc_async_read_page(core * 7 + i, weights, dest);
        } else if (i == 6) {
            noc_async_read_page((core % 32) * 7 + i, weights, dest);
        }
    }
    noc_async_read_barrier();
    // DRAM reads need matching 64-byte offsets. Split the stick in L1,
    // otherwise face 1 silently receives a duplicate of face 0.
    for (uint32_t i = 0; i < 7; ++i) {
        const uint32_t dest = get_write_ptr(13) + i * 2048;
        noc_async_read(get_noc_addr(dest + 32), dest + 512, 32);
    }
    noc_async_read_barrier();
    cb_push_back(13, 7);
    uint32_t active[mamba_users];
    for (uint32_t j = 0; j < mamba_users; ++j) {
        active[j] = (slots[2 * j] >= 0 && slots[2 * j + 1] > 0) ? slots[2 * j] + 1 : 0;
        if constexpr (prompt) {
            // Slot zero always wins at an absolute position of zero.
            const int32_t restore = slots[3];
            if (slots[1] > 0 && restore > 0) {
                active[j] = static_cast<uint32_t>(restore);
            }
        }
        if (load_history && core < 48) {
            noc_async_read_page(active[j] * 48 + core, history, buf + 128 + j * history_bytes);
        }
    }
    noc_async_read_barrier();
    cb_push_back(24, 2);
#ifdef MAMBA_READER_HISTORY
    // Expand the three previous sticks while the writer exchanges
    // activation tiles. CB24 remains read-only until the program ends.
    if (core < 48) {
        cb_reserve_back(12, 3);
        for (uint32_t j = 0; j < mamba_users; ++j) {
            for (uint32_t t = 0; t < 3; ++t) {
#ifdef MAMBA_WIDE
                const uint32_t src = buf + 128 + j * 384 + t * 128;
                const uint32_t dst = get_write_ptr(12) + t * 4096 + j * 64;
                noc_async_read(get_noc_addr(src), dst, 64);
                noc_async_read(get_noc_addr(src + 64), dst + 1024, 64);
#else
                const uint32_t src = buf + 128 + j * 192 + t * 64;
                const uint32_t dst = get_write_ptr(12) + t * 2048 + j * 32;
#if (MAMBA_PROBE & 32768) && BATCH_SIZE == 16
                // Expand both local fragments by word, avoiding 96
                // single-packet loopback transactions on each worker.
                const auto* x = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(src);
                auto* y = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dst);
#pragma GCC unroll 8
                for (uint32_t n = 0; n < 8; ++n) {
                    y[n] = x[n];
                    y[128 + n] = x[8 + n];
                }
#else
                noc_async_read(get_noc_addr(src), dst, 32);
                noc_async_read(get_noc_addr(src + 32), dst + 512, 32);
#endif
#endif
            }
        }
        noc_async_read_barrier();
        cb_push_back(12, 3);
    }
#endif
#if BATCH_SIZE == 16
    stamp(27);
#endif
    if (load_state && core < ssm_workers) {
#if (MAMBA_PROBE & 16384) && BATCH_SIZE == 16
        // Up to six states need 24 pages. Publish two states per
        // burst, ending with one on the workers assigned five rows.
        for (uint32_t j = mamba_first_user(core); j < mamba_users; j += 2 * ssm_slices) {
            const uint32_t n = j + ssm_slices < mamba_users ? 2 : 1;
            cb_reserve_back(10, 4 * n);
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t slot = active[j + i * ssm_slices];
                for (uint32_t t = 0; t < 4; ++t) {
                    noc_async_read_page((slot * 32 + core % 32) * 4 + t, state, get_write_ptr(10) + (4 * i + t) * 4096);
                }
            }
            noc_async_read_barrier();
            cb_push_back(10, 4 * n);
        }
#else
        for (uint32_t j = mamba_first_user(core); j < mamba_users; j += ssm_slices) {
            cb_reserve_back(10, 4);
            for (uint32_t k = 0; k < 4; ++k) {
                const uint32_t t = mamba_bank_order(core, k, false);
                noc_async_read_page((active[j] * 32 + core % 32) * 4 + t, state, get_write_ptr(10) + t * 4096);
            }
            noc_async_read_barrier();
            cb_push_back(10, 4);
#if BATCH_SIZE == 16 && defined(STAGE_TIMES)
            if (j < ssm_slices) {
                stamp(28);
            }
#endif
        }
#endif
    }
#if BATCH_SIZE == 16
    stamp(29);
#endif
}

#ifdef MAMBA_READER_DRAIN
inline void mamba_writeback(uint32_t core) {
    if (core >= ssm_workers) {
        return;
    }
#ifdef MAMBA_STATE_WINDOW
    stamp(30);
    cb_wait_front(24, 2);
    for (uint32_t j = mamba_first_user(core); j < BATCH_SIZE; j += ssm_slices) {
        mamba_drain_item<true>(core, j);
    }
    noc_async_write_barrier();
#else
    const InterleavedAddrGen<true> state = {
        .bank_base_address = get_arg_val<uint32_t>(mamba_aux + 3), .page_size = 4096};
    // Mixer input metadata stays resident. The writer uses it only
    // before the first barrier. The first packed state follows it.
    cb_wait_front(24, 2);
    const auto* slots = reinterpret_cast<volatile tt_l1_ptr int32_t*>(get_read_ptr(24));
#if MAMBA_PROBE & (1 << 19)
    constexpr uint32_t group = 2;
#else
    constexpr uint32_t group = 1;
#endif
    for (uint32_t j = mamba_first_user(core); j < BATCH_SIZE; j += ssm_slices * group) {
        const uint32_t n = group == 2 && j + ssm_slices < BATCH_SIZE ? 2 : 1;
        cb_wait_front(11, 4 * n);
        for (uint32_t item = 0; item < n; ++item) {
            const uint32_t offset = 2 * (j + ssm_slices * item);
            const int32_t slot = slots[offset];
            if (slot < 0 || slots[offset + 1] < 0) {
                continue;
            }
            const uint32_t page = ((slot + 1) * 32 + (core % 32)) * 4;
            for (uint32_t k = 0; k < 4; ++k) {
                const uint32_t t = mamba_bank_order(core, k, true);
                noc_async_write_page(page + t, state, get_read_ptr(11) + (item * 4 + t) * 4096);
            }
        }
        noc_async_write_barrier();
        cb_pop_front(11, 4 * n);
    }
    cb_pop_front(24, 2);
#endif
}
#endif
