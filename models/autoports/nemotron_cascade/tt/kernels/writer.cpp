// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "fabric.hpp"
#include "profile.hpp"

#ifdef MAMBA
#include "mamba_writer.hpp"
#elif defined(ATTENTION)
#include "attention_writer.hpp"
#endif

inline void collect(uint32_t core, uint32_t active, uint32_t n, uint32_t dst) {
    cb_reserve_back(dst, active * n);
    if (core < active) {
        cb_wait_front(6, n);
        exchange_rows(core, get_read_ptr(6), get_write_ptr(dst) + core * n * 2048, n);
        noc_async_write_barrier();
        cb_pop_front(6, n);
    }
    barrier(core);
    cb_push_back(dst, active * n);
}

#ifdef MOE
#include "moe_writer.hpp"
#endif

#ifdef TP_REDUCE
#include "collective_writer.hpp"
#endif
void kernel_main() {
    const uint32_t core = get_arg_val<uint32_t>(0);
    stamp(0);
#ifdef POST_ONLY
    constexpr uint32_t width = 84;
#else
    cb_reserve_back(7, 12);
    if (core < 12) {
        cb_wait_front(33, 1);
#if defined(PROJECTION_ONLY) || defined(LM_HEAD) || BATCH_SIZE > 16
        // Projection ablations also validate the padded rows against CPU.
        exchange(core, get_read_ptr(33), get_write_ptr(7) + core * 4096, 4096);
#else
        // Only column zero of the first 16 rows participates in the scale.
        exchange(core, get_read_ptr(33), get_write_ptr(7) + core * 4096, BATCH_SIZE * 64);
#endif
        noc_async_write_barrier();
        cb_pop_front(33, 1);
    }
    barrier(core);
    cb_push_back(7, 12);
    stamp(1);
    collect(core, 12, 7, 2);
    stamp(2);
#ifdef MOE
    expert_exchange(core);
    constexpr uint32_t width = 84;
#else
#if !defined(PROJECTION_ONLY) && !defined(LM_HEAD)
    collect(core, WIDTH, 1, 4);
    stamp(3);
    mixer(core);
    stamp(4);
    constexpr uint32_t width = 84;
#else
    constexpr uint32_t width = WIDTH;
#endif
#endif
#endif
#ifndef LM_HEAD
    if (core < width) {
        cb_wait_front(6, 1);
        stamp(7);
    }
#endif
#ifdef TP_REDUCE
    collective_write(core);
    stamp(8);
#endif
    for (uint32_t col = core; col < width; col += 100) {
        const InterleavedAddrGen<true> dst = {.bank_base_address = get_arg_val<uint32_t>(5), .page_size = 2048};
        cb_wait_front(6, 1);
        noc_async_write_page(col, dst, get_read_ptr(6));
        noc_async_write_barrier();
        cb_pop_front(6, 1);
    }
    stamp(9);
    flush_stamps(core);
}
