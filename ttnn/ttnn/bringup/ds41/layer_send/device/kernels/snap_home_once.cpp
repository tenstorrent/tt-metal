// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// SNAP_ONCE (deepseek_v41_flash_d_p SN.1, PACKED_SNAPSHOT_SEND=once): the home core of one chip. Every segment's
// snapshot of a layer in one call, any segment count up to M (a runtime value): the zero blocks and the blocks this
// chip holds itself (local, or owned by it) go ring -> slab here; every other block arrives as the owner's 2D fabric
// multicast (snap_port_once.cpp), counted in pages on one arrival counter (a global semaphore on this core). The
// program ends once every expected page has landed; the counter is taken back by the count (an atomic add, so an
// increment of a sender one call ahead is kept).
#include <cstdint>
#include "api/dataflow/dataflow_api.h"

constexpr uint32_t CODE_ZERO = 0xFFFFFFFFu;
constexpr uint32_t CODE_LOCAL = 0xFFFFFFFEu;
// block b's code from the packed word (8 bits a block: 0xFF zero, 0xFE local, else the owner's chip-linear index)
inline uint32_t snap_code(uint32_t cp, uint32_t b) {
    const uint32_t c = (cp >> (8 * b)) & 0xFFu;
    return c == 0xFFu ? CODE_ZERO : c == 0xFEu ? CODE_LOCAL : c;
}

constexpr uint32_t PAGE = get_compile_time_arg_val(0);
constexpr uint32_t M = get_compile_time_arg_val(1);  // segment slots of the program (the call's count: a value)
constexpr uint32_t WAIT_LIMIT = get_compile_time_arg_val(2);
constexpr uint32_t NB = 4;
constexpr uint32_t BR = 32;
constexpr auto g_args = TensorAccessorArgs<3>();
constexpr auto s_args = TensorAccessorArgs<g_args.next_compile_time_args_offset()>();

inline void wait_min_bounded(volatile tt_l1_ptr uint32_t* p, uint32_t v) {
    for (uint32_t i = 0; i < WAIT_LIMIT && *p < v; ++i) {
        invalidate_l1_cache();
    }
}

void kernel_main() {
    // common [ns, (ring, slab, page0, rows, codes) x M]; per core [me, sem]
    const uint32_t ns = get_common_arg_val<uint32_t>(0);
    constexpr uint32_t V = 1;
    const uint32_t me = get_arg_val<uint32_t>(0);
    const uint32_t sem = get_arg_val<uint32_t>(1);
    const uint32_t buf = (get_write_ptr(0) + 63) & ~63u;
    const uint32_t zbuf = buf + BR * PAGE;
    bool zeroed = false;
    uint32_t expected = 0;  // pages other chips multicast here
    for (uint32_t s = 0; s < ns && s < M; ++s) {
        const auto G = TensorAccessor(g_args, get_common_arg_val<uint32_t>(V + 5 * s), PAGE);
        const auto S = TensorAccessor(s_args, get_common_arg_val<uint32_t>(V + 5 * s + 1), PAGE);
        const uint32_t page0 = get_common_arg_val<uint32_t>(V + 5 * s + 2);
        const uint32_t rrp = get_common_arg_val<uint32_t>(V + 5 * s + 3);
        const uint32_t cp = get_common_arg_val<uint32_t>(V + 5 * s + 4);
        for (uint32_t b = 0; b < NB; ++b) {
            const uint32_t code = snap_code(cp, b);
            if (code == CODE_ZERO) {
                if (!zeroed) {
                    volatile tt_l1_ptr uint32_t* z = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(zbuf);
                    for (uint32_t i = 0; i < PAGE / 4; ++i) {
                        z[i] = 0;
                    }
                    zeroed = true;
                }
                for (uint32_t i = 0; i < BR; ++i) {
                    noc_async_write(zbuf, S.get_noc_addr(page0 + b * BR + i), PAGE);
                }
            } else if (code == CODE_LOCAL || code == me) {
                const uint32_t rr = (rrp >> (8 * b)) & 0xFFu;
                for (uint32_t i = 0; i < BR; ++i) {
                    noc_async_read(G.get_noc_addr(rr + i), buf + i * PAGE, PAGE);
                }
                noc_async_read_barrier();
                for (uint32_t i = 0; i < BR; ++i) {
                    noc_async_write(buf + i * PAGE, S.get_noc_addr(page0 + b * BR + i), PAGE);
                }
                noc_async_write_barrier();
            } else {
                expected += BR;
            }
        }
    }
    noc_async_write_barrier();
    if (expected != 0) {
        volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem);
        wait_min_bounded(arrived, expected);
        noc_semaphore_inc(get_noc_addr(sem), 0u - expected);
        noc_async_atomic_barrier();
    }
}
