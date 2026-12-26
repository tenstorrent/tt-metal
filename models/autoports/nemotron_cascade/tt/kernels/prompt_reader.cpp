// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"

template <uint32_t bytes = 2048>
inline void column(uint32_t cb, uint32_t addr, uint32_t col, uint32_t stride, uint32_t rows = 4) {
    const InterleavedAddrGen<true> tensor = {.bank_base_address = addr, .page_size = bytes};
    cb_reserve_back(cb, rows);
    const uint32_t base = get_write_ptr(cb);
    for (uint32_t i = 0; i < rows; ++i) {
        noc_async_read_page(i * stride + col, tensor, base + i * bytes);
    }
    noc_async_read_barrier();
    cb_push_back(cb, rows);
}

inline void input(uint32_t cb, uint32_t core, uint32_t group) {
#ifdef EMBED
    // One contiguous interleaved 64-byte stick per token and column.
    const InterleavedAddrGen<true> tokens = {.bank_base_address = get_arg_val<uint32_t>(14), .page_size = 128};
    const uint32_t buf = get_write_ptr(10);
    const auto* ids = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(buf);
    cb_reserve_back(cb, 4);
    for (uint32_t t = 0; t < 4; ++t) {
        noc_async_read_page(4 * group + t, tokens, buf);
        noc_async_read_barrier();
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t id = ids[r];
            const InterleavedAddrGen<true> table = {
                .bank_base_address = get_arg_val<uint32_t>(17 + (id >> 14)), .page_size = 64};
            noc_async_read_page((id & 16383) * 84 + core, table, buf + 128 + r * 64);
        }
        noc_async_read_barrier();
        for (uint32_t r = 0; r < 32; ++r) {
            const uint32_t src = buf + 128 + r * 64;
            const uint32_t dst = get_write_ptr(cb) + t * 2048 + (r / 16) * 1024 + (r % 16) * 32;
            noc_async_read(get_noc_addr(src), dst, 32);
            noc_async_read(get_noc_addr(src + 32), dst + 512, 32);
        }
        noc_async_read_barrier();
    }
    cb_push_back(cb, 4);
#else
#ifdef FP32_INPUT
    column<4096>(cb, get_arg_val<uint32_t>(1), core + group * 336, 84);
#else
    column(cb, get_arg_val<uint32_t>(1), core + group * 336, 84);
#endif
#endif
}

void kernel_main() {
    const uint32_t core = get_arg_val<uint32_t>(0);
    if (core >= 84) {
        return;
    }
    for (uint32_t group = 0; group < GROUPS; ++group) {
#ifdef POST
#ifdef PARTIAL_ONLY
        column(2, get_arg_val<uint32_t>(3), core + group * 336, 84);
#else
        if (core < 32) {
            column(49, get_arg_val<uint32_t>(3), core + group * 128, 32);
        }
        if (!group) {
            column(3, get_arg_val<uint32_t>(2), core, 84, 32);
        }
#endif
        input(35, core, group);
#else
        input(49, core, group);
        if (!group) {
            column(1, get_arg_val<uint32_t>(3), core, 84, 1);
            if (core < WIDTH) {
                column(3, get_arg_val<uint32_t>(2), core, WIDTH, 84);
            }
        }
#endif
    }
}
