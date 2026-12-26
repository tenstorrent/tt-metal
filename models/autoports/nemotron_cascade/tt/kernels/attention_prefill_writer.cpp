// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "fabric.hpp"
#include "attention_prefill_common.hpp"

void kernel_main() {
    using namespace cascade_prefill;
    const auto core = get_arg_val<uint32_t>(0);
    const InterleavedAddrGen<true> qkv = {.bank_base_address = get_arg_val<uint32_t>(1), .page_size = 2048};
    const InterleavedAddrGen<true> out = {.bank_base_address = get_arg_val<uint32_t>(2), .page_size = 2048};
    const InterleavedAddrGen<true> k = {.bank_base_address = get_arg_val<uint32_t>(3), .page_size = 2048};
    const InterleavedAddrGen<true> v = {.bank_base_address = get_arg_val<uint32_t>(4), .page_size = 2048};
    const InterleavedAddrGen<true> meta = {.bank_base_address = get_arg_val<uint32_t>(5), .page_size = 128};
    const InterleavedAddrGen<true> table = {.bank_base_address = get_arg_val<uint32_t>(8), .page_size = 32768};
    const auto info = get_write_ptr(0);
    const auto map_base = get_write_ptr(1);
    cb_reserve_back(0, 1);
    noc_async_read_page(0, meta, info);
    noc_async_read_barrier();
    const auto start = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(info)[1];
    const uint32_t valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(info)[2];
    const uint32_t length = valid_length(get_arg_val<uint32_t>(9), valid);
    const auto pages = (start + length + 127) / 128;
    noc_async_read(table.get_noc_addr(0), map_base, ((pages + 15) / 16) * 64);
    noc_async_read_barrier();
    auto* map = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(map_base);
    const uint32_t buf = get_write_ptr(2);
    for (uint32_t row = core * 32; row < length; row += 100 * 32) {
        const uint32_t first = start + row;
        const uint32_t rows = minimum(length - row, 32);
        for (uint32_t i = 0; i < 8; ++i) {
            noc_async_read_page(row / 32 * 40 + 32 + i, qkv, buf + i * 2048);
        }
        noc_async_read_barrier();
        for (uint32_t i = 0; i < 8; ++i) {
            const auto& cache = i < 4 ? k : v;
            const uint32_t src = buf + i * 2048;
            if (rows == 32 && first % 32 == 0) {
                const uint32_t tile = map[first / 128] * 16 + first % 128 / 32 * 4 + i % 4;
                noc_async_write_page(tile, cache, src);
            } else {
                for (uint32_t r = 0; r < rows; ++r) {
                    const uint32_t p = first + r;
                    const uint32_t tile = map[p / 128] * 16 + p % 128 / 32 * 4 + i % 4;
                    for (uint32_t h = 0; h < 2; ++h) {
                        noc_async_write(src + half_row(r, h), cache.get_noc_addr(tile, half_row(p % 32, h)), 32);
                    }
                }
            }
        }
        noc_async_write_barrier();
    }
    barrier(core);
    cb_push_back(0, 1);

    const uint32_t total = count(length);
    for (uint32_t i = core; i < total; i += 100) {
        cb_wait_front(8, heads * 4);
        const auto src = get_read_ptr(8);
        const uint32_t tile = task(i, total) * heads * 4;
        for (uint32_t j = 0; j < heads * 4; ++j) {
            noc_async_write_page(tile + j, out, src + j * 2048);
        }
        noc_async_write_barrier();
        cb_pop_front(8, heads * 4);
    }
}
