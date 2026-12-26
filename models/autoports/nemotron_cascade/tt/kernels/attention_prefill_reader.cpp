// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "attention_prefill_common.hpp"

namespace cascade_prefill {
inline void zero_after(uint32_t tile, uint32_t rows) {
    for (uint32_t f = 0; f < 4; ++f) {
        const uint32_t base = f / 2 * 16;
        const uint32_t used = rows > base ? minimum(rows - base, 16) : 0;
        for (uint32_t i = 32 * used; i < 512; i += MEM_ZEROS_SIZE) {
            noc_async_read(get_noc_addr(MEM_ZEROS_BASE), tile + f * 512 + i, minimum(MEM_ZEROS_SIZE, 512 - i));
        }
    }
}

inline void make_mask(uint32_t base, uint32_t first, uint32_t end, uint32_t page) {
    auto* mask = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    for (uint32_t t = 0; t < 4; ++t) {
        for (uint32_t f = 0; f < 4; ++f) {
            for (uint32_t i = 0; i < 16; ++i) {
                const uint32_t hi = minimum(first + f / 2 * 16 + i + 1, end);
                const uint32_t lo = page * 128 + t * 32 + f % 2 * 16;
                for (uint32_t k = 0; k < 8; ++k) {
                    const uint32_t x = lo + k * 2;
                    mask[t * 512 + f * 128 + i * 8 + k] = x >= hi ? 0xff80ff80u : x + 1 == hi ? 0xff800000u : 0;
                }
            }
        }
    }
}

inline void causal_mask(uint32_t first, uint32_t end, uint32_t page, uint32_t item) {
    cb_reserve_back(7, heads * 4);
    const auto base = get_write_ptr(7);
    const uint32_t split = 8 - (item * heads) % 8;
    make_mask(base, first, end, page);
    if (split < heads) {
        make_mask(base + split * 8192, first + 32, end, page);
    }
    for (uint32_t h = 1; h < heads; ++h) {
        if (h != split) {
            const uint32_t source = h > split ? base + split * 8192 : base;
            noc_async_read(get_noc_addr(source), base + h * 8192, 8192);
        }
    }
    noc_async_read_barrier();
    cb_push_back(7, heads * 4);
}
}  // namespace cascade_prefill

void kernel_main() {
    using namespace cascade_prefill;
    const auto core = get_arg_val<uint32_t>(0);
    const InterleavedAddrGen<true> qkv = {.bank_base_address = get_arg_val<uint32_t>(1), .page_size = 2048};
    const InterleavedAddrGen<true> keys = {.bank_base_address = get_arg_val<uint32_t>(3), .page_size = 2048};
    const InterleavedAddrGen<true> values = {.bank_base_address = get_arg_val<uint32_t>(4), .page_size = 2048};
    cb_wait_front(0, 1);
    const uint32_t start = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(0))[1];
    const uint32_t valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(0))[2];
    const uint32_t length = valid_length(get_arg_val<uint32_t>(9), valid);
    auto* map = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(1));
    cb_pop_front(0, 1);
    cb_reserve_back(3, 1);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(3))[0] = start;
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(3))[1] = length;
    cb_push_back(3, 1);
    const uint32_t total = count(length);
    for (uint32_t work = core; core < wave && work < total * lanes; work += wave) {
        const uint32_t i = work / lanes;
        const uint32_t lane = work % lanes;
        const uint32_t item = task(i, total);
        const uint32_t row = first_row(item);
        const uint32_t first = start + row;
        const uint32_t end = start + minimum(end_row(task(i, total)), length);
        const uint32_t n = active(first);
        if (lane >= n) {
            continue;
        }
        cb_reserve_back(4, heads * 4);
        const uint32_t qbase = get_write_ptr(4);
        for (uint32_t j = 0; j < heads * 4; ++j) {
            const uint32_t index = minimum(item * heads + j / 4, (length + 31) / 32 * 8 - 1);
            const uint32_t qtile = index / 8 * 40 + index % 8 * 4 + j % 4;
            noc_async_read_page(qtile, qkv, qbase + j * 2048);
        }
        noc_async_read_barrier();
        if (end - first < 32) {
            for (uint32_t j = 0; j < heads * 4; ++j) {
                zero_after(qbase + j * 2048, end - first);
            }
            noc_async_read_barrier();
        }
        cb_push_back(4, heads * 4);
        for (uint32_t page = lane; page * 128 < end; page += n) {
            cb_reserve_back(5, 16);
            cb_reserve_back(6, 16);
            const uint32_t base = map[page] * 16;
            const auto kb = get_write_ptr(5);
            const auto vb = get_write_ptr(6);
            for (uint32_t j = 0; j < 16; ++j) {
                noc_async_read_page(base + j, keys, kb + (j % 4 * 4 + j / 4) * 2048);
                noc_async_read_page(base + j, values, vb + j * 2048);
            }
            noc_async_read_barrier();
            // Zero uninitialized V before P @ V, even when P is exactly zero.
            if (page * 128 + 128 > start + length) {
                for (uint32_t j = 0; j < 16; ++j) {
                    const uint32_t offset = page * 128 + j / 4 * 32;
                    const uint32_t valid = start + length > offset ? start + length - offset : 0;
                    zero_after(kb + (j % 4 * 4 + j / 4) * 2048, valid);
                    zero_after(vb + j * 2048, valid);
                }
                noc_async_read_barrier();
            }
            cb_push_back(5, 16);
            cb_push_back(6, 16);
            if (page * 128 + 128 > first + 1) {
                causal_mask(first, end, page, item);
            }
        }
    }
}
