// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "api/dataflow/dataflow_api.h"
#include "attention_prefill_dataflow.hpp"
#include "attention_peers.hpp"

namespace cascade_prefill {
inline void make_mask(uint32_t base, uint32_t first, uint32_t end, uint32_t page) {
    auto* mask = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(base);
    for (uint32_t t = 0; t < 4; ++t) {
        for (uint32_t f = 0; f < 4; ++f) {
            for (uint32_t i = 0; i < 16; ++i) {
                const uint32_t hi = minimum(first + f / 2 * 16 + i + 1, end);
                const uint32_t lo = page * 128 + t * 32 + f % 2 * 16;
                auto* dest = mask + t * 512 + f * 128 + i * 8;
                if (hi <= lo || hi >= lo + 16) {
                    const uint32_t value = hi <= lo ? 0xff80ff80u : 0;
#pragma GCC unroll 8
                    for (uint32_t k = 0; k < 8; ++k) {
                        dest[k] = value;
                    }
                    continue;
                }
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
#ifndef GQA_V_WRITER
    const InterleavedAddrGen<true> values = {.bank_base_address = get_arg_val<uint32_t>(4), .page_size = 2048};
#ifdef SPLIT_VALUE
    const InterleavedAddrGen<true> vlow = {.bank_base_address = get_arg_val<uint32_t>(11), .page_size = 2048};
#endif
#endif
#ifdef SPLIT_KEY
    const InterleavedAddrGen<true> low = {.bank_base_address = get_arg_val<uint32_t>(10), .page_size = 2048};
#endif
    cb_wait_front(0, 1);
    const uint32_t start = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(0))[1];
    const uint32_t valid = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(0))[2];
    const uint32_t dynamic = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(0))[6];
    const uint32_t capacity = get_arg_val<uint32_t>(9);
    const uint32_t length = valid_length(capacity, valid, dynamic);
    auto* map = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_read_ptr(1));
    cb_pop_front(0, 1);
    cb_reserve_back(3, 1);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(3))[0] = start;
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(3))[1] = length;
    cb_push_back(3, 1);
    const bool solo = single_page(start, length);
#ifdef GQA_SHARE
    uint32_t seq = 0;
#endif
    const uint32_t total = solo ? ((length + 31) / 32) * 8 : count(length);
    const uint32_t groups = solo ? 1 : lanes;
    const uint32_t local_heads = solo ? 1 : heads;
    for (uint32_t work = first_work(core); (serial || core < wave) && work < work_limit(total, groups);
         work += next_work) {
        const uint32_t i = work / groups;
        const uint32_t lane = work % groups;
        const uint32_t item = work_item(core, i, total);
        const uint32_t row = solo ? item / 8 * 32 : first_row(item);
        const uint32_t first = start + row;
        const uint32_t end = start + minimum(solo ? row + 32 : end_row(item), length);
        const uint32_t n = active(first);
        if (lane >= n) {
            continue;
        }
        cb_reserve_back(4, local_heads * cascade_query::tiles);
        const uint32_t qbase = get_write_ptr(4);
        for (uint32_t j = 0; j < local_heads * 4; ++j) {
            const uint32_t index = minimum(item * local_heads + j / 4, (length + 31) / 32 * 8 - 1);
            const uint32_t qtile = index / 8 * cascade_query::stride + index % 8 * 4 + j % 4;
            noc_async_read_page(qtile, qkv, qbase + j * 2048);
#ifdef SPLIT_QUERY
            noc_async_read_page(qtile + 40, qkv, qbase + (local_heads * 4 + j) * 2048);
#endif
        }
        noc_async_read_barrier();
        if (end - first < 32) {
            for (uint32_t j = 0; j < local_heads * cascade_query::tiles; ++j) {
                zero_after(qbase + j * 2048, end - first);
            }
            noc_async_read_barrier();
        }
        cb_push_back(4, local_heads * cascade_query::tiles);
        for (uint32_t page = lane; page * 128 < end; page += n) {
            cb_reserve_back(5, cascade_query::key_tiles);
#ifndef GQA_V_WRITER
            cb_reserve_back(6, cascade_query::value_tiles);
#endif
            const uint32_t base = map[page] * 16;
            const auto kb = get_write_ptr(5);
#ifndef GQA_V_WRITER
            const auto vb = get_write_ptr(6);
#endif
#ifdef GQA_SHARE
            if (!solo && paired(i, total)) {
                read_pair(core, ++seq, base, kb, vb, keys, low, values);
            } else
#endif
            {
                for (uint32_t j = 0; j < 16; ++j) {
                    noc_async_read_page(base + j, keys, kb + (j % 4 * 4 + j / 4) * 2048);
#ifndef GQA_V_WRITER
                    noc_async_read_page(base + j, values, vb + j * 2048);
#ifdef SPLIT_VALUE
                    noc_async_read_page(base + j, vlow, vb + (16 + j) * 2048);
#endif
#endif
#ifdef SPLIT_KEY
                    noc_async_read_page(base + j, low, kb + (16 + j % 4 * 4 + j / 4) * 2048);
#endif
                }
                noc_async_read_barrier();
            }
            // Zero uninitialized V before P @ V, even when P is exactly zero.
            if (page * 128 + 128 > start + length) {
                for (uint32_t j = 0; j < 16; ++j) {
                    const uint32_t offset = page * 128 + j / 4 * 32;
                    const uint32_t valid = start + length > offset ? start + length - offset : 0;
                    zero_after(kb + (j % 4 * 4 + j / 4) * 2048, valid);
#ifndef GQA_V_WRITER
                    zero_after(vb + j * 2048, valid);
#ifdef SPLIT_VALUE
                    zero_after(vb + (16 + j) * 2048, valid);
#endif
#endif
#ifdef SPLIT_KEY
                    zero_after(kb + (16 + j % 4 * 4 + j / 4) * 2048, valid);
#endif
                }
                noc_async_read_barrier();
            }
            cb_push_back(5, cascade_query::key_tiles);
#ifndef GQA_V_WRITER
            cb_push_back(6, cascade_query::value_tiles);
#endif
            if (page * 128 + 128 > first + 1) {
                if (solo) {
                    cb_reserve_back(7, 4);
                    make_mask(get_write_ptr(7), first, end, page);
                    cb_push_back(7, 4);
                } else {
                    causal_mask(first, end, page, item);
                }
            }
        }
    }
}
