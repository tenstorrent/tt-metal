// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Sampling candidates from the LM head's logits, stage 2 of 2 (TEN-115 2A, tt/lm_head_topk.py LMCandidatesOp; its
// emulate_merge is this loop in torch). One core (BRISC) merges the scan cores' lists (lm_candidates_scan.cpp; list
// i covers lower columns than list i + 1, and each list is best first, ties by column) into the chip's K best per
// user by the exact fp32 order key, ties to the lower column, and writes them as the outputs _candidates_device had:
// column (index in the chip's vocab part) uint32 and the logit's fp32 bits, ROW_MAJOR [1, 1, users, K], plus the best
// one as _greedy_device's (index, value) ROW_MAJOR [1, 1, users, 1].
//
// compile-time args: [users, K, n_lists, cb_scratch]
// common runtime args: [lists_addr, idx_addr, val_addr, greedy_idx_addr, greedy_val_addr]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"

namespace {
constexpr uint32_t NO_ID = 0x80000000u;

FORCE_INLINE uint32_t order_key(uint32_t b) {
    if (b == 0x80000000u) {
        b = 0;
    }
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}
}  // namespace

void kernel_main() {
    constexpr uint32_t users = get_compile_time_arg_val(0);
    constexpr uint32_t K = get_compile_time_arg_val(1);
    constexpr uint32_t n_lists = get_compile_time_arg_val(2);
    constexpr uint32_t cb_scr = get_compile_time_arg_val(3);
    constexpr uint32_t list_page_bytes = users * K * 8;
    constexpr uint32_t row_bytes = K * 4;

    const InterleavedAddrGen<true> s_lists = {
        .bank_base_address = get_common_arg_val<uint32_t>(0), .page_size = list_page_bytes};
    const InterleavedAddrGen<true> s_idx = {
        .bank_base_address = get_common_arg_val<uint32_t>(1), .page_size = row_bytes};
    const InterleavedAddrGen<true> s_val = {
        .bank_base_address = get_common_arg_val<uint32_t>(2), .page_size = row_bytes};
    const InterleavedAddrGen<true> s_gidx = {.bank_base_address = get_common_arg_val<uint32_t>(3), .page_size = 4};
    const InterleavedAddrGen<true> s_gval = {.bank_base_address = get_common_arg_val<uint32_t>(4), .page_size = 4};

    // scratch: [one list page | keys (users x K) | merged: per user K columns then K bits]
    cb_reserve_back(cb_scr, 1);
    const uint32_t scr = get_write_ptr(cb_scr);
    volatile tt_l1_ptr uint32_t* in = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scr);
    volatile tt_l1_ptr uint32_t* keys = in + users * 2 * K;
    const uint32_t out_addr = scr + list_page_bytes + users * K * 4;  // 64-byte aligned (K is a multiple of 16)
    volatile tt_l1_ptr uint32_t* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(out_addr);
    for (uint32_t i = 0; i < users * K; ++i) {
        keys[i] = 0;
    }
    for (uint32_t u = 0; u < users; ++u) {
        for (uint32_t j = 0; j < K; ++j) {
            out[u * 2 * K + j] = NO_ID;
            out[u * 2 * K + K + j] = 0;
        }
    }

    for (uint32_t l = 0; l < n_lists; ++l) {
        noc_async_read(s_lists.get_noc_addr(l), scr, list_page_bytes);
        noc_async_read_barrier();
        for (uint32_t u = 0; u < users; ++u) {
            volatile tt_l1_ptr uint32_t* k_ = keys + u * K;
            volatile tt_l1_ptr uint32_t* ids = out + u * 2 * K;
            volatile tt_l1_ptr uint32_t* bits = ids + K;
            for (uint32_t j = 0; j < K; ++j) {
                const uint32_t id = in[u * 2 * K + j];
                if (id == NO_ID) {
                    break;  // the rest of this list is empty
                }
                const uint32_t v = in[u * 2 * K + K + j];
                const uint32_t key = order_key(v);
                if (key <= k_[K - 1]) {
                    break;  // the list is best first: nothing after this one enters either
                }
                uint32_t p = K - 1;
                while (p > 0 && k_[p - 1] < key) {
                    k_[p] = k_[p - 1];
                    ids[p] = ids[p - 1];
                    bits[p] = bits[p - 1];
                    --p;
                }
                k_[p] = key;
                ids[p] = id;
                bits[p] = v;
            }
        }
    }

    for (uint32_t u = 0; u < users; ++u) {
        const uint32_t ids = out_addr + u * 2 * K * 4;
        noc_async_write(ids, s_idx.get_noc_addr(u), row_bytes);
        noc_async_write(ids + row_bytes, s_val.get_noc_addr(u), row_bytes);
        noc_async_write(ids, s_gidx.get_noc_addr(u), 4);
        noc_async_write(ids + row_bytes, s_gval.get_noc_addr(u), 4);
    }
    noc_async_write_barrier();
}
