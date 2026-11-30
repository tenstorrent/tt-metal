// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#include "api/tensor/tensor_accessor.h"

// route_decode, the merge core (RISCV_0): once every column's reducer has left its top_k candidates in cb_cand (each
// slot best first, equal keys lower id first), a k-way merge of the slots' heads -- the higher key, of equal keys the
// lower expert id -- is the row's top_k. It writes them as the persistent MoE's request routing (persistent.h
// kFeHdrRouting): the ids as u16 with bit 15 set, then their bf16 scores (the unbiased scores: the router's are bf16,
// so this keeps them exactly), padded to 16 u16s -- the output's one 32-byte page.
//
// Compile-time args: 0: cb_cand   1: num_cols   2: top_k   3: sem_cand   4: cb_page   5+: TensorAccessorArgs(output)
// Runtime args: 0: output address

void kernel_main() {
    constexpr uint32_t cb_cand = get_compile_time_arg_val(0);
    constexpr uint32_t num_cols = get_compile_time_arg_val(1);
    constexpr uint32_t top_k = get_compile_time_arg_val(2);
    constexpr uint32_t sem_cand = get_compile_time_arg_val(3);
    constexpr uint32_t cb_page = get_compile_time_arg_val(4);
    constexpr auto output_args = TensorAccessorArgs<5>();
    constexpr uint32_t kRoutingK = 6;  // persistent.h kFeHdrRoutingK
    constexpr uint32_t kPageBytes = 32;
    constexpr uint32_t slot_words = top_k * 3u;
    static_assert(top_k <= kRoutingK, "a request carries at most kFeHdrRoutingK experts");

    const auto output = TensorAccessor(output_args, get_arg_val<uint32_t>(0));
    {
        DeviceZoneScopedN("ROUTE_CAND_WAIT");
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_cand)), num_cols);
    }
    DeviceZoneScopedN("ROUTE_MERGE");
    invalidate_l1_cache();
    // Each slot's head (key, id), and one more slot entry per pick: top_k + num_cols entries read in all.
    auto* cand = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_cand));
    uint32_t head[num_cols];
    uint32_t head_key[num_cols];
    uint32_t head_id[num_cols];
    for (uint32_t c = 0; c < num_cols; ++c) {
        head[c] = 0;
        head_key[c] = cand[c * slot_words];
        head_id[c] = cand[c * slot_words + 1u];
    }
    cb_reserve_back(cb_page, 1);
    auto* page = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_page));
    uint32_t id_words[kRoutingK / 2u] = {};
    uint32_t score_words[kRoutingK / 2u] = {};
    for (uint32_t j = 0; j < top_k; ++j) {
        uint32_t best_c = num_cols;
        for (uint32_t c = 0; c < num_cols; ++c) {
            if (head[c] < top_k && (best_c == num_cols || head_key[c] > head_key[best_c] ||
                                    (head_key[c] == head_key[best_c] && head_id[c] < head_id[best_c]))) {
                best_c = c;
            }
        }
        const uint32_t at = best_c * slot_words + 3u * head[best_c];
        const uint32_t shift = (j & 1u) * 16u;
        id_words[j >> 1] |= (head_id[best_c] | 0x8000u) << shift;
        score_words[j >> 1] |= (cand[at + 2u] >> 16) << shift;
        if (++head[best_c] < top_k) {
            head_key[best_c] = cand[at + 3u];
            head_id[best_c] = cand[at + 4u];
        }
    }
    for (uint32_t w = 0; w < kRoutingK / 2u; ++w) {
        page[w] = id_words[w];
        page[kRoutingK / 2u + w] = score_words[w];
    }
    page[kRoutingK] = 0;
    page[kRoutingK + 1u] = 0;
    noc_async_write(get_write_ptr(cb_page), output.get_noc_addr(0), kPageBytes);
    noc_async_write_barrier();
}
