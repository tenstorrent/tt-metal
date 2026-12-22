// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

// Each worker reduces one width span. Its root receives disjoint tiles in symmetric
// local memory and publishes them to compute in column order once all writes have landed.
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc_semaphore.h"
#include "plan.hpp"

namespace {
constexpr uint32_t rc_index(uint32_t r, uint32_t c) {
    return (((r >> 4) << 1) + (c >> 4)) * 256u + (r & 15u) * 16u + (c & 15u);
}

constexpr uint32_t slot_index(uint32_t k, uint32_t l) {
    return (k >> 3) * 256u + (4u * ((k & 7u) >> 1) + (l >> 3)) * 16u + 2u * (l & 7u) + (k & 1u);
}

using ptr_t = volatile tt_l1_ptr uint32_t*;

// dst coefficient-major slots [0, 32) <- src row-major columns [0, 32) (slot k = column k, lane l = row l)
inline void cols_to_soa(const volatile tt_l1_ptr uint32_t* src, volatile tt_l1_ptr uint32_t* dst) {
#pragma GCC unroll 1
    for (uint32_t l = 0; l < 32; ++l) {
        const volatile tt_l1_ptr uint32_t* s = src + rc_index(l, 0);
        volatile tt_l1_ptr uint32_t* d = dst + slot_index(0, l);
#pragma GCC unroll 32
        for (uint32_t k = 0; k < 32; ++k) {
            d[slot_index(k, 0)] = s[rc_index(0, k)];
        }
    }
}

}  // namespace

void kernel_main() {
    using namespace engram;
    constexpr auto args = TensorAccessorArgs<0>();
    const auto gates = TensorAccessor(args, get_common_arg_val<uint32_t>(0), page);
    const uint32_t row = get_arg_val<uint32_t>(0);
    const uint32_t part = get_arg_val<uint32_t>(1);
    const uint32_t x = get_arg_val<uint32_t>(2);
    const uint32_t y = get_arg_val<uint32_t>(3);
    const uint32_t sem = get_semaphore(ready);
    cb_reserve_back(cb_part, parts);
    cb_reserve_back(cb_stage, 1);
    ptr_t stage = reinterpret_cast<ptr_t>(get_write_ptr(cb_stage));
    for (uint32_t j = 0; j < 1024; ++j) {
        stage[j] = 0;
    }
    cb_wait_front(cb_acc, 3);
    cb_reserve_back(cb_soa, 3);
    for (uint32_t t = 0; t < 3; ++t) {
        cols_to_soa(
            reinterpret_cast<ptr_t>(get_read_ptr(cb_acc) + t * page),
            reinterpret_cast<ptr_t>(get_write_ptr(cb_soa) + t * page));
    }
    cb_push_back(cb_soa, 3);
    cb_pop_front(cb_acc, 3);
    cb_wait_front(cb_soa_out, 3);
    for (uint32_t t = 0; t < 3; ++t) {
        ptr_t src = reinterpret_cast<ptr_t>(get_read_ptr(cb_soa_out) + t * page);
        for (uint32_t l = 0; l < 32; ++l) {
            stage[slot_index(t * streams + part / groups, l)] = src[slot_index(0, l)];
        }
    }
    cb_pop_front(cb_soa_out, 3);
    noc_async_write(get_write_ptr(cb_stage), get_noc_addr(x, y, get_write_ptr(cb_part) + part * page), page);
    noc_async_write_barrier();
    noc_semaphore_inc(get_noc_addr(x, y, sem), 1);
    noc_async_atomic_barrier();
    if (part == 0) {
        ptr_t arrived = reinterpret_cast<ptr_t>(sem);
        noc_semaphore_wait(arrived, parts);
        noc_semaphore_set(arrived, 0);
        cb_push_back(cb_part, parts);
        for (uint32_t j = 0; j < 1024; ++j) {
            stage[j] = 0;
        }
        cb_wait_front(cb_fin, 1);
        ptr_t final_row = reinterpret_cast<ptr_t>(get_read_ptr(cb_fin));
        for (uint32_t l = 0; l < 32; ++l) {
            for (uint32_t i = 0; i < streams; ++i) {
                stage[rc_index(l, i)] = final_row[slot_index(3 * streams + i, l)];
            }
        }
        cb_pop_front(cb_fin, 1);
        noc_async_write_page(row, gates, get_write_ptr(cb_stage));
        noc_async_write_barrier();
    }
}
