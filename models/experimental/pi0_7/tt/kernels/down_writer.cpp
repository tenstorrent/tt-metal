// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Split-K expert down matmul: writer. Reads this core's KG weight tiles (column j, k tiles k0 .. k0+KG-1) with one
// read from the DRAM bank that holds them contiguously (shard_down lays the weight out per core, bank-local). Then, on
// a final core (K group 0, which owns output column j), waits for the other groups' fp32 partials (semaphore 1 counts
// them) and hands them to compute; on the other cores, sends the fp32 partial compute packed into slot `slot` of the
// final core's partial CB and bumps its semaphore 1.
// Compile-time args: Mt, KG, NG, PREFETCHED (the weights are already in the weight CB, see fused_down.prefetch_plan)
// Runtime args: w_addr, dram bank, byte offset in the bank, is_final, final noc x, final noc y, slot
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t Mt = get_compile_time_arg_val(0);
    constexpr uint32_t KG = get_compile_time_arg_val(1);
    constexpr uint32_t NG = get_compile_time_arg_val(2);
    constexpr uint32_t PREFETCHED = get_compile_time_arg_val(3);
    const uint32_t w_addr = get_arg_val<uint32_t>(0);
    const uint32_t bank = get_arg_val<uint32_t>(1);
    const uint32_t w_off = get_arg_val<uint32_t>(2);
    const uint32_t is_final = get_arg_val<uint32_t>(3);
    constexpr uint32_t cb_w = 1, cb_p = 3, cb_part = 4;
    const uint32_t tw = get_tile_size(cb_w);
    cb_reserve_back(cb_w, KG);
    if constexpr (!PREFETCHED) {
        noc_async_read(get_noc_addr_from_bank_id<true>(bank, w_addr + w_off), get_write_ptr(cb_w), KG * tw);
        noc_async_read_barrier();
    }
    cb_push_back(cb_w, KG);
    const uint32_t sem = get_semaphore(1);
    if (is_final) {
        cb_reserve_back(cb_p, (NG - 1) * Mt);
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem), NG - 1);
        cb_push_back(cb_p, (NG - 1) * Mt);
    } else {
        const uint32_t fx = get_arg_val<uint32_t>(4), fy = get_arg_val<uint32_t>(5), slot = get_arg_val<uint32_t>(6);
        const uint32_t tp = get_tile_size(cb_part);
        cb_wait_front(cb_part, Mt);
        noc_async_write(get_read_ptr(cb_part), get_noc_addr(fx, fy, get_write_ptr(cb_p) + slot * Mt * tp), Mt * tp);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(fx, fy, sem), 1);
        noc_async_atomic_barrier();
        cb_pop_front(cb_part, Mt);
    }
}
