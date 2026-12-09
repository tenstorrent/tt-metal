// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Split-K expert down matmul: reader. h ([Mt, Kt]) is width-sharded so that source core s holds k tiles s*SC ..
// s*SC+SC-1 as one contiguous [Mt, SC] shard. One sender per K group gathers the group's NSRC shards into its in0 CB
// (source-major: tile (r, kl) at (kl / SC) * Mt * SC + r * SC + kl % SC, same address on every core), SPC shards per
// chunk, and multicasts each chunk to the group's rectangles followed by a semaphore set to c + 1 (ordered behind the
// data on the same NoC). Everyone else waits for the last chunk. 72 sources each multicasting their own tiles
// serialized (130 us), and every core reading all shards itself saturated the few rows the shards live in (120 us).
// With PF_H1 > 0, non-senders that hold part of the next qkv's weights (fused_mm64) read the first PF_H1 of their
// tiles into CB 6 on this NoC (the writer reads the rest).
// Compile-time args: Mt, KG (k tiles per group), SC (k tiles per source core), NSRC (sources per group), SPC, PF_H1
// Runtime args: is_sender; on senders: h shard address, n_rects, per rect: noc x0, y0, x1, y1, n, self; then NSRC
// pairs of source noc x, y; on the others: has_pf, pf_addr, pf_bank, pf_offset
#include "api/dataflow/dataflow_api.h"

void kernel_main() {
    constexpr uint32_t Mt = get_compile_time_arg_val(0);
    constexpr uint32_t KG = get_compile_time_arg_val(1);
    constexpr uint32_t SC = get_compile_time_arg_val(2);
    constexpr uint32_t NSRC = get_compile_time_arg_val(3);
    constexpr uint32_t SPC = get_compile_time_arg_val(4);
    constexpr uint32_t PF_H1 = get_compile_time_arg_val(5);
    constexpr uint32_t NCH = NSRC / SPC;
    constexpr uint32_t cb_in0 = 0;
    const uint32_t is_sender = get_arg_val<uint32_t>(0);
    const uint32_t len = Mt * SC * get_tile_size(cb_in0);
    const uint32_t sem = get_semaphore(0);
    volatile tt_l1_ptr uint32_t* sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(sem);
    cb_reserve_back(cb_in0, Mt * KG);
    const uint32_t base = get_write_ptr(cb_in0);
    if (is_sender) {
        const uint32_t h_addr = get_arg_val<uint32_t>(1);
        const uint32_t n_rects = get_arg_val<uint32_t>(2);
        const uint32_t sa = 3 + 6 * n_rects;  // source coordinates
        for (uint32_t c = 0; c < NCH; ++c) {
            for (uint32_t s = c * SPC; s < (c + 1) * SPC; ++s) {
                noc_async_read(
                    get_noc_addr(get_arg_val<uint32_t>(sa + 2 * s), get_arg_val<uint32_t>(sa + 1 + 2 * s), h_addr),
                    base + s * len,
                    len);
            }
            noc_async_read_barrier();
            noc_async_writes_flushed();  // the previous semaphore multicast has read its source before it changes
            *sem_ptr = c + 1;
            const uint32_t off = c * SPC * len;
            for (uint32_t q = 0; q < n_rects; ++q) {
                const uint32_t x0 = get_arg_val<uint32_t>(3 + 6 * q), y0 = get_arg_val<uint32_t>(4 + 6 * q);
                const uint32_t x1 = get_arg_val<uint32_t>(5 + 6 * q), y1 = get_arg_val<uint32_t>(6 + 6 * q);
                const uint32_t n = get_arg_val<uint32_t>(7 + 6 * q), self = get_arg_val<uint32_t>(8 + 6 * q);
                // NOC1 routes the other way round, so its multicast rectangle runs from the far corner
                const uint64_t md = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, base + off)
                                                   : get_noc_multicast_addr(x1, y1, x0, y0, base + off);
                const uint64_t ms = noc_index == 0 ? get_noc_multicast_addr(x0, y0, x1, y1, sem)
                                                   : get_noc_multicast_addr(x1, y1, x0, y0, sem);
                if (self) {
                    noc_async_write_multicast_loopback_src(base + off, md, SPC * len, n, true);
                    noc_semaphore_set_multicast_loopback_src(sem, ms, n);
                } else {
                    noc_async_write_multicast(base + off, md, SPC * len, n, true);
                    noc_semaphore_set_multicast(sem, ms, n);
                }
            }
        }
        noc_async_write_barrier();
    } else {
        const bool pf = PF_H1 > 0 && get_arg_val<uint32_t>(1);
        if (pf) {
            noc_async_read(
                get_noc_addr_from_bank_id<true>(
                    get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(2) + get_arg_val<uint32_t>(4)),
                get_write_ptr(6),
                PF_H1 * get_tile_size(6));
        }
        noc_semaphore_wait_min(sem_ptr, NCH);
        cb_push_back(cb_in0, Mt * KG);
        if (pf) {
            noc_async_read_barrier();
        }
        return;
    }
    cb_push_back(cb_in0, Mt * KG);
}
