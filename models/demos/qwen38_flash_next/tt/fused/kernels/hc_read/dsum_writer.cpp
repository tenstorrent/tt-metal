// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Hyper-connection read (tt/fused/hc_read.py), di reducer (j, g), writer. A group g > 0 reducer sends its fp32 sum into
// slot g - 1 of the root's cb_dsub (the same L1 address on every reducer) and raises the root's sem_sub. The root
// writes its bf16 tile: page j of act (a low-rank tile), or page 0 of gains (the inject tile).
//
// fuse_gate (the merged read, QWEN38_HC_READ_V2): there is no act tensor. The act tiles reach every worker's cb_act
// (the same L1 address on every core) through one collector, the low-rank root of page 0: every other low-rank root
// writes its bf16 tile into slot `page` of the collector's cb_act and raises the collector's sem_act; the collector
// puts its own tile in slot 0, waits for the nlr - 1 others, multicasts the nlr tiles to the workers in one block and
// raises every worker's sem_act by nlr in one multicast increment (the workers wait for nlr). One multicast instead of
// one per root: concurrent multicasts of the roots to the same worker rectangles stalled one of them by up to ~40 us
// at random (traced Galaxy profile, Task 137). The inject root writes gains as before.
//
// Named compile-time args: cb_dsub, cb_dfwd, cb_dout, sem_sub, fuse_gate, nlr, cb_act, sem_act, max_rects.
// Compile-time args: TensorAccessorArgs of act (with fuse_gate a placeholder, never written), gains, chained from 0.
// Runtime args: 0 is root, 1-2 root NoC x, y, 3 slot in the root's cb_dsub (NO_SLOT on the root), 4 act addr (unused
// with fuse_gate), 5 gains addr, 6 page, 7 is the inject tile; fuse_gate: 8.. the workers' multicast rectangles
// (mcast_rects.h block; the collector's only), then is the collector, collector NoC x, y.

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "api/debug/assert.h"
#include "mcast_rects.h"
#include "tools/profiler/kernel_profiler.hpp"

void kernel_main() {
    const bool is_root = get_arg_val<uint32_t>(0) != 0;
    const uint32_t root_x = get_arg_val<uint32_t>(1);
    const uint32_t root_y = get_arg_val<uint32_t>(2);
    const uint32_t slot = get_arg_val<uint32_t>(3);
    const uint32_t act_addr = get_arg_val<uint32_t>(4);
    const uint32_t gains_addr = get_arg_val<uint32_t>(5);
    const uint32_t page = get_arg_val<uint32_t>(6);
    const bool is_gain = get_arg_val<uint32_t>(7) != 0;
    constexpr uint32_t cb_dsub = get_named_compile_time_arg_val("cb_dsub");
    constexpr uint32_t cb_dfwd = get_named_compile_time_arg_val("cb_dfwd");
    constexpr uint32_t cb_dout = get_named_compile_time_arg_val("cb_dout");
    constexpr uint32_t sem_sub = get_named_compile_time_arg_val("sem_sub");
    constexpr auto act_args = TensorAccessorArgs<0>();
    constexpr auto gains_args = TensorAccessorArgs<act_args.next_compile_time_args_offset()>();
    constexpr bool fuse_gate = get_named_compile_time_arg_val("fuse_gate") != 0;
    constexpr uint32_t nlr = get_named_compile_time_arg_val("nlr");
    constexpr uint32_t cb_act = get_named_compile_time_arg_val("cb_act");
    constexpr uint32_t sem_act = get_named_compile_time_arg_val("sem_act");
    constexpr uint32_t max_rects = get_named_compile_time_arg_val("max_rects");
    constexpr uint32_t worker_rects = 8;  // first arg of the workers' multicast rectangles (fuse_gate)

    if (!is_root) {
        ASSERT(slot != 0xFFFFFFFFu);  // NO_SLOT (hc_read.py): the root's, never a forwarding reducer's
        const uint32_t bytes = get_tile_size(cb_dfwd);
        cb_wait_front(cb_dfwd, 1);
        noc_async_write(
            get_read_ptr(cb_dfwd), get_noc_addr(root_x, root_y, get_write_ptr(cb_dsub) + slot * bytes), bytes);
        noc_async_write_barrier();
        noc_semaphore_inc(get_noc_addr(root_x, root_y, get_semaphore(sem_sub)), 1);
        cb_pop_front(cb_dfwd, 1);
        noc_async_atomic_barrier();
        return;
    }
    cb_wait_front(cb_dout, 1);
    if (is_gain) {
        noc_async_write_page(page, TensorAccessor(gains_args, gains_addr), get_read_ptr(cb_dout));
        noc_async_write_barrier();
    } else if constexpr (fuse_gate) {
        constexpr uint32_t collector_arg = worker_rects + 1 + hc_mcast::RECT_FIELDS * max_rects;
        const bool is_collector = get_arg_val<uint32_t>(collector_arg) != 0;
        const uint32_t collector_x = get_arg_val<uint32_t>(collector_arg + 1);
        const uint32_t collector_y = get_arg_val<uint32_t>(collector_arg + 2);
        // Bounds: the act slot lies inside cb_act (nlr tiles); the collector holds page 0.
        ASSERT(page < nlr);
        ASSERT(is_collector == (page == 0));
        const uint32_t bytes = get_tile_size(cb_dout);
        const uint32_t act_l1 = get_write_ptr(cb_act);  // the same address on every core
        const uint64_t collector_slot = get_noc_addr(collector_x, collector_y, act_l1 + page * bytes);
        if (!is_collector) {
            DeviceZoneScopedN("V2-send-act");
            noc_async_write(get_read_ptr(cb_dout), collector_slot, bytes);
            noc_async_write_barrier();  // the tile is in the collector's cb_act before its sem_act moves
            noc_semaphore_inc(get_noc_addr(collector_x, collector_y, get_semaphore(sem_act)), 1);
            noc_async_atomic_barrier();
        } else {
            DeviceZoneScopedN("V2-mcast-act");
            noc_async_write(get_read_ptr(cb_dout), collector_slot, bytes);  // its own tile, slot 0
            noc_async_write_barrier();
            volatile tt_l1_ptr uint32_t* landed =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_act));
            {
                DeviceZoneScopedN("V2-collect-act");
                noc_semaphore_wait(landed, nlr - 1);
            }
            noc_semaphore_set(landed, 0);
            const uint32_t rects = hc_mcast::rect_count<max_rects>(worker_rects);
            for (uint32_t r = 0; r < rects; ++r) {
                const hc_mcast::Rect dst = hc_mcast::rect(worker_rects, r);
                noc_async_write_multicast(act_l1, hc_mcast::mcast_addr(dst, act_l1), nlr * bytes, dst.dests);
            }
            noc_async_write_barrier();  // the tiles are in every worker's cb_act before its sem_act moves
            for (uint32_t r = 0; r < rects; ++r) {
                const hc_mcast::Rect dst = hc_mcast::rect(worker_rects, r);
                noc_semaphore_inc_multicast(hc_mcast::mcast_addr(dst, get_semaphore(sem_act)), nlr, dst.dests);
            }
            noc_async_atomic_barrier();
        }
    } else {
        noc_async_write_page(page, TensorAccessor(act_args, act_addr), get_read_ptr(cb_dout));
        noc_async_write_barrier();
    }
    cb_pop_front(cb_dout, 1);
}
