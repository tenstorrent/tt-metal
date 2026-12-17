// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul GCB (DESIGN.md 2.49): the weight side of the global-circular-buffer (DRAM prefetcher) program. tt-metal's
// prefetcher (ttnn.dram_prefetcher, on its own sub-device) writes this receiver's weight slice into the global CB, one
// page per K block ([KB][W] tiles, K-row-major), K order. The in1 CB (cb_in1, local) is the GCB ring itself: the
// firmware aligns its pointers to the remote CB's read pointer at launch (ALIGN_LOCAL_CBS_TO_REMOTE_CBS), its pages are
// tiles and it wraps where the remote CB wraps (page-aligned limit), so a K block is always contiguous.
// Per block p: reserve the local slot, wait until the prefetcher has delivered it (remote_cb_wait_front is cumulative
// from the remote read pointer), push it to compute. A delivered block's GCB slot goes back to the prefetcher
// (remote_cb_pop_front: the ack to the sender) as soon as compute has drained it, AHEAD blocks behind the newest push:
// so the prefetcher refills the slot while this matmul still runs (tt-metal's gathered program acks all blocks at the
// end). "Drained" is the in1 CB's consumer ack, which the compute kernel's cb_pop_front publishes after the unpacker
// has read the block (STALLWAIT on the unpacker), so the prefetcher never overwrites a block mid-read; this is
// tt-metal's stream_in1 handshake (reader_bmm_tile_layout_in1_ring_all_gather.cpp) with AHEAD a compile-time arg.
// At the end the remote read pointer is stored back to the GCB's L1 config for the next program on it.
// No DRAM traffic: the acks are atomics to the sender core's L1 (DESIGN.md 2.41's audit lists this kernel as DRAM-free).
// RISCV_0 on NoC0 (the activation gather is RISCV_1 on NoC1: K1).
// Compile-time args: 0 cb_in1 (local), 1 the remote CB index, 2 NB (K blocks = ring size), 3 tiles per block (KB x W),
//                    4 AHEAD (blocks staged beyond the one compute drains; the GCB holds >= AHEAD + 1 blocks).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/remote_circular_buffer.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    constexpr uint32_t cb_in1 = get_compile_time_arg_val(0);
    constexpr uint32_t remote_cb = get_compile_time_arg_val(1);
    constexpr uint32_t NB = get_compile_time_arg_val(2);
    constexpr uint32_t wblk = get_compile_time_arg_val(3);
    constexpr uint32_t AHEAD = get_compile_time_arg_val(4);
    DeviceZoneScopedN("G_IN1");
    const uint32_t fifo_tiles = get_local_cb_interface(cb_in1).fifo_num_pages;
    uint32_t acked = 0;  // blocks handed back to the prefetcher
    // block q drained by compute, with `pushed` blocks pushed: at most pushed - q - 1 blocks left unconsumed
    auto retire = [&](uint32_t pushed) {
        const uint32_t left = pushed - acked - 1;
#ifndef GCB_PLANT  // (the race test's planted bug: ack without waiting for compute)
        while (!cb_pages_reservable_at_back(cb_in1, fifo_tiles - left * wblk)) {
            invalidate_l1_cache();
        }
#else
        (void)left;
        (void)fifo_tiles;
#endif
        experimental::remote_cb_pop_front(remote_cb, 1);
        ++acked;
    };
    for (uint32_t p = 0; p < NB; ++p) {
        cb_reserve_back(cb_in1, wblk);
        experimental::remote_cb_wait_front(remote_cb, p - acked + 1);
        cb_push_back(cb_in1, wblk);
        while (p + 1 - acked > AHEAD) {
            retire(p + 1);
        }
    }
    while (acked < NB) {
        retire(NB);
    }
    experimental::update_remote_cb_config_in_l1(remote_cb);
    noc_async_atomic_barrier();
}
