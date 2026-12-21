// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — landing-core forwarder (RISCV_0, NoC1), one per incoming (direction, link) per chip.
//
// The upstream chip's port of this (direction, link) sends each piece (all its served cores' tiles, contiguous, in
// served order) in full packets into this core's landing buffer, with a fused increment of this core's counter on
// every inc_every-th packet and on the last (the same schedule, from the same compile-time args). The increment is
// issued by the receiving router after its own write to this core, and every earlier packet wrote this same core
// over the same path, so when the counter reaches e every byte up to the e-th incrementing packet is here. After each
// increment the forwarder WRITES each served core whose bytes are now complete into that core's landing slot (slot q
// of cb_arrival, backed by the scratch shard: same address on every core) and then increments the core's arrival
// global semaphore (one increment per piece): the core's bytes are in its own L1 when it sees the signal.
//
// NoC1 (north, then west): the 20 writes leave up this core's own column and run along each core's row. On NoC0 (east,
// then south) every landing core's traffic to its cores runs along the transport row, which then carries up to ~320 KB
// per piece: a core waited up to 2 us (4 us with a faster transport) for its bytes (perf_experiments/hop_chain_latency).
//
// Ordering: core j's signal follows core j's write from this core to the same core, on the same NoC and virtual channel
// (NOC_UNICAST_WRITE_VC for both), issued only once that write has left this core (noc_async_write_flushed_with_trid):
// the routes are deterministic, so the signal arrives behind the bytes. Pipelined by transaction id: core j's write is
// issued before core j-1's signal, which waits only for core j-1's write to have left.
//
// The landing buffer is written again only in the next call, after the downstream ready fence: the upstream port
// waits for this chip's opposite port, whose program starts only after this whole program has finished. At the end
// the counter is re-armed (decremented by the increments consumed).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "mrs_zones.hpp"

void kernel_main() {
    constexpr uint32_t n_pieces = get_compile_time_arg_val(0);
    constexpr uint32_t ncores = get_compile_time_arg_val(1);      // served matmul cores (same list as the port's)
    constexpr uint32_t core_bytes = get_compile_time_arg_val(2);  // one core's tiles of a piece
    constexpr uint32_t pkt_bytes = get_compile_time_arg_val(3);   // payload per full packet
    constexpr uint32_t inc_every = get_compile_time_arg_val(4);   // packets per counter increment (and the last)
    constexpr uint32_t piece_bytes = ncores * core_bytes;
    constexpr uint32_t n_pkt = (piece_bytes + pkt_bytes - 1) / pkt_bytes;
    static_assert(core_bytes <= NOC_MAX_BURST_SIZE, "one write packet per core and piece");

    const uint32_t lc_landing = get_arg_val<uint32_t>(0);    // this core's landing buffer
    const uint32_t lc_sem = get_arg_val<uint32_t>(1);        // this core's counter (global semaphore)
    const uint32_t arrival_addr = get_arg_val<uint32_t>(2);  // the served cores' arrival counter (global semaphore)
    const uint32_t slot_base = get_arg_val<uint32_t>(3);     // landing slot 0 (cb_arrival) on every matmul core
    constexpr uint32_t cores_idx = 4;                        // 2 ncores args: NoC (x, y) of each served core

    auto signal = [&](uint32_t j) {
        const uint32_t x = get_arg_val<uint32_t>(cores_idx + 2 * j);
        const uint32_t y = get_arg_val<uint32_t>(cores_idx + 2 * j + 1);
        noc_async_write_flushed_with_trid(j & 0xF);  // core j's bytes have left: the signal follows them
        noc_semaphore_inc(get_noc_addr(x, y, arrival_addr), 1);
    };

    volatile tt_l1_ptr uint32_t* cnt = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(lc_sem);
    uint32_t events = 0;
    for (uint32_t q = 0; q < n_pieces; ++q) {
        MaybeDeviceZoneScope("LC-FORWARD");  // one piece: its landing waits, the pushes and the signals
        uint32_t done = 0;
        for (uint32_t i = 0; i < n_pkt; ++i) {
            if ((i + 1) % inc_every != 0 && i + 1 != n_pkt) {
                continue;
            }
            noc_semaphore_wait_min(cnt, ++events);
            const uint32_t landed = (i + 1 == n_pkt) ? piece_bytes : (i + 1) * pkt_bytes;
            const uint32_t upto = landed / core_bytes;
            for (uint32_t j = done; j < upto; ++j) {
                const uint32_t x = get_arg_val<uint32_t>(cores_idx + 2 * j);
                const uint32_t y = get_arg_val<uint32_t>(cores_idx + 2 * j + 1);
                noc_async_write_one_packet_with_trid(
                    lc_landing + q * piece_bytes + j * core_bytes, get_noc_addr(x, y, slot_base + q * core_bytes),
                    core_bytes, j & 0xF);
                if (j > done) {
                    signal(j - 1);
                }
            }
            if (upto > done) {
                signal(upto - 1);
            }
            done = upto;
        }
    }
    if (events > 0) {
        noc_semaphore_inc(get_noc_addr(lc_sem), 0u - events);
    }
    noc_async_write_set_trid(0);
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
