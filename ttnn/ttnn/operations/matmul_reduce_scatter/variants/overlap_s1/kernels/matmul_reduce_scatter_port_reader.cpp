// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — port reader of port (direction d, link l), transport_pack7 candidate. Runs on NCRISC / NoC0
// (NoC1 sender) or BRISC / NoC1 (NoC0 sender); every NoC call uses the kernel's own NoC.
//
// gather: the port forwards, in entry order, every (entry, half) whose piece this chip sends in direction d, for the
//   matmul cores of its link. Per item: wait the half's handoff counter (one increment per core and item), then per
//   core NoC-read only the VALID tiles of its finished slot (rows x cols of the piece inside the core's bm x bn band:
//   the garbage tiles past the piece edge are dropped; one read when every column is valid, else one per row) into the
//   port's tile ring (cb_port_chunks, cbt tiles), back to back: the item is one tile stream. Batches of port_depth / 2
//   cores (one read barrier, one push, then one consumed ack per core); a read or push that crosses the ring end is
//   split there. After the item's last core the stream is padded to a multiple of pkt tiles, so every item starts
//   packet-aligned in the ring (cbt is a multiple of pkt: no packet straddles the ring end).
// host duty (pack7 arrival protocol): this core hosts the landed-tile counters (one per half, the arrival semaphore
//   words of this core) of the flow that arrives on this chip over link l from the neighbour this port faces; the
//   neighbour's port adds the tiles sent since its last increment, fused and flushed on every inc_pkts-th packet of an
//   item and on its last; the consumers poll it by NoC reads. At the end, once every tile arrived and every consumer
//   said it stopped polling (done), re-arm (back to 0) for the next call (the ready fence keeps the neighbour from
//   sending before this chip's next call started).
//
// Raw-API note: a pull with per-producer acks (as the ttnn op's port reader); no helper expresses it.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
// Per-stage device zones (permanent). Compiled in only with MRS_PERF_ZONES (host: MRS_ZONES=1): the ccl_perf protocol
// holds 600 programs per profiler read, which per-entry zones would overflow, so headline numbers run without them.
#ifndef MaybeDeviceZoneScope
#if defined(MRS_PERF_ZONES)
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
#endif

FORCE_INLINE uint32_t band_valid(uint32_t n, uint32_t b, uint32_t w) {
    const uint32_t lo = b * w;
    return n > lo ? ((n - lo) < w ? (n - lo) : w) : 0;
}

void kernel_main() {
    constexpr uint32_t cb_port_chunks = get_compile_time_arg_val(0);
    constexpr uint32_t cb_finished = get_compile_time_arg_val(1);
    constexpr uint32_t P = get_compile_time_arg_val(2);
    constexpr uint32_t handoff_depth = get_compile_time_arg_val(3);
    constexpr uint32_t pkt = get_compile_time_arg_val(4);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(6);
    constexpr uint32_t port_depth = get_compile_time_arg_val(7);
    constexpr uint32_t gn = get_compile_time_arg_val(8);
    constexpr uint32_t bm = get_compile_time_arg_val(9);
    constexpr uint32_t bn = get_compile_time_arg_val(10);
    constexpr uint32_t cbt = get_compile_time_arg_val(11);  // ring tiles, a multiple of pkt
    constexpr uint32_t slot_bytes = P * tile_bytes;
    constexpr uint32_t batch = port_depth / 2 > 0 ? port_depth / 2 : 1;
    static_assert(cbt % pkt == 0, "ring must hold whole packets");

    // runtime: dir, link, num_items, n_cores half 0, n_cores half 1, items..., rcs..., cores half 0..., cores
    // half 1...,
    //          host: tiles arriving per half (2), consumers (1)
    const uint32_t dir = get_arg_val<uint32_t>(0);
    const uint32_t num_items = get_arg_val<uint32_t>(2);
    const uint32_t ncores[2] = {get_arg_val<uint32_t>(3), get_arg_val<uint32_t>(4)};
    const uint32_t items_idx = 5;
    const uint32_t rcs_idx = items_idx + num_items;
    const uint32_t cores_idx[2] = {rcs_idx + num_items, rcs_idx + num_items + ncores[0]};
    const uint32_t host_idx = cores_idx[1] + ncores[1];
    const uint32_t host_arr[2] = {get_arg_val<uint32_t>(host_idx), get_arg_val<uint32_t>(host_idx + 1)};
    const uint32_t host_done = get_arg_val<uint32_t>(host_idx + 2);

    const uint32_t finished_base = get_write_ptr(cb_finished);
    const uint32_t ring_base = get_write_ptr(cb_port_chunks);  // nothing pushed yet
    const uint32_t consumed_sem = get_semaphore(dir);          // matmul cores: consumed ack of direction dir
    volatile tt_l1_ptr uint32_t* handoff[2] = {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0)),
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1))};
    uint32_t seen[2] = {0, 0};

    uint32_t wpos = 0;  // ring write position (tiles)
    // n tiles from src into the ring at position `at`, split at the ring end
    auto read_ring = [&](uint64_t src, uint32_t at, uint32_t n) {
        const uint32_t first = (cbt - at) < n ? (cbt - at) : n;
        noc_async_read(src, ring_base + at * tile_bytes, first * tile_bytes);
        if (n > first) {
            noc_async_read(src + first * tile_bytes, ring_base, (n - first) * tile_bytes);
        }
    };
    // push n tiles at wpos (a push never crosses the ring end: split there)
    auto push_ring = [&](uint32_t n) {
        const uint32_t first = (cbt - wpos) < n ? (cbt - wpos) : n;
        cb_push_back(cb_port_chunks, first);
        if (n > first) {
            cb_push_back(cb_port_chunks, n - first);
        }
        wpos += n;
        wpos = wpos >= cbt ? wpos - cbt : wpos;
    };

    uint32_t acks[batch];
    for (uint32_t it = 0; it < num_items; ++it) {
        const uint32_t item = get_arg_val<uint32_t>(items_idx + it);
        const uint32_t rc = get_arg_val<uint32_t>(rcs_idx + it);
        const uint32_t rows = rc & 0xFFFF, cols = rc >> 16;
        const uint32_t h = item & 0x1;
        const uint32_t e = (item >> 1) & 0x7FF;
        const uint32_t slot_off = (e % handoff_depth) * slot_bytes;
        seen[h] += ncores[h];
        {
            MaybeDeviceZoneScope("PR-WAIT");
            noc_semaphore_wait_min(handoff[h], seen[h]);
        }
        MaybeDeviceZoneScope("PR-GATHER");
        uint32_t item_tiles = 0;
        uint32_t c = 0;
        while (c < ncores[h]) {
            const uint32_t n = (ncores[h] - c) < batch ? (ncores[h] - c) : batch;
            uint32_t ntiles = 0;
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t ci = get_arg_val<uint32_t>(cores_idx[h] + c + i) >> 16;
                ntiles += band_valid(rows, ci / gn, bm) * band_valid(cols, ci % gn, bn);
            }
            cb_reserve_back(cb_port_chunks, ntiles);
            uint32_t spos = wpos;
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t cw = get_arg_val<uint32_t>(cores_idx[h] + c + i);
                const uint32_t ci = cw >> 16;
                const uint32_t vr = band_valid(rows, ci / gn, bm), vc = band_valid(cols, ci % gn, bn);
                acks[i] = cw;
                const uint64_t src = get_noc_addr(cw & 0xFF, (cw >> 8) & 0xFF, finished_base + slot_off);
                if (vc == bn) {  // rows 0..vr-1 are contiguous in the slot
                    read_ring(src, spos, vr * bn);
                    spos += vr * bn;
                    spos = spos >= cbt ? spos - cbt : spos;
                } else {
                    for (uint32_t r = 0; r < vr; ++r) {
                        read_ring(src + r * bn * tile_bytes, spos, vc);
                        spos += vc;
                        spos = spos >= cbt ? spos - cbt : spos;
                    }
                }
            }
            noc_async_read_barrier();
            push_ring(ntiles);
            for (uint32_t i = 0; i < n; ++i) {
                noc_semaphore_inc(get_noc_addr(acks[i] & 0xFF, (acks[i] >> 8) & 0xFF, consumed_sem), 1);
            }
            item_tiles += ntiles;
            c += n;
        }
        const uint32_t pad = (pkt - item_tiles % pkt) % pkt;  // the next item starts packet-aligned
        if (pad) {
            cb_reserve_back(cb_port_chunks, pad);
            push_ring(pad);
        }
    }

    // host duty: re-arm this core's tile counters once every tile arrived and every consumer stopped polling
    if (host_done) {
        const uint32_t cnt_addr[2] = {get_common_arg_val<uint32_t>(1), get_common_arg_val<uint32_t>(2)};
        const uint32_t done_addr = get_common_arg_val<uint32_t>(4);
        for (uint32_t h = 0; h < 2; ++h) {
            if (host_arr[h]) {
                noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cnt_addr[h]), host_arr[h]);
            }
        }
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(done_addr), host_done);
        for (uint32_t h = 0; h < 2; ++h) {
            if (host_arr[h]) {
                noc_semaphore_inc(get_noc_addr(cnt_addr[h]), 0u - host_arr[h]);
            }
        }
        noc_semaphore_inc(get_noc_addr(done_addr), 0u - host_done);
    }
    noc_async_atomic_barrier();
}
