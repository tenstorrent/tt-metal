// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — port reader (NCRISC, NoC0) of port (direction d, link l).
//
// gather (send side): the port forwards, in entry order, every (entry, half) whose piece this chip sends in direction
//   d (chain start or relay), for the matmul cores of its link. Each core hands a finished slot off by incrementing
//   its own flag word on this core (flags: one word per (half, core of the link group), a persistent zeroed L1 array,
//   back to 0 at the end of every call); the reader gathers a core as soon as its flag counts the item, batching the
//   consecutive ready cores (so an item's first chunks leave while its later cores still finish), NoC-reads each
//   core's P-tile finished slot (slot = entry mod handoff depth; cb_finished sits at the same L1 address on every
//   core) into cb_port_chunks and, once the read barrier returned, increments that core's consumed counter of d.
// rx fan-out (receive side): this core also hosts the receive ring (cb_rx) of the items travelling back(d) that the
//   neighbour in direction d sends into this chip over this link. The neighbour's sender packs them into full packets
//   that land in the ring with a non-flushed fused increment, by the packet's tiles, of this core's arrival counter of
//   back(d) (data and counter on one core: ordered). In every wait this kernel tells each consumer whose chunk has
//   fully landed (increment of the consumer's arrival counter of back(d)); the consumer reads its chunk from the ring
//   and acks on its slot's word; slots are freed in order once every chunk of their group was read, and the freed
//   count is published to this core's sender, which returns one credit per slot beyond the ring's first R.
//   The ring's address is published once to the consumers (program semaphore sem_rxbase) before any notification.
//
// Sliding-window pull (MRS_PULL_WIN, Perf 1 latency bucket, push_handoff experiment): on the row strip each ready
//   core's slot is read on its own transaction id (1..W), up to W reads in flight, and pushed and acked as soon as it
//   and every earlier read landed, instead of a barrier per batch of reads: the link sees a steady chunk stream.
//   Measured (fastest / slowest chip): glm53_q_a_proj_rows -3.5 / -2.3%, kimi_k31_q_a_proj_rows -2.3 / -0.3%,
//   glm53_qkv_a_rows -1.7 / -2.2%, kimi_k31_qkv_a_rows -0.6 / -3.1%. Carve-out, measured: the column strip keeps the
//   batch (deepseek_v3_q_a_proj slowest chip +0.7..+0.85 us at windows 2 / 4 / 8; its sender, not the gather, bounds
//   item 0 there).
//
// Raw-API note: a pull with per-producer acks and a counter-gated fan-out with in-order slot frees (Perf 1,
// port_chunk_cost experiment); no helper expresses them.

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

void kernel_main() {
    constexpr uint32_t cb_port_chunks = get_compile_time_arg_val(0);
    constexpr uint32_t cb_finished = get_compile_time_arg_val(1);
    constexpr uint32_t P = get_compile_time_arg_val(2);
    constexpr uint32_t handoff_depth = get_compile_time_arg_val(3);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(6);
    constexpr uint32_t slot_bytes = P * tile_bytes;
    constexpr uint32_t port_depth = get_compile_time_arg_val(7);  // core chunks in cb_port_chunks
    constexpr uint32_t batch = port_depth / 2 > 0 ? port_depth / 2 : 1;
    constexpr uint32_t cb_rx = get_compile_time_arg_val(8);
    constexpr uint32_t RX_K = get_compile_time_arg_val(9);    // core chunks per ring slot
    constexpr uint32_t RX_R = get_compile_time_arg_val(10);   // ring slots
    constexpr uint32_t NMAXL = get_compile_time_arg_val(12);  // flag words per half
    constexpr uint32_t sem_rxbase = get_compile_time_arg_val(13);
    constexpr uint32_t sem_freed = get_compile_time_arg_val(15);

    const uint32_t arrival_sem_addr[2] = {get_common_arg_val<uint32_t>(0), get_common_arg_val<uint32_t>(1)};
    const uint32_t flags_addr = get_common_arg_val<uint32_t>(3);

    // runtime: dir, num_items, n_cores half 0, n_cores half 1, rx items, items..., cores half 0..., cores half 1...,
    // the half of each received item...
    const uint32_t dir = get_arg_val<uint32_t>(0);
    const uint32_t num_items = get_arg_val<uint32_t>(1);
    const uint32_t ncores[2] = {get_arg_val<uint32_t>(2), get_arg_val<uint32_t>(3)};
    const uint32_t rx_items = get_arg_val<uint32_t>(4);
    const uint32_t items_idx = 5;
    const uint32_t cores_idx[2] = {items_idx + num_items, items_idx + num_items + ncores[0]};
    const uint32_t rx_idx = cores_idx[1] + ncores[1];
    if (num_items == 0 && rx_items == 0) {
        return;
    }

    const uint32_t finished_base = get_write_ptr(cb_finished);
    const uint32_t consumed_sem = get_semaphore(dir);  // matmul cores: consumed ack of direction dir
    volatile tt_l1_ptr uint32_t* flags = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flags_addr);

    // ---- rx fan-out ----
    const uint32_t rx_dir = 1 - dir;  // the received items travel back(dir)
    const uint32_t rx_base = get_write_ptr(cb_rx);
    volatile tt_l1_ptr uint32_t* rx_counter = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrival_sem_addr[rx_dir]);
    volatile tt_l1_ptr uint32_t* rx_acks = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(rx_base);
    volatile tt_l1_ptr uint32_t* freed_pub = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_freed));
    uint32_t rx_groups = 0, rx_tiles = 0, rx_halves = 0;
    for (uint32_t j = 0; j < rx_items; ++j) {
        const uint32_t h = get_arg_val<uint32_t>(rx_idx + j);
        rx_groups += (ncores[h] + RX_K - 1) / RX_K;
        rx_tiles += ncores[h] * P;
        rx_halves |= 1u << h;
    }
    if (rx_items) {
        for (uint32_t i = 0; i < RX_R; ++i) {
            rx_acks[i] = 0;  // no consumer of this call acks before it is notified (below)
        }
        // the ring's address to every consumer (the same on every port core of every chip)
        const uint32_t rxbase_sem = get_semaphore(sem_rxbase);
        for (uint32_t h = 0; h < 2; ++h) {
            if (!((rx_halves >> h) & 1)) {
                continue;
            }
            for (uint32_t c = 0; c < ncores[h]; ++c) {
                const uint32_t cw = get_arg_val<uint32_t>(cores_idx[h] + c);
                noc_inline_dw_write(get_noc_addr(cw & 0xFF, (cw >> 8) & 0xFF, rxbase_sem), rx_base);
            }
        }
        noc_async_write_barrier();
    }
    // notification cursor: item fj, its core fc (of fn), complete once the counter holds f_need tiles
    uint32_t fj = 0, fc = 0, f_need = P;
    uint32_t fh = rx_items ? get_arg_val<uint32_t>(rx_idx) : 0;
    uint32_t fn = ncores[fh];
    // free cursor: group gf (group gi of item gj)
    uint32_t gf = 0, gj = 0, gi = 0;
    auto service = [&]() {
        if (gf >= rx_groups) {
            return;
        }
        invalidate_l1_cache();
        const uint32_t landed = *rx_counter;
        while (fj < rx_items && landed >= f_need) {
            const uint32_t cw = get_arg_val<uint32_t>(cores_idx[fh] + fc);
            noc_semaphore_inc(get_noc_addr(cw & 0xFF, (cw >> 8) & 0xFF, arrival_sem_addr[rx_dir]), 1);
            f_need += P;
            if (++fc == fn) {
                fc = 0;
                if (++fj < rx_items) {
                    fh = get_arg_val<uint32_t>(rx_idx + fj);
                    fn = ncores[fh];
                }
            }
        }
        bool any = false;
        while (gf < rx_groups) {
            const uint32_t n = ncores[get_arg_val<uint32_t>(rx_idx + gj)];
            const uint32_t gpi = (n + RX_K - 1) / RX_K;
            const uint32_t size = (gi + 1 == gpi) ? n - gi * RX_K : RX_K;
            const uint32_t slot = gf % RX_R;
            if (rx_acks[slot] < size) {
                break;
            }
            rx_acks[slot] = 0;  // its next use is acked only after the credit below has let new data in
            ++gf;
            if (++gi == gpi) {
                gi = 0;
                ++gj;
            }
            any = true;
        }
        if (any) {
            *freed_pub = gf;
        }
    };

    // ---- gather ----
    uint32_t seen[2] = {0, 0};
#if defined(MRS_PULL_WIN)
    {
        constexpr uint32_t WIN = MRS_PULL_WIN;
        static_assert(WIN >= 1 && WIN <= 8);  // transaction ids 1..WIN: no other read of this kernel uses an id
        const uint32_t cb_base = get_write_ptr(cb_port_chunks);
        uint32_t q_core[WIN];
        uint32_t issued = 0, landed = 0;  // chunks of the call: read issued / pushed (chunk k at CB slot k mod depth)
        auto retire = [&]() {
            if (landed < issued) {
                while (!noc_cmd_buf_ready(noc_index, read_cmd_buf));
                while (landed < issued && ncrisc_noc_read_with_transaction_id_flushed(noc_index, 1 + landed % WIN)) {
                    invalidate_l1_cache();
                    cb_reserve_back(cb_port_chunks, P);  // reserved at issue (below): never waits
                    cb_push_back(cb_port_chunks, P);
                    const uint32_t cw = q_core[landed % WIN];
                    noc_semaphore_inc(get_noc_addr(cw & 0xFF, (cw >> 8) & 0xFF, consumed_sem), 1);
                    ++landed;
                }
            }
        };
        for (uint32_t it = 0; it < num_items; ++it) {
            const uint32_t item = get_arg_val<uint32_t>(items_idx + it);
            const uint32_t h = item & 0x1;
            const uint32_t e = (item >> 1) & 0x7FF;
            const uint32_t slot_off = (e % handoff_depth) * slot_bytes;
            volatile tt_l1_ptr uint32_t* hflags = flags + h * NMAXL;
            seen[h] += 1;
            MaybeDeviceZoneScope("PR-GATHER");
            for (uint32_t c = 0; c < ncores[h]; ++c) {
                // core c handed this item off, a window slot is free and the CB has room for every chunk in flight
                while (true) {
                    retire();
                    invalidate_l1_cache();
                    if (hflags[c] >= seen[h] && issued - landed < WIN &&
                        cb_pages_reservable_at_back(cb_port_chunks, (issued - landed + 1) * P)) {
                        break;
                    }
                    service();
                }
                const uint32_t cw = get_arg_val<uint32_t>(cores_idx[h] + c);
                q_core[issued % WIN] = cw;
                noc_async_read_set_trid(1 + issued % WIN);
                noc_async_read(
                    get_noc_addr(cw & 0xFF, (cw >> 8) & 0xFF, finished_base + slot_off),
                    cb_base + (issued % port_depth) * slot_bytes,
                    slot_bytes);
                ++issued;
                retire();
            }
        }
        while (landed < issued) {
            retire();
            service();
        }
        noc_async_read_set_trid(0);
    }
#else
    uint32_t pos = 0;  // chunks pushed so far (a reservation ends at the next multiple of `batch`: never wraps)
    uint32_t acks[batch];
    for (uint32_t it = 0; it < num_items; ++it) {
        const uint32_t item = get_arg_val<uint32_t>(items_idx + it);
        const uint32_t h = item & 0x1;
        const uint32_t e = (item >> 1) & 0x7FF;
        const uint32_t slot_off = (e % handoff_depth) * slot_bytes;
        volatile tt_l1_ptr uint32_t* hflags = flags + h * NMAXL;
        seen[h] += 1;
        MaybeDeviceZoneScope("PR-GATHER");
        uint32_t c = 0;
        while (c < ncores[h]) {
            const uint32_t need = batch - pos % batch;
            uint32_t n = (ncores[h] - c) < need ? (ncores[h] - c) : need;
            // core c must have handed this item off; take the consecutive ready cores after it
            while (true) {
                invalidate_l1_cache();
                if (hflags[c] >= seen[h]) {
                    break;
                }
                service();
            }
            uint32_t ready = 1;
            while (ready < n && hflags[c + ready] >= seen[h]) {
                ++ready;
            }
            n = ready;
            while (!cb_pages_reservable_at_back(cb_port_chunks, n * P)) {
                service();
            }
            cb_reserve_back(cb_port_chunks, n * P);
            const uint32_t wptr = get_write_ptr(cb_port_chunks);
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t cw = get_arg_val<uint32_t>(cores_idx[h] + c + i);
                acks[i] = cw;
                noc_async_read(
                    get_noc_addr(cw & 0xFF, (cw >> 8) & 0xFF, finished_base + slot_off),
                    wptr + i * slot_bytes,
                    slot_bytes);
            }
            noc_async_read_barrier();
            cb_push_back(cb_port_chunks, n * P);
            for (uint32_t i = 0; i < n; ++i) {
                noc_semaphore_inc(get_noc_addr(acks[i] & 0xFF, (acks[i] >> 8) & 0xFF, consumed_sem), 1);
            }
            pos += n;
            c += n;
            service();
        }
    }

#endif
    {
        MaybeDeviceZoneScope("PR-RX-DRAIN");
        while (gf < rx_groups) {
            service();
        }
    }
    if (rx_tiles) {
        noc_semaphore_inc(get_noc_addr(arrival_sem_addr[rx_dir]), 0u - rx_tiles);  // re-arm the rx counter
    }
    // every hand-off of this call has been seen: the flags back to 0 for the next call
    for (uint32_t h = 0; h < 2; ++h) {
        if (seen[h]) {
            for (uint32_t c = 0; c < ncores[h]; ++c) {
                flags[h * NMAXL + c] = 0;
            }
        }
    }
    noc_async_atomic_barrier();
}
