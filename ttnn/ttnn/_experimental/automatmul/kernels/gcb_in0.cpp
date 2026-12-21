// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul GCB (DESIGN.md 2.64): the activation gather of the global-circular-buffer (DRAM prefetcher) program.
// The activation is L1 width-sharded on the R ring cores (shard k = K block k, [MR][KB] tiles row-major); every ring core
// needs all of it. Each core reads the R shards straight out of the owners' L1 (no relay, no semaphore: the shards are
// this op's input, written before it starts and freed after every core of it has finished) into its resident in0 CB in
// K order (block k at k x shard bytes). Read order: ring core i reads shard (i + j) % R at step j, so at every step the
// R cores read R different owners (each owner serves one reader at a time); IN0_WIN blocks in flight, one transaction id
// each. A block is pushed to compute once it and every block before it in K order have landed (compute consumes K
// order, as the weight arrives from the prefetcher). L1 reads only: no DRAM traffic (the door / lock rules do not
// apply; DESIGN.md 2.41's audit lists this kernel as DRAM-free). RISCV_1 on NoC1, the GCB consumer RISCV_0 on NoC0 (K1).
// AMM_IN0_ROT (host define, GCB3 2026-12-18, DESIGN.md 2.74: tt-metal's stream_in1 ring order over a PrefetcherPipe):
// the CB holds the shards in this core's read order instead (slot j = shard (i + j) % R), each pushed as it lands, so
// compute walks K blocks i, i + 1, ... as the pipe delivers them. The same kernel serves the Metal 2.0 pipe programs
// (positional ct / rt varargs; cb_in0 = the in0 DFB's id).
// AMM_IN0_PACE=P (host define, GCB7, DESIGN.md 2.95; with AMM_IN0_ROT or with AMM_IN0_GMC's sender): the paced gather.
// One shard read at a time, in compute's order, and read j is issued only once this core's pipe has landed block j - P
// (pipe_in1.cpp sets semaphore "pace" to the landed count; reads 0 .. P go at once): the gather follows the weight
// stream through the layer instead of loading every ring core at the call's start, when the producer's writes into
// the same cores restart (§4 GCB7-1). Every shard before j is pushed before read j waits, so a landing that needs
// compute to drain an earlier block (a short ring) never waits on this kernel.
// AMM_IN0_NRING (host define, GCB8, DESIGN.md 2.95 round 3): the neighbour ring (tt-metal's ring all-gather,
// reader_bmm_tile_layout_in0_ring_all_gather). Ring core i holds shard i; at step s (0 .. R - 2) it forwards the shard
// it holds at that step, (i + s) % R, to ring core i - 1 (one hop for row neighbours, NoC coordinates from the common
// args) into the same CB slot address there (the in0 CB sits at one L1 address on every ring core), then counts it into
// that core's semaphore 0 (a program semaphore, 0 at every launch). Step s waits until this core holds s shards from
// core i + 1. Every core sends one shard at a time and receives one at a time, one hop, in place of R (R - 1) reads
// across the grid at the call's start. K order: slot k = shard k, the K-order prefix pushed as shards land (ring core
// i starts once shard 0 is in, R - i steps in); with AMM_IN0_ROT (ring order) slot s = shard (i + s) % R, pushed per
// step (compute's order). The data then its count on this kernel's NoC and VC (static), the data flushed first (same
// route and VC: in order); L1 only, nothing read but this core's own shard. AMM_IN0_RPLANT (race hook PIPE_RPLANT=1):
// forward before landing: no step waits for its count, so shards are forwarded and published before they land (the
// check must fail).
// AMM_IN0_AVO (host define, GCB10, DESIGN.md 2.95 round 5; K order, with the neighbour ring or the direct reads):
// availability order's activation (compute.cpp AMM_AVO): the shards sit in K order (slot k = shard k, as K order) and
// each is pushed as it lands, in this core's ring order (its own first, as AMM_IN0_ROT), so one gather serves a core
// that computes in ring order and one that computes in K order (compute waits for shard k's landing position). No
// AMM_IN0_ROT / GMC / PACE / KORD with it.
// AMM_IN0_OWN (host define, GCB10 PIPE_OWN; with AMM_IN0_AVO or AMM_IN0_ROT): this core's own shard is not copied into
// its slot:
// compute reads it in place from the activation tensor (the DFB ct arg 4, borrowed from the tensor's L1 on this core),
// which this kernel publishes at once (nothing moves); its slot's landing is still counted (first, as before), so the
// other shards' positions are unchanged. The neighbour ring forwards it from the tensor as before.
// Compile-time args: 0 cb_in0, 1 R, 2 shard bytes, 3 tiles per shard (MR x KB), 4 the own-shard DFB (AMM_IN0_OWN).
// Runtime args: 0 the activation's L1 address (the same on every shard core), 1 this core's ring index i,
//               2 .. 2 + 2R: NoC x, y of ring core k (k = 0 .. R - 1), the NoC coordinates of this kernel's NoC
//               (AMM_IN0_COMMON, GCB5: those x, y are common runtime varargs 0 .. 2R - 1 instead).
#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"
#if defined(AMM_IN0_GMC) || defined(AMM_IN0_PACE)
#include "api/semaphore.h"
#endif
#if defined(AMM_IN0_NRING) && (defined(AMM_IN0_GMC) || defined(AMM_IN0_PACE) || defined(AMM_IN0_KORD))
#error "gcb_in0: the neighbour ring is its own gather (no GMC, pace or K-order direct reads)"
#endif
#if defined(AMM_IN0_OWN) && !(defined(AMM_IN0_AVO) || defined(AMM_IN0_ROT)) || defined(AMM_IN0_OWN) && defined(AMM_IN0_GMC)
#error "gcb_in0: the own shard in place needs availability order or ring order (and no GMC)"
#endif
#if defined(AMM_IN0_AVO) && (defined(AMM_IN0_ROT) || defined(AMM_IN0_GMC) || defined(AMM_IN0_PACE) || defined(AMM_IN0_KORD))
#error "gcb_in0: availability order keeps K-order slots pushed in ring order (no ROT, GMC, pace or K-order reads)"
#endif
// AMM_IN0_AVO: K-order slots (as K order) pushed per landing (as ring order)
#if defined(AMM_IN0_ROT) || defined(AMM_IN0_AVO)
#define AMM_IN0_PUSH_EACH 1
#endif

#ifndef IN0_WIN
#define IN0_WIN 8  // blocks in flight (transaction ids 1 .. IN0_WIN)
#endif

void kernel_main() {
    constexpr uint32_t cb_in0 = get_compile_time_arg_val(0);
    constexpr uint32_t R = get_compile_time_arg_val(1);
    constexpr uint32_t shard_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t shard_tiles = get_compile_time_arg_val(3);
    static_assert(IN0_WIN >= 1 && IN0_WIN <= 15, "gcb_in0: IN0_WIN transaction ids 1..15");
    constexpr uint32_t WIN = IN0_WIN < R ? IN0_WIN : R;
    const uint32_t a_addr = get_arg_val<uint32_t>(0);
    const uint32_t ring = get_arg_val<uint32_t>(1);
    DeviceZoneScopedN("G_IN0");
#ifdef AMM_IN0_OWN
    {  // the own shard: already in place (the tensor), published at once
        constexpr uint32_t cb_own = get_compile_time_arg_val(4);
        cb_reserve_back(cb_own, shard_tiles);
        cb_push_back(cb_own, shard_tiles);
    }
#endif
#ifdef AMM_TTL
    // (GCB11 A/B hook PIPE_TTPROG=in0: tt-metal's buffers: in0 (= its in2) holds the R - 1 shards that move, in arrival
    // order; the own shard stays in the activation (AMM_IN0_OWN); the neighbour ring in ring order only)
#if !(defined(AMM_IN0_NRING) && defined(AMM_IN0_ROT) && defined(AMM_IN0_OWN))
#error "gcb_in0: AMM_TTL is the neighbour ring in ring order with the own shard in place"
#endif
    cb_reserve_back(cb_in0, (R - 1) * shard_tiles);
#else
    cb_reserve_back(cb_in0, R * shard_tiles);
#endif
    const uint32_t base = get_write_ptr(cb_in0);
    bool landed[R];
    for (uint32_t k = 0; k < R; ++k) {
        landed[k] = false;
    }
#ifdef AMM_IN0_NRING
    {
        static_assert(R >= 2, "gcb_in0: the neighbour ring needs two ring cores");
        const uint32_t cnt_addr = get_semaphore(0);
        volatile tt_l1_ptr uint32_t* cnt_p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cnt_addr);
        const uint32_t nb = ring == 0 ? R - 1 : ring - 1;  // the ring core this one forwards to
        const uint32_t nx = get_common_vararg(2 * nb), ny = get_common_vararg(2 * nb + 1);
        const uint64_t n_cnt = get_noc_addr(nx, ny, cnt_addr);
#if defined(AMM_TTL)
        auto slot = [](uint32_t s, uint32_t) { return s - 1; };  // (step s >= 1 only: the own shard has no slot)
#elif defined(AMM_IN0_ROT)
        auto slot = [](uint32_t s, uint32_t) { return s; };
#else
        auto slot = [](uint32_t, uint32_t k) { return k; };
#endif
        // this core's own shard into its slot (a read of its own L1); it is forwarded from the activation itself
#ifndef AMM_IN0_OWN
        noc_async_read(get_noc_addr(get_common_vararg(2 * ring), get_common_vararg(2 * ring + 1), a_addr),
                       base + slot(0, ring) * shard_bytes, shard_bytes);
#endif
        uint32_t prefix = 0;
        for (uint32_t s = 0; s < R; ++s) {
            const uint32_t k = (ring + s) % R;
#ifdef AMM_IN0_RPLANT
            (void)cnt_p;
#else
            if (s > 0) {
                while (true) {
                    invalidate_l1_cache();
                    if (*cnt_p >= s) {
                        break;
                    }
                }
            }
#endif
            if (s + 1 < R) {  // the next core holds shard k at its step s + 1
                const uint32_t src = s == 0 ? a_addr : base + slot(s, k) * shard_bytes;
                const uint64_t dst = get_noc_addr(nx, ny, base + slot(s + 1, k) * shard_bytes);
                noc_async_write(src, dst, shard_bytes);
                noc_async_writes_flushed();  // the shard leaves L1 ahead of its count (same NoC, route and VC)
                noc_semaphore_inc(n_cnt, 1);
            }
            if (s == 0) {
                noc_async_read_barrier();
            }
#ifdef AMM_IN0_PUSH_EACH
#ifdef AMM_TTL
            if (s > 0) {
                cb_push_back(cb_in0, shard_tiles);
            }
#else
            cb_push_back(cb_in0, shard_tiles);
#endif
#else
            landed[k] = true;
            uint32_t p = prefix;
            while (p < R && landed[p]) {
                ++p;
            }
            if (p > prefix) {
                cb_push_back(cb_in0, (p - prefix) * shard_tiles);
                prefix = p;
            }
#endif
        }
        (void)prefix;
        noc_async_write_barrier();
        noc_async_atomic_barrier();
        return;
    }
#endif
#ifdef AMM_IN0_PACE
    static_assert(AMM_IN0_PACE >= 1, "gcb_in0: the paced gather reads at least one shard ahead");
    Semaphore<> pace(sem::pace);
    auto pace_wait = [&](uint32_t j) {
        if (j > AMM_IN0_PACE) {
            pace.wait_min(j - AMM_IN0_PACE);
        }
    };
#endif
#ifdef AMM_IN0_GMC
    // GCB6 GMC (DESIGN.md 2.88; K order, the ring one rectangle, AMM_IN0_COMMON): one ring core (the sender, common arg
    // 2R + 4: the rectangle's corner this kernel's NoC leaves from) reads shard k from owner k in K order (WIN in
    // flight) and multicasts each landed shard to the ring's rectangle (common args 2R .. 2R + 3, the sender's corner
    // first; R - 1 destinations, itself excluded; non-linked, path-reserving), lets it leave L1, then multicasts the
    // landed count k + 1 into semaphore 0 of the others (a 4 B multicast write behind the data on the same NoC / VC /
    // tree). The others read nothing and push the K-order prefix as their count rises: every owner's L1 serves one copy
    // of its shard instead of R - 1, and shard 0 lands everywhere one read and one multicast after the start. The count
    // is a program semaphore (0 at every launch, before the go; the next go waits for every core of this one).
    static_assert(R >= 2, "gcb_in0: GMC needs a destination other than the sender (K7)");
    {
        const uint32_t snd = get_common_vararg(2 * R + 4);
        const uint32_t cnt_addr = get_semaphore(0);
        volatile tt_l1_ptr uint32_t* cnt_p = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(cnt_addr);
        if (ring != snd) {
            uint32_t pushed = 0;
            while (pushed < R) {
                invalidate_l1_cache();
                uint32_t v = *cnt_p;
                v = v > R ? R : v;
                if (v > pushed) {
                    cb_push_back(cb_in0, (v - pushed) * shard_tiles);
                    pushed = v;
                }
            }
            return;
        }
        const uint32_t mx0 = get_common_vararg(2 * R), my0 = get_common_vararg(2 * R + 1);
        const uint32_t mx1 = get_common_vararg(2 * R + 2), my1 = get_common_vararg(2 * R + 3);
        const uint64_t mc_cnt = get_noc_multicast_addr(mx0, my0, mx1, my1, cnt_addr);
        auto rd = [&](uint32_t k) {
            noc_async_read_set_trid((k % WIN) + 1);
            noc_async_read(get_noc_addr(get_common_vararg(2 * k), get_common_vararg(2 * k + 1), a_addr),
                           base + k * shard_bytes, shard_bytes);
        };
#ifdef AMM_IN0_MCPLANT  // race plant (PIPE_MCPLANT=1): every count up before any shard is read (the check must fail)
        *cnt_p = R;
        noc_semaphore_set_multicast(cnt_addr, mc_cnt, R - 1);
        noc_async_writes_flushed();
        riscv_wait(AMM_IN0_MCPLANT);
#endif
#ifdef AMM_IN0_PACE
        for (uint32_t k = 0; k < R; ++k) {  // GCB7: one shard at a time, behind this core's landed blocks
            pace_wait(k);
            rd(k);
            noc_async_read_barrier_with_trid((k % WIN) + 1);
            const uint32_t src = base + k * shard_bytes;
            noc_async_write_multicast(src, get_noc_multicast_addr(mx0, my0, mx1, my1, src), shard_bytes, R - 1, false);
            noc_async_writes_flushed();  // the shard (and the previous count) leave L1 before the count word changes
            *cnt_p = k + 1;
            noc_semaphore_set_multicast(cnt_addr, mc_cnt, R - 1);
            cb_push_back(cb_in0, shard_tiles);
        }
        noc_async_read_set_trid(0);
        noc_async_write_barrier();
        return;
#endif
        for (uint32_t k = 0; k < WIN; ++k) {
            rd(k);
        }
        for (uint32_t k = 0; k < R; ++k) {
            noc_async_read_barrier_with_trid((k % WIN) + 1);
            if (k + WIN < R) {
                rd(k + WIN);
            }
            const uint32_t src = base + k * shard_bytes;
            noc_async_write_multicast(src, get_noc_multicast_addr(mx0, my0, mx1, my1, src), shard_bytes, R - 1, false);
            noc_async_writes_flushed();  // the shard (and the previous count) leave L1 before the count word changes
            *cnt_p = k + 1;
            noc_semaphore_set_multicast(cnt_addr, mc_cnt, R - 1);
            cb_push_back(cb_in0, shard_tiles);
        }
        noc_async_read_set_trid(0);
        noc_async_write_barrier();
        return;
    }
#endif
    auto issue = [&](uint32_t j) {
#if defined(AMM_IN0_KORD) && !defined(AMM_IN0_ROT)
        const uint32_t k = j;  // (GCB6 A/B hook PIPE_GKORD: every core reads shard 0 first, K order)
#else
        const uint32_t k = (ring + j) % R;
#endif
#ifdef AMM_IN0_COMMON  // GCB5 (pipe programs, Metal 2.0): the ring's NoC x / y are common runtime args
        const uint32_t x = get_common_vararg(2 * k), y = get_common_vararg(2 * k + 1);
#else
        const uint32_t x = get_arg_val<uint32_t>(2 + 2 * k), y = get_arg_val<uint32_t>(3 + 2 * k);
#endif
#ifdef AMM_IN0_OWN
        if (k == ring) {
            return;  // in place (its transaction id has nothing outstanding: its barrier passes at once)
        }
#endif
        noc_async_read_set_trid((j % WIN) + 1);
#ifdef AMM_IN0_ROT
        noc_async_read(get_noc_addr(x, y, a_addr), base + j * shard_bytes, shard_bytes);
#else
        noc_async_read(get_noc_addr(x, y, a_addr), base + k * shard_bytes, shard_bytes);
#endif
    };
#if defined(AMM_IN0_PACE) && !defined(AMM_IN0_GMC)
    static_assert(
#ifdef AMM_IN0_ROT
        true,
#else
        false,
#endif
        "gcb_in0: the direct paced gather needs compute's order to be the read order (ring order)");
    for (uint32_t j = 0; j < R; ++j) {  // GCB7: one shard at a time, behind this core's landed blocks
        pace_wait(j);
        issue(j);
        noc_async_read_barrier_with_trid((j % WIN) + 1);
        cb_push_back(cb_in0, shard_tiles);
    }
    noc_async_read_set_trid(0);
    return;
#endif
    for (uint32_t j = 0; j < WIN; ++j) {
        issue(j);
    }
    uint32_t prefix = 0;  // blocks pushed (K order)
    for (uint32_t j = 0; j < R; ++j) {
        noc_async_read_barrier_with_trid((j % WIN) + 1);
#ifdef AMM_IN0_PUSH_EACH
        if (j + WIN < R) {
            issue(j + WIN);
        }
        cb_push_back(cb_in0, shard_tiles);
        continue;
#endif
#if defined(AMM_IN0_KORD)
        landed[j] = true;
#else
        landed[(ring + j) % R] = true;
#endif
        if (j + WIN < R) {
            issue(j + WIN);
        }
        uint32_t p = prefix;
        while (p < R && landed[p]) {
            ++p;
        }
        if (p > prefix) {
            cb_push_back(cb_in0, (p - prefix) * shard_tiles);
            prefix = p;
        }
    }
    noc_async_read_set_trid(0);
}
