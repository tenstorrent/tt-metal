// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The GDN out-projection + reduce-scatter as two P3 phases (kind 3), data movement (P3-PHASE-INTERFACE.md sections 4,
// 8, 11).  The math is gdn_out's (gated row x the BF8 out-projection, fp32 dest, HiFi2; the reduce-scatter as the sum
// of the four devices' partial rows in rank order); the compute side is phase_outrs_compute.h.
//
// Roles (Args.role): 1 out-projection worker (bank b, reader i: output tiles 10 b + 2 i + c, c < NC), 2 sum core s
// (this device's local output tiles s x SUM_TILES ..).
//   outproj (phase g, EXTERNAL + ROUND, posts WORKERS, round BYTES per device): NCRISC reads the worker's whole weight
//     slice for this layer (K x NC tiles, gated on release >= g - lookahead, so it lands during the units); BRISC reads
//     row 0 of the K `gated` tiles after release >= g, waits for the NC output tiles and writes their row 0 (64 B each)
//     into this device's place of round k's slot on the exchange core (slot + rank x stride + 64 t); one `ext` post.
//   sum (phase g, EXTERNAL, posts SUM_CORES): after release >= g (round k complete on this device), each sum core reads
//     the four devices' pieces of its output tiles from round k's slot, sums them on the FPU in rank order and writes
//     its tiles of `block_out` (this device's [32, 640] block, row 0 valid, rows 1-31 zero); one `ext` post each.
// Every CB has one producer RISC and one consumer RISC (phase_outrs_cbs.h; in P3 the in-projection's roles: NCRISC
// produces W_W, BRISC produces W_IN0 and consumes W_OUT).  Nothing is written to a peer's L1 before
// the phase's release (P3 section 4: release >= g means every core has started this token); the only peer writes are
// the exchange core's round slot (a persistent L1 buffer) and the `ext` posts.  Row count R = 1 (the slot holds one row
// per output tile; asserted on the host).

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/circular_buffer.h"
#include "phase_outrs_cbs.h"

namespace outrs_phase {

constexpr uint32_t ROLE_NONE = 0, ROLE_WORKER = 1, ROLE_SUM = 2;
constexpr uint32_t KB = 8, NC = 2, BANK_TILES = 10, OUT_TILES = 80, LOCAL_TILES = 20;
constexpr uint32_t SUM_TILES = 5, DEVICES = 4, PIECE = 64;
constexpr uint32_t T16 = 2048, TBF8 = 1088;

FORCE_INLINE volatile tt_l1_ptr uint32_t* w32(uint32_t addr) {
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr);
}

// Runtime words from `base` (the harness's layout; P3 builds the same struct from its own words 280-295).
struct Args {
    uint32_t role, index, rank, xx, xy, land, slot_bytes, stride;
    uint32_t bank, reader;        // worker: DRAM bank and reader index in the bank
    uint32_t gated_addr, w_addr;  // the units' gated buffer; this layer's bank-local out-projection weight address
    uint32_t block_out_addr;      // this device's block_out tensor (the harness's sum role)
    uint32_t k_tiles;             // K of this layer's out-projection in tiles (48 GDN; QSA's o-proj from its record)

    static FORCE_INLINE Args load(uint32_t base) {
        Args a;
        uint32_t i = base;
        a.role = get_arg_val<uint32_t>(i++);
        a.index = get_arg_val<uint32_t>(i++);
        a.rank = get_arg_val<uint32_t>(i++);
        a.xx = get_arg_val<uint32_t>(i++);
        a.xy = get_arg_val<uint32_t>(i++);
        a.land = get_arg_val<uint32_t>(i++);
        a.slot_bytes = get_arg_val<uint32_t>(i++);
        a.stride = get_arg_val<uint32_t>(i++);
        a.bank = get_arg_val<uint32_t>(i++);
        a.reader = get_arg_val<uint32_t>(i++);
        a.gated_addr = get_arg_val<uint32_t>(i++);
        a.w_addr = get_arg_val<uint32_t>(i++);
        a.block_out_addr = get_arg_val<uint32_t>(i++);
        a.k_tiles = get_arg_val<uint32_t>(i++);
        return a;
    }
};
constexpr uint32_t ARGS = 14;

// Per-core state across calls of one launch (the caller keeps it): stage marks of the last call.
struct State {
    uint32_t zeroed = 0;
    uint32_t mark[6] = {0, 0, 0, 0, 0, 0};
};

FORCE_INLINE void wait_release(volatile tt_l1_ptr uint32_t* release, uint32_t g) { noc_semaphore_wait_min(release, g); }

// `slot` = round k's slot on the exchange core, land + ((e0 + k) & 1) x slot_bytes (the caller knows e0 and k: P3's
// exchange-core instance word and round index); device d's place starts at d x stride.
FORCE_INLINE uint64_t slot_noc(const Args& a, uint32_t slot, uint32_t device, uint32_t offset) {
    return get_noc_addr(a.xx, a.xy, slot + device * a.stride + offset);
}

// ---- outproj, worker -------------------------------------------------------------------------------------------
// NCRISC: this layer's weight slice (K x NC tiles, contiguous in the bank: one read per KB block) into W_W after
// release >= g - lookahead, then padding up to the ring's page count.
FORCE_INLINE void worker_reader(
    const Args& a, State& s, volatile tt_l1_ptr uint32_t* release, uint32_t g, uint32_t lookahead) {
    wait_release(release, g > lookahead ? g - lookahead : 0);
    s.mark[0] = get_timestamp_32b();
    const uint32_t slice = a.reader * a.k_tiles * NC;  // tiles from the shard start
    for (uint32_t k = 0; k < a.k_tiles; k += KB) {
        const uint32_t n = (a.k_tiles - k < KB ? a.k_tiles - k : KB) * NC;
        cb_reserve_back(W_W, n);
        noc_async_read(
            get_noc_addr_from_bank_id<true>(a.bank, a.w_addr + (slice + k * NC) * TBF8), get_write_ptr(W_W), n * TBF8);
        noc_async_read_barrier();
        cb_push_back(W_W, n);
    }
    s.mark[1] = get_timestamp_32b();
    const uint32_t pad = W_PAGES - a.k_tiles * NC;
    if (pad) {
        cb_reserve_back(W_W, pad);
        cb_push_back(W_W, pad);
    }
}

// BRISC: row 0 of the K gated tiles into W_IN0 (KB per push, then padding to the ring), then row 0 of the NC output
// tiles into this device's place of round k's slot, then the completion post.
template <typename Gated>
FORCE_INLINE void worker_writer(
    const Args& a,
    State& s,
    volatile tt_l1_ptr uint32_t* release,
    uint32_t g,
    uint32_t slot,
    const Gated& gated,
    uint64_t ext) {
    wait_release(release, g);
    s.mark[2] = get_timestamp_32b();
    for (uint32_t k = 0; k < a.k_tiles; k += KB) {
        const uint32_t n = a.k_tiles - k < KB ? a.k_tiles - k : KB;
        cb_reserve_back(W_IN0, n);
        const uint32_t l1 = get_write_ptr(W_IN0);
        for (uint32_t kk = 0; kk < n; ++kk) {
            const uint64_t src = gated.get_noc_addr(k + kk, 0);
            noc_async_read(src, l1 + kk * T16, 32);              // face 0, row 0
            noc_async_read(src + 512, l1 + kk * T16 + 512, 32);  // face 1, row 0
        }
        noc_async_read_barrier();
        cb_push_back(W_IN0, n);
    }
    const uint32_t pad = IN0_PAGES - a.k_tiles;
    if (pad) {
        cb_reserve_back(W_IN0, pad);
        cb_push_back(W_IN0, pad);
    }
    cb_wait_front(W_OUT, OUT_PUSH);
    s.mark[3] = get_timestamp_32b();
    const uint32_t src = get_read_ptr(W_OUT);
    const uint32_t t0 = a.bank * BANK_TILES + a.reader * NC;
    for (uint32_t c = 0; c < NC; ++c) {
        const uint64_t dst = slot_noc(a, slot, a.rank, (t0 + c) * PIECE);
        noc_async_write(src + c * T16, dst, 32);
        noc_async_write(src + c * T16 + 512, dst + 32, 32);
    }
    noc_async_write_barrier();
    cb_pop_front(W_OUT, OUT_PUSH);
    noc_semaphore_inc(ext, 1);
    noc_async_atomic_barrier();
}

// ---- sum ----------------------------------------------------------------------------------------------------------
// NCRISC: per output tile j of this core, the four devices' pieces (rank order) into S_PIECES as zero-padded tiles.
FORCE_INLINE void sum_reader(const Args& a, State& s, volatile tt_l1_ptr uint32_t* release, uint32_t g, uint32_t slot) {
    if (!s.zeroed) {
        // the zero operand, and the piece tiles' rows 1-31 (the CB holds exactly one call's tiles, so its pages
        // repeat across calls and stay zero outside row 0)
        cb_reserve_back(S_ZERO, 1);
        volatile tt_l1_ptr uint32_t* z = w32(get_write_ptr(S_ZERO));
        for (uint32_t i = 0; i < T16 / 4; ++i) {
            z[i] = 0;
        }
        cb_push_back(S_ZERO, 1);
        volatile tt_l1_ptr uint32_t* p = w32(get_write_ptr(S_PIECES));
        for (uint32_t i = 0; i < SUM_TILES * DEVICES * T16 / 4; ++i) {
            p[i] = 0;
        }
        s.zeroed = 1;
    }
    wait_release(release, g);
    s.mark[4] = get_timestamp_32b();
    cb_reserve_back(S_PIECES, SUM_TILES * DEVICES);
    const uint32_t l1 = get_write_ptr(S_PIECES);
    for (uint32_t j = 0; j < SUM_TILES; ++j) {
        const uint32_t t = a.rank * LOCAL_TILES + a.index * SUM_TILES + j;  // global output tile of this device's block
        for (uint32_t d = 0; d < DEVICES; ++d) {
            const uint32_t dst = l1 + (j * DEVICES + d) * T16;
            const uint64_t src = slot_noc(a, slot, d, t * PIECE);
            noc_async_read(src, dst, 32);
            noc_async_read(src + 32, dst + 512, 32);
        }
    }
    noc_async_read_barrier();
    cb_push_back(S_PIECES, SUM_TILES * DEVICES);
}

// BRISC: the summed tiles into block_out (local tiles index x SUM_TILES ..), then the completion post.
template <typename Block>
FORCE_INLINE void sum_writer(
    const Args& a, State& s, volatile tt_l1_ptr uint32_t* release, uint32_t g, const Block& block_out, uint64_t ext) {
    wait_release(release, g);
    cb_wait_front(S_OUT, SUM_TILES);
    const uint32_t src = get_read_ptr(S_OUT);
    for (uint32_t j = 0; j < SUM_TILES; ++j) {
        noc_async_write(src + j * T16, block_out.get_noc_addr(a.index * SUM_TILES + j, 0), T16);
    }
    noc_async_write_barrier();
    cb_pop_front(S_OUT, SUM_TILES);
    noc_semaphore_inc(ext, 1);
    noc_async_atomic_barrier();
    s.mark[5] = get_timestamp_32b();
}

}  // namespace outrs_phase
