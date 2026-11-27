// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Gate/up weights read by the gate/up core itself (on NOC0 from its NCRISC, gate_up_x_forwarder.cpp), through a grant /
// landing-slot protocol with the receiver. Chunk c of the call (load
// l = c / PER_E, chunk ce = c % PER_E) is read from this core's slot bank once the receiver has granted it (the
// receiver's grant counter >= c + 1) into landing slot (region of l) x PER_E + ce, DEPTH reads in flight (transaction
// ids TRID0 ..), and the receiver's DATA count is set as chunks land, in order: the receiver loop
// (gate_up_core_reader.cpp) and the compute publish blocks by that count.
//
// Runtime args (kGateUpReadArgs from the index init takes): 0 gate/up weights address (bank-local), 1 bank id, 2 this
// core's first block in the bank (slot region + block j), 3 chunk bytes (RG blocks), 4 landing ring address
#pragma once
#include <stdint.h>
#include "ttnn/cpp/ttnn/operations/experimental/moe_block/common/kernels/moe_block_args.hpp"
#include "api/dataflow/dataflow_api.h"
#include "flat_options.hpp"
#include "zz_probes.hpp"
#include "zz_hist.hpp"

constexpr uint32_t kGateUpReadArgs = 5;
constexpr uint32_t kGateUpReadFirstTrid = 8;  // (x forwarding writes use ids 1..; the h writes id 0)

// The loads list a BRISC hands its NCRISC: [loads, load l's expert | region << 8 ..] in the NCRISC's half of CB 7,
// then the local semaphore flat_options::gate_up_mailbox_sem set (zero at launch)
struct GateUpWeightReads {
    uint32_t base = 0, bank = 0, chunk = 0, blk = 0, per_e = 0, land = 0, depth = 1;
    // (MEASUREMENT zz::gu_rif0: reads in flight during the first load; the ids cycle over ring = max(depth, rif0))
    uint32_t ring = 1;
    uint32_t total = 0, iss = 0, done = 0, ri = 0, rd = 0, l = 0, ce = 0;
    // a block read as PIECES reads of blk / PIECES (DEPTH counts pieces in flight); iss / done count pieces, pc the
    // next piece of the block being issued
    static constexpr uint32_t pieces = flat_options::gate_up_read_pieces;
    uint32_t pbytes = 0, pc = 0;
    uint32_t skipped = 0;  // (MEASUREMENT: chunks marked landed without a read this step)
    // (MEASUREMENT zz::bank_pace: the bank's cores' landed pieces - word j core j's, at `pace_arr` on every core of the
    // bank - semaphore 11 the start barrier, semaphore 13 the token's arrivals)
    static constexpr uint32_t kPaceSem = 11, kTokenSem = 13, kPaceMax = 8;
    uint32_t pace_n = 0, pace_me = 0, pace_arr = 0, reported = 0, passes = 0, in_hold = 0, wait_t0 = 0;
    uint32_t bypass = 0, pace_wait = 0;
    uint64_t pace_peer[kPaceMax] = {};
    uint64_t token_next = 0;

    // args at a0: the pace words' L1 address, this core's index in its bank, the bank's cores, their xy (x << 16 | y)
    void pace_init(uint32_t a0) {
        if constexpr (zz::bank_pace != 0) {
            pace_arr = moe_block_args::arg(a0);
            pace_me = moe_block_args::arg(a0 + 1);
            pace_n = moe_block_args::arg(a0 + 2);
            for (uint32_t k = 0; k < pace_n; ++k) {
                const uint32_t xy = moe_block_args::arg(a0 + 3 + k);
                pace_peer[k] = get_noc_addr(xy >> 16, xy & 0xFFFF, 0);
            }
            token_next = pace_peer[(pace_me + 1) % pace_n] | get_semaphore(kTokenSem);
            volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pace_arr);
            for (uint32_t k = 0; k < kPaceMax; ++k) {
                w[k] = 0;
            }
            // (every core's words zeroed before any core reports into them)
            for (uint32_t k = 0; k < pace_n; ++k) {
                noc_semaphore_inc(pace_peer[k] | get_semaphore(kPaceSem), 1);
            }
            volatile tt_l1_ptr uint32_t* b = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(kPaceSem));
            while (*b < pace_n) {
                invalidate_l1_cache();
            }
        }
    }
    bool has_token() const {
        return (pace_me == 0 ? 1u : 0u) + *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(kTokenSem)) >
               passes;
    }
    void pass_token() {
        noc_semaphore_inc(token_next, 1);
        ++passes;
        in_hold = 0;
    }
    // may piece `iss` be issued now
    bool pace_ok() {
        if constexpr (zz::bank_pace == 0) {
            return true;
        } else {
            bool ok;
            if constexpr (zz::bank_pace == 1) {
                volatile tt_l1_ptr uint32_t* w = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(pace_arr);
                uint32_t m = 0xFFFFFFFF;
                for (uint32_t k = 0; k < pace_n; ++k) {
                    const uint32_t v = k == pace_me ? done : w[k];
                    m = v < m ? v : m;
                }
                ok = iss < m + zz::bank_lag;
            } else {
                ok = has_token() && in_hold < zz::bank_tok_t;
            }
            if (ok) {
                if (wait_t0 != 0) {
                    pace_wait += get_timestamp_32b() - wait_t0;
                }
                wait_t0 = 0;
            } else if (wait_t0 == 0) {
                wait_t0 = get_timestamp_32b() | 1;
            } else if (get_timestamp_32b() - wait_t0 > zz::bank_wd * 1350u) {
                ++bypass;
                pace_wait += get_timestamp_32b() - wait_t0;
                wait_t0 = 0;
                ok = true;
            }
            return ok;
        }
    }
    // after a step: report the landed pieces (progress counter), pass a held token (token)
    void pace_after() {
        if constexpr (zz::bank_pace == 1) {
            if (done - reported >= zz::bank_rep || (done == total && done != reported)) {
                for (uint32_t k = 0; k < pace_n; ++k) {
                    if (k != pace_me) {
                        noc_semaphore_inc(pace_peer[k] | (pace_arr + 4 * pace_me), done - reported);
                    }
                }
                reported = done;
            }
        } else if constexpr (zz::bank_pace == 2) {
            // (passed once the hold's pieces are issued, or at once when this core cannot issue now)
            if (has_token()) {
                pass_token();
            }
        }
    }
    volatile tt_l1_ptr uint32_t* grant = nullptr;
    volatile tt_l1_ptr uint32_t* data = nullptr;
    const volatile tt_l1_ptr uint32_t* loads = nullptr;  // expert | region << 8 a load

    void init(
        uint32_t a0,
        uint32_t blk_bytes,
        uint32_t per_e_,
        uint32_t depth_,
        uint32_t n_load,
        const volatile tt_l1_ptr uint32_t* loads_,
        volatile tt_l1_ptr uint32_t* grant_,
        volatile tt_l1_ptr uint32_t* data_) {
        init_from(
            moe_block_args::arg(a0),
            moe_block_args::arg(a0 + 1),
            moe_block_args::arg(a0 + 2),
            moe_block_args::arg(a0 + 3),
            moe_block_args::arg(a0 + 4),
            blk_bytes,
            per_e_,
            depth_,
            n_load,
            loads_,
            grant_,
            data_);
    }

    // (the same from the five args' values: MEASUREMENT FLAT_GU_W_NOC1, the receiver reads with its NCRISC's args)
    void init_from(
        uint32_t w_addr,
        uint32_t bank_,
        uint32_t first,
        uint32_t chunk_,
        uint32_t land_,
        uint32_t blk_bytes,
        uint32_t per_e_,
        uint32_t depth_,
        uint32_t n_load,
        const volatile tt_l1_ptr uint32_t* loads_,
        volatile tt_l1_ptr uint32_t* grant_,
        volatile tt_l1_ptr uint32_t* data_) {
        base = w_addr + first;
        bank = bank_;
        chunk = chunk_;
        land = land_;
        blk = blk_bytes;
        per_e = per_e_;
        depth = depth_;
        ring = zz::gu_rif0 > depth ? zz::gu_rif0 : depth;
        pbytes = blk / pieces;
        total = n_load * per_e * pieces;
        loads = loads_;
        grant = grant_;
        data = data_;
        // (preload emulation: the first pre_w loads are in the ring already - published by the receiver at its start)
        const uint32_t pre = (zz::pre_w < n_load ? zz::pre_w : n_load);
        iss = done = pre * per_e * pieces;
        l = pre;
    }

    // Issues the granted reads, publishes the landed ones; true once every chunk has landed (call with the L1 cache
    // invalidated: the grant counter is the receiver's)
    bool step() {
        while (iss < total && iss - done < (zz::gu_rif0 && l == 0 ? zz::gu_rif0 : depth) &&
               *grant >= iss / pieces + 1 && pace_ok()) {
            if constexpr (zz::bank_pace == 2) {
                ++in_hold;
            }
            const uint32_t v = loads[l];
            const uint32_t src = base + ((v & 0xFF) * per_e + ce) * chunk + pc * pbytes;
            const uint32_t dst = land + (((v >> 8) & 0xFF) * per_e + ce) * blk + pc * pbytes;
            if ((zz::iso & 1) == 0 && l >= zz::pre_w) {
                noc_async_read_set_trid(kGateUpReadFirstTrid + ri);
                noc_async_read(get_noc_addr_from_bank_id<true>(bank, src), dst, pbytes);
            } else {
                (void)src;
                (void)dst;
                ++done;  // (MEASUREMENT: landed at once)
                ++skipped;
            }
            ++iss;
            ri = ri + 1 == ring ? 0 : ri + 1;
            if (++pc == pieces) {
                pc = 0;
                if (++ce == per_e) {
                    ce = 0;
                    ++l;
                }
            }
        }
        // (the read command buffer drained first: an id's outstanding count covers only requests the NIU has taken)
        while (done < iss && !noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
        }
        bool moved = skipped > 0;
        skipped = 0;
        while (done < iss && ncrisc_noc_read_with_transaction_id_flushed(noc_index, kGateUpReadFirstTrid + rd)) {
            ++done;
            zz::hist.add(pbytes);
            rd = rd + 1 == ring ? 0 : rd + 1;
            moved = true;
        }
        if (moved) {
            *data = done / pieces;
        }
        if constexpr (zz::bank_pace != 0) {
            pace_after();
        }
        return done == total;
    }

    // the read command buffer's transaction id back to 0 and every read retired (the next program starts clean)
    void finish() {
        noc_async_read_set_trid(0);
        noc_async_read_barrier();
    }
};
