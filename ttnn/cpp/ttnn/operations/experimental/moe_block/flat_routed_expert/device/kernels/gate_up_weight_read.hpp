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
#include "flat_preload_here.hpp"

constexpr uint32_t kGateUpReadArgs = 5;
constexpr uint32_t kGateUpReadFirstTrid = 8;  // (x forwarding writes use ids 1..; the h writes id 0)

// The loads list a BRISC hands its NCRISC: [loads, load l's expert | region << 8 ..] in the NCRISC's half of CB 7,
// then the local semaphore flat_options::gate_up_mailbox_sem set (zero at launch)
struct GateUpWeightReads {
    uint32_t base = 0, bank = 0, chunk = 0, blk = 0, per_e = 0, land = 0, depth = 1;
    // pieces in flight at most: `boost` until piece boost_until is issued, then `cap` (the reads' transaction ids
    // cycle over `depth`: a core a preload left out reads its first preload loads alone - the others' are in their
    // rings - so it reads them flat_preload::skip_depth deep)
    uint32_t cap = 1, boost = 1, boost_until = 0;
    uint32_t total = 0, iss = 0, done = 0, ri = 0, rd = 0, l = 0, ce = 0;
    // a block read as PIECES reads of blk / PIECES (DEPTH counts pieces in flight); iss / done count pieces, pc the
    // next piece of the block being issued
    static constexpr uint32_t pieces = flat_options::gate_up_read_pieces;
    uint32_t pbytes = 0, pc = 0;
    volatile tt_l1_ptr uint32_t* grant = nullptr;
    volatile tt_l1_ptr uint32_t* data = nullptr;
    const volatile tt_l1_ptr uint32_t* loads = nullptr;  // expert | region << 8 a load

    void init(
        uint32_t a0,
        uint32_t blk_bytes,
        uint32_t per_e_,
        uint32_t depth_,
        uint32_t n_load_,
        const volatile tt_l1_ptr uint32_t* loads_,
        volatile tt_l1_ptr uint32_t* grant_,
        volatile tt_l1_ptr uint32_t* data_) {
        base = moe_block_args::arg(a0) + moe_block_args::arg(a0 + 2);
        bank = moe_block_args::arg(a0 + 1);
        chunk = moe_block_args::arg(a0 + 3);
        land = moe_block_args::arg(a0 + 4);
        blk = blk_bytes;
        per_e = per_e_;
        depth = depth_;
        pbytes = blk / pieces;
        // preload_only: only the first preload_gate_up_loads loads are read; else those loads are already in the ring
        // (the receiver published them) and the reads start at the next one
        uint32_t n_load = n_load_;
        if constexpr (flat_options::preload_only) {
            n_load = n_load_ < flat_options::preload_gate_up_loads ? n_load_ : flat_options::preload_gate_up_loads;
        } else {
            const uint32_t pre_gu = flat_preload::gate_up_loads();  // (0 on a skipped core)
            const uint32_t pre = pre_gu < n_load_ ? pre_gu : n_load_;
            iss = done = pre * per_e * pieces;
            l = pre;
            if (flat_options::preload_gate_up_loads && !flat_preload::here()) {
                const uint32_t miss =
                    flat_options::preload_gate_up_loads < n_load_ ? flat_options::preload_gate_up_loads : n_load_;
                depth = flat_preload::skip_depth > depth_ ? flat_preload::skip_depth : depth_;
                boost = depth;
                boost_until = miss * per_e * pieces;
            }
        }
        cap = depth_;
        total = n_load * per_e * pieces;
        loads = loads_;
        grant = grant_;
        data = data_;
    }

    // Issues the granted reads, publishes the landed ones; true once every chunk has landed (call with the L1 cache
    // invalidated: the grant counter is the receiver's)
    bool step() {
        while (iss < total && iss - done < (iss < boost_until ? boost : cap) && *grant >= iss / pieces + 1) {
            const uint32_t v = loads[l];
            const uint32_t src = base + ((v & 0xFF) * per_e + ce) * chunk + pc * pbytes;
            const uint32_t dst = land + (((v >> 8) & 0xFF) * per_e + ce) * blk + pc * pbytes;
            noc_async_read_set_trid(kGateUpReadFirstTrid + ri);
            noc_async_read(get_noc_addr_from_bank_id<true>(bank, src), dst, pbytes);
            ++iss;
            ri = ri + 1 == depth ? 0 : ri + 1;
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
        bool moved = false;
        while (done < iss && ncrisc_noc_read_with_transaction_id_flushed(noc_index, kGateUpReadFirstTrid + rd)) {
            ++done;
            rd = rd + 1 == depth ? 0 : rd + 1;
            moved = true;
        }
        if (moved) {
            *data = done / pieces;
        }
        return done == total;
    }

    // the read command buffer's transaction id back to 0 and every read retired (the next program starts clean)
    void finish() {
        noc_async_read_set_trid(0);
        noc_async_read_barrier();
    }
};
