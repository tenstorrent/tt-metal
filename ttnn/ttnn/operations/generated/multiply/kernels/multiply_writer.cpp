// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// multiply writer.
//
// flat_stream (regime 0): explicit sync (the host lists the out ring in disable_dfb_implicit_sync_for). Hart w
//   serves NEOs w, w+W, ... (its ring counters, in pop order); per tile: wait for it, write it on user trid
//   WRITE_TRID, wait until the write has left L1 (async_writes_flushed: the condition the implicit-sync ISR
//   acks on), pop it. One write barrier at the end: the firmware waits only for implicit-sync writes. Why not
//   the implicit-sync overload: its acks come from DM0's ISR in batches spanning both writer harts, and DM0
//   then flushes the rings at kernel exit, a tail that shows on a short call. WRITE_TRID is no trid the reader
//   uses: a trid's ack counter counts reads and non-posted writes alike, and a read barrier on a trid the
//   writes share waits for writes to land in DRAM, which slows a DRAM-bound call.
// row_bcast_strips (regime 1): explicit sync (the host lists the out ring in disable_dfb_implicit_sync_for). Hart w
//   serves NEOs w, w+W, ... (its ring counters, which every pop rotates through): one chunk of up to W_CHUNK tiles
//   of each NEO a round, each NEO's tiles in the order it packs them (multiply::TileCursor over its sub-run); per
//   chunk: wait, write each tile on this hart's trid (15 - w: trid counters are per cluster, so the two writer
//   harts and the readers' 1..12 never share one), wait until the writes have left L1, pop. A chunk never runs past
//   the end of its counter's ring (pop_front(k) steps the read pointer back to the ring's base on reaching the
//   end, without the overflow). A NEO whose sub-run is done is passed with pop_front(0): it acks nothing and moves
//   the pointer by nothing (a STRIDED ring's jump is its stride), only to the next counter; a NEO's tiles may
//   outnumber the next one's by a unit's rows. Chunks of 4 were faster than chunks of 2 and of 8 on YOLOv8's box
//   calls at the plan (4, 4, 2).
// sharded_local (regime 2): no writes. The out ring is borrowed from the output's resident shard, so the
//   packed tiles are already in place; this kernel is the ring's consumer only to retire them: one wait /
//   pop a NEO counter over that NEO's share of the shard (explicit sync, the ring listed in
//   disable_dfb_implicit_sync_for; STRIDED, each pop moves to the next counter), hart w of W the counters of NEOs
//   w, w+W, ... Where the fused SiLU loop runs (CT `resident_inputs`) the compute takes no credits on out either
//   and this kernel returns at its first statement, so the program does not end on this kernel's wait / pop.
//
// bank_local (regime 3): no writes. out is a ring borrowed from the output's slice of this cluster's L1 bank and
//   the compute packs into it in place without credits: this kernel returns at its first statement.
//
// The kernel hands the tag register back with the user id 0 at the end.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "multiply_block_walker.hpp"

namespace {
constexpr uint32_t WRITE_TRID = 7;  // a user trid the reader never uses
constexpr uint32_t W_CHUNK = 4;     // row_bcast_strips: tiles a chunk (<= half the out ring's 8 entries a NEO)
}  // namespace

void kernel_main() {
    constexpr uint32_t regime = get_arg(args::regime);
    if constexpr (regime == 3 || (regime == 2 && get_arg(args::resident_inputs))) {
        return;  // bank_local, and sharded_local's fused SiLU loop: out is packed in place without credits, nothing to retire
    }
    constexpr uint32_t W = get_arg(args::writer_threads);
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t block_cols = get_arg(args::block_cols);
    // An output tile in the last tile row of its image (H % 32 = last_rows != 0) is written back only up to the
    // bytes that hold its logical rows (out_span, one span from the page's start); the rest of the page is padding.
    constexpr uint32_t last_rows = get_arg(args::last_rows);
    constexpr uint32_t out_span = get_arg(args::out_span);
    const uint32_t start = get_arg(args::start);
    const uint32_t count = get_arg(args::count);

    DataflowBuffer dfb_out(dfb::out);
    Noc noc;
    const auto acc_out = TensorAccessor(tensor::out);

    if constexpr (regime == 0) {
        static_assert(C % W == 0, "STRIDED rings: W divides C");
        constexpr uint32_t TCS = C / W;
        constexpr NocOptVals opt = {.trid = WRITE_TRID};
        const uint32_t w = get_my_thread_id();
        const uint32_t bytes = dfb_out.get_tile_size();
        // In pop order this hart's tiles are w, w + W, w + 2W, ... (C = TCS * W): `pos`, the page's tile index in
        // its image, steps by W without a division.
        const uint32_t HWt = get_arg(args::Ht) * get_arg(args::Wt);
        const uint32_t last_from = HWt - get_arg(args::Wt);
        uint32_t pos = last_rows ? (start + w) % HWt : 0;
        // Round j: the j-th tile of each of this hart's NEOs (NEO w + m*W), in pop order. A NEO of a higher
        // index has no more tiles than a lower one, so the first NEO without a j-th tile ends the run.
        for (uint32_t j = 0;; ++j) {
            bool any = false;
            for (uint32_t m = 0; m < TCS; ++m) {
                const uint32_t i = w + m * W + j * C;  // the cluster's tile, computed by NEO i % C
                if (i >= count) {
                    break;
                }
                dfb_out.wait_front(1);
                noc.async_write<NocOptions::TXN_ID>(
                    dfb_out, acc_out, last_rows && pos >= last_from ? out_span : bytes, {}, {.page_id = start + i}, opt);
                if constexpr (last_rows != 0) {
                    for (pos += W; pos >= HWt; pos -= HWt) {
                    }
                }
                noc.async_writes_flushed<NocOptions::TXN_ID>(opt);
                dfb_out.pop_front(1);
                any = true;
            }
            if (!any) {
                break;
            }
        }
        noc.async_write_barrier<NocOptions::TXN_ID>(opt);
    } else if constexpr (regime == 2) {
        static_assert(C % W == 0, "STRIDED rings: W divides C");
        // Hart w of W retires the counters of NEOs w, w+W, ... (two a hart at the plan (4, 4, 2)).
        for (uint32_t m = get_my_thread_id(); m < C; m += W) {
            const uint32_t n = count / C + (m < count % C ? 1u : 0u);
            dfb_out.wait_front(n);
            dfb_out.pop_front(n);
        }
    } else {
        static_assert(C % W == 0, "STRIDED rings: W divides C");
        constexpr uint32_t TCS = C / W;
        const uint32_t G = get_arg(args::G);
        const uint32_t Ht = get_arg(args::Ht);
        const uint32_t Wt = get_arg(args::Wt);
        const uint32_t w = get_my_thread_id();
        const NocOptVals opt = {.trid = 15 - w};
        const uint32_t bytes = dfb_out.get_tile_size();
        const uint32_t stride = bytes * dfb_out.get_consumer_stride_tiles();
        const uint32_t depth = dfb_out.get_local_num_entries();  // entries of each of this hart's counters
        multiply::TileCursor cursors[TCS];
        uint32_t pos[TCS];  // each counter's read slot, mod depth
        for (uint32_t m = 0; m < TCS; ++m) {
            cursors[m] = multiply::TileCursor(multiply::neo_share(start, count, C, w + m * W), G, Ht, Wt, block_cols);
            pos[m] = 0;
        }
        uint32_t pages[W_CHUNK];
        bool lasts[W_CHUNK];  // the tile lies in its image's last tile row
        for (;;) {
            bool any = false;
            for (uint32_t m = 0; m < TCS; ++m) {
                const uint32_t room = depth - pos[m];
                const uint32_t kmax = W_CHUNK < room ? W_CHUNK : room;
                uint32_t k = 0;
                while (k < kmax && cursors[m].next(pages[k], lasts[k])) {
                    ++k;
                }
                if (k == 0) {
                    if constexpr (TCS > 1) {
                        dfb_out.pop_front(0);  // rotate past a NEO whose sub-run is done
                    }
                    continue;
                }
                pos[m] = pos[m] + k == depth ? 0 : pos[m] + k;
                dfb_out.wait_front(k);
                for (uint32_t e = 0; e < k; ++e) {
                    noc.async_write<NocOptions::TXN_ID>(
                        dfb_out, acc_out, last_rows && lasts[e] ? out_span : bytes, {.offset_bytes = e * stride},
                        {.page_id = pages[e]}, opt);
                }
                noc.async_writes_flushed<NocOptions::TXN_ID>(opt);
                dfb_out.pop_front(k);
                any = true;
            }
            if (!any) {
                break;
            }
        }
        noc.async_write_barrier<NocOptions::TXN_ID>(opt);
    }
    // Hand the tag register back with the user id 0.
    noc_async_write_set_trid(0, noc.get_noc_id());
}
