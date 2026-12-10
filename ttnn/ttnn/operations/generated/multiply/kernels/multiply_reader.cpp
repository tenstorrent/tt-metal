// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// multiply reader. One of four regimes, chosen on the host (CT arg `regime`):
//
// flat_stream (regime 0, equal shapes): a and b have the output's page ids; NEO t of C computes the cluster's
//   tiles t, t+C, ... Explicit sync (the host lists in_a and in_b in disable_dfb_implicit_sync_for; every
//   transfer carries a user trid). Why not the implicit-sync overload: its credits are posted by DM0's ISR in
//   batches whose threshold spans every reader hart (at (4,4,2) the first credit of a ring needs the first two
//   reads of all four harts landed), so a NEO's first tile waits for sixteen reads of the cluster. Here the hart
//   posts its NEO's credit itself as soon as that NEO's own pair lands.
//   - one ring counter per hart (R == C, every plan thread_plan makes): hart r feeds NEO r. Its tiles go one
//     pair a chunk, up to READ_WINDOW chunks in flight on trids 1..READ_WINDOW, retired in order (barrier on
//     the oldest chunk's trid, push it). The trids are not the writer's: a trid's ack counter counts reads and
//     non-posted writes alike, so a shared trid would make a read barrier wait for writes to land in DRAM.
//   - several counters per hart (R < C): a hart can only reserve on its current counter, so one chunk of up to
//     MULTI_CHUNK entries of one NEO's slice at a time, the counters in push order (counter m is NEO r + m*R).
//
// row_bcast_strips (regime 1, b of size 1 along H): reader hart r feeds NEO r alone (R == C; STRIDED rings, so
//   hart r's counter's entries are NEO r's) and walks NEO r's contiguous sub-run of the cluster's units
//   (multiply::neo_share) with the shared block walker. Explicit sync on both rings (the host lists in_a and in_b
//   in disable_dfb_implicit_sync_for), every transfer on a user trid of this hart's own: trid counters are counted
//   per cluster (a barrier on a trid waits for every DM core's transfers on it), so hart r takes trids
//   1 + 3r .. 3 + 3r (at most 12, R <= 4) and no other hart's barrier waits on its reads.
//   load_b_window  the block's `cols` b tiles into one nominal `block_cols` window of this NEO's entries (window
//                  slot j at j strides), issued while the previous block's last a chunks land, one barrier, one
//                  push; the window stays resident while NEO r walks the block's rows. Nominal windows keep every
//                  window aligned to the ring, so compute's indexed reads never straddle the ring's end.
//   load_a_block   the block's rows x cols a tiles row-major, in chunks of A_CHUNK on A_CHUNKS trids: a chunk is
//                  pushed as soon as it lands (polled before every read) or when its trid is needed again. A chunk
//                  never runs past the ring's last slot: push_back(k) steps the write pointer back to the ring's
//                  base on reaching the end, without the overflow, so a chunk straddling the end would desynchronise
//                  it (a short chunk at a block's end shifts every later chunk).
//   b's image is mapped through (sb0, sb1), so a b broadcast along leading dims is read from its one image.
//   Why not the implicit-sync overload for a: its credits come from DM0's ISR in batches spanning every hart;
//   under a multi-NEO plan each hart posts its NEO's credits itself (flat_stream's reason).
//
// sharded_local (regime 2, both operands width-sharded in L1): no reads at all. The a and b rings are
//   borrowed from the resident shards (zero copy); this kernel is their producer only to credit them (explicit
//   sync, both rings listed in disable_dfb_implicit_sync_for): one reserve / push a NEO counter over that NEO's
//   share of each shard (STRIDED: NEO m's entries are the shard's tiles m, m+C, ...; each push moves to the next
//   counter), hart r of R the counters of NEOs r, r+R, ... (one hart setting up all four NEOs' counters of both
//   rings was the last DM core of the program's set-up). Where the compute reads the shards without credits (CT
//   `resident_inputs`: the fused SiLU loop) it returns at its first statement: this DM core starts last in the
//   cluster, and building its rings and accessors before returning would only lengthen the program.
//
// bank_local (regime 3, every operand interleaved in L1 and its page p the output's page p): no reads at all.
//   The cluster of L1 bank k computes the pages that lie in its own bank; a, b and out are rings borrowed from the
//   three tensors' slices of that bank, the compute reads them by index and packs out in place without credits, so
//   this kernel returns at its first statement (as sharded_local's resident path).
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
constexpr uint32_t READ_WINDOW = 2;  // chunks (tile pairs) in flight per hart; trids 1..READ_WINDOW
constexpr uint32_t MULTI_CHUNK = 2;  // entries per chunk on a hart with several counters
// row_bcast_strips: a tiles a chunk, chunks in flight a hart (one trid each), and the trids a hart owns (the a
// chunks' and the b window's). A_CHUNK x A_CHUNKS <= STREAM_DEPTH of the regime (8 a entries a NEO).
constexpr uint32_t A_CHUNK = 2;
constexpr uint32_t A_CHUNKS = 2;
constexpr uint32_t TRIDS_PER_HART = A_CHUNKS + 1;
}  // namespace

void kernel_main() {
    constexpr uint32_t regime = get_arg(args::regime);
    if constexpr (regime == 3 || (regime == 2 && get_arg(args::resident_inputs))) {
        return;  // bank_local, and sharded_local's fused SiLU loop: compute reads its own L1 by index, no credits to post
    }
    constexpr uint32_t R = get_arg(args::reader_threads);
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t block_cols = get_arg(args::block_cols);
    // A tile in the last tile row of an image whose H % 32 = last_rows != 0 moves only the bytes that hold its
    // logical rows: one span from the page's start, a_span / b_span bytes (host: tile_span_bytes; the page size
    // when nothing is cut). b of size 1 along H (RowBcastStrips) is one such row in every tile.
    constexpr uint32_t last_rows = get_arg(args::last_rows);
    constexpr uint32_t a_span = get_arg(args::a_span);
    constexpr uint32_t b_span = get_arg(args::b_span);
    const uint32_t start = get_arg(args::start);
    const uint32_t count = get_arg(args::count);

    DataflowBuffer dfb_a(dfb::in_a);
    DataflowBuffer dfb_b(dfb::in_b);
    Noc noc;
    const auto acc_a = TensorAccessor(tensor::a);
    const auto acc_b = TensorAccessor(tensor::b);

    if constexpr (regime == 0) {
        static_assert(C % R == 0, "STRIDED rings: R divides C");
        const uint32_t r = get_my_thread_id();
        const uint32_t a_bytes = dfb_a.get_tile_size();
        const uint32_t b_bytes = dfb_b.get_tile_size();
        // Entry e of this hart's current counter lies e strides past its cursor.
        const uint32_t a_stride = a_bytes * dfb_a.get_producer_stride_tiles();
        const uint32_t b_stride = b_bytes * dfb_b.get_producer_stride_tiles();
        // a, b and out share page ids; a page in its image's last tile row is cut to its logical rows.
        const uint32_t HWt = get_arg(args::Ht) * get_arg(args::Wt);
        const uint32_t last_from = HWt - get_arg(args::Wt);
        auto read_pair = [&](uint32_t page, uint32_t a_off, uint32_t b_off, uint32_t trid, bool last) {
            const NocOptVals opt = {.trid = trid};
            noc.async_read<NocOptions::TXN_ID>(
                acc_a, dfb_a, last ? a_span : a_bytes, {.page_id = page}, {.offset_bytes = a_off}, opt);
            noc.async_read<NocOptions::TXN_ID>(
                acc_b, dfb_b, last ? b_span : b_bytes, {.page_id = page}, {.offset_bytes = b_off}, opt);
        };

        if constexpr (R == C) {
            // NEO r's n tiles, READ_WINDOW pairs in flight. The ring entries ahead of the cursor are reserved,
            // not pushed; reserve(k) counts from the cursor, so reserving `in_flight + 1` covers the new pair.
            // A window never exceeds a NEO's ring share (STREAM_DEPTH >= READ_WINDOW), so `in_flight` strides
            // from the cursor never wrap past an unpushed entry; the slot math wraps at the ring share.
            const uint32_t depth = dfb_a.get_local_num_entries();  // this counter's entries (STREAM_DEPTH)
            const uint32_t n = count > r ? (count - r + C - 1) / C : 0;
            uint32_t cur = 0;        // cursor slot of this counter (pairs pushed, mod depth)
            uint32_t in_flight = 0;  // pairs issued and not yet pushed
            uint32_t oldest = 0;     // oldest pair not yet pushed
            // The page's tile index in its image, advanced by C without a division (a divide a tile is costly here).
            uint32_t pos = last_rows ? (start + r) % HWt : 0;
            auto retire = [&]() {
                noc.async_read_barrier<NocOptions::TXN_ID>({.trid = 1 + oldest % READ_WINDOW});
                dfb_a.push_back(1);
                dfb_b.push_back(1);
                --in_flight;
                cur = cur + 1 == depth ? 0 : cur + 1;
                ++oldest;
            };
            for (uint32_t j = 0; j < n; ++j) {
                if (in_flight == READ_WINDOW) {
                    retire();
                }
                dfb_a.reserve_back(in_flight + 1);
                dfb_b.reserve_back(in_flight + 1);
                const uint32_t slot = cur + in_flight < depth ? cur + in_flight : cur + in_flight - depth;
                // Modular: a slot that wrapped lies below the cursor, and the address wraps with it.
                read_pair(
                    start + r + j * C, (slot - cur) * a_stride, (slot - cur) * b_stride, 1 + j % READ_WINDOW,
                    last_rows && pos >= last_from);
                ++in_flight;
                if constexpr (last_rows != 0) {
                    for (pos += C; pos >= HWt; pos -= HWt) {
                    }
                }
            }
            while (in_flight) {
                retire();
            }
        } else {
            // Counter m is NEO r + m*R; its j-th entry is the cluster's tile r + m*R + j*C. Chunks start at
            // multiples of MULTI_CHUNK, which divides the ring share, so a chunk never straddles the ring's end.
            constexpr NocOptVals opt = {.trid = 1};
            constexpr uint32_t TCS = C / R;
            for (uint32_t q = 0;; ++q) {
                bool any = false;
                for (uint32_t m = 0; m < TCS; ++m) {
                    const uint32_t t = r + m * R;
                    const uint32_t n = count > t ? (count - t + C - 1) / C : 0;
                    if (n <= q * MULTI_CHUNK) {
                        break;  // later counters' NEOs have no more tiles than this one
                    }
                    const uint32_t kq = n - q * MULTI_CHUNK < MULTI_CHUNK ? n - q * MULTI_CHUNK : MULTI_CHUNK;
                    dfb_a.reserve_back(kq);
                    dfb_b.reserve_back(kq);
                    for (uint32_t e = 0; e < kq; ++e) {
                        const uint32_t page = start + t + (q * MULTI_CHUNK + e) * C;
                        read_pair(page, e * a_stride, e * b_stride, opt.trid, last_rows && page % HWt >= last_from);
                    }
                    noc.async_read_barrier<NocOptions::TXN_ID>(opt);
                    dfb_a.push_back(kq);
                    dfb_b.push_back(kq);
                    any = true;
                }
                if (!any) {
                    break;
                }
            }
        }
    } else if constexpr (regime == 2) {
        static_assert(C % R == 0, "STRIDED rings: R divides C");
        const uint32_t b_tiles = get_arg(args::b_tiles);
        // One counter a NEO: NEO m's entries are the shard's tiles m, m+C, ... (STRIDED). Hart r of R holds the
        // counters of NEOs r, r+R, ... (one a hart at the plan (4, 4, 2)); each push moves to its next counter.
        const uint32_t r = get_my_thread_id();
        for (uint32_t m = r; m < C; m += R) {
            const uint32_t na = count / C + (m < count % C ? 1u : 0u);
            dfb_a.reserve_back(na);
            dfb_a.push_back(na);
        }
        for (uint32_t m = r; m < C; m += R) {
            const uint32_t nb = b_tiles / C + (m < b_tiles % C ? 1u : 0u);
            dfb_b.reserve_back(nb);
            dfb_b.push_back(nb);
        }
    } else {
        static_assert(regime != 1 || R == C, "row_bcast_strips: reader hart r feeds NEO r (R == C)");
        static_assert(regime != 1 || R * TRIDS_PER_HART <= 12, "row_bcast_strips: trids 1..12 for the readers");
        const uint32_t G = get_arg(args::G);
        const uint32_t Ht = get_arg(args::Ht);
        const uint32_t Wt = get_arg(args::Wt);
        const uint32_t o1 = get_arg(args::o1);
        const uint32_t sb0 = get_arg(args::sb0);
        const uint32_t sb1 = get_arg(args::sb1);
        const uint32_t r = get_my_thread_id();
        const uint32_t trid0 = 1 + r * TRIDS_PER_HART;  // a chunks: trid0 .. trid0 + A_CHUNKS - 1
        const NocOptVals b_txn = {.trid = trid0 + A_CHUNKS};
        const multiply::Share share = multiply::neo_share(start, count, C, r);
        const uint32_t a_bytes = dfb_a.get_tile_size();
        const uint32_t b_bytes = dfb_b.get_tile_size();
        // Entry e of this hart's counter lies e strides past its cursor.
        const uint32_t a_stride = a_bytes * dfb_a.get_producer_stride_tiles();
        const uint32_t b_stride = b_bytes * dfb_b.get_producer_stride_tiles();
        const uint32_t depth = dfb_a.get_local_num_entries();  // this counter's a entries (>= A_CHUNK x A_CHUNKS)

        uint32_t cur = 0;        // a cursor slot (tiles pushed, mod depth)
        uint32_t in_flight = 0;  // a tiles issued and not yet pushed
        uint32_t chunks = 0;     // closed chunks in flight
        uint32_t fill = 0;       // tiles of the open chunk
        uint32_t oldest = 0;     // chunk number of the oldest chunk in flight
        uint32_t open = 0;       // chunk number of the open chunk
        uint32_t sizes[A_CHUNKS];
        auto close = [&]() {
            if (fill) {
                sizes[open % A_CHUNKS] = fill;
                ++open;
                ++chunks;
                fill = 0;
            }
        };
        auto retire = [&]() {
            const uint32_t k = sizes[oldest % A_CHUNKS];
            noc.async_read_barrier<NocOptions::TXN_ID>({.trid = trid0 + oldest % A_CHUNKS});
            dfb_a.push_back(k);
            in_flight -= k;
            cur = cur + k < depth ? cur + k : cur + k - depth;
            ++oldest;
            --chunks;
        };
        // One a tile into the open chunk: each a tile's read is here and only here.
        auto read_a = [&](uint32_t page, uint32_t bytes) {
            while (chunks && noc.is_read_trid_flushed(trid0 + oldest % A_CHUNKS)) {
                retire();
            }
            if (fill == 0 && chunks == A_CHUNKS) {
                retire();
            }
            dfb_a.reserve_back(in_flight + 1);
            const uint32_t slot = cur + in_flight < depth ? cur + in_flight : cur + in_flight - depth;
            // Modular: a slot that wrapped lies below the cursor, and the address wraps with it.
            noc.async_read<NocOptions::TXN_ID>(
                acc_a, dfb_a, bytes, {.page_id = page}, {.offset_bytes = (slot - cur) * a_stride},
                {.trid = trid0 + open % A_CHUNKS});
            ++in_flight;
            if (++fill == A_CHUNK || slot == depth - 1) {
                close();
            }
        };

        multiply::BlockWalker walker(share.start, share.count, G, Ht, Wt, block_cols);
        multiply::Block blk;
        while (walker.next(blk)) {
            // load_b_window: b has one tile row per image.
            const uint32_t d0 = blk.n / o1;
            const uint32_t d1 = blk.n - d0 * o1;
            const uint32_t b_base = (d0 * sb0 + d1 * sb1) * Wt + blk.col_begin;
            dfb_b.reserve_back(block_cols);
            for (uint32_t j = 0; j < blk.cols; ++j) {
                noc.async_read<NocOptions::TXN_ID>(
                    acc_b, dfb_b, b_span, {.page_id = b_base + j}, {.offset_bytes = j * b_stride}, b_txn);
            }
            // The previous block's last a chunks land while the window is read; pushing them all also keeps the
            // next block's window reservation live (it needs NEO r past the block before).
            close();
            while (chunks) {
                retire();
            }
            noc.async_read_barrier<NocOptions::TXN_ID>(b_txn);
            dfb_b.push_back(block_cols);

            // load_a_block: rows x cols, row-major.
            uint32_t a_row = (blk.n * Ht + blk.row_begin) * Wt + blk.col_begin;
            for (uint32_t row = 0; row < blk.rows; ++row, a_row += Wt) {
                const uint32_t bytes = last_rows && blk.row_begin + row == Ht - 1 ? a_span : a_bytes;
                for (uint32_t j = 0; j < blk.cols; ++j) {
                    read_a(a_row + j, bytes);
                }
            }
        }
        close();
        while (chunks) {
            retire();
        }
    }
    // Hand the hart back with the user id 0 in its tag register: a program that follows with untagged
    // transfers would otherwise have them counted under this kernel's last trid.
    noc_async_read_set_trid(0, noc.get_noc_id());
}
