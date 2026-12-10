// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// rms_norm reader (block operation `load_row`). Hart p of R feeds NEOs p, p+R, ... (C/R of them) through the
// STRIDED `x_tiles` ring, one tile each in strict rotation: its k-th read lands with NEO p + (k mod C/R) * R.
//
// Per round, per row of the NEO's unit, the row's Wt tiles are streamed `passes` times: once in the
// `rows_resident` regime (the row stays in the NEO's slice of the ring for the Σx² pass and the x·γ pass), twice
// in the `rows_streamed` regime (once per pass). The dealing of rows is rms_norm_rows.hpp.
//
// Implicit sync: each tagged read is one ring entry; the DM0 interrupt handler posts the credits. The read tag is
// handed back as the last statement.
//
// sharded_width (RMS_NORM_SHARDED): no reads at all. x_tiles is borrowed from the core's resident shard (zero
// copy); this kernel is its producer only to credit it: one reserve / push over the whole shard (explicit sync,
// the ring listed in disable_dfb_implicit_sync_for). The shard is never addressed through a TensorAccessor.
//
// width_split_combine (RMS_NORM_SHARDED with RMS_NORM_SLICE_INTERLEAVED): the sharded compute and combine, but the
// core's column slice (Wt tiles of each of its rows, from column tile `col_start` of a row `row_pitch` tiles wide) is
// a logical shard of an interleaved tensor: it is read through the accessor like the rows path's rows (implicit
// sync, one tagged read per entry), into an allocated x_tiles that holds it whole.
//
// residual (RMS_NORM_RESIDUAL): the residual's page is read beside every x page, into the STRIDED `res_tiles` ring in
// the same rotation, so NEO j's k-th residual tile is the partner of its k-th x tile (compute adds them in its
// add_residual block). Sharded: res_tiles is borrowed from the residual's shard and credited whole, like x_tiles.

// Residual read plan: the residual's pages may be read by a kernel of their own (this source compiled with
// RMS_NORM_RES_READER, host knob RES_READER_THREADS), its harts issuing beside the x reader's instead of between its
// reads. That kernel produces res_tiles only, with the same dealing (its own thread count, as `reader_threads`); the x
// reader is then compiled with RMS_NORM_RES_SEPARATE and reads x only. Interleaved and split paths only: a borrowed
// shard has no reads to share.

// Read window (RMS_NORM_READ_WINDOW, host READ_WINDOW_CLUSTERS = K): on a rows-program call whose x is in DRAM and that
// engages more than K clusters, at most K clusters issue their first round's reads at once. Cluster i (in row order)
// waits until the cluster K places before it has issued its first round's last read: hart p waits on its own semaphore
// `rw_go_p`, and once its round's last read is issued it increments `rw_go_p` of the cluster K places after it (one
// unicast increment). The first K clusters start at once; a cluster with no partner K places on signals nobody. Every
// increment a cluster receives is waited for, and its semaphore is set back to 0 at the end of the run. One hart's
// issue rate caps what a cluster reads, so K is the smallest power of two whose clusters still fill the DRAM read rate;
// signalling at the landing instead of the issue, and smaller windows, were slower. Raw primitives: no helper covers a
// window across clusters; the read itself is the implicit-sync read above.

// Explicit batches (RMS_NORM_READER_EXPLICIT, host reader_explicit()): on an input in L1, where x_tiles holds the NEO's
// row whole (rows_resident, no residual) and each hart feeds one NEO (R == C), the hart keeps the ring's credits itself
// (x_tiles in disable_dfb_implicit_sync_for): it reserves a batch of `read_batch_tiles` entries, issues the batch's
// reads together under its own transaction id (1 + its thread id: the weight reader's reads, on the same NoC, are under
// 0, and a barrier counts every transfer of its id in the cluster), waits for them once and pushes the batch. A row
// starts at the head of the hart's slice of the ring and a batch lies inside a row, so a batch never straddles the
// ring's end; its entries are `get_stride_size()` apart. An L1 page lands a few cycles after its request, so the
// barrier costs nothing a batch, and no credit goes through DM0's interrupt tile by tile. Not for an input in DRAM,
// whose reads must stay in flight across batches.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "rms_norm_rows.hpp"
#ifdef RMS_NORM_READ_WINDOW
#include "api/semaphore.h"
#endif

#ifdef RMS_NORM_RES_READER
#define RMS_NORM_READS_X 0
#define RMS_NORM_READS_RES 1
#elif defined(RMS_NORM_RESIDUAL) && !defined(RMS_NORM_RES_SEPARATE)
#define RMS_NORM_READS_X 1
#define RMS_NORM_READS_RES 1
#else
#define RMS_NORM_READS_X 1
#define RMS_NORM_READS_RES 0
#endif

void kernel_main() {
    const uint32_t num_rows = get_arg(args::num_rows);
    const uint32_t row_start = get_arg(args::row_start);
    constexpr uint32_t Wt = get_arg(args::Wt);
    constexpr uint32_t passes = get_arg(args::passes);
    constexpr uint32_t rows_per_unit = get_arg(args::rows_per_unit);
    // The plan's counts, not get_num_threads(): were a thread not to run, its rows would be missing.
    constexpr uint32_t R = get_arg(args::reader_threads);
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t group = C / R;  // NEOs this hart serves

#if RMS_NORM_READS_X
    DataflowBuffer x_tiles(dfb::x_tiles);
#endif
#if RMS_NORM_READS_RES
    DataflowBuffer res_tiles(dfb::res_tiles);
#endif
#if defined(RMS_NORM_SHARDED) && !defined(RMS_NORM_SLICE_INTERLEAVED)
    static_assert(RMS_NORM_READS_X, "a borrowed shard is credited by the x reader: no residual reader");
    static_assert(R == 1, "sharded_width credits the whole shard: one reader hart");
    x_tiles.reserve_back(num_rows * Wt);
    x_tiles.push_back(num_rows * Wt);
#ifdef RMS_NORM_RESIDUAL
    res_tiles.reserve_back(num_rows * Wt);
    res_tiles.push_back(num_rows * Wt);
#endif
    (void)row_start;
    (void)group;
    (void)rows_per_unit;
    (void)passes;
#else
    const uint32_t p = get_my_thread_id();
    const uint32_t rounds = rms_norm_rows::rounds(num_rows, C, rows_per_unit);
#ifdef RMS_NORM_SLICE_INTERLEAVED
    const uint32_t col_start = get_arg(args::col_start);
    constexpr uint32_t row_pitch = get_arg(args::row_pitch);
#else
    constexpr uint32_t col_start = 0;  // the whole row
    constexpr uint32_t row_pitch = Wt;
#endif

    Noc noc;
#if RMS_NORM_READS_X
    const auto acc_x = TensorAccessor(tensor::x);
#endif
#if RMS_NORM_READS_RES
    const auto acc_res = TensorAccessor(tensor::residual);
#endif

#ifdef RMS_NORM_READ_WINDOW
    const uint32_t rw_waits = get_arg(args::rw_waits);      // gated rounds of this cluster (0: starts at once)
    const uint32_t rw_signals = get_arg(args::rw_signals);  // rounds whose last read releases the cluster K on
    const uint32_t rw_next_x = get_arg(args::rw_next_x);
    const uint32_t rw_next_y = get_arg(args::rw_next_y);
    Semaphore<> rw_sems[R] = {
        Semaphore<>(sem::rw_go_0),
#if RMS_NORM_READ_WINDOW_HARTS > 1
        Semaphore<>(sem::rw_go_1),
#endif
#if RMS_NORM_READ_WINDOW_HARTS > 2
        Semaphore<>(sem::rw_go_2),
        Semaphore<>(sem::rw_go_3),
#endif
    };
    Semaphore<>& rw_go = rw_sems[p];
#endif

#ifdef RMS_NORM_READER_EXPLICIT
    static_assert(R == C && passes == 1, "reader_explicit: one hart per NEO, the row read once");
#if !RMS_NORM_READS_X || RMS_NORM_READS_RES
#error "reader_explicit: the x reader of a call without a residual"
#endif
    constexpr uint32_t batch = get_arg(args::read_batch_tiles);
    const NocOptVals x_txn = {.trid = 1 + p};
    const uint32_t stride = x_tiles.get_stride_size();
    const uint32_t entry_bytes = x_tiles.get_entry_size();
    for (uint32_t round = 0; round < rounds; ++round) {
        for (uint32_t i = 0; i < rows_per_unit; ++i) {
            const uint32_t row = rms_norm_rows::row_of(row_start, num_rows, C, rows_per_unit, p, round, i);
            for (uint32_t b = 0; b < Wt; b += batch) {
                const uint32_t n = (Wt - b < batch) ? Wt - b : batch;
                x_tiles.reserve_back(n);
                for (uint32_t j = 0; j < n; ++j) {
                    noc.async_read<NocOptions::TXN_ID>(
                        acc_x, x_tiles, entry_bytes, {.page_id = row * row_pitch + col_start + b + j},
                        {.offset_bytes = j * stride}, x_txn);
                }
                noc.async_read_barrier<NocOptions::TXN_ID>(x_txn);
                x_tiles.push_back(n);
            }
        }
    }
    noc_async_read_set_trid(0, noc.get_noc_id());
    (void)group;
    return;
#endif

    for (uint32_t round = 0; round < rounds; ++round) {
#ifdef RMS_NORM_READ_WINDOW
        if (round < rw_waits) {
            rw_go.wait_min(round + 1);
        }
#endif
        for (uint32_t i = 0; i < rows_per_unit; ++i) {
            for (uint32_t pass = 0; pass < passes; ++pass) {
                for (uint32_t w = 0; w < Wt; ++w) {
                    for (uint32_t j = 0; j < group; ++j) {
                        const uint32_t row =
                            rms_norm_rows::row_of(row_start, num_rows, C, rows_per_unit, p + j * R, round, i);
                        const uint32_t page = row * row_pitch + col_start + w;
#if RMS_NORM_READS_X
                        noc.async_read<NocOptions::TXN_ID>(acc_x, x_tiles, {.page_id = page}, {});
#endif
#if RMS_NORM_READS_RES
                        noc.async_read<NocOptions::TXN_ID>(acc_res, res_tiles, {.page_id = page}, {});
#endif
                    }
                }
            }
        }
#ifdef RMS_NORM_READ_WINDOW
        if (round < rw_signals) {
            // The tags back to 0 first: the increment is not a ring's transfer.
            noc_async_read_set_trid(0, noc.get_noc_id());
            noc_async_write_set_trid(0, noc.get_noc_id());
            rw_go.up(noc, rw_next_x, rw_next_y, 1);
        }
#endif
    }
#ifdef RMS_NORM_READ_WINDOW
    if (rw_waits) {
        rw_go.set(0);  // every increment of this run was waited for
    }
    if (rw_signals) {
        noc_async_atomic_barrier(noc.get_noc_id());
    }
#endif
    // Hand the hart back with the user id in its tag register. The register is sticky: a program that runs next
    // with plain transfers (tt-metal's untilize, say) would inherit this ring's id and have its transfers counted
    // for a ring.
    noc_async_read_set_trid(0, noc.get_noc_id());
#endif
}
