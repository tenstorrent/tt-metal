// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// permute writer: the store operation of each regime.
//
//   PageCopy / TileRowGather / TileTranspose   store_page / store_m_tiles: the entry to output page j
//                                              (explicit sync: ops of up to write_block entries on one
//                                              tile counter, each wait, write_block tagged writes, a flush, pop;
//                                              one barrier at the end. write_block = 0 is implicit sync, one
//                                              tagged write per entry, kept for PageCopy of row-major pages in DRAM)
//   RowTranspose                               an entry is one transposed tile (explicit sync: wait, writes
//                                              tagged trid 0, flush, pop; one barrier at the end):
//                                              store_bank_runs (CT bank_runs, the host's bank_run_domain): the
//                                              tile is in TILE format, so output page (b1, b2, w) of <= 16
//                                              elements is one face row, and face rows sit one slot / num_banks
//                                              apart; the pages w, w+nb, ... of a face (one bank, consecutive
//                                              slots) go out in ONE write, the slot padding between them taking
//                                              the other banks' face rows (never read).
//                                              store_row_segments (elsewhere): the tile untilized, 32 rows of 32
//                                              elements; each valid row w goes to output page (b1, b2, w) at
//                                              element offset 32 i, one write per row.
//                                              Flush, not barrier, before the pop: the pop needs the entry's
//                                              bytes out of L1, not their arrival (and it measured faster).
//                                              Units are (b1, k, b2, i), as the reader's.
//   TileSlabTranspose                          store_m_tiles: the transposed M tile written whole (explicit ops,
//                                              as TileTranspose) or, when the output's H is a slab dim, its w rows
//                                              scattered by face rows into the output tiles (explicit: flush before the
//                                              pop, one barrier at the end, as RowTranspose)
//
// Dealing mirrors the reader's: hart w of W takes this cluster's units w, w+W, ... For RowTranspose hart w
// drains NEOs w, w+W, ... one entry each in strict rotation; a NEO's stripe is stripe_width_tiles entries,
// and a NEO that recomputed NEO 0's unit in the last round has its result stored again (same bytes).
//
// Transaction ids: hart t tags its explicit-sync transfers writer_trid_base + writer_trid_step * t, from
// the host (`transaction_ids`; see the reader). With every hart on one id a hart's flush waited for every hart's
// writes to leave L1, and the reader's barrier for all of them to be acknowledged.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "permute_common.hpp"

using permute::Lanes;
using permute::min_u32;
using permute::Odometer4;

// Explicit whole-page writes in ops of up to K entries, slot by slot (permute_common.hpp, Lanes): wait, K tagged
// writes, a flush (the op's bytes have left L1), pop; one barrier when the hart is done. page_at(j) returns the
// output page of slot j's next unit and moves slot j on.
template <uint32_t K, uint32_t SLOTS, typename Ring, typename Acc, typename PageAt>
inline void write_pages_blocked(
    Ring& ring, const Noc& noc, const Acc& acc, const NocOptVals& txn, const Lanes& lanes, PageAt&& page_at) {
    const uint32_t entry = ring.get_entry_size();
    const uint32_t stride = ring.get_stride_size();
    for (uint32_t done = 0;; done += K) {
        for (uint32_t j = 0; j < SLOTS; ++j) {
            if (lanes.cnt[j] <= done) {
                noc.async_write_barrier<NocOptions::TXN_ID>(txn);  // every write landed before the kernel ends
                return;
            }
            const uint32_t m = min_u32(K, lanes.cnt[j] - done);
            ring.wait_front(m);
            for (uint32_t i = 0; i < m; ++i) {
                noc.async_write<NocOptions::TXN_ID>(
                    ring, acc, entry, {.offset_bytes = i * stride}, {.page_id = page_at(j)}, txn);
            }
            noc.async_writes_flushed<NocOptions::TXN_ID>(txn);
            ring.pop_front(m);
        }
    }
}

void kernel_main() {
    const uint32_t unit_start = get_arg(args::unit_start);
    const uint32_t num_units = get_arg(args::num_units);
    constexpr uint32_t W = get_arg(args::writer_threads);
    [[maybe_unused]] constexpr uint32_t C = get_arg(args::compute_threads);

    const uint32_t thread = get_my_thread_id();
    // Within the ids user kernels own, [0, USER_TXN_ID_MAX] (the host checks); a step of 0 folds to a constant.
    [[maybe_unused]] const NocOptVals user_txn = {
        .trid = get_arg(args::writer_trid_base) + get_arg(args::writer_trid_step) * thread};
    DataflowBuffer ring(dfb::writer_in);
    Noc noc;
    const auto acc = TensorAccessor(tensor::output);
    // Explicit whole-page ops: a hart drains C / W NEOs (on a DM -> DM ring, its reader hart), each holding
    // every C-th (W-th) unit of the cluster.
    [[maybe_unused]] constexpr uint32_t write_block = get_arg(args::write_block);
    [[maybe_unused]] constexpr uint32_t slots = C == 0 ? 1 : C / W;
    [[maybe_unused]] constexpr uint32_t unit_stride = C == 0 ? W : C;

#if PERMUTE_REGIME == PERMUTE_PAGE_COPY || PERMUTE_REGIME == PERMUTE_TILE_ROW_GATHER || \
    PERMUTE_REGIME == PERMUTE_TILE_TRANSPOSE
    // Units are output pages in output order.
    if constexpr (write_block == 0) {
        for (uint32_t i = thread; i < num_units; i += W) {
            noc.async_write<NocOptions::TXN_ID>(ring, acc, {}, {.page_id = unit_start + i});
        }
    } else {
        uint32_t next[slots];
        for (uint32_t j = 0; j < slots; ++j) {
            next[j] = unit_start + thread + j * W;
        }
        auto page_at = [&](uint32_t j) {
            const uint32_t page = next[j];
            next[j] += unit_stride;
            return page;
        };
        write_pages_blocked<write_block, slots>(
            ring, noc, acc, user_txn, permute::lane_counts<slots>(thread, W, unit_stride, num_units), page_at);
    }
    noc_async_write_set_trid(0, noc.get_noc_id());

#elif PERMUTE_REGIME == PERMUTE_ROW_TRANSPOSE
    constexpr uint32_t ob1 = get_arg(args::ob1), ob2 = get_arg(args::ob2), ow = get_arg(args::ow);
    constexpr uint32_t s_q = get_arg(args::s_q), s_w = get_arg(args::s_w);
    constexpr uint32_t swt = get_arg(args::stripe_width_tiles);
    constexpr uint32_t stripe_rows = get_arg(args::stripe_rows);
    constexpr uint32_t tile_cols = get_arg(args::tile_cols);
    constexpr uint32_t elem = get_arg(args::elem_bytes);
    constexpr uint32_t stripe_cols = swt * tile_cols;
    constexpr uint32_t out_row_bytes = stripe_rows * elem;  // one untilized row of a transposed tile
    constexpr uint32_t group = C / W;                       // NEOs this hart drains
    constexpr bool bank_runs = get_arg(args::bank_runs);
    constexpr uint32_t nb = get_arg(args::num_banks);
    constexpr uint32_t slot = get_arg(args::slot_bytes);
    constexpr uint32_t face_rows = get_arg(args::face_rows);
    constexpr uint32_t face_row_bytes = get_arg(args::face_row_bytes);
    constexpr auto face_off = permute::face_row_offset<
        face_rows, get_arg(args::faces_per_row), get_arg(args::face_bytes), face_row_bytes>;
    // The placement the runs rely on is the interleaved accessor's contiguity contract (tensor_accessor.h,
    // contiguous_page_stride / num_contiguous_pages): page j in bank j mod NUM_DRAM_BANKS, the pages of a bank
    // aligned_page_size apart.
    static_assert(!bank_runs || nb == NUM_DRAM_BANKS, "the host's DRAM bank count differs from the kernel's");
    static_assert(!bank_runs || slot == nb * face_row_bytes, "a run needs a slot of num_banks face rows");
    static_assert(!bank_runs || (s_q * elem <= face_row_bytes && ow == 1), "outside the bank-run domain");
    if constexpr (bank_runs) {
        ASSERT(acc.get_aligned_page_size() == slot);
    }

    Odometer4 unit(get_arg(args::mg1), get_arg(args::mg2), get_arg(args::mg3));  // (b1, k, b2, i)
    uint32_t page_base[group];
    uint32_t w_first[group];
    uint32_t seg_offset[group];
    uint32_t seg_bytes[group];
    const uint32_t rounds = (num_units + C - 1) / C;
    for (uint32_t round = 0; round < rounds; ++round) {
        for (uint32_t j = 0; j < group; ++j) {
            const uint32_t local = round * C + thread + j * W;
            unit.seek(unit_start + (local < num_units ? local : round * C));
            const uint32_t q0 = unit.c3 * stripe_rows;
            page_base[j] = unit.c0 * ob1 + unit.c2 * ob2;
            w_first[j] = unit.c1 * stripe_cols;
            seg_offset[j] = q0 * elem;
            seg_bytes[j] = min_u32(stripe_rows, s_q - q0) * elem;
        }
        for (uint32_t t = 0; t < swt; ++t) {
            for (uint32_t j = 0; j < group; ++j) {
                const uint32_t w0 = w_first[j] + t * tile_cols;
                const uint32_t valid = w0 < s_w ? min_u32(tile_cols, s_w - w0) : 0;
                ring.wait_front(1);
                if constexpr (bank_runs) {
                    // store_bank_runs: per face of up to face_rows valid rows, one write per bank. The run from
                    // row g0 + b holds pages w0+g0+b, +nb, ...; it ends at its last page's segment.
                    for (uint32_t g0 = 0; g0 < valid; g0 += face_rows) {
                        const uint32_t n = min_u32(face_rows, valid - g0);
                        for (uint32_t b = 0; b < nb && b < n; ++b) {
                            const uint32_t pages = (n - b + nb - 1) / nb;
                            const uint32_t first = page_base[j] + w0 + g0 + b;
                            ASSERT(acc.num_contiguous_pages(first, first + (pages - 1) * nb + 1) == pages);
                            noc.async_write<NocOptions::TXN_ID>(
                                ring, acc, (pages - 1) * slot + seg_bytes[j],
                                {.offset_bytes = face_off(g0, 0) + b * face_row_bytes},
                                {.page_id = first, .offset_bytes = 0}, user_txn);
                        }
                    }
                } else {
                    // store_row_segments
                    for (uint32_t c = 0; c < valid; ++c) {
                        noc.async_write<NocOptions::TXN_ID>(
                            ring, acc, seg_bytes[j],
                            {.offset_bytes = c * out_row_bytes},
                            {.page_id = page_base[j] + (w0 + c) * ow, .offset_bytes = seg_offset[j]}, user_txn);
                    }
                }
                noc.async_writes_flushed<NocOptions::TXN_ID>(user_txn);  // the entry's bytes have left L1
                ring.pop_front(1);
            }
        }
    }
    noc.async_write_barrier<NocOptions::TXN_ID>(user_txn);  // every write landed before the kernel ends
    noc_async_write_set_trid(0, noc.get_noc_id());

#elif PERMUTE_REGIME == PERMUTE_TILE_SLAB_TRANSPOSE
    constexpr bool scatter = get_arg(args::scatter);
    constexpr uint32_t ob1 = get_arg(args::ob1), ob2 = get_arg(args::ob2), ow = get_arg(args::ow);
    constexpr uint32_t oshb1 = get_arg(args::oshb1), oshb2 = get_arg(args::oshb2);
    constexpr uint32_t out_row_src = get_arg(args::out_row_src);
    constexpr uint32_t s_w = get_arg(args::s_w);
    constexpr uint32_t tile_rows = get_arg(args::tile_rows);
    constexpr uint32_t faces_per_row = get_arg(args::faces_per_row);
    constexpr uint32_t face_row_bytes = get_arg(args::face_row_bytes);
    constexpr auto face_off = permute::face_row_offset<
        get_arg(args::face_rows), faces_per_row, get_arg(args::face_bytes), face_row_bytes>;

    static_assert(scatter || write_block > 0, "TileSlabTranspose writes whole tiles in explicit ops");
    if constexpr (!scatter) {
        // The output's H is w: the transposed M tile is the output tile (.., .., wt, qt), written whole in explicit
        // ops (as TileTranspose).
        Odometer4 od[slots];
        for (uint32_t j = 0; j < slots; ++j) {
            od[j] = Odometer4(get_arg(args::mg1), get_arg(args::mg2), get_arg(args::mg3));  // (b1, b2, wt, qt)
            od[j].seek(unit_start + thread + j * W);
        }
        auto page_at = [&](uint32_t j) {
            const uint32_t page = (od[j].c0 >> oshb1) * ob1 + (od[j].c1 >> oshb2) * ob2 + od[j].c3 + od[j].c2 * ow;
            od[j].advance(unit_stride);
            return page;
        };
        write_pages_blocked<write_block, slots>(
            ring, noc, acc, user_txn, permute::lane_counts<slots>(thread, W, unit_stride, num_units), page_at);
    } else {
        Odometer4 unit(get_arg(args::mg1), get_arg(args::mg2), get_arg(args::mg3));  // (b1, b2, wt, qt)
        unit.seek(unit_start + thread);
        for (uint32_t i = thread; i < num_units; i += W) {
            const uint32_t base = (unit.c0 >> oshb1) * ob1 + (unit.c1 >> oshb2) * ob2 + unit.c3;
            // Transposed row c is output row w = 32 wt + c; it lands at row (H coordinate % 32) of its tile.
            const uint32_t row_out = (out_row_src == 1 ? unit.c0 : unit.c1) % tile_rows;
            const uint32_t w0 = unit.c2 * tile_rows;
            const uint32_t valid = min_u32(tile_rows, s_w - w0);
            ring.wait_front(1);
            for (uint32_t c = 0; c < valid; ++c) {
                for (uint32_t f = 0; f < faces_per_row; ++f) {
                    noc.async_write<NocOptions::TXN_ID>(
                        ring, acc, face_row_bytes,
                        {.offset_bytes = face_off(c, f)},
                        {.page_id = base + (w0 + c) * ow, .offset_bytes = face_off(row_out, f)}, user_txn);
                }
            }
            noc.async_writes_flushed<NocOptions::TXN_ID>(user_txn);  // the entry's bytes have left L1
            ring.pop_front(1);
            unit.advance(W);
        }
        noc.async_write_barrier<NocOptions::TXN_ID>(user_txn);  // every write landed before the kernel ends
    }
    noc_async_write_set_trid(0, noc.get_noc_id());
#endif
}
