// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// permute reader: the load operation of each regime.
//
//   PageCopy / TileTranspose   load_page / load_m_tiles: output page j <- input page src(j) = sum_k og_k * ss_k
//                              (explicit sync: ops of up to read_block entries on one tile counter, each
//                              reserve, read_block tagged reads, one barrier, push; read_block = 0 is implicit sync,
//                              one tagged read per entry with DM0's interrupt handler posting credits, kept for
//                              PageCopy of row-major pages in DRAM only, where explicit ops measured slower)
//   TileRowGather              gather_tile: up to 32 input tile-rows, 2 face-row reads each, into one entry
//                              (explicit sync: reserve, reads tagged trid 0, barrier, push)
//   RowTranspose               load_stripe: up to 32 input row chunks into one stripe entry (explicit sync)
//   TileSlabTranspose          load_m_tiles: a whole input tile (explicit ops, as TileTranspose) or, when q is
//                              not H, the M tile's q rows gathered by face rows (explicit)
//
// Dealing (STRIDED rings): hart p of R takes this cluster's units p, p+R, ... For RowTranspose, whose unit is
// one entry here but several on the writer's side, every NEO takes `rounds` stripes: hart p feeds NEOs
// p, p+R, ... one stripe each per round, and a NEO without a unit in the last round gets NEO 0's again.
// RowTranspose's units are (b1, k, b2, i): the w-chunk k outside the inner slab dim, so that the stripes a
// cluster reads at one time are consecutive slabs, as they are when W is one chunk. With the chunk innermost,
// cutting W gave erratic timings on YOLOv8l's stem permute, (1,16,640,640) dims (0,2,3,1). The reading of it: a
// slab's chunks are pages of one DRAM bank there, and a round of them put every reader hart of the grid on that
// bank at once.
//
// Transaction ids: hart t tags its explicit-sync transfers reader_trid_base + reader_trid_step * t, from
// the host (`transaction_ids`). A cluster keeps ONE count of outstanding transfers per id for all of its
// data-movement harts, reads and writes alike, so with every hart on one id a stripe's read barrier also waited
// for the other harts' reads and for the cluster's writes to be acknowledged.
//
// Explicit whole-page ops: an implicit-sync ring costs DM0 a set-up per hart on it before the kernels start and a
// credit post per transfer. Explicit ops of 4 entries with one barrier each measured faster on YOLOv8's tile-layout
// calls, and faster than ops of 1, of 2 and of 8 entries.
//
// Raw dataflow API: no kernel-lib helper expresses a page-index remap, a row-chunk stripe or a face-row
// gather, nor an explicit-sync block of whole pages dealt per tile counter.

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

// Explicit whole-page reads in ops of up to K entries, slot by slot (permute_common.hpp, Lanes). page_at(j) returns
// the input page of slot j's next unit and moves slot j on.
template <uint32_t K, uint32_t SLOTS, typename Ring, typename Acc, typename PageAt>
inline void read_pages_blocked(
    Ring& ring, const Noc& noc, const Acc& acc, const NocOptVals& txn, const Lanes& lanes, PageAt&& page_at) {
    const uint32_t entry = ring.get_entry_size();
    const uint32_t stride = ring.get_stride_size();
    for (uint32_t done = 0;; done += K) {
        for (uint32_t j = 0; j < SLOTS; ++j) {
            if (lanes.cnt[j] <= done) {
                return;
            }
            const uint32_t m = min_u32(K, lanes.cnt[j] - done);
            ring.reserve_back(m);
            for (uint32_t i = 0; i < m; ++i) {
                noc.async_read<NocOptions::TXN_ID>(
                    acc, ring, entry, {.page_id = page_at(j)}, {.offset_bytes = i * stride}, txn);
            }
            noc.async_read_barrier<NocOptions::TXN_ID>(txn);
            ring.push_back(m);
        }
    }
}

void kernel_main() {
    const uint32_t unit_start = get_arg(args::unit_start);
    const uint32_t num_units = get_arg(args::num_units);
    // The plan's counts, not get_num_threads(): were a thread not to run, its units would be missing.
    constexpr uint32_t R = get_arg(args::reader_threads);
    [[maybe_unused]] constexpr uint32_t C = get_arg(args::compute_threads);

    const uint32_t thread = get_my_thread_id();
    // Within the ids user kernels own, [0, USER_TXN_ID_MAX] (the host checks); a step of 0 folds to a constant.
    [[maybe_unused]] const NocOptVals user_txn = {
        .trid = get_arg(args::reader_trid_base) + get_arg(args::reader_trid_step) * thread};
    DataflowBuffer ring(dfb::reader_out);
    Noc noc;
    const auto acc = TensorAccessor(tensor::input);
    // Explicit whole-page ops: a hart feeds C / R NEOs (on a DM -> DM ring, its writer hart), each taking
    // every C-th (R-th) unit of the cluster.
    [[maybe_unused]] constexpr uint32_t read_block = get_arg(args::read_block);
    [[maybe_unused]] constexpr uint32_t slots = C == 0 ? 1 : C / R;
    [[maybe_unused]] constexpr uint32_t unit_stride = C == 0 ? R : C;

#if PERMUTE_REGIME == PERMUTE_PAGE_COPY || PERMUTE_REGIME == PERMUTE_TILE_TRANSPOSE
    constexpr uint32_t ss0 = get_arg(args::ss0), ss1 = get_arg(args::ss1);
    constexpr uint32_t ss2 = get_arg(args::ss2), ss3 = get_arg(args::ss3);
    if constexpr (read_block == 0) {
        Odometer4 og(get_arg(args::og1), get_arg(args::og2), get_arg(args::og3));
        og.seek(unit_start + thread);
        for (uint32_t i = thread; i < num_units; i += R) {
            const uint32_t src = og.c0 * ss0 + og.c1 * ss1 + og.c2 * ss2 + og.c3 * ss3;
            noc.async_read<NocOptions::TXN_ID>(acc, ring, {.page_id = src}, {});
            og.advance(R);
        }
    } else {
        Odometer4 od[slots];
        for (uint32_t j = 0; j < slots; ++j) {
            od[j] = Odometer4(get_arg(args::og1), get_arg(args::og2), get_arg(args::og3));
            od[j].seek(unit_start + thread + j * R);
        }
        auto page_at = [&](uint32_t j) {
            const uint32_t src = od[j].c0 * ss0 + od[j].c1 * ss1 + od[j].c2 * ss2 + od[j].c3 * ss3;
            od[j].advance(unit_stride);
            return src;
        };
        read_pages_blocked<read_block, slots>(
            ring, noc, acc, user_txn, permute::lane_counts<slots>(thread, R, unit_stride, num_units), page_at);
    }
    // Hand the hart back with transaction id 0 in its tag register.
    noc_async_read_set_trid(0, noc.get_noc_id());

#elif PERMUTE_REGIME == PERMUTE_TILE_ROW_GATHER
    constexpr uint32_t a0 = get_arg(args::a0), a1 = get_arg(args::a1);
    constexpr uint32_t sh0 = get_arg(args::sh0), sh1 = get_arg(args::sh1);
    constexpr uint32_t row_dim = get_arg(args::row_dim);
    constexpr uint32_t hs = get_arg(args::hs);
    constexpr uint32_t o2 = get_arg(args::o2);
    constexpr uint32_t tile_rows = get_arg(args::tile_rows);
    constexpr uint32_t faces_per_row = get_arg(args::faces_per_row);
    constexpr uint32_t face_row_bytes = get_arg(args::face_row_bytes);
    constexpr auto face_off = permute::face_row_offset<
        get_arg(args::face_rows), faces_per_row, get_arg(args::face_bytes), face_row_bytes>;

    Odometer4 og(get_arg(args::og1), get_arg(args::og2), get_arg(args::og3));
    og.seek(unit_start + thread);
    for (uint32_t i = thread; i < num_units; i += R) {
        // Output tile (o0, o1, ht', wt): its rows are output rows h' = ht' * 32 + r' of input dim p[2].
        const uint32_t base = (og.c0 >> sh0) * a0 + (og.c1 >> sh1) * a1 + og.c3;
        const uint32_t row_in = (row_dim == 0 ? og.c0 : og.c1) % tile_rows;
        const uint32_t h0 = og.c2 * tile_rows;
        const uint32_t valid = min_u32(tile_rows, o2 - h0);
        ring.reserve_back(1);
        for (uint32_t r = 0; r < valid; ++r) {
            const uint32_t src_tile = base + (h0 + r) * hs;
            for (uint32_t f = 0; f < faces_per_row; ++f) {
                noc.async_read<NocOptions::TXN_ID>(
                    acc, ring, face_row_bytes,
                    {.page_id = src_tile, .offset_bytes = face_off(row_in, f)},
                    {.offset_bytes = face_off(r, f)}, user_txn);
            }
        }
        noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
        ring.push_back(1);
        og.advance(R);
    }
    noc_async_read_set_trid(0, noc.get_noc_id());

#elif PERMUTE_REGIME == PERMUTE_ROW_TRANSPOSE
    constexpr uint32_t ib1 = get_arg(args::ib1), ib2 = get_arg(args::ib2), iq = get_arg(args::iq);
    constexpr uint32_t s_q = get_arg(args::s_q), s_w = get_arg(args::s_w);
    constexpr uint32_t swt = get_arg(args::stripe_width_tiles);
    constexpr uint32_t stripe_rows = get_arg(args::stripe_rows);
    constexpr uint32_t tile_cols = get_arg(args::tile_cols);
    constexpr uint32_t elem = get_arg(args::elem_bytes);
    constexpr uint32_t stripe_cols = swt * tile_cols;
    constexpr uint32_t stripe_row_bytes = stripe_cols * elem;
    constexpr uint32_t group = C / R;  // NEOs this hart feeds

    Odometer4 unit(get_arg(args::mg1), get_arg(args::mg2), get_arg(args::mg3));  // (b1, k, b2, i)
    const uint32_t rounds = (num_units + C - 1) / C;
    for (uint32_t round = 0; round < rounds; ++round) {
        for (uint32_t j = 0; j < group; ++j) {
            const uint32_t neo = thread + j * R;
            const uint32_t local = round * C + neo;
            unit.seek(unit_start + (local < num_units ? local : round * C));
            const uint32_t w0 = unit.c1 * stripe_cols;
            const uint32_t q0 = unit.c3 * stripe_rows;
            const uint32_t chunk_bytes = min_u32(stripe_cols, s_w - w0) * elem;
            const uint32_t valid_rows = min_u32(stripe_rows, s_q - q0);
            const uint32_t first_page = unit.c0 * ib1 + unit.c2 * ib2 + q0 * iq;
            // Rows past `valid_rows` keep stale bytes: they become output columns past S_q, never written.
            ring.reserve_back(1);
            for (uint32_t r = 0; r < valid_rows; ++r) {
                noc.async_read<NocOptions::TXN_ID>(
                    acc, ring, chunk_bytes,
                    {.page_id = first_page + r * iq, .offset_bytes = w0 * elem},
                    {.offset_bytes = r * stripe_row_bytes}, user_txn);
            }
            noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
            ring.push_back(1);
        }
    }
    noc_async_read_set_trid(0, noc.get_noc_id());

#elif PERMUTE_REGIME == PERMUTE_TILE_SLAB_TRANSPOSE
    constexpr bool gather = get_arg(args::gather);
    constexpr uint32_t ib1 = get_arg(args::ib1), ib2 = get_arg(args::ib2), iq = get_arg(args::iq);
    constexpr uint32_t shb1 = get_arg(args::shb1), shb2 = get_arg(args::shb2);
    constexpr uint32_t in_row_src = get_arg(args::in_row_src);
    constexpr uint32_t s_q = get_arg(args::s_q);
    constexpr uint32_t tile_rows = get_arg(args::tile_rows);
    constexpr uint32_t faces_per_row = get_arg(args::faces_per_row);
    constexpr uint32_t face_row_bytes = get_arg(args::face_row_bytes);
    constexpr auto face_off = permute::face_row_offset<
        get_arg(args::face_rows), faces_per_row, get_arg(args::face_bytes), face_row_bytes>;

    static_assert(gather || read_block > 0, "TileSlabTranspose reads whole tiles in explicit ops");
    if constexpr (!gather) {
        // q is H: the M tile is the input tile (b1, b2, qt, wt), read whole in explicit ops (as TileTranspose).
        Odometer4 od[slots];
        for (uint32_t j = 0; j < slots; ++j) {
            od[j] = Odometer4(get_arg(args::mg1), get_arg(args::mg2), get_arg(args::mg3));  // (b1, b2, wt, qt)
            od[j].seek(unit_start + thread + j * R);
        }
        auto page_at = [&](uint32_t j) {
            const uint32_t src = (od[j].c0 >> shb1) * ib1 + (od[j].c1 >> shb2) * ib2 + od[j].c2 + od[j].c3 * iq;
            od[j].advance(unit_stride);
            return src;
        };
        read_pages_blocked<read_block, slots>(
            ring, noc, acc, user_txn, permute::lane_counts<slots>(thread, R, unit_stride, num_units), page_at);
    } else {
        // q is a leading dim: M-tile row r is row (H coordinate % 32) of the input tile at q = q0 + r.
        Odometer4 unit(get_arg(args::mg1), get_arg(args::mg2), get_arg(args::mg3));  // (b1, b2, wt, qt)
        unit.seek(unit_start + thread);
        for (uint32_t i = thread; i < num_units; i += R) {
            const uint32_t base = (unit.c0 >> shb1) * ib1 + (unit.c1 >> shb2) * ib2 + unit.c2;
            const uint32_t q0 = unit.c3 * tile_rows;
            const uint32_t row_in = (in_row_src == 1 ? unit.c0 : unit.c1) % tile_rows;
            const uint32_t valid = min_u32(tile_rows, s_q - q0);
            ring.reserve_back(1);
            for (uint32_t r = 0; r < valid; ++r) {
                for (uint32_t f = 0; f < faces_per_row; ++f) {
                    noc.async_read<NocOptions::TXN_ID>(
                        acc, ring, face_row_bytes,
                        {.page_id = base + (q0 + r) * iq, .offset_bytes = face_off(row_in, f)},
                        {.offset_bytes = face_off(r, f)}, user_txn);
                }
            }
            noc.async_read_barrier<NocOptions::TXN_ID>(user_txn);
            ring.push_back(1);
            unit.advance(R);
        }
    }
    noc_async_read_set_trid(0, noc.get_noc_id());
#endif
}
