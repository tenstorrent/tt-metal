// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// add reader (load_block): this cluster's contiguous page range [start_id, start_id + num_tiles) of a and b
// into cb_a_tiles / cb_b_tiles. Reader hart r of R takes cluster-local tiles r, r+R, ... (STRIDED rings: a
// hart's turn always lands on the same NEOs because R divides C).
//
// Explicit sync on the stream: groups of the NEO's handshake quantum read on
// user transaction ids and posted by this thread as they land (add_stream_dm.hpp). Other regimes
// say their own protocol below. TensorAccessor resolves DRAM and L1 interleaved pages alike.
//
// ADD_BROADCAST (regime broadcast_resident_operand, add_broadcast.hpp): tensor a is the operand of the larger role
// (the host binds them swapped when the caller's order is the other one). Per block of the walk: a ROW operand's
// slice of its row (chunk_tiles pages) or a SCALAR operand's tile (C entries, one per NEO), once, into its ring,
// where the NEOs hold it for the whole block; then per tile-row a FULL operand's chunk_tiles pages or a COL
// operand's column tile (C entries, one per NEO). Reader hart r of R takes the entries r, r+R, ... of each;
// chunk_tiles is a multiple of C, so of R, and a hart's column set is the same in every row.
//
// Split readers (host knob split_readers): the host builds this file twice, as kernel "reader_a" with
// ADD_READ_A_ONLY (producer of cb_a_tiles only) and as kernel "reader_b" with ADD_READ_B_ONLY (producer of
// cb_b_tiles only), each with R threads, so each ring keeps one producer kernel and a hart issues one read per
// tile instead of two. Without either define the kernel reads both operands, as above.
//
// ADD_SHARDED (regime sharded_in_place, always split readers): the cluster's block is its whole shard, num_tiles
// tiles (add_shard.hpp). With ADD_A_BORROWED / ADD_B_BORROWED the operand's ring is its resident shard and this
// kernel (one thread) only credits it: no NoC transfer, explicit sync (the host opts the ring out of implicit
// sync). With ADD_A_BATCHED / ADD_B_BATCHED (host knob IN_PLACE_BATCH_STREAM) one explicit-sync thread reads the
// whole shard of the operand through its accessor into the fresh ring in one batch (add_shard::read_batched).
// Otherwise hart r of R reads the shard tiles r, r+R, ... of the cluster's shard position through the accessor,
// implicit sync as above.
//
// ADD_B_NUMBER with ADD_READ_B_ONLY (regime number_operand, kernel reader_b, one thread): b is a Python number, no
// tensor. This kernel builds one tile per NEO in cb_b_tiles itself (load_block of b): reserve, one store of the
// host's word b_bits at element [0][0] (the number rounded to the operands' format: float32 bits, or a bfloat16 in the
// low half with element [0][1] zero), flush that DM cache line to L1 so the NEO's unpacker sees it, push. Explicit sync
// (the host lists cb_b_tiles in this kernel's disable_dfb_implicit_sync_for); the kernel issues no NoC transfer at all.
// The NEO holds the tile for its one block and reads element [0][0] alone: the FPU's BroadcastDim::Scalar and the
// vector unit's scalar spread (row 0 into D2, then column 0 of D2) never read another element, so the rest of the
// entry is left as it is, not zeroed (zeroing it by the NoC first would stand, serial on this one thread, before the
// NEOs could start).

// ADD_B_ROW_VALID with ADD_BROADCAST and ADD_READ_B_ONLY (kernel reader_b, a ROW b not held across images, host
// b_row_valid()): the slice's pages read as row 0 of faces 0 and 1 alone, explicit sync (add_row_valid.hpp).

// ADD_B_MCAST with ADD_BROADCAST and ADD_READ_B_ONLY (kernel reader_b, one thread; host knob
// B_MCAST, off by default): a ROW b slice shared by a group of clusters, each with one block. The group's first cluster
// reads the slice from DRAM into the first slots of its fresh cb_b_tiles (explicit sync, reads tagged trid 0) and
// multicasts it to the same slots of the group's other clusters (MCAST_ARRAY_ARGS(b_mcast): the kernel library's
// sender(noc).send() / receiver(noc).receive(), receivers signal ready first); every cluster then posts the slots
// to its NEOs. Slower than every cluster reading its own slice on the shapes tried, hence off.

// ADD_VALID_ROWS (regime valid_rows, always split readers, R = C; add_valid_rows.hpp): every tile page holds h <= 16
// valid rows; hart r gathers the two h-row pieces (faces 0 and 1) of P pages per ring entry (a pseudo-tile) for NEO
// r, explicit sync (the host lists the ring in disable_dfb_implicit_sync_for), every read tagged with a user trid.

// ADD_TILIZE (regime row_major_tilize, always split readers; add_tilize.hpp): one operand is row-major beside a tile
// one. The unit is a chunk of one tile-row, tz_cw tiles wide; round q of the cluster's rounds gives unit
// q*C + t to NEO t (the call's last unit again where the last round runs out). The kernel of the row-major operand
// (ADD_ROWS_READER, explicit sync, listed in its disable_dfb_implicit_sync_for) fills one entry of cb_X_rows per unit:
// the unit's 32 rows of tz_cw*32 elements, in row-major order, each gathered from the operand's pages (a whole row, or
// each shard's piece of it) at any byte offset, every read tagged with the user transaction id 0, one barrier per
// entry; an entry with padding (the last tile-row of an image, the last chunk of a short row) is zeroed first by the
// DM engine. Hart r of R fills the units of NEOs r, r+R, ... (push_back steps to the next NEO). The kernel of the tile
// operand reads the unit's tz_cw tiles, tile j of NEO t as entry j*C + t of the round, implicit sync. Or both
// operands are row-major (two ADD_ROWS_READER kernels), each broadcast over rows and leading dims by its gather's
// addresses (row_span, ImageWalk), a column operand (ADD_COL_A / ADD_COL_B) one element per row; or a row-major a
// beside a number b, whose reader_b is the number filler below (ADD_FILLS_B_NUMBER: one tile per NEO, held for the
// whole share). With ADD_ROWS_DIRECT (no column operand: the NEO adds pseudo-tiles, add_tilize.hpp Slots) the rows go
// straight into the cb_X_tiles entries, cw per unit; otherwise into one cb_X_rows entry per unit, which the NEO
// tilizes.

#include <type_traits>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#if defined(ADD_BROADCAST)
#include "add_broadcast.hpp"
#if defined(ADD_B_ROW_VALID) && defined(ADD_READ_B_ONLY)
#include "add_row_valid.hpp"
#endif
#endif
#if defined(ADD_SHARDED)
#include "add_shard.hpp"
#endif
#if defined(ADD_VALID_ROWS)
#include "add_valid_rows.hpp"
#endif
#if defined(ADD_TILIZE)
#include "add_broadcast.hpp"  // ImageWalk: the leading-dim broadcast of a row-major operand
#include "add_tilize.hpp"
#endif
#if defined(ADD_B_NUMBER) && defined(ADD_READ_B_ONLY)
#define ADD_FILLS_B_NUMBER 1
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
#if defined(ADD_NUMBER_EDGE)
#include "add_number_edge.hpp"
#endif
#endif
#if defined(ADD_B_MCAST) && defined(ADD_BROADCAST) && defined(ADD_READ_B_ONLY)
#define ADD_FILLS_B_MCAST 1
#include "add_mcast_args.hpp"
#endif
// Regimes interleaved_stream and number_operand (reader_a, or the one reader of both): the stream branch at the end.
#if !defined(ADD_TILIZE) && !defined(ADD_FILLS_B_NUMBER) && !defined(ADD_FILLS_B_MCAST) && !defined(ADD_BROADCAST) && \
    !defined(ADD_SHARDED) && !defined(ADD_VALID_ROWS)
#define ADD_STREAM 1
#include "add_stream_dm.hpp"
#endif
// walk_stream_reader: the walk's FULL operands read with explicit sync, polled (add_walk_dm.hpp). The host
// defines ADD_WALK_POLL_A / ADD_WALK_POLL_B for the operands whose ring it lists in disable_dfb_implicit_sync_for.
#if defined(ADD_BROADCAST) && defined(ADD_WALK_POLL_A) && !defined(ADD_READ_B_ONLY) && !defined(ADD_ROWS_READER)
#define ADD_POLLS_A 1
#endif
#if defined(ADD_BROADCAST) && defined(ADD_WALK_POLL_B) && !defined(ADD_READ_A_ONLY) && !defined(ADD_FILLS_B_NUMBER) && \
    !defined(ADD_FILLS_B_MCAST) && !defined(ADD_ROWS_READER)
#define ADD_POLLS_B 1
#endif
#if defined(ADD_POLLS_A) || defined(ADD_POLLS_B)
#include "add_walk_dm.hpp"
#endif

void kernel_main() {
    constexpr uint32_t R = get_arg(args::reader_threads);

#if !defined(ADD_READ_B_ONLY) && !defined(ADD_ROWS_READER)
#define ADD_READS_A 1
#if !defined(ADD_STREAM)
#if !defined(ADD_POLLS_A)
    DataflowBuffer cb_a_tiles(dfb::cb_a_tiles);
#endif
    [[maybe_unused]] const auto acc_a = TensorAccessor(tensor::a);
#endif
#endif
#if !defined(ADD_READ_A_ONLY) && !defined(ADD_FILLS_B_NUMBER) && !defined(ADD_FILLS_B_MCAST) && !defined(ADD_ROWS_READER)
#define ADD_READS_B 1
#if !defined(ADD_STREAM)
#if !defined(ADD_POLLS_B)
    DataflowBuffer cb_b_tiles(dfb::cb_b_tiles);
#endif
    [[maybe_unused]] const auto acc_b = TensorAccessor(tensor::b);
#endif
#endif
    Noc noc;
    [[maybe_unused]] const uint32_t r = get_my_thread_id();

#if defined(ADD_TILIZE) && !defined(ADD_FILLS_B_NUMBER)
    constexpr uint32_t C = get_arg(args::compute_threads);
    const add_tilize::Units units{
        get_arg(args::tz_units), get_arg(args::tz_chunks), get_arg(args::tz_cw), get_arg(args::tz_Ht),
        get_arg(args::tz_Wt)};
#if defined(ADD_ROWS_READER)
    // load_block of a row-major operand: one cb_X_rows entry per unit, its image through the operand's walk
#if defined(ADD_READ_A_ONLY)
#if defined(ADD_ROWS_DIRECT)
    DataflowBuffer cb_rows(dfb::cb_a_tiles);  // pseudo-tiles, added as they are (add_tilize.hpp, Slots)
#else
    DataflowBuffer cb_rows(dfb::cb_a_rows);
#endif
    const auto acc_rows = TensorAccessor(tensor::a);
    ADD_IMAGE_WALK(walk, a);
    const add_tilize::RowGeometry geo{
        get_arg(args::tz_H),
        get_arg(args::tz_W),
        get_arg(args::tz_a_page_elems),
        get_arg(args::tz_elem_bytes),
        get_arg(args::tz_a_H),
        get_arg(args::tz_a_W)};
#if defined(ADD_COL_A)
    constexpr bool col = true;
#else
    constexpr bool col = false;
#endif
#else
#if defined(ADD_ROWS_DIRECT)
    DataflowBuffer cb_rows(dfb::cb_b_tiles);
#else
    DataflowBuffer cb_rows(dfb::cb_b_rows);
#endif
    const auto acc_rows = TensorAccessor(tensor::b);
    ADD_IMAGE_WALK(walk, b);
    const add_tilize::RowGeometry geo{
        get_arg(args::tz_H),
        get_arg(args::tz_W),
        get_arg(args::tz_b_page_elems),
        get_arg(args::tz_elem_bytes),
        get_arg(args::tz_b_H),
        get_arg(args::tz_b_W)};
#if defined(ADD_COL_B)
    constexpr bool col = true;
#else
    constexpr bool col = false;
#endif
#endif
#if defined(ADD_ROWS_DIRECT)
    const uint32_t tile_bytes = cb_rows.get_entry_size();
#else
    constexpr uint32_t tile_bytes = 0;  // one cb_X_rows entry per unit, tilized by the NEO
#endif
#if defined(ADD_ROWS_DIRECT)
    constexpr bool direct = true;
#else
    constexpr bool direct = false;
#endif
    add_tilize::read_rows<col, direct>(
        noc,
        cb_rows,
        acc_rows,
        units,
        geo,
        walk,
        get_arg(args::start_round),
        get_arg(args::num_rounds),
        C,
        r,
        R,
        tile_bytes,
        get_arg(args::tz_push),
        add_tilize::BankRuns{get_arg(args::tz_banks), get_arg(args::tz_pages)});
#else
    // load_block of the tile operand: the unit's tiles, j-major over the round's NEOs
    add_tilize::for_each_tile(
        units, get_arg(args::start_round), get_arg(args::num_rounds), C, r, R, [&](uint32_t page) {
#if defined(ADD_READS_A)
            noc.async_read<NocOptions::TXN_ID>(acc_a, cb_a_tiles, {.page_id = page}, {});
#else
            noc.async_read<NocOptions::TXN_ID>(acc_b, cb_b_tiles, {.page_id = page}, {});
#endif
        });
#endif
#elif defined(ADD_FILLS_B_NUMBER)
    // load_block of b: one number tile per NEO (this hart's NEOs r, r+R, ...: push_back steps to the next counter)
    DataflowBuffer cb_b_tiles(dfb::cb_b_tiles);
    constexpr uint32_t C = get_arg(args::compute_threads);
    const uint32_t b_bits = get_arg(args::b_bits);
#if defined(ADD_NUMBER_EDGE)
    // beside an MX result with an edge (add_number_edge.hpp): every NEO gets its edge_b_tiles tiles in
    // order, the scalar tile, then the row and column tiles, only the lanes the broadcasts read written (and only
    // those of the tiles this call's edges use). push_back steps to the next NEO, so the kind is the outer loop.
    const uint32_t elem_bytes = get_arg(args::b_elem_bytes);
    const uint32_t wr = get_arg(args::edge_wr);
    const uint32_t hr = get_arg(args::edge_hr);
    const uint32_t kinds = get_arg(args::edge_b_tiles);
#else
    constexpr uint32_t kinds = 1;
#endif
    for (uint32_t kind = 0; kind < kinds; ++kind) {
        for (uint32_t k = r; k < C; k += R) {
            cb_b_tiles.reserve_back(1);
            const uint32_t addr = cb_b_tiles.get_write_ptr();
            [[maybe_unused]] uint32_t written = sizeof(uint32_t);
            if (kind == 0) {
                dataflow_kernel_lib::addr_to_l1_ptr(addr)[0] = b_bits;
            }
#if defined(ADD_NUMBER_EDGE)
            else {
                // only the tiles of the edges this call has (a tile no run reads is still posted, unwritten)
                written = add_edge::write_lanes(addr, kind, b_bits, elem_bytes, wr, hr);
            }
#endif
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
            if (written) {
                flush_l2_cache_range(addr, written);  // DM stores land in the DM cache, the unpacker reads L1
            }
#endif
            cb_b_tiles.push_back(1);
        }
    }
#elif defined(ADD_FILLS_B_MCAST)
    // load_block of b, ADD_B_MCAST (one thread, explicit sync): the cluster's one block's row slice of
    // chunk_tiles tiles. The ring is fresh (one block per cluster, the host's mcast_groups()), so the slice takes its
    // first chunk_tiles slots, contiguous in L1 (STRIDED: slot j is NEO j % C's), at the same address on every
    // cluster of the program. The group's sender reads it from DRAM and multicasts it there; a receiver signals ready
    // and waits for it. Then each posts the slots to its NEOs, one entry at a time (push_back steps to the next NEO).
    DataflowBuffer cb_b_tiles(dfb::cb_b_tiles);
    const auto acc_b = TensorAccessor(tensor::b);
    constexpr auto b_mcast = MCAST_ARRAY_ARGS(b_mcast);
    const uint32_t Ht = get_arg(args::Ht);
    const uint32_t Wt = get_arg(args::Wt);
    const uint32_t chunk_tiles = get_arg(args::chunk_tiles);
    const uint32_t page_bytes = get_arg(args::b_page_bytes);
    ADD_IMAGE_WALK(b_walk, b);
    noc_async_write_set_trid(0, noc.get_noc_id());  // the multicast's untagged writes take tag 0, as the reads
    add_broadcast::for_each_block(
        get_arg(args::start_unit),
        get_arg(args::num_units),
        Ht,
        get_arg(args::n_chunks),
        chunk_tiles,
        ADD_RES_ROWS(),
        [&](const add_broadcast::Block& blk) {
            cb_b_tiles.reserve_back(1);
            uint32_t slice = cb_b_tiles.get_write_ptr();
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
            if (slice >= MEM_L1_UNCACHED_BASE) {
                slice -= MEM_L1_UNCACHED_BASE;  // the NoC addresses the cached view of L1
            }
#endif
            if (b_mcast.should_send(0)) {
                const uint32_t b_img = b_walk.operand_image(blk.image);
                const uint32_t page = add_broadcast::operand_page<add_broadcast::ROW>(b_img, 0, blk.col0, Ht, Wt);
                for (uint32_t j = 0; j < chunk_tiles; ++j) {
                    noc.async_read<NocOptions::TXN_ID>(
                        acc_b,
                        CoreLocalMem<uint32_t>(slice + j * page_bytes),
                        page_bytes,
                        {.page_id = page + j},
                        {},
                        {.trid = 0});
                }
                noc.async_read_barrier<NocOptions::TXN_ID>({.trid = 0});
                b_mcast.sender(noc).send(slice, slice, chunk_tiles * page_bytes);
            } else {
                b_mcast.receiver(noc).receive(0);
            }
            for (uint32_t j = 0; j < chunk_tiles; ++j) {
                cb_b_tiles.reserve_back(1);
                cb_b_tiles.push_back(1);
            }
        });
    noc_async_write_set_trid(0, noc.get_noc_id());
#elif defined(ADD_BROADCAST)
    constexpr uint32_t C = get_arg(args::compute_threads);
    [[maybe_unused]] constexpr uint32_t a_role = get_arg(args::a_role);
    [[maybe_unused]] constexpr uint32_t b_role = get_arg(args::b_role);
    const uint32_t Ht = get_arg(args::Ht);
    const uint32_t Wt = get_arg(args::Wt);
    const uint32_t chunk_tiles = get_arg(args::chunk_tiles);
#if defined(ADD_READS_A)
    ADD_IMAGE_WALK(a_walk, a);
#endif
#if defined(ADD_READS_B)
    ADD_IMAGE_WALK(b_walk, b);
#endif
#if defined(ADD_B_ROW_VALID) && defined(ADD_READ_B_ONLY)
    // a ROW b's slice read as row 0 of each page, explicit sync (add_row_valid.hpp)
    add_rv::RowSlice<R, C> b_rows(
        dfb::cb_b_tiles, get_arg(args::b_rv_piece), get_arg(args::b_rv_face), r, noc.get_noc_id());
#endif
    // One operand's entries for result tile-row h of a block: a FULL operand's chunk_tiles tiles (hart r takes
    // r, r+R, ...), a COL operand's column tile once per NEO (C entries, hart r takes copies r, r+R, ...).
    // A ROW operand's slice and a SCALAR operand's tile are per block (row_slice below).
    [[maybe_unused]] auto read_row = [&](auto& ring, const auto& acc, auto role_c, uint32_t img, uint32_t h, uint32_t col0) {
        constexpr uint32_t role = decltype(role_c)::value;
        if constexpr (role == add_broadcast::FULL) {
            const uint32_t page = add_broadcast::operand_page<role>(img, h, col0, Ht, Wt);
            for (uint32_t j = r; j < chunk_tiles; j += R) {
                noc.async_read<NocOptions::TXN_ID>(acc, ring, {.page_id = page + j}, {});
            }
        } else if constexpr (role == add_broadcast::COL) {
            const uint32_t page = add_broadcast::operand_page<role>(img, h, 0, Ht, Wt);
            for (uint32_t k = r; k < C; k += R) {
                noc.async_read<NocOptions::TXN_ID>(acc, ring, {.page_id = page}, {});
            }
        }
    };
    [[maybe_unused]] auto row_slice = [&](auto& ring, const auto& acc, auto role_c, uint32_t img, uint32_t col0) {
        constexpr uint32_t role = decltype(role_c)::value;
        if constexpr (role == add_broadcast::ROW) {
            const uint32_t page = add_broadcast::operand_page<role>(img, 0, col0, Ht, Wt);
#if defined(ADD_B_ROW_VALID) && defined(ADD_READ_B_ONLY)
            b_rows.read(noc, acc, page, chunk_tiles);
#else
            for (uint32_t j = r; j < chunk_tiles; j += R) {
                noc.async_read<NocOptions::TXN_ID>(acc, ring, {.page_id = page + j}, {});
            }
#endif
        } else if constexpr (role == add_broadcast::SCALAR) {
            const uint32_t page = add_broadcast::operand_page<role>(img, 0, 0, Ht, Wt);
            for (uint32_t k = r; k < C; k += R) {
                noc.async_read<NocOptions::TXN_ID>(acc, ring, {.page_id = page}, {});
            }
        }
    };
    using a_role_c [[maybe_unused]] = std::integral_constant<uint32_t, a_role>;
    using b_role_c [[maybe_unused]] = std::integral_constant<uint32_t, b_role>;
#if defined(ADD_POLLS_A) || defined(ADD_POLLS_B)
#if defined(ADD_READS_A) && defined(ADD_READS_B) && !(defined(ADD_POLLS_A) && defined(ADD_POLLS_B))
#error "add: one reader of both rings polls both (two FULL operands) or neither"
#endif
    // load_block of the FULL operand(s), explicit sync, polled (add_walk_dm.hpp): per block, per tile-row, the hart's
    // rounds of G * C tiles, one group of G per counter (NEO t = r + m * R takes tiles off + t + e * C of the row); with
    // one reader of both rings (two FULL operands) a's group and b's group of the same tiles on one id, so neither ring
    // fills ahead of the other
    {
        constexpr uint32_t G = get_arg(args::read_group);
        constexpr uint32_t TCS = C / R;
        static_assert(C % R == 0, "R divides C");
#if defined(ADD_POLLS_A)
        static_assert(a_role == add_broadcast::FULL, "add: only a FULL operand is polled");
        const uint32_t trid0 = get_arg(args::read_trid_a) + r * get_arg(args::read_trid_step);
        const auto& acc0 = acc_a;
        const auto& walk0 = a_walk;
        constexpr uint32_t ring0 = dfb::cb_a_tiles;
#if defined(ADD_POLLS_B)
        static_assert(b_role == add_broadcast::FULL, "add: only a FULL operand is polled");
        constexpr bool both = true;
        const auto& acc1 = acc_b;
        constexpr uint32_t ring1 = dfb::cb_b_tiles;
#else
        constexpr bool both = false;
        const auto& acc1 = acc_a;
        constexpr uint32_t ring1 = ring0;
#endif
#else
        static_assert(b_role == add_broadcast::FULL, "add: only a FULL operand is polled");
        const uint32_t trid0 = get_arg(args::read_trid_b) + r * get_arg(args::read_trid_step);
        constexpr bool both = false;
        const auto& acc0 = acc_b;
        const auto& acc1 = acc_b;
        const auto& walk0 = b_walk;
        constexpr uint32_t ring0 = dfb::cb_b_tiles;
        constexpr uint32_t ring1 = ring0;
#endif
        add_walk::PolledReader<TCS, G, get_arg(args::read_window), get_arg(args::read_trids), get_arg(args::read_free0),
                               both, std::decay_t<decltype(acc0)>, std::decay_t<decltype(acc1)>>
            rd(noc.get_noc_id(), ring0, ring1, acc0, acc1, trid0);
        add_broadcast::for_each_block(
            get_arg(args::start_unit),
            get_arg(args::num_units),
            Ht,
            get_arg(args::n_chunks),
            chunk_tiles,
            ADD_RES_ROWS(),
            [&](const add_broadcast::Block& blk) {
                const uint32_t img0 = walk0.operand_image(blk.image);
                [[maybe_unused]] uint32_t img1 = 0;
#if defined(ADD_POLLS_A) && defined(ADD_POLLS_B)
                img1 = b_walk.operand_image(blk.image);
#endif
                for (uint32_t i = 0; i < blk.rows; ++i) {
                    const uint32_t p0 = add_broadcast::operand_page<add_broadcast::FULL>(
                        walk0.row_image(img0, i), add_broadcast::row_h(blk.ht0, i), blk.col0, Ht, Wt);
                    [[maybe_unused]] uint32_t p1 = 0;
                    if constexpr (both) {
                        p1 = add_broadcast::operand_page<add_broadcast::FULL>(img1, blk.ht0 + i, blk.col0, Ht, Wt);
                    }
                    for (uint32_t off = r; off < chunk_tiles; off += G * C) {
                        for (uint32_t m = 0; m < TCS; ++m) {
                            const uint32_t pa = p0 + off + m * R;
                            const uint32_t pb = p1 + off + m * R;
                            rd.group(
                                m, [&](uint32_t e) { return pa + e * C; }, [&](uint32_t e) { return pb + e * C; });
                        }
                    }
                }
            });
        rd.finish();
    }
#else
    add_broadcast::for_each_block(
        get_arg(args::start_unit),
        get_arg(args::num_units),
        Ht,
        get_arg(args::n_chunks),
        chunk_tiles,
        ADD_RES_ROWS(),
        [&](const add_broadcast::Block& blk) {
            // load_block: the per-block operand (b's resident row slice or scalar tile) first, then row by row the
            // streamed entries, b's column tile before a's row in each row (two FULL operands alternate tile by
            // tile): one reader kernel serving both rings never waits on a full ring whose consumer first needs the
            // other ring's next entry
#if defined(ADD_READS_A)
            const uint32_t a_img = a_walk.operand_image(blk.image);
#endif
#if defined(ADD_READS_B)
            // resident across images: b's held segment is row ht0 of its image, addressed as a ROW slice of the
            // image's tile-rows
            const uint32_t b_img = add_broadcast::RESIDENT_IMAGES ? b_walk.operand_image(blk.image) * Ht + blk.ht0
                                                                  : b_walk.operand_image(blk.image);
            row_slice(cb_b_tiles, acc_b, b_role_c{}, b_img, blk.col0);
#endif
            for (uint32_t i = 0; i < blk.rows; ++i) {
#if defined(ADD_READS_A) && defined(ADD_READS_B)
                if constexpr (a_role == add_broadcast::FULL && b_role == add_broadcast::FULL) {
                    // both streamed tile by tile (over_leading): alternate, as interleaved_stream does, so neither
                    // ring fills ahead of the NEO's other operand
                    const uint32_t pa = add_broadcast::operand_page<add_broadcast::FULL>(a_img, blk.ht0 + i, blk.col0, Ht, Wt);
                    const uint32_t pb = add_broadcast::operand_page<add_broadcast::FULL>(b_img, blk.ht0 + i, blk.col0, Ht, Wt);
                    for (uint32_t j = r; j < chunk_tiles; j += R) {
                        noc.async_read<NocOptions::TXN_ID>(acc_a, cb_a_tiles, {.page_id = pa + j}, {});
                        noc.async_read<NocOptions::TXN_ID>(acc_b, cb_b_tiles, {.page_id = pb + j}, {});
                    }
                    continue;
                }
#endif
#if defined(ADD_READS_B)
                read_row(cb_b_tiles, acc_b, b_role_c{}, b_img, blk.ht0 + i, blk.col0);
#endif
#if defined(ADD_READS_A)
                read_row(cb_a_tiles, acc_a, a_role_c{}, a_walk.row_image(a_img, i), add_broadcast::row_h(blk.ht0, i), blk.col0);
#endif
            }
        });
#endif
#elif defined(ADD_SHARDED)
    constexpr uint32_t C = get_arg(args::compute_threads);
    const uint32_t num_tiles = get_arg(args::num_tiles);
    // load_block: the whole shard, credited in place or streamed
    auto load = [&](auto& ring, const auto& acc, auto borrowed) {
        if constexpr (decltype(borrowed)::value) {
            add_shard::credit_produced(ring, num_tiles, C, R);
        } else {
            add_shard::for_each_page(
                num_tiles,
                r,
                R,
                get_arg(args::row0),
                get_arg(args::col0),
                get_arg(args::shard_cols),
                get_arg(args::Wt),
                [&](uint32_t page) { noc.async_read<NocOptions::TXN_ID>(acc, ring, {.page_id = page}, {}); });
        }
    };
    // a batched streamed ring (ADD_A_BATCHED / ADD_B_BATCHED, one explicit-sync thread): the whole shard at once
    [[maybe_unused]] auto load_batched = [&](auto& ring, const auto& acc) {
        add_shard::read_batched(
            noc,
            ring,
            acc,
            num_tiles,
            C,
            get_arg(args::row0),
            get_arg(args::col0),
            get_arg(args::shard_cols),
            get_arg(args::Wt));
    };
#if defined(ADD_READS_A)
#if defined(ADD_A_BORROWED)
    load(cb_a_tiles, acc_a, std::true_type{});
#elif defined(ADD_A_BATCHED)
    load_batched(cb_a_tiles, acc_a);
#else
    load(cb_a_tiles, acc_a, std::false_type{});
#endif
#endif
#if defined(ADD_READS_B)
#if defined(ADD_B_BORROWED)
    load(cb_b_tiles, acc_b, std::true_type{});
#elif defined(ADD_B_BATCHED)
    load_batched(cb_b_tiles, acc_b);
#else
    load(cb_b_tiles, acc_b, std::false_type{});
#endif
#endif
#elif defined(ADD_VALID_ROWS)
    // regime valid_rows (split readers, one hart per NEO): gather hart r's pseudo-tiles of the operand's valid rows
    // into its NEO's slots (add_valid_rows.hpp), explicit sync, every read tagged with a user trid
    {
        constexpr uint32_t C = get_arg(args::compute_threads);
        ADD_VR_WALK(walk, r);
#if defined(ADD_READS_A)
        add_vr::read<C, get_arg(args::vr_depth), get_arg(args::vr_inflight), get_arg(args::vr_fast) != 0,
                     get_arg(args::vr_runs_a) != 0, get_arg(args::vr_page_step_a)>(noc, cb_a_tiles, acc_a, walk);
#else
        add_vr::read<C, get_arg(args::vr_depth), get_arg(args::vr_inflight), get_arg(args::vr_fast) != 0,
                     get_arg(args::vr_runs_b) != 0, get_arg(args::vr_page_step_b)>(noc, cb_b_tiles, acc_b, walk);
#endif
    }
#else
    // load_block of the stream (interleaved_stream, number_operand): add_stream_dm.hpp, stream_read(), explicit sync
    // (the host lists the rings in this kernel's disable_dfb_implicit_sync_for), every read on a user trid.
    {
        constexpr uint32_t C = get_arg(args::compute_threads);
        const uint32_t hart = R == 1 ? 0u : r;
#if defined(ADD_READ_B_ONLY)
        const uint32_t trid0 = get_arg(args::read_trid_b) + hart * get_arg(args::read_trid_step);
#else
        const uint32_t trid0 = get_arg(args::read_trid_a) + hart * get_arg(args::read_trid_step);
#endif
#if defined(ADD_READS_A) && defined(ADD_READS_B)
        constexpr bool both = true;
        const auto acc0 = TensorAccessor(tensor::a);
        const auto acc1 = TensorAccessor(tensor::b);
        constexpr uint32_t ring0 = dfb::cb_a_tiles;
        constexpr uint32_t ring1 = dfb::cb_b_tiles;
#elif defined(ADD_READS_A)
        constexpr bool both = false;
        const auto acc0 = TensorAccessor(tensor::a);
        const auto& acc1 = acc0;
        constexpr uint32_t ring0 = dfb::cb_a_tiles;
        constexpr uint32_t ring1 = ring0;
#else
        constexpr bool both = false;
        const auto acc0 = TensorAccessor(tensor::b);
        const auto& acc1 = acc0;
        constexpr uint32_t ring0 = dfb::cb_b_tiles;
        constexpr uint32_t ring1 = ring0;
#endif
        // The cluster's tiles: where the host dealt every cluster derive_tiles tiles in row-major order over the
        // rectangle of clusters at (derive_x0, derive_y0), derive_gw wide (derive_start), from the cluster's
        // logical coordinates (firmware globals, cached) instead of two uncached runtime-arg loads before
        // the first read; else the runtime args. The first page is the cluster's index times derive_step: its
        // count on a contiguous split, 1 on the strided one (cluster k of N takes pages k, k + N, ...).
        uint32_t num_tiles, start_id;
        if constexpr (get_arg(args::derive_start) != 0) {
            num_tiles = get_arg(args::derive_tiles);
            start_id = ((get_absolute_logical_y() - get_arg(args::derive_y0)) * get_arg(args::derive_gw) +
                        (get_absolute_logical_x() - get_arg(args::derive_x0))) *
                       get_arg(args::derive_step);
        } else {
            num_tiles = get_arg(args::num_tiles);
            start_id = get_arg(args::start_id);
        }
        add_stream::stream_read<R, C, get_arg(args::read_group), get_arg(args::read_window), get_arg(args::read_trids),
                                get_arg(args::page_stride), both>(
            noc.get_noc_id(), ring0, ring1, acc0, acc1, num_tiles, start_id, trid0, hart);
    }
#endif
    // Hand the hart's sticky transaction tag back, so an untagged transfer of a program that follows (a
    // tt-metal untilize, say) is not counted for one of these rings.
    noc_async_read_set_trid(0, noc.get_noc_id());
}
