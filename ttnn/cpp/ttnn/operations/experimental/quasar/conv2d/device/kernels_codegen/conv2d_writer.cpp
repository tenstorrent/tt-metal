// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d writer: stores the output tiles the NEOs pack.
//
// Writer hart w of W drains NEOs w, w+W, ... (C/W of them) from the STRIDED ring cb_out_tiles, one tile each in
// strict rotation. NEO t packs, per unit tile-row i and per subblock s of N_sub channel tiles, its N_sub tiles in
// order; tile d of that subblock is output tile (row(t, i), col_start + s*N_sub + d), output page
// row * n_tiles + col. The rows are the reader's: NEO t's unit of round r is round*C + t, a padded slot recomputes
// the round's first unit, and a tile-row past the last repeats the last one (identical bytes stored again).
//
// The output in DRAM: implicit sync, one tagged write per ring entry, the accessor resolving each page.
// The output height-sharded in L1 (M group m's shard on the cluster of (m, 0)), cb_out_tiles BLOCKED and borrowed from
// the output (explicit sync, Conv2dCodegenProgramFactory), a block = one unit (block k from NEO k mod C, the unit
// round * C + k mod C), laid out as M group m's shard:
//   CONV2D_OUT_DIRECT (g_n = 1): the ring is the cluster's own shard and the NEOs packed each unit in place; the writer
//     returns the credits, one block (one unit) at a time, and moves no byte. Writer hart w of W returns those of
//     NEOs w, w + W, ...
//   CONV2D_OUT_RUN (with CONV2D_OUT_DIRECT; TAPS with spans): a block is a NEO's run of the cluster's tile-rows
//     (conv2d_taps_spans.hpp), block t from NEO t, packed in place; the writer returns the credit of the block of
//     every NEO that the cluster's tile-rows reach.
//   CONV2D_OUT_SHADOW (g_n > 1): a block spans the unit's M_b tile-rows across the whole C_out, and each NEO packed its
//     N_b columns at col_start. N group 0's cluster holds the shard: its NEOs packed in place, nothing to move. Another
//     N group's NEOs packed at the same offsets of its own L1 (the output's lockstep allocation, unused there): each
//     tile-row's N_b tiles are one NoC write to the same offset of the shard on (m, 0); a tile-row past the last is
//     not stored. The ring holds every unit of the call, so no slot is reused: the writes stay in flight and are
//     waited for once, at the end.
//   CONV2D_OUT_BLOCKED alone (g_n > 1 where the shard is larger than one ring, kRingCap: Plan::out_shadow): a ring of
//     its own BLOCKED by subblock, one NoC write a block (one NEO's subblock of N_sub tiles, block k from NEO k mod C):
//     its tiles are consecutive pages of one tile-row, so contiguous in the shard that holds the row, and all of the
//     cluster's rows lie in M group m's shard, whose NoC address is taken once. Every transfer with the user id 0.
//
// The native op's shards (CONV2D_OUT_NATIVE, the host's Plan::out_through_writer): the output is cut into other shards
// than the plan's clusters pack, height shards of out_shard_tile_rows tile-rows. The NEOs pack as above all the same:
// where cb_out_tiles is the cluster's shard above (CONV2D_OUT_DIRECT, CONV2D_OUT_RUN, CONV2D_OUT_SHADOW, the window in
// one block) it is a ring of the program laid out as that shard, on every cluster. This hart, the one writer, sends
// every block it takes to the output's pages before it returns the block's credit: the block's tiles are consecutive
// pages of the output (a tile-row's part, or whole tile-rows), which are contiguous inside a shard, so they go in NoC
// writes of up to out_write_tiles tiles inside one shard, each write's place resolved by the accessor (the user id 0).
// No slot of such a ring is packed twice, so the writes stay in flight and the hart waits for them once, at its end:
// the output is whole when this kernel returns, and nothing in the program reads it. A ring of the writer's own
// (CONV2D_OUT_BLOCKED alone), whose slots are packed again, is stored block by block as above, each block where the
// accessor has its tile-row.
//
// The window in place (CONV2D_WINDOW_IN_PLACE, the host's Plan::window_in_place): the program has no gather reader,
// and cb_window_rows is the cluster's own shard of the input (borrowed, window_ring_rows entries, one a tile-row). This
// hart reserves and pushes it whole before anything else, no byte moved; the NEOs unpack every window tile from it.
// Such a plan deals the cluster's output tiles to its NEOs in runs of neo_run_tiles (whole tile-rows, or cells:
// conv2d_cell_runs.hpp), and cb_out_tiles, the cluster's own shard of the output, is BLOCKED by a run (block t from
// NEO t): the NEOs packed it in place, and the writer returns the credit of the block of every NEO that the cluster's
// window_rows tile-rows reach. A plan that deals cells of a gathered window (CONV2D_WINDOW_GATHERED, the host's
// Plan::window_gathered) has the same runs and blocks, but its cb_window_rows is filled by the gather reader: this hart
// does not push it, and its cells are dealt by channel tiles (CONV2D_CELL_COLUMNS): cb_out_tiles is BLOCKED by a NEO's
// channel tiles of one tile-row, block b from NEO b mod C.
//
// TAPS with spans (CONV2D_SPANS; conv2d_taps_spans.hpp): the cluster's band is the ring cb_band, of which this hart
// is the one producer and which every NEO sees whole (ALL consumers). The band is laid out by thread: a round of it
// is one row of each NEO's input rows (the rows its run's tile-rows read), row i of NEO t's at byte
// (i * C + t) * band_row_sticks * stick_bytes of the ring, a round whole tiles. This hart reads none of it: it
// reserves the whole ring before anything else, leaves the L1 address of the ring's first entry in the word band_base,
// which it shares with the gather reader, and raises band_ready. The gather reader's threads read their NEOs' rows to
// that address (conv2d_reader.cpp), a step of band_push_rounds rounds at a time, and raise band_ready for each step
// that has landed; this hart pushes a step's rounds once every thread has raised it. Explicit sync: one reserve, a
// push a step. A NEO waits for the rounds that hold its next unit's rows, so its products start while the rest of the
// band lands. A cluster without rounds has no band: its ring is pushed as it is, for its NEOs to wait for and pop.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "api/dataflow/endpoints.h"
#include "experimental/kernel_args.h"
#ifdef CONV2D_SPANS
#include "api/scratchpad.h"
#include "api/semaphore.h"
#endif
#if defined(CONV2D_OUT_RUN) || defined(CONV2D_SPANS)
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_taps_spans.hpp"
#endif

void kernel_main() {
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t W = get_arg(args::writer_threads);
    static_assert(C % W == 0, "a writer hart serves whole NEOs");
    constexpr uint32_t group = C / W;
    constexpr uint32_t M_b = get_arg(args::unit_tile_rows);
    constexpr uint32_t m_tiles = get_arg(args::m_tiles);
    constexpr uint32_t n_tiles = get_arg(args::n_tiles);
    constexpr uint32_t N_b = get_arg(args::n_block_tiles);
    constexpr uint32_t N_sub = get_arg(args::n_subblock_tiles);
    static_assert(N_b % N_sub == 0, "a unit's channel tiles are whole subblocks");
    constexpr uint32_t num_sub = N_b / N_sub;

#ifndef CONV2D_WINDOW_IN_PLACE
    const uint32_t num_rounds = get_arg(args::num_rounds);
    const uint32_t round_start = get_arg(args::round_start);
    const uint32_t col_start = get_arg(args::col_start);
    const uint32_t w_id = get_my_thread_id();
#endif
#ifdef CONV2D_ROT
    // The cluster computes its rounds in a rotated order, round_rot first (the reader's).
    const uint32_t round_rot = get_arg(args::round_rot);
    auto rot = [&](uint32_t lr) __attribute__((always_inline)) -> uint32_t {
        return lr + round_rot < num_rounds ? lr + round_rot : lr + round_rot - num_rounds;
    };
#endif

    DataflowBuffer out(dfb::cb_out_tiles);
    Noc noc;
    const auto acc_out = TensorAccessor(tensor::output);
#ifdef CONV2D_OUT_NATIVE
    static_assert(W == 1, "one writer hart takes the ring's blocks in order and sends them");
    // The pages (tiles) of one shard of the output, and the most of them in one write (the host's).
    constexpr uint32_t native_shard_tiles = get_arg(args::out_shard_tile_rows) * n_tiles;
    constexpr uint32_t native_write_tiles = get_arg(args::out_write_tiles);
    static_assert(native_write_tiles >= 1, "a write holds a tile");
    constexpr NocOptVals native_txn = {.trid = 0};
    // `tiles` consecutive pages of the output from `page` on, which lie at `src` in this cluster's L1.
    auto send_native = [&](uint32_t src, uint32_t page, uint32_t tiles) __attribute__((always_inline)) {
        const uint32_t page_bytes = out.get_entry_size();
        while (tiles != 0) {
            const uint32_t in_shard = native_shard_tiles - page % native_shard_tiles;
            uint32_t part = tiles < in_shard ? tiles : in_shard;
            part = part < native_write_tiles ? part : native_write_tiles;
            noc.async_write<NocOptions::TXN_ID>(
                UnicastEndpoint{},
                PrecomposedUnicastEndpoint{},
                part * page_bytes,
                {.addr = src},
                {.noc_addr = acc_out.get_noc_addr(page)},
                native_txn);
            src += part * page_bytes;
            page += part;
            tiles -= part;
        }
    };
#endif

#ifdef CONV2D_SPANS
    {
        static_assert(W == 1, "one writer hart pushes the band");
        constexpr uint32_t band_entries = get_arg(args::band_entries);
        constexpr uint32_t push_rounds = get_arg(args::band_push_rounds);
        static_assert(
            conv2d_spans::band_rounds_are_tiles(C, get_arg(args::band_row_sticks), get_arg(args::in_c)),
            "a round of the band is whole tiles");
        constexpr uint32_t round_tiles =
            conv2d_spans::band_round_tiles(C, get_arg(args::band_row_sticks), get_arg(args::in_c));
        static_assert(push_rounds >= 1, "the band is pushed in rounds");
        // The rounds that hold the input rows of every NEO's run (the rule the NEOs and the gather threads follow).
        const uint32_t rounds = conv2d_spans::band_rounds(
            round_start * C * M_b,
            conv2d_spans::cluster_tile_rows(round_start, num_rounds, C, M_b, m_tiles),
            C,
            get_arg(args::neo_tile_rows),
            get_arg(args::out_positions),
            get_arg(args::out_h),
            get_arg(args::out_w),
            get_arg(args::in_h),
            get_arg(args::stride_h),
            get_arg(args::window_reach_rows));
        DataflowBuffer band(dfb::cb_band);
        band.reserve_back(band_entries);
        // The ring's first entry, where a transfer lands in it: the write pointer before the first push.
#if defined(ARCH_QUASAR)
        Scratchpad<uint32_t>(scratch::band_base)[0] = band.get_write_ptr() - MEM_L1_UNCACHED_BASE;
#else
        Scratchpad<uint32_t>(scratch::band_base)[0] = band.get_write_ptr();
#endif
        // band_ready counts this hart, once the address is there, and then every gather thread once for each step of
        // push_rounds rounds whose rows of its own have landed, the threads in order within a step: a step is in
        // place when the count holds every thread for it.
        Semaphore band_ready(sem::band_ready);
        band_ready.up(1);
        uint32_t pushed = 0;  // tiles
        for (uint32_t step = 1; (step - 1) * push_rounds < rounds; ++step) {
            band_ready.wait_min(1 + step * get_arg(args::reader_threads));
            // The step's rounds; with the band's last round, what is left of the ring.
            const uint32_t tiles = step * push_rounds < rounds ? push_rounds * round_tiles : band_entries - pushed;
            band.push_back(tiles);
            pushed += tiles;
        }
        // A cluster without rounds has no band: its ring is pushed as it is, for its NEOs to wait for and pop.
        if (pushed < band_entries) {
            band.push_back(band_entries - pushed);
        }
    }
#endif

#if defined(CONV2D_WINDOW_IN_PLACE)
    static_assert(W == 1, "one writer hart pushes the input's shard and takes the output's blocks in order");
    static_assert(n_tiles == N_b, "the cluster's NEOs pack whole tile-rows of the output in place");
    constexpr uint32_t run_tiles = get_arg(args::neo_run_tiles);  // a NEO's run: its block of the output's shard
    static_assert(run_tiles >= 1, "a NEO's run holds a tile");
    const uint32_t cluster_rows = get_arg(args::window_rows);  // the cluster's tile-rows of the output (0: a pad)
#ifdef CONV2D_OUT_NATIVE
    const uint32_t first_page = get_arg(args::window_first) * n_tiles;  // the first page of the cluster's tile-rows
#endif
#if !defined(CONV2D_WINDOW_GATHERED)
    constexpr uint32_t window_ring_rows = get_arg(args::window_ring_rows);
    DataflowBuffer window(dfb::cb_window_rows);
    window.reserve_back(window_ring_rows);
    window.push_back(window_ring_rows);
#endif
#if defined(CONV2D_CELL_COLUMNS)
    // The cells dealt by channel tiles: a block is one NEO's channel tiles of one tile-row, block b NEO b mod C's.
    constexpr uint32_t neo_tiles = n_tiles / C;
    for (uint32_t b = 0; b < cluster_rows * C; ++b) {
        out.wait_front(neo_tiles);
#ifdef CONV2D_OUT_NATIVE
        send_native(out.get_read_ptr(), first_page + b * neo_tiles, neo_tiles);
#endif
        out.pop_front(neo_tiles);
    }
#else
    for (uint32_t first = 0; first < cluster_rows * n_tiles; first += run_tiles) {
        out.wait_front(run_tiles);
#ifdef CONV2D_OUT_NATIVE
        // (the last run of the plan's last cluster may hold fewer tiles than a run)
        const uint32_t left = cluster_rows * n_tiles - first;
        send_native(out.get_read_ptr(), first_page + first, left < run_tiles ? left : run_tiles);
#endif
        out.pop_front(run_tiles);
    }
#endif
#ifdef CONV2D_OUT_NATIVE
    noc.async_write_barrier<NocOptions::TXN_ID>(native_txn);
#endif
#elif defined(CONV2D_OUT_RUN)
    // A block is a NEO's run of the cluster's tile-rows (conv2d_spans::Run), packed in place: this hart returns the
    // credit of the block of each of its NEOs that the cluster's tile-rows reach.
    constexpr uint32_t run_tiles = get_arg(args::neo_run_tiles);
    constexpr uint32_t neo_rows = run_tiles / N_b;
    static_assert(n_tiles == N_b && run_tiles % N_b == 0, "a NEO's run is whole tile-rows of the output");
    const uint32_t cluster_rows = conv2d_spans::cluster_tile_rows(round_start, num_rounds, C, M_b, m_tiles);
    for (uint32_t neo = w_id; neo < C; neo += W) {
        const uint32_t rows = conv2d_spans::thread_run_rows(neo, neo_rows, cluster_rows);
        if (rows != 0) {
            out.wait_front(run_tiles);
#ifdef CONV2D_OUT_NATIVE
            // NEO t's run is the cluster's tile-rows from t * neo_rows on.
            send_native(out.get_read_ptr(), (round_start * C * M_b + neo * neo_rows) * n_tiles, rows * n_tiles);
#endif
            out.pop_front(run_tiles);
        }
    }
#ifdef CONV2D_OUT_NATIVE
    noc.async_write_barrier<NocOptions::TXN_ID>(native_txn);
#endif
#elif defined(CONV2D_OUT_DIRECT)
    // The ring's blocks are dealt to the writer harts as to the NEOs, in turn: this hart takes the blocks of its
    // `group` NEOs, in order.
    constexpr uint32_t unit_tiles = M_b * N_b;
#ifdef CONV2D_OUT_NATIVE
    static_assert(n_tiles == N_b, "a unit packed in place spans the output's channel tiles");
#endif
    for (uint32_t b = 0; b < num_rounds * group; ++b) {
        out.wait_front(unit_tiles);
#ifdef CONV2D_OUT_NATIVE
        // Block b is NEO b mod C's (b / C)-th unit, at its place in the plan's shard: its tile-rows that the output
        // has (a unit past the last tile-row is a recomputed one).
#ifdef CONV2D_ROT
        const uint32_t unit = (round_start + rot(b / C)) * C + b % C;
#else
        const uint32_t unit = round_start * C + b;
#endif
        if (unit * M_b < m_tiles) {
            const uint32_t rows = m_tiles - unit * M_b < M_b ? m_tiles - unit * M_b : M_b;
            send_native(out.get_read_ptr(), unit * M_b * n_tiles, rows * n_tiles);
        }
#endif
        out.pop_front(unit_tiles);
    }
#ifdef CONV2D_OUT_NATIVE
    noc.async_write_barrier<NocOptions::TXN_ID>(native_txn);
#endif
#elif defined(CONV2D_OUT_SHADOW)
    static_assert(W == 1, "one writer hart takes the BLOCKED ring's blocks in order");
    constexpr uint32_t unit_tiles = M_b * n_tiles;
    constexpr NocOptVals user_txn = {.trid = 0};
    const uint32_t shard_page0 = round_start * C * M_b * n_tiles;  // M group m's first page
    const uint64_t shard_base = acc_out.get_noc_addr(shard_page0);
    const uint32_t page_bytes = out.get_entry_size();
    for (uint32_t b = 0; b < num_rounds * C; ++b) {
        out.wait_front(unit_tiles);
#ifdef CONV2D_OUT_NATIVE
        {  // (every cluster sends: none of them holds the output's shard in its ring)
#else
        if (col_start != 0) {
#endif
            const uint32_t src = out.get_read_ptr();
#ifdef CONV2D_ROT
            const uint32_t unit = (round_start + rot(b / C)) * C + b % C;  // block b: NEO b mod C's (b / C)-th unit
#else
            const uint32_t unit = round_start * C + b;  // the unit whose place in the shard this block is
#endif
            for (uint32_t i = 0; i < M_b; ++i) {
                const uint32_t row = unit * M_b + i;
                if (row < m_tiles) {
                    const uint32_t off = (i * n_tiles + col_start) * page_bytes;
#ifdef CONV2D_OUT_NATIVE
                    send_native(src + off, row * n_tiles + col_start, N_b);
#else
                    noc.async_write<NocOptions::TXN_ID>(
                        UnicastEndpoint{},
                        PrecomposedUnicastEndpoint{},
                        N_b * page_bytes,
                        {.addr = src + off},
                        {.noc_addr = shard_base + (row * n_tiles + col_start - shard_page0) * page_bytes},
                        user_txn);
#endif
                }
            }
        }
        out.pop_front(unit_tiles);
    }
    noc.async_write_barrier<NocOptions::TXN_ID>(user_txn);
#elif defined(CONV2D_OUT_BLOCKED)
    static_assert(W == 1, "one writer hart takes the BLOCKED ring's blocks in order");
    constexpr NocOptVals user_txn = {.trid = 0};
    const uint32_t shard_page0 = round_start * C * M_b * n_tiles;  // M group m's first page
    const uint64_t shard_base = acc_out.get_noc_addr(shard_page0);
    const uint32_t page_bytes = out.get_entry_size();
    for (uint32_t lr = 0; lr < num_rounds; ++lr) {
#ifdef CONV2D_ROT
        const uint32_t round = round_start + rot(lr);
#else
        const uint32_t round = round_start + lr;
#endif
#ifdef CONV2D_SUB_MAJOR  // a fused unit packs both tile-rows of a subblock, then the next subblock
        for (uint32_t s = 0; s < num_sub; ++s) {
            for (uint32_t i = 0; i < M_b; ++i) {
#else
        for (uint32_t i = 0; i < M_b; ++i) {
            for (uint32_t s = 0; s < num_sub; ++s) {
#endif
                const uint32_t col0 = col_start + s * N_sub;
                for (uint32_t g = 0; g < C; ++g) {
                    uint32_t unit = round * C + g;
                    if (unit * M_b >= m_tiles) {
                        unit = round * C;
                    }
                    const uint32_t row_raw = unit * M_b + i;
                    const uint32_t row = row_raw < m_tiles ? row_raw : m_tiles - 1;
                    out.wait_front(N_sub);
#ifdef CONV2D_OUT_NATIVE
                    send_native(out.get_read_ptr(), row * n_tiles + col0, N_sub);
#else
                    noc.async_write<NocOptions::TXN_ID>(
                        UnicastEndpoint{},
                        PrecomposedUnicastEndpoint{},
                        N_sub * page_bytes,
                        {.addr = out.get_read_ptr()},
                        {.noc_addr = shard_base + (row * n_tiles + col0 - shard_page0) * page_bytes},
                        user_txn);
#endif
                    noc.async_write_barrier<NocOptions::TXN_ID>(user_txn);
                    out.pop_front(N_sub);
                }
            }
        }
    }
#else
    for (uint32_t lr = 0; lr < num_rounds; ++lr) {
#ifdef CONV2D_ROT
        const uint32_t round = round_start + rot(lr);
#else
        const uint32_t round = round_start + lr;
#endif
        // The first tile-row of each of this hart's NEOs' units in this round.
        uint32_t first_row[group];
        for (uint32_t g = 0; g < group; ++g) {
            uint32_t unit = round * C + w_id + g * W;
            if (unit * M_b >= m_tiles) {
                unit = round * C;
            }
            first_row[g] = unit * M_b;
        }
#ifdef CONV2D_SUB_MAJOR
        for (uint32_t s = 0; s < num_sub; ++s) {
            for (uint32_t i = 0; i < M_b; ++i) {
#else
        for (uint32_t i = 0; i < M_b; ++i) {
            for (uint32_t s = 0; s < num_sub; ++s) {
#endif
                const uint32_t col0 = col_start + s * N_sub;
                for (uint32_t d = 0; d < N_sub; ++d) {
                    for (uint32_t g = 0; g < group; ++g) {
                        const uint32_t row_raw = first_row[g] + i;
                        const uint32_t row = row_raw < m_tiles ? row_raw : m_tiles - 1;
                        noc.async_write<NocOptions::TXN_ID>(out, acc_out, {}, {.page_id = row * n_tiles + col0 + d});
                    }
                }
            }
        }
    }
#endif
    // Hand the hart back with id 0 in its tag register.
    noc_async_write_set_trid(0, noc.get_noc_id());
}
