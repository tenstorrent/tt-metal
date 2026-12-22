// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// conv2d, split PADGRID: the output's compaction.
//
// NEO t packs each unit, M_b padded tile-rows x N_b channel tiles, into its own column of cb_out_tiles (STRIDED on both
// sides: slot (e, t) = e * C + t; writer thread t, W = C, consumes column t) and pushes every tile as it packs it:
// tile k of a unit is the k-th pack, pass s, tile-row i, channel d of the pass (k = (s * M_b + i) * N_sub + d), at
// read_ptr + k * stride. Tile-row i is padded tile-row P = row_start + (u * C + t) * M_b + i (row_start: the M group's
// first padded tile-row; a slot past the group's last tile-row is a recomputed one and is not stored), its channel
// tile col_start + s * N_sub + d. Row r of padded tile-row P is padded output position q = 32 P + r - n * img_out of
// image n = 32 P / img_out, (i, j') = (q / wp, q % wp): a real output position where j' < W_out, output row
// o = n * H_out * W_out + i * W_out + j'. The real rows of a tile are runs (one per padded row they lie in) and a
// run's rows are consecutive output rows; a run is cut where its source rows leave a face (16 rows) and where its
// output rows leave one, and each piece is one NoC write per column face (rows of 16 values: a face row is
// face_row_bytes, the rows of a face are contiguous) from the packed tile into the output tile at its place, straight
// into the height-sharded output. The garbage rows (j' >= W_out) and a recomputed slot past the last padded tile-row
// are never stored.
//
// A unit: its pieces worked out first, a table of row_pieces entries a tile-row (the plan's most, from the host), while
// the products still run; then each tile's writes as soon as it is pushed (the first under the pack of the next ones,
// and with several passes under the next pass's products), one barrier, one pop. The hand-over is a tile, not the
// whole unit (a BLOCKED ring, one block a unit), so that the writes do not wait for the unit's last pack.
//
// The last unit's entries are given back (popped) as soon as its writes are issued, before their barrier: nothing is
// packed into the ring after it, the NoC writes read the entries before this kernel returns (its barrier), and the
// compute kernel's exit, which waits for these pops, then runs under the writes. Every other unit is popped after its
// barrier, as its entries are packed again.
//
// Explicit sync (the host lists cb_out_tiles in disable_dfb_implicit_sync_for): a tile's wait is wait_front(k + 1),
// cumulative over the unit (a STRIDED ring: an op may be any number of entries; nothing is popped before the unit's
// end). Writer thread t on the user id 2 + t (the weight reader's are 0, the band's 1), handed back as 0.
//
// The kernel's threads share its globals (ONE data segment of 4 KB a kernel, not one a thread: a single table would be
// overwritten by every thread), so the piece table has a row of tables a thread, eight bytes an entry.
//
// Regime STAIR (CONV2D_PADGRID_STAIR): the M group's staircase path (conv2d_padgrid_stair.hpp, the compute kernel's
// definition too) in passes of L = stair_len tiles, dealt to the NEOs in turn: NEO t's pass u is the path's pass
// u * C + t, its tile j position (u * C + t) * L + j of the path, packed j-th and pushed as it is packed, and every
// pass moves the column by L (a short pass pushes its unused entries empty). Its tile-rows get a slot of the table
// each (a new slot where a tile's tile-row is not the previous tile's). Where the data segment holds a table for every
// pass of a NEO, they are all worked out before the NEO's first tile, while the band is staged and the first pass
// runs, so that between two passes the writer only issues writes and does not fall behind its NEO. Else there is one
// table, worked out before each pass's first tile.
//
// Regime BLOCKS (CONV2D_PADGRID_BLOCKS, with STAIR's define; conv2d_padgrid_stair.hpp): NEO t's pass of round u is a
// row group's tile-rows x its strip of two channel tiles, a block whose tile j (the j-th packed and pushed) is its
// tile-row j / 2 and the strip's channel tile j mod 2. Everything else is STAIR's: a slot of the table a tile-row,
// every pass moving the column by L, the tallest block's tiles.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/conv2d/device/kernels_codegen/conv2d_padgrid_stair.hpp"

// A piece of a tile-row: its destination as an offset in one of the (at most two) shards the tile-row's real rows lie
// in (a tile-row's real rows are at most 32 consecutive output rows; a shard is whole tiles high), its source offset
// inside a packed tile, its bytes (<= 512) and that shard (bit 15).
struct Piece {
    uint32_t dst_off;
    uint16_t src_in;
    uint16_t bytes_sel;
};

void kernel_main() {
    constexpr uint32_t C = get_arg(args::compute_threads);
    constexpr uint32_t W = get_arg(args::writer_threads);
    static_assert(W == C, "writer thread t takes NEO t's column");
    constexpr uint32_t M_b = get_arg(args::unit_tile_rows);
    constexpr uint32_t N_b = get_arg(args::n_block_tiles);
    constexpr uint32_t N_sub = get_arg(args::n_subblock_tiles);
    static_assert(N_b % N_sub == 0, "a unit's channel tiles are whole passes");
    [[maybe_unused]] constexpr uint32_t num_sub = N_b / N_sub;
    constexpr uint32_t n_tiles = get_arg(args::n_tiles);
    constexpr uint32_t wp = get_arg(args::row_pitch);
    constexpr uint32_t img_out = get_arg(args::img_out);
    constexpr uint32_t out_h = get_arg(args::out_h);
    constexpr uint32_t out_w = get_arg(args::out_w);
    constexpr uint32_t m_pad_t = get_arg(args::m_pad_tiles);
    constexpr uint32_t shard_pages = get_arg(args::shard_pages);  // pages (tiles) of one output shard
    constexpr uint32_t row_pieces = get_arg(args::row_pieces);    // the most pieces a tile-row of the plan has
    [[maybe_unused]] constexpr uint32_t blk = M_b * N_b;
    constexpr uint32_t ROWS = 32, FACE_ROWS = 16;
    [[maybe_unused]] constexpr uint32_t one_packet = NOC_MAX_BURST_SIZE;  // a piece is at most 16 face rows
    // The threads' piece tables' share of the kernel's 4 KB data segment.
    constexpr uint32_t TABLE_BYTES = 3072;
#ifdef CONV2D_PADGRID_STAIR
    constexpr uint32_t L = get_arg(args::stair_len);
#ifdef CONV2D_PADGRID_BLOCKS
    constexpr uint32_t strip_tiles = 2;  // a strip's channel tiles: a block's tiles of one tile-row
    constexpr uint32_t block_rows = get_arg(args::block_rows);            // a row group's tile-rows, and
    constexpr uint32_t block_late_rows = get_arg(args::block_late_rows);  // from round block_late_round on
    constexpr uint32_t block_late_round = get_arg(args::block_late_round);
    constexpr uint32_t strips = N_b / strip_tiles;
    static_assert(N_b % strip_tiles == 0 && C % strips == 0, "the strips of two channel tiles divide the NEOs");
    static_assert(
        block_late_rows >= 1 && block_late_rows <= block_rows && L == block_rows * strip_tiles,
        "a pass moves the column by the tallest block's tiles");
#endif
    // A STAIR pass's tile-rows (a new one where a tile's is not the previous tile's): where every strip of the path is
    // two channel tiles wide a tile-row holds two consecutive tiles of it, so a pass has at most L / 2 + 1; where the
    // last strip is one wide, at most L.
#ifdef CONV2D_PADGRID_BLOCKS
    constexpr uint32_t SLOTS = block_rows;  // a block's tile-rows, the tallest one's
#else
    constexpr uint32_t SLOTS = N_b % 2 == 0 ? L / 2 + 1 : L;
#endif
    constexpr uint32_t max_passes = get_arg(args::stair_passes);  // the most passes a NEO of the plan runs
    // The host takes STAIR for a plan of at most stair_row_pieces pieces a tile-row (kPadgridStairRowPieces), whatever
    // its passes' length: one table of the longest pass the host may choose (stair_max_len, DEST's tiles) must fit
    // with that many.
    constexpr uint32_t max_len = get_arg(args::stair_max_len);
    constexpr uint32_t row_pieces_cap = get_arg(args::stair_row_pieces);
    static_assert(L <= max_len, "a pass must be within the host's longest");
    static_assert(row_pieces <= row_pieces_cap, "the plan's pieces a tile-row must be within the host's cap");
    static_assert(
        W * max_len * (row_pieces_cap * sizeof(Piece) + 2 * sizeof(uint64_t)) <= TABLE_BYTES,
        "the host's cap of pieces a tile-row must fit the piece table of the longest pass");
#else
    constexpr uint32_t SLOTS = M_b;     // a unit's tile-rows
    constexpr uint32_t max_passes = 1;  // one table, the unit's
#endif
    // A thread's tables: one for every pass of its NEO where they fit, else one.
    constexpr uint32_t table_bytes = SLOTS * (row_pieces * sizeof(Piece) + 2 * sizeof(uint64_t));
    constexpr bool tables_ahead = max_passes > 1 && W * max_passes * table_bytes <= TABLE_BYTES;
    constexpr uint32_t TABLES = tables_ahead ? max_passes : 1;
    static_assert(
        W * TABLES * table_bytes <= TABLE_BYTES,
        "the threads' piece tables must fit their share of the kernel's data segment");
    static_assert(row_pieces <= UINT8_MAX && N_b <= UINT8_MAX, "a table's counts and channel tiles are bytes");

    const uint32_t num_rounds = get_arg(args::num_rounds);
    // The M group's first padded tile-row and its tile-rows (whole rounds, or whole images: the host's regime IMG).
    const uint32_t row_start = get_arg(args::row_start);
    constexpr uint32_t group_rows = get_arg(args::group_tile_rows);
    const uint32_t row_end = row_start + group_rows < m_pad_t ? row_start + group_rows : m_pad_t;
    const uint32_t col_start = get_arg(args::col_start);
    const uint32_t t = get_my_thread_id();

    DataflowBuffer out(dfb::cb_out_tiles);
    Noc noc;
    const auto acc_out = TensorAccessor(tensor::output);
    const NocOptVals txn = {.trid = 2 + t};
    // The tile's bytes at compile time (the host passes the ring's entry size): every offset of a piece is then a shift
    // and an add; read from the ring (out.get_entry_size()) they would be run-time multiplications on the path of every
    // write.
    constexpr uint32_t tile_bytes = get_arg(args::tile_bytes);
    constexpr uint32_t face_bytes = tile_bytes / 4;
    constexpr uint32_t face_row_bytes = face_bytes / FACE_ROWS;

    static Piece piece_tables[W][TABLES][SLOTS][row_pieces];
    // slot i's tile-row's shards' NoC bases (channel tile col_start's page)
    static uint64_t base_tables[W][TABLES][SLOTS][2];
    auto& pieces = piece_tables[t];
    auto& bases = base_tables[t];
    uint8_t num_pieces[TABLES][SLOTS];
    const uint32_t stride = out.get_stride_size();  // bytes between this thread's consecutive entries of the ring

    // The stateful writes carry no id of their own: the hart's sticky tag, set here to this thread's id, tags them, and
    // the barrier below waits on it (the tag is handed back as 0 at the end).
    noc_async_write_set_trid(txn.trid, noc.get_noc_id());
    // Padded tile-row p's pieces into slot i of table `tab`: its runs of real rows, cut at the faces.
    auto row_table = [&](uint32_t tab, uint32_t i, uint32_t p) {
        auto& count = num_pieces[tab][i];
        auto& base = bases[tab][i];
        count = 0;
        uint32_t first_shard = 0;
        const uint32_t n = p * ROWS / img_out;
        const uint32_t q0 = p * ROWS - n * img_out;
        uint32_t r = 0;
        while (r < ROWS) {
            const uint32_t qq = q0 + r;
            const uint32_t row = qq / wp;
            const uint32_t j = qq - row * wp;
            if (j >= out_w) {
                r += wp - j;  // the padded row's garbage columns
                continue;
            }
            uint32_t len = out_w - j < ROWS - r ? out_w - j : ROWS - r;
            uint32_t o = n * out_h * out_w + row * out_w + j;
            while (len != 0) {
                const uint32_t rs = FACE_ROWS - (r & (FACE_ROWS - 1));
                const uint32_t os = FACE_ROWS - (o & (FACE_ROWS - 1));
                uint32_t piece = len < rs ? len : rs;
                piece = piece < os ? piece : os;
                const uint32_t page0 = (o / ROWS) * n_tiles + col_start;
                const uint32_t shard = page0 / shard_pages;
                if (count == 0) {
                    first_shard = shard;
                    base[0] = base[1] = acc_out.get_noc_addr(shard * shard_pages);
                } else if (shard != first_shard && base[1] == base[0]) {
                    base[1] = acc_out.get_noc_addr(shard * shard_pages);
                }
                const uint32_t sel = shard != first_shard;
                const uint32_t orow = o & (ROWS - 1);
                const uint32_t dst_in = (orow / FACE_ROWS) * 2 * face_bytes + (orow & (FACE_ROWS - 1)) * face_row_bytes;
                Piece& pc = pieces[tab][i][count++];
                pc.dst_off = (page0 - shard * shard_pages) * tile_bytes + dst_in;
                pc.src_in = (r / FACE_ROWS) * 2 * face_bytes + (r & (FACE_ROWS - 1)) * face_row_bytes;
                pc.bytes_sel = piece * face_row_bytes | sel << 15;
                r += piece;
                o += piece;
                len -= piece;
            }
        }
    };
    // The pieces of slot i of table `tab`: a piece's two column faces from the packed tile at src_tile into channel
    // tile ch_off of its destination. The slot's row of the tables is taken once a tile: the hart issues the writes as
    // fast as it steps through them, so every index worked out a piece is time of the write.
    auto issue_tile = [&](uint32_t tab, uint32_t i, uint32_t src_tile, uint32_t ch_off) __attribute__((always_inline)) {
        const Piece* const slot_pieces = pieces[tab][i];
        const uint64_t* const slot_bases = bases[tab][i];
        const uint32_t count = num_pieces[tab][i];
        for (uint32_t pi = 0; pi < count; ++pi) {
            const Piece& pc = slot_pieces[pi];
            const uint32_t bytes = pc.bytes_sel & 0x7fff;
            const uint64_t dst = slot_bases[pc.bytes_sel >> 15] + pc.dst_off + ch_off;
            // the piece's length and the shard holder's node in the write command buffer once: its two column faces
            // are one-packet stateful writes (source and destination address, issue)
            noc.set_async_write_state<NocOptions::DEFAULT, one_packet>(
                PrecomposedUnicastEndpoint{}, bytes, {.noc_addr = dst});
            for (uint32_t cf = 0; cf < 2; ++cf) {
                noc.async_write_with_state<NocOptions::DEFAULT, one_packet>(
                    UnicastEndpoint{},
                    PrecomposedUnicastEndpoint{},
                    bytes,
                    {.addr = src_tile + pc.src_in + cf * face_bytes},
                    {.noc_addr = dst + cf * face_bytes});
            }
        }
    };
#ifdef CONV2D_PADGRID_STAIR
    // Regime STAIR: NEO t's num_rounds passes of the group's path, pass u the path's pass u * C + t.
    const uint32_t rows = row_end - row_start;
    const uint32_t tiles = rows * N_b;
    // Pass u into table `tab`: its real tiles (none: a pass past the path's end, which recomputes the path's last
    // tile, never stored), each tile's slot and channel tile, and the slots' pieces.
    uint8_t counts[TABLES], slot_of[TABLES][L], ch_of[TABLES][L];
    auto pass_table = [&](uint32_t u, uint32_t tab) __attribute__((always_inline)) {
#ifdef CONV2D_PADGRID_BLOCKS
        // Regime BLOCKS: the pass's block, a slot of the table for each of its tile-rows.
        const conv2d_padgrid::Block block =
            conv2d_padgrid::block_of(u, C, t, strips, block_rows, block_late_rows, block_late_round, rows);
        for (uint32_t i = 0; i < block.rows; ++i) {
            row_table(tab, i, row_start + block.row + i);
        }
        const uint32_t count = block.rows * strip_tiles;
        for (uint32_t j = 0; j < count; ++j) {
            slot_of[tab][j] = j / strip_tiles;
            ch_of[tab][j] = block.strip * strip_tiles + j % strip_tiles;
        }
        counts[tab] = count;
#else
        const conv2d_padgrid::StairPass dealt = conv2d_padgrid::stair_pass(u, C, t, L, tiles);
        const uint32_t first = dealt.first;
        const uint32_t count = dealt.count;
        uint32_t slots = 0, prev = ~0u;
        for (uint32_t j = 0; j < count; ++j) {
            uint32_t r, c;
            conv2d_padgrid::stair_tile(first + j, rows, N_b, r, c);
            if (r != prev) {
                row_table(tab, slots++, row_start + r);
                prev = r;
            }
            slot_of[tab][j] = slots - 1;
            ch_of[tab][j] = c;
        }
        counts[tab] = count;
#endif
    };
    if constexpr (tables_ahead) {
        for (uint32_t u = 0; u < num_rounds; ++u) {
            pass_table(u, u);
        }
    }
    for (uint32_t u = 0; u < num_rounds; ++u) {
        const uint32_t tab = tables_ahead ? u : 0;
        if constexpr (!tables_ahead) {
            pass_table(u, tab);
        }
        const uint32_t count = counts[tab];
        // Each tile's writes as soon as the compute has pushed it.
        const uint32_t src0 = out.get_read_ptr();
        for (uint32_t j = 0; j < count; ++j) {
            out.wait_front(j + 1);  // the j-th tile the compute packed (cumulative: nothing popped yet)
            issue_tile(tab, slot_of[tab][j], src0 + j * stride, ch_of[tab][j] * tile_bytes);
        }
        out.wait_front(L);  // the pass's other entries (a short pass's, pushed empty)
        const bool last = u + 1 == num_rounds;
        if (last) {
            out.pop_front(L);  // nothing is packed after the last pass: its entries back before the writes land
        }
        noc.async_write_barrier<NocOptions::TXN_ID>(txn);
        if (!last) {
            out.pop_front(L);
        }
    }
#else
    for (uint32_t u = 0; u < num_rounds; ++u) {
        // The unit's pieces: tile-row i's runs of real rows, cut at the faces.
        for (uint32_t i = 0; i < M_b; ++i) {
            const uint32_t p = row_start + (u * C + t) * M_b + i;
            if (p >= row_end) {
                num_pieces[0][i] = 0;
                continue;  // a recomputed slot (past the group's last tile-row): never stored
            }
            row_table(0, i, p);
        }
        // Each tile's writes as soon as the compute has pushed it.
        const uint32_t src0 = out.get_read_ptr();
        uint32_t k = 0;
        for (uint32_t s = 0; s < num_sub; ++s) {
            for (uint32_t i = 0; i < M_b; ++i) {
                for (uint32_t d = 0; d < N_sub; ++d, ++k) {
                    out.wait_front(k + 1);  // the k-th tile the compute packed (cumulative: nothing popped yet)
                    issue_tile(0, i, src0 + k * stride, (s * N_sub + d) * tile_bytes);
                }
            }
        }
        const bool last = u + 1 == num_rounds;
        if (last) {
            out.pop_front(blk);  // nothing is packed after the last unit: its entries back before the writes land
        }
        noc.async_write_barrier<NocOptions::TXN_ID>(txn);
        if (!last) {
            out.pop_front(blk);
        }
    }
#endif  // CONV2D_PADGRID_STAIR
    // Hand the hart back with id 0 in its tag register.
    noc_async_write_set_trid(0, noc.get_noc_id());
}
