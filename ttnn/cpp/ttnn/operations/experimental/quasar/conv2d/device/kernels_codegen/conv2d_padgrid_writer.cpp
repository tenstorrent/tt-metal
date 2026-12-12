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
// Regime STAIR (CONV2D_PADGRID_STAIR): NEO t's tiles are a run of the M group's staircase path (stair_tile, the compute
// kernel's function), in passes of L = stair_len tiles; tile j of pass u is position t * per_neo + u * L + j of the
// path, packed j-th and pushed as it is packed, and every pass moves the column by L (a short pass pushes its unused
// entries empty). Its tile-rows get a slot of the table each (a new slot where a tile's tile-row is not the previous
// tile's: at most L a pass), worked out before the pass's first tile.
//
// Regime COL (CONV2D_PADGRID_COL, conv2d_col_compute.cpp; a STAIR plan): NEO t's tiles are its own channel tile on the
// group's seven padded tile-rows, so the "path" is column-major; the cluster's output is packed at the end of the
// call, and the writes go on the write command buffer directly. With CONV2D_COL_COMPACT the pack has already laid the
// NEO's image column out in the output's own layout, and the writes are whole tiles (see below).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"

// A piece of a tile-row: its destination as an offset in one of the (at most two) shards the tile-row's real rows lie
// in (a tile-row's real rows are at most 32 consecutive output rows; a shard is whole tiles high), its source offset
// inside a packed tile, its bytes (<= 512) and that shard (bit 15).
struct Piece {
    uint32_t dst_off;
    uint16_t src_in;
    uint16_t bytes_sel;
};

#ifdef CONV2D_PADGRID_COL
#define COL_CMD(buf, reg, value) \
    __builtin_riscv_ttrocc_cmdbuf_wr_reg(buf, TT_ROCC_ACCEL_TT_ROCC_CPU0_CMD_BUF_R_##reg##_REG_OFFSET / 8, value)
#endif

#ifdef CONV2D_PADGRID_STAIR
// Regime STAIR: the tile of position q of the group's path (the compute kernel's stair_tile, the same function).
inline __attribute__((always_inline)) void stair_tile(
    uint32_t q, uint32_t rows, uint32_t n_b, uint32_t& r, uint32_t& c) {
#ifdef CONV2D_PADGRID_COL
    // Regime COL (conv2d_col_compute.cpp): a NEO's tiles are its own channel tile on the group's tile-rows in order,
    // so position q of the "path" is column-major.
    r = q % rows;
    c = q / rows;
    return;
#endif
    const uint32_t s = q / (2 * rows);
    const uint32_t w = q - s * 2 * rows;
    uint32_t i = w, x = 0;
    if (n_b - 2 * s >= 2) {
        i = w >> 1;
        x = (w & 1) ^ (i & 1);
    }
    r = (s & 1) ? rows - 1 - i : i;
    c = 2 * s + x;
}
#endif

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
#ifdef CONV2D_PADGRID_STAIR
    constexpr uint32_t L = get_arg(args::stair_len);
    constexpr uint32_t SLOTS = L;  // a STAIR pass's tile-rows (a new one where a tile's is not the previous tile's)
#else
    constexpr uint32_t SLOTS = M_b;  // a unit's tile-rows
#endif
    static_assert(
        W * SLOTS * (row_pieces * sizeof(Piece) + 2 * sizeof(uint64_t)) <= 3072,
        "the threads' piece tables fit the kernel's 4 KB data segment");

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

    static Piece piece_tables[W][SLOTS][row_pieces];
    static uint64_t base_tables[W][SLOTS][2];  // slot i's tile-row's shards' NoC bases (channel tile col_start's page)
    auto& pieces = piece_tables[t];
    auto& bases = base_tables[t];
    uint32_t num_pieces[SLOTS];
    const uint32_t stride = out.get_stride_size();  // bytes between this thread's consecutive entries of the ring

    // The stateful writes carry no id of their own: the hart's sticky tag, set here to this thread's id, tags them, and
    // the barrier below waits on it (the tag is handed back as 0 at the end).
    noc_async_write_set_trid(txn.trid, noc.get_noc_id());
    // Padded tile-row p's pieces into slot i of the table: its runs of real rows, cut at the faces.
    auto row_table = [&](uint32_t i, uint32_t p) {
        num_pieces[i] = 0;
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
                if (num_pieces[i] == 0) {
                    first_shard = shard;
                    bases[i][0] = bases[i][1] = acc_out.get_noc_addr(shard * shard_pages);
                } else if (shard != first_shard && bases[i][1] == bases[i][0]) {
                    bases[i][1] = acc_out.get_noc_addr(shard * shard_pages);
                }
                const uint32_t sel = shard != first_shard;
                const uint32_t orow = o & (ROWS - 1);
                const uint32_t dst_in = (orow / FACE_ROWS) * 2 * face_bytes + (orow & (FACE_ROWS - 1)) * face_row_bytes;
                Piece& pc = pieces[i][num_pieces[i]++];
                pc.dst_off = (page0 - shard * shard_pages) * tile_bytes + dst_in;
                pc.src_in = (r / FACE_ROWS) * 2 * face_bytes + (r & (FACE_ROWS - 1)) * face_row_bytes;
                pc.bytes_sel = piece * face_row_bytes | sel << 15;
                r += piece;
                o += piece;
                len -= piece;
            }
        }
    };
    // A piece's two column faces from the packed tile at src_tile into channel tile ch_off of its destination.
    auto issue_tile = [&](uint32_t i, uint32_t src_tile, uint32_t ch_off) __attribute__((always_inline)) {
        for (uint32_t pi = 0; pi < num_pieces[i]; ++pi) {
            const Piece& pc = pieces[i][pi];
            const uint32_t bytes = pc.bytes_sel & 0x7fff;
            const uint64_t dst = bases[i][pc.bytes_sel >> 15] + pc.dst_off + ch_off;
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
    // Regime STAIR: NEO t's run of the group's path, positions [t * per_neo, + mine), in num_rounds passes of L tiles.
    const uint32_t rows = row_end - row_start;
    const uint32_t tiles = rows * N_b;
    const uint32_t per_neo = (tiles + C - 1) / C;
    const uint32_t mine0 = t * per_neo;
    const uint32_t mine = tiles > mine0 ? (tiles - mine0 < per_neo ? tiles - mine0 : per_neo) : 0;
#ifdef CONV2D_COL_COMPACT
    // Regime COL with the compacted pack (conv2d_col_compute.cpp, col::pack_compact): the NEO's image column is in
    // L1 in the OUTPUT's layout, in this NEO's region of the ring (the ring cut in C equal parts, by the place of
    // the NEO's first entry): 16-datum row 32 B + 16 h + r for the real output row phase + p, B = (phase + p) / 16,
    // r its rest, h the column half; a block of sixteen rows is then the bytes of half a tile. The writes: whole
    // tiles, half tiles, and for the image's first and last block where it starts or ends inside one, the block's
    // rows a column half: about ten packets a NEO, where the packed tiles cut into runs would take several times as
    // many (the cluster's one NoC interface takes a packet at a time, whatever its size). The pack fills the region
    // in the output's order and pushes an entry where two more blocks are whole: a packet leaves when its blocks are,
    // most of them while the packer works.
    {
        static_assert(L * ROWS == img_out && FACE_ROWS * face_row_bytes * 4 == tile_bytes, "an image a cluster");
        ASSERT(num_rounds == 1 && rows == L && mine == L && row_start * ROWS % img_out == 0);
        struct Packet {
            uint32_t src, dst, node;
            uint16_t bytes, need;  // need: the NEO's pushes that say the packet's blocks are whole
        };
        Packet packets[16];
        uint32_t num = 0;
        const LocalDFBInterface& ring = get_local_dfb_interface(dfb::cb_out_tiles);
        const auto& ring_slot = ring.tc_slots[ring.tc_idx];
        // NEO t's first entry is the ring's t-th; its region the ring's t-th seven entries (the NIU's view of L1)
        const uint32_t region = ring_slot.ptr + t * (L - 1) * tile_bytes;
        const uint32_t o0 = row_start * ROWS / img_out * out_h * out_w, o1 = o0 + out_h * out_w;
        const uint32_t ch = mine0 / rows;  // this NEO's channel tile (stair_tile)
        constexpr uint32_t block_bytes = 2 * face_bytes;
        uint32_t shard_now = ~0u, node = 0, base = 0;
        auto add = [&](uint32_t gb, uint32_t in, uint32_t bytes) {
            const uint32_t page0 = (gb / 2) * n_tiles + col_start;
            const uint32_t shard = page0 / shard_pages;
            if (shard != shard_now) {
                const uint64_t a = acc_out.get_noc_addr(shard * shard_pages);
                node = static_cast<uint32_t>(a >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK;
                base = static_cast<uint32_t>(a);
                shard_now = shard;
            }
            ASSERT(num < 16);
            // The pack's push i says the region's first 2 i blocks are whole (the seventh: all; the generator's
            // PACK_BLOCKS, gen_conv2d_col_compute.py).
            const uint32_t last = gb - o0 / FACE_ROWS + (bytes > block_bytes);
            const uint32_t need = last / 2 + 1 < L ? last / 2 + 1 : L;
            packets[num++] = {
                region + (gb - o0 / FACE_ROWS) * block_bytes + in,
                base + (page0 - shard * shard_pages + ch) * tile_bytes + (gb & 1) * block_bytes + in,
                node,
                static_cast<uint16_t>(bytes),
                static_cast<uint16_t>(need)};
        };
        for (uint32_t gb = o0 / FACE_ROWS; gb * FACE_ROWS < o1; ++gb) {
            const uint32_t lo = gb * FACE_ROWS > o0 ? gb * FACE_ROWS : o0;
            const uint32_t hi = (gb + 1) * FACE_ROWS < o1 ? (gb + 1) * FACE_ROWS : o1;
            if (hi - lo != FACE_ROWS) {
                const uint32_t in = (lo - gb * FACE_ROWS) * face_row_bytes, bytes = (hi - lo) * face_row_bytes;
                add(gb, in, bytes);
                add(gb, in + face_bytes, bytes);
            } else if ((gb & 1) == 0 && (gb + 2) * FACE_ROWS <= o1) {
                add(gb, 0, 2 * block_bytes);  // a whole tile
                ++gb;
            } else {
                add(gb, 0, block_bytes);
            }
        }
        out.wait_front(1);
        COL_CMD(OVERLAY_WR_CMD_BUF, MISC, CMD_BUF_MISC_WRITE_TRANS | CMD_BUF_MISC_SRC_INCLUDE);
        COL_CMD(OVERLAY_WR_CMD_BUF, REQ_VC, NocOptVals{}.vc);
        COL_CMD(OVERLAY_WR_CMD_BUF, RESP_VC, NOC_OVERLAY_WR_RESP_VC);
        uint32_t cur_node = ~0u, cur_bytes = ~0u, have = 1;
        for (uint32_t i = 0; i < num; ++i) {
            const Packet& pk = packets[i];
            if (pk.need > have) {
                have = pk.need;
                out.wait_front(have);  // (cumulative: nothing popped yet)
            }
            if (pk.node != cur_node) {
                cur_node = pk.node;
                COL_CMD(OVERLAY_WR_CMD_BUF, DEST_COORD, cur_node);
            }
            if (pk.bytes != cur_bytes) {
                cur_bytes = pk.bytes;
                COL_CMD(OVERLAY_WR_CMD_BUF, LEN_BYTES, cur_bytes);
            }
            COL_CMD(OVERLAY_WR_CMD_BUF, SRC_ADDR, pk.src);
            COL_CMD(OVERLAY_WR_CMD_BUF, DEST_ADDR, pk.dst);
            __builtin_riscv_ttrocc_cmdbuf_issue_trans(OVERLAY_WR_CMD_BUF);
        }
        noc_nonposted_writes_num_issued[noc.get_noc_id()] += num;  // (the library's counts of this hart's writes)
        noc_nonposted_writes_acked[noc.get_noc_id()] += num;
        out.wait_front(L);
        out.pop_front(L);  // nothing is packed after: the entries back before the writes land
        noc.async_write_barrier<NocOptions::TXN_ID>(txn);
    }
#else
    for (uint32_t u = 0; u < num_rounds; ++u) {
        // the pass's real tiles (none: a pass that recomputes the path's last tile, never stored)
        const uint32_t count = mine > u * L ? (mine - u * L < L ? mine - u * L : L) : 0;
        uint32_t slot_of[L], ch_of[L];
        uint32_t slots = 0, prev = ~0u;
        for (uint32_t j = 0; j < count; ++j) {
            uint32_t r, c;
            stair_tile(mine0 + u * L + j, rows, N_b, r, c);
            if (r != prev) {
                row_table(slots++, row_start + r);
                prev = r;
            }
            slot_of[j] = slots - 1;
            ch_of[j] = c * tile_bytes;
        }
        // Each tile's writes as soon as the compute has pushed it.
#ifdef CONV2D_PADGRID_COL
        // Regime COL packs a cluster's whole output at the end of the call, so the call ends when these harts have
        // issued their writes: the write command buffer's state is set ONCE here (what ncrisc_noc_write_set_state
        // writes a piece), and a write is its two addresses and the issue; a piece's length and its shard holder's
        // node are written when they change (set_async_write_state / async_write_with_state rewrite more of the
        // buffer's state a write).
        uint32_t node[L][2], base[L][2];  // slot i's shards: the holder's node, the address of this thread's tiles
        for (uint32_t i = 0; i < slots; ++i) {
            for (uint32_t k = 0; k < 2; ++k) {
                node[i][k] = static_cast<uint32_t>(bases[i][k] >> NOC_ADDR_COORD_SHIFT) & NOC_COORDINATE_MASK;
                base[i][k] = static_cast<uint32_t>(bases[i][k]);
            }
        }
        COL_CMD(OVERLAY_WR_CMD_BUF, MISC, CMD_BUF_MISC_WRITE_TRANS | CMD_BUF_MISC_SRC_INCLUDE);
        COL_CMD(OVERLAY_WR_CMD_BUF, REQ_VC, NocOptVals{}.vc);
        COL_CMD(OVERLAY_WR_CMD_BUF, RESP_VC, NOC_OVERLAY_WR_RESP_VC);
        uint32_t cur_node = ~0u, cur_bytes = ~0u, issued = 0;
        const uint32_t src0 = out.get_read_ptr() - MEM_L1_UNCACHED_BASE;  // (the NIU's view of L1)
        ASSERT(src0 < MEM_L1_SIZE);
        for (uint32_t j = 0; j < count; ++j) {
            out.wait_front(j + 1);  // the j-th tile the compute packed (cumulative: nothing popped yet)
            const uint32_t i = slot_of[j];
            const uint32_t src_tile = src0 + j * stride;
            for (uint32_t pi = 0; pi < num_pieces[i]; ++pi) {
                const Piece& pc = pieces[i][pi];
                const uint32_t bytes = pc.bytes_sel & 0x7fff, k = pc.bytes_sel >> 15;
                if (node[i][k] != cur_node) {
                    cur_node = node[i][k];
                    COL_CMD(OVERLAY_WR_CMD_BUF, DEST_COORD, cur_node);
                }
                if (bytes != cur_bytes) {
                    cur_bytes = bytes;
                    COL_CMD(OVERLAY_WR_CMD_BUF, LEN_BYTES, bytes);
                }
                const uint32_t src = src_tile + pc.src_in, dst = base[i][k] + pc.dst_off + ch_of[j];
                COL_CMD(OVERLAY_WR_CMD_BUF, SRC_ADDR, src);
                COL_CMD(OVERLAY_WR_CMD_BUF, DEST_ADDR, dst);
                __builtin_riscv_ttrocc_cmdbuf_issue_trans(OVERLAY_WR_CMD_BUF);
                COL_CMD(OVERLAY_WR_CMD_BUF, SRC_ADDR, src + face_bytes);
                COL_CMD(OVERLAY_WR_CMD_BUF, DEST_ADDR, dst + face_bytes);
                __builtin_riscv_ttrocc_cmdbuf_issue_trans(OVERLAY_WR_CMD_BUF);
                issued += 2;
            }
        }
        noc_nonposted_writes_num_issued[noc.get_noc_id()] += issued;  // (the library's counts of this hart's writes)
        noc_nonposted_writes_acked[noc.get_noc_id()] += issued;
#else
        const uint32_t src0 = out.get_read_ptr();
        for (uint32_t j = 0; j < count; ++j) {
            out.wait_front(j + 1);  // the j-th tile the compute packed (cumulative: nothing popped yet)
            issue_tile(slot_of[j], src0 + j * stride, ch_of[j]);
        }
#endif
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
#endif  // CONV2D_COL_COMPACT
#else
    for (uint32_t u = 0; u < num_rounds; ++u) {
        // The unit's pieces: tile-row i's runs of real rows, cut at the faces.
        for (uint32_t i = 0; i < M_b; ++i) {
            const uint32_t p = row_start + (u * C + t) * M_b + i;
            if (p >= row_end) {
                num_pieces[i] = 0;
                continue;  // a recomputed slot (past the group's last tile-row): never stored
            }
            row_table(i, p);
        }
        // Each tile's writes as soon as the compute has pushed it.
        const uint32_t src0 = out.get_read_ptr();
        uint32_t k = 0;
        for (uint32_t s = 0; s < num_sub; ++s) {
            for (uint32_t i = 0; i < M_b; ++i) {
                for (uint32_t d = 0; d < N_sub; ++d, ++k) {
                    out.wait_front(k + 1);  // the k-th tile the compute packed (cumulative: nothing popped yet)
                    issue_tile(i, src0 + k * stride, (s * N_sub + d) * tile_bytes);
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
