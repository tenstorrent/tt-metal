// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// max_pool2d writer: the data-movement kernel that stores the pooled sticks (block operation `store_pooled`).
//
// No kernel-library helper writes the real sticks of a ring entry to row-major output pages at per-stick
// offsets: raw Device-2.0 NoC + DFB API, as in the Quasar example writer (explicit sync).
//
// Writer thread w of W drains NEOs w, w+W, ... (C/W of them) through the STRIDED cb_pooled_sticks ring in
// strict rotation, one block (bt entries) at a time: its b-th op belongs to NEO w + (b mod C/W)*W, that NEO's
// block b / (C/W). Block b of a NEO is round b / ncb, channel block b % ncb, i.e. the cluster's position block
// t*rounds + round. Per block: one wait, the writes of all its entries, one barrier, one pop (the
// compute kernel packs a block at a time, and the ring holds whole blocks, so a block never straddles its
// wrap; entry e of the block lies e ring strides past the read pointer). Only real positions are written
// (Cb*elem bytes each, through the output's accessor: this cluster's own output shard for contiguous NEO ranges,
// the shard of the core that holds the position for a column tile, the position's page of an
// interleaved result (regime fold_band_dram_out, or the DRAM / L1 memory_config the caller names),
// or the pages of a sharded memory_config the caller names); pad blocks and the ragged tail are
// popped without writing.
//
// An output page holds out_page_ch channels (a row of a result shard, or all C of an interleaved page), and a row
// of the result out_page_cols pages. A block's channels [ch0, ch0 + Cb) are written per page column they span: one
// write per stick when they lie in one page (the op's own result, an interleaved one), several when a caller's
// shards are narrower than the channel block.
//
// Writer runs: where `out_run_rows` > 1 (the plan's out_run_rows(): a sharded result, each channel block in one
// page column), the consecutive positions of one ring entry that fall in one shard of the result (rows
// [k*out_run_rows, (k+1)*out_run_rows)) are a run: one accessor lookup finds its first page, and its pages follow one
// aligned page apart. With `out_run_whole` (the entry's stick pitch is that page stride and a block covers its page)
// the run is one write: the bytes between two sticks land in a page's alignment padding. Otherwise its sticks are
// written one by one at the base + the page stride (the accessor lookup, not the write, was most of a stick's cost).
// A run ends at the entry's end (a STRIDED ring's next entry of this thread is not adjacent), at the block's last
// real position and at a shard boundary. out_run_rows == 1 (an interleaved result, split_sticks): a lookup and a
// write per stick, as before.
//
// `neo_mask` is a test probe (all ones by default): with bit t clear NEO t's entries are drained but not
// stored, so a test can show which NEO produced which positions.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/kernel_thread_globals.h"
#include "api/tensor/noc_traits.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"

void kernel_main() {
    constexpr uint32_t W = get_arg(args::writer_threads);
    constexpr uint32_t C = get_arg(args::compute_threads);
    static_assert(C % W == 0, "a writer thread serves a fixed set of NEOs");
    constexpr uint32_t group = C / W;
    constexpr uint32_t bt = get_arg(args::block_tiles);
    constexpr uint32_t Pb = get_arg(args::block_positions);
    constexpr uint32_t g = get_arg(args::positions_per_tile);
    // The pooled ring holds the result's dtype: a stick of it is out_entry_stick bytes apart (the window ring's
    // entry_stick_bytes scaled by out_elem / elem), each channel out_elem bytes.
    constexpr uint32_t entry_stick = get_arg(args::out_entry_stick_bytes);
    constexpr uint32_t ncb = get_arg(args::num_channel_blocks);
    constexpr uint32_t Cb = get_arg(args::block_channels);
    constexpr uint32_t Cb_last = get_arg(args::last_block_channels);
    constexpr uint32_t elem = get_arg(args::out_elem_bytes);
    constexpr uint32_t out_page_cols = get_arg(args::out_page_cols);
    constexpr uint32_t out_page_ch = get_arg(args::out_page_ch);
    // Whether a channel block may span several output pages (a caller's shards narrower than it); 0: one write per
    // stick, the page column and offset fixed per block.
    constexpr bool split_sticks = get_arg(args::split_sticks) != 0;
    constexpr uint32_t run_rows = get_arg(args::out_run_rows);
    static_assert(run_rows <= 1 || !split_sticks, "a run is of whole pages");
    // A run is one write (the stick pitch is the page stride and a block covers its page), else a write per stick
    // from the run's one lookup.
    constexpr bool run_whole = get_arg(args::out_run_whole) != 0;
    constexpr uint32_t neo_mask = get_arg(args::neo_mask);
    constexpr NocOptVals user_txn = {.trid = 0};
#ifdef POOLED_BLOCKED
    // A BLOCKED pooled ring (regime strided_h): a block's entries are adjacent and hold its Pb positions as
    // one run of sticks, entry_stick apart (the host passes the packed row's pitch, C * out_elem), so for the loops
    // below the block is one entry of Pb sticks.
    constexpr uint32_t gw = Pb;
#else
    constexpr uint32_t gw = g;
#endif

    const uint32_t p_start = get_arg(args::p_start);
    const uint32_t num_positions = get_arg(args::num_positions);
    const uint32_t rounds = get_arg(args::rounds);
    // NEO t's positions: [t*neo_stride, t*neo_stride + neo_positions) of the core's, clipped to num_positions (the
    // reader's split: contiguous ranges, or a column tile).
    const uint32_t neo_stride = get_arg(args::neo_stride);
    const uint32_t neo_positions = get_arg(args::neo_positions);
    // The cluster's first channel: with out_page_ch it gives each channel block's output page column and offset.
    const uint32_t out_ch_base = get_arg(args::out_ch_base);
#ifdef VIP_ROT
    // The in-place V feed (regime vrow_in_place): NEO t folds its output rows from row (vip_rot >> 8t) & 0xff on and
    // wraps, so its b-th block is output row (b + rot) mod rounds of its range.
    const uint32_t vip_rot = get_arg(args::vip_rot);
#endif

    const uint32_t w = get_my_thread_id();
    DataflowBuffer pooled(dfb::cb_pooled_sticks);
    Noc noc;
    const auto acc_out = TensorAccessor(tensor::output);

    const uint32_t page_stride = acc_out.get_aligned_page_size();  // a row's page to the next in a result shard
    const uint32_t ring_stride = pooled.get_stride_size();  // bytes from one of this thread's entries to the next
    const uint32_t blocks_per_neo = rounds * ncb;
    for (uint32_t blk = 0; blk < blocks_per_neo; ++blk) {
        const uint32_t round = blk / ncb;
        const uint32_t cblk = blk - round * ncb;
        const uint32_t ch0 = out_ch_base + cblk * Cb;
        const uint32_t nch = cblk + 1 == ncb ? Cb_last : Cb;
        const uint32_t col0 = ch0 / out_page_ch;  // the block's first page column, and its channel in that page
        const uint32_t in_page0 = ch0 - col0 * out_page_ch;
        for (uint32_t m = 0; m < group; ++m) {
            const uint32_t neo = w + m * W;
            pooled.wait_front(bt);
            if ((neo_mask >> neo) & 1u) {
#ifdef VIP_ROT
                uint32_t rr = round + ((vip_rot >> (8 * neo)) & 0xffu);
                rr = rr >= rounds ? rr - rounds : rr;
                const uint32_t lq0 = neo * neo_stride + rr * Pb;
#else
                const uint32_t lq0 = neo * neo_stride + round * Pb;  // the block's first cluster-local position
#endif
                const uint32_t neo_end_raw = neo * neo_stride + neo_positions;
                const uint32_t neo_end = neo_end_raw < num_positions ? neo_end_raw : num_positions;
                const uint32_t q_count = lq0 < neo_end ? (neo_end - lq0 < Pb ? neo_end - lq0 : Pb) : 0;
                if constexpr (run_rows > 1) {
                    // Rows left in the shard of the block's first position; a run never crosses its end.
                    uint32_t row = p_start + lq0;
                    uint32_t to_edge = run_rows - row % run_rows;
                    uint32_t q = 0;
                    for (uint32_t tile = 0; q < q_count; ++tile) {
                        const uint32_t q_end = (tile + 1) * gw < q_count ? (tile + 1) * gw : q_count;
                        uint32_t src = tile * ring_stride;
                        while (q < q_end) {
                            uint32_t n = q_end - q;
                            n = n < to_edge ? n : to_edge;
                            if constexpr (run_whole) {
                                noc.async_write<NocOptions::TXN_ID>(
                                    pooled, acc_out, (n - 1) * entry_stick + nch * elem, {.offset_bytes = src},
                                    {.page_id = row * out_page_cols + col0, .offset_bytes = in_page0 * elem}, user_txn);
                            } else {
                                uint64_t dst = acc_out.get_noc_addr(row * out_page_cols + col0, in_page0 * elem);
                                for (uint32_t i = 0; i < n; ++i) {
                                    noc.async_write<NocOptions::TXN_ID>(
                                        pooled, PrecomposedUnicastEndpoint{}, nch * elem,
                                        {.offset_bytes = src + i * entry_stick}, {.noc_addr = dst}, user_txn);
                                    dst += page_stride;
                                }
                            }
                            q += n;
                            row += n;
                            src += n * entry_stick;
                            to_edge -= n;
                            if (to_edge == 0) {
                                to_edge = run_rows;
                            }
                        }
                    }
                } else {
                    for (uint32_t q = 0; q < q_count; ++q) {
                        const uint32_t tile = q / gw;
                        const uint32_t src = tile * ring_stride + (q - tile * gw) * entry_stick;
                        const uint32_t row_page = (p_start + lq0 + q) * out_page_cols;
                        if constexpr (!split_sticks) {
                            noc.async_write<NocOptions::TXN_ID>(
                                pooled, acc_out, nch * elem, {.offset_bytes = src},
                                {.page_id = row_page + col0, .offset_bytes = in_page0 * elem}, user_txn);
                        } else {
                            uint32_t done = 0, col = col0, in_page = in_page0;
                            while (done < nch) {  // one piece per output page column the block's channels span
                                const uint32_t room = out_page_ch - in_page;
                                const uint32_t piece = nch - done < room ? nch - done : room;
                                noc.async_write<NocOptions::TXN_ID>(
                                    pooled, acc_out, piece * elem, {.offset_bytes = src + done * elem},
                                    {.page_id = row_page + col, .offset_bytes = in_page * elem}, user_txn);
                                done += piece;
                                ++col;
                                in_page = 0;
                            }
                        }
                    }
                }
                if (q_count != 0) {
                    noc.async_write_barrier<NocOptions::TXN_ID>(user_txn);
                }
            }
            pooled.pop_front(bt);
        }
    }
    noc_async_write_set_trid(0, noc.get_noc_id());
}
