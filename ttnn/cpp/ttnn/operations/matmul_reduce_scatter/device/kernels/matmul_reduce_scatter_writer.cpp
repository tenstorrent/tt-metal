// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul-core writer (BRISC, NoC1): feed_shared_block + hand_off_block / store_block.
//
// feed_shared_block: per piece, nkb K-block windows of the shared operand (A CM x kb on scatter -1, W kb x CN on
//   scatter -2). The first nkb_res windows are the resident K-prefix (cb_shared_res, capacity = one pass over every
//   shared-operand region): on the first piece of a region (fill) the row's sender core (the first core of the row on
//   scatter -1, the last on scatter -2: host plan sh_last) reads them from DRAM and multicasts them along the row
//   (Mcast "shared"); on every later piece they are re-credited (reserve + push,
//   no NoC) because the ring wraps exactly onto the bytes of the fill. Windows past the prefix (cb_shared_str) are
//   read and multicast every piece.
// hand_off_block (PUSH, perf_experiments/port_push): a finished piece that travels on is written by this core straight
//   into its port's L1 staging ring (entry (k * n_c + i) mod R for this core's k-th piece in direction d, i = its index
//   in the port's core list, n_c = the list's length), then, once the write has landed (push_async, the default: the
//   writes carry a transaction id that a later poll sees acknowledged; otherwise a write barrier), announced with one
//   increment of this core's mailbox slot on the port, and the cb_finished slot is popped (its bytes left).
//   A push needs a free staging entry: the first R entries are free at the start (initial credits, computed here), each
//   later one is credited by the port (sem_fin_ack[d] += 1) once it sent the entry's previous occupant. No ack round
//   trip, no gather read on the port. An owner piece is stored: its
//   valid tiles are written to the output (block-relative pages), one write barrier. With an output split
//   (split_cols < out_cols) tile column col < split_cols goes to page row * split_cols + col of output lo and any
//   other column to page row * (out_cols - split_cols) + (col - split_cols) of output hi (DRAM or L1 interleaved
//   each); still one write barrier per piece.
// compact (balanced_blocks, DEST-resident valid-width compute): the finished slot holds the core's valid vm x vn tiles
// at row stride vn; the push span is vm * vn tiles and the store reads row i at slot + i * vn tiles.
// Hand-offs are POLLED inside every feed wait (try_handoff), so a finished piece reaches its port as soon as compute
// packs it and its staging entry is free, whatever the feed is waiting for.
//
// Raw-API note (op_design.md "Helpers considered and rejected"): the hand-off is a many-to-one push into a credited
// ring on another core; no helper expresses it. The multicast uses the kernel-lib Mcast helper.
//
// packed4_feed (perf_experiments/packed4_feed, host plan policy p4f: scatter -1 with 0 < res_kt < Kt):
//   res_spread: the resident K-blocks are spread over the K loop (mrs::res_block) so the re-read K-suffix windows
//     arrive one per ~nkb / (nkb - nkb_res) matmul windows instead of back to back at the tail of every piece.
//   sh_ahead D: the K-suffix multicast is sent with SourceL1Guard::CallerManaged + detail::wait_write_sources_read
//     before the next send (helper bypass, same as the reader's stream feed: the Mcast helper has no send policy
//     that returns once issued and defers the source-read wait), and after each suffix window's push the DRAM reads
//     of up to D next suffix windows are issued into their slots once free on this core (trids 3..6 by ordinal).
//   Measured (kimi_k3_dense_ffn_down_packed4_ring, same lease, fastest / slowest chip): base 1680.1 / 1787.4 us ->
//   policy 1443.6 / 1606.7 (median of 3); bit-identical to the base.
//
// Split shared reads (rd_split): the row sender reads fs_n of every fs_d tiles of a window on NoC 0 (scatter_dim -2:
// every other tile; scatter_dim -1, fill_split_sd1: 1 of 3, where the host plan rule fill_split_on holds) and the
// rest on its own NoC 1 (the multicast's NoC): the fill's DRAM traffic leaves through two NIU paths instead of one.
// On scatter_dim -1 only the cores whose reader is not a stream sender run in dynamic NoC mode (host fs 2): the
// stream senders keep dedicated mode (their per-read issue cost) and their writer reads on NoC 1 only.
// Dynamic NoC mode (host): the reads on NoC 0 use transaction ids 5..8 (the reader's stream reads use 1..4 on NoC 0),
// the window barrier waits each NoC's id. Never on a core whose reader multicasts linked on NoC 0 (the top core of
// each half column, or its staggered row, other_ok = 0): a non-multicast transaction issued while a linked transaction
// is pending on the same NoC from the same core deadlocks the NIU (sanitize.h).

// fill_granularity (perf_experiments/fill_granularity, host plan ff > 1): a resident fill window (the first piece of a
// shared-operand region) is read and multicast in ff sub-windows of kf = kb / ff K-tiles, each its own multicast round
// and its own cb_push_back of the sub-window's pages, so compute can start K-steps of the window as soon as their
// sub-window landed (cumulative waits), and the piece's last K-step trails the fill by a sub-window instead of a
// window. A K sub-range is one contiguous byte range of the window: W (kb x CN, K-rows) on scatter -2, A with one row
// per core (CM == 1, K-columns) on scatter -1 (host ff_ok). ff_ahead D (<= 3): the DRAM reads of up to D fill
// sub-windows past the one being multicast (same window, or the next fill windows', each slot free on this core) are
// in flight, each under its own transaction id, so the sender's reads continue through every multicast round.
// The window layout in L1 is unchanged: later pieces re-credit the same bytes in whole windows.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/cpp/ttnn/operations/matmul_reduce_scatter/device/kernels/matmul_reduce_scatter_args.hpp"
#include "ttnn/cpp/ttnn/operations/matmul_reduce_scatter/device/kernels/matmul_reduce_scatter_common.hpp"
#include "ttnn/cpp/ttnn/operations/matmul_reduce_scatter/device/kernels/matmul_reduce_scatter_zones.hpp"

namespace mrs_args = matmul_reduce_scatter;

using namespace dataflow_kernel_lib;

void kernel_main() {
    constexpr uint32_t cb_shared_res = get_named_compile_time_arg_val("cb_shared_res");
    constexpr uint32_t cb_shared_str = get_named_compile_time_arg_val("cb_shared_str");
    constexpr uint32_t cb_finished = get_named_compile_time_arg_val("cb_finished");
    constexpr bool sd_m2 = get_named_compile_time_arg_val("sd_m2") != 0;  // shared operand is W (columns)
    constexpr uint32_t CM = get_named_compile_time_arg_val("CM");
    constexpr uint32_t CN = get_named_compile_time_arg_val("CN");
    constexpr uint32_t P = get_named_compile_time_arg_val("P");
    constexpr uint32_t kb = get_named_compile_time_arg_val("kb");
    constexpr uint32_t nkb = get_named_compile_time_arg_val("nkb");
    constexpr uint32_t nkb_res = get_named_compile_time_arg_val("nkb_res");
    constexpr uint32_t Kt = get_named_compile_time_arg_val("Kt");
    constexpr uint32_t Nt = get_named_compile_time_arg_val("Nt");
    constexpr uint32_t NP = get_named_compile_time_arg_val("NP");
    constexpr uint32_t chunks_m = get_named_compile_time_arg_val("chunks_m");
    constexpr uint32_t n_row = get_named_compile_time_arg_val("n_row");
    constexpr uint32_t n_col = get_named_compile_time_arg_val("n_col");
    constexpr uint32_t t_shared = get_named_compile_time_arg_val("t_shared");
    constexpr uint32_t d_fin = get_named_compile_time_arg_val("d_fin");
    constexpr uint32_t out_cols = get_named_compile_time_arg_val("out_cols");
    constexpr uint32_t split_cols = get_named_compile_time_arg_val("split_cols");  // out_cols: no split
    constexpr uint32_t hi_cols = out_cols - split_cols;
    static_assert(split_cols > 0 && split_cols <= out_cols, "split inside the output");
    constexpr uint32_t sem_ack0 = get_named_compile_time_arg_val("sem_ack0");
    constexpr uint32_t out_tile_bytes = get_named_compile_time_arg_val("tile_bytes");  // the output: bf16
    // balanced_blocks (valid-width compute): the finished slot holds the valid vm x vn tiles compactly (row stride vn)
    constexpr bool compact = get_named_compile_time_arg_val("compact") != 0;
    // s1fix remainder fold: slot tiles (r, vn) of this core's remainder rows are the remainder column's tiles
    constexpr bool fold = get_named_compile_time_arg_val("fold") != 0;
    static_assert(!fold || (!compact && !sd_m2), "fold: scatter -1, slots at row stride CN");
    constexpr auto shared_args = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<shared_args.next_compile_time_args_offset()>();
    // output hi of a split (no split: the output's own args, never addressed)
    [[maybe_unused]] constexpr auto out_hi_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto mc = McastArgs<
        get_named_compile_time_arg_val("shared_ct_offset"),
        get_named_compile_time_arg_val("shared_rt_offset")>();
    constexpr uint32_t T0 = mrs::table_base(mrs_args::writer_common::TABLE);  // piece table base
    constexpr uint32_t win = sd_m2 ? kb * CN : CM * kb;
    constexpr uint32_t win_bytes = win * t_shared;

    const uint32_t shared_addr = get_common_arg_val<uint32_t>(mrs_args::writer_common::SHARED_ADDR);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(mrs_args::writer_common::OUT_ADDR);
    const uint32_t mailbox_addr = get_common_arg_val<uint32_t>(mrs_args::writer_common::MAILBOX_ADDR);
    const uint32_t out_hi_addr = get_common_arg_val<uint32_t>(mrs_args::writer_common::OUT_HI_ADDR);
    namespace core_word = mrs_args::core_word;
    mrs::set_chip(mrs_args::writer_common::TABLE);
    const uint32_t core = get_arg_val<uint32_t>(mrs_args::writer_rt::CORE);
    const uint32_t i_r = core & core_word::W_FIELD_MASK;
    const uint32_t i_c = (core >> core_word::W_I_C_SHIFT) & core_word::W_FIELD_MASK;
    const uint32_t link = (core >> core_word::W_LINK_SHIFT) & 1;
    // per direction d: this core's port (d, link) and its index in that port's core list
    uint64_t mailbox_noc[2];
    uint64_t stage_noc[2];
    uint32_t push_i[2], push_n[2], push_r[2], push_init[2];
    constexpr uint32_t entry_bytes = P * out_tile_bytes;
    // the port's staging ring ends where cb_finished ends (the port core holds no matmul CB below it: free L1)
    const uint32_t fin_end = get_read_ptr(cb_finished) + d_fin * P * out_tile_bytes;
    for (uint32_t d = 0; d < 2; ++d) {
        const uint32_t port = mrs_args::writer_common::PORT0 + mrs_args::writer_common::WORDS_PER_PORT *
                                                                   (mrs_args::writer_common::PORT_LINKS * d + link);
        const uint32_t xy = get_common_arg_val<uint32_t>(port);
        const uint32_t pw = get_common_arg_val<uint32_t>(port + 1);
        push_i[d] = (core >> (core_word::W_INDEX_SHIFT + 8 * d)) & 0xFF;
        mailbox_noc[d] = get_noc_addr(xy & 0xFFFF, xy >> 16, mailbox_addr + push_i[d] * mrs_args::MAILBOX_STRIDE);
        push_n[d] = (pw >> 8) & 0xFF;
        push_r[d] = pw >> 16;
        // entries free at the start: this core's sequence numbers k * n_c + i below R
        push_init[d] =
            (push_n[d] == 0 || push_i[d] >= push_r[d]) ? 0 : (push_r[d] - push_i[d] + push_n[d] - 1) / push_n[d];
        stage_noc[d] = get_noc_addr(xy & 0xFFFF, xy >> 16, fin_end - push_r[d] * entry_bytes);
    }
    volatile tt_l1_ptr uint32_t* credits[2] = {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_ack0)),
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_ack0 + 1))};
    const auto shared_acc = TensorAccessor(shared_args, shared_addr, t_shared);
    const auto out_acc = TensorAccessor(out_args, out_addr, out_tile_bytes);
    [[maybe_unused]] const auto out_hi_acc = TensorAccessor(out_hi_args, out_hi_addr, out_tile_bytes);
    const uint32_t finished_base = get_read_ptr(cb_finished);  // slot 0 (nothing popped yet)

    // ---- hand_off_block (push) / store_block, polled
    // push_async: the push's writes carry transaction id push_trid and the writer never waits for them: a later poll
    // sees them acked (landed on the port), then increments the mailbox and pops the slot. Otherwise a write barrier.
    constexpr bool push_async = get_named_compile_time_arg_val("push_async") != 0;
    constexpr uint32_t push_trid = 12;  // reader windows 1..4, split shared reads 5..8, landing 9
    uint32_t hand_p = 0;                // next piece to hand off (cb_finished front)
    uint32_t sent[2] = {0, 0};
    bool pending = false;  // push_async: a push's writes are in flight (piece hand_p, direction pend_d)
    uint32_t pend_d = 0;
    MRS_ACC(acc_push);  // push: write issue + write barrier (the bytes landed on the port)
    auto try_handoff = [&]() {
        while (hand_p < NP) {
            if (pending) {
                if (!ncrisc_noc_nonposted_write_with_transaction_id_flushed(noc_index, push_trid)) {
                    return;
                }
                noc_semaphore_inc(mailbox_noc[pend_d], 1);  // the span landed on the port
                sent[pend_d] += 1;
                pending = false;
                cb_pop_front(cb_finished, P);
                ++hand_p;
                continue;
            }
            if (!cb_pages_available_at_front(cb_finished, P)) {
                return;
            }
            const mrs::Piece pc = mrs::read_piece(T0, hand_p);
            const uint32_t slot = finished_base + (hand_p % d_fin) * P * out_tile_bytes;
            const mrs::CoreBlock blk = mrs::core_block<fold>(T0, NP, chunks_m, pc, n_row, n_col, i_r, i_c);
            if (pc.act == mrs::ACT_STORE) {
                MaybeDeviceZoneScope("wr_store");
                // the core block's columns [col0, col0 + vn) cut at the split: the first n_lo to output lo
                const uint32_t n_lo =
                    blk.col0 >= split_cols ? 0 : (blk.vn < split_cols - blk.col0 ? blk.vn : split_cols - blk.col0);
                for (uint32_t i = 0; i < blk.vm; ++i) {
                    [[maybe_unused]] const uint32_t row = blk.row0 + i;
                    [[maybe_unused]] const uint32_t src = slot + i * (compact ? blk.vn : CN) * out_tile_bytes;
                    [[maybe_unused]] const uint32_t page_lo = row * split_cols + blk.col0;
#ifndef MRS_ABLATE_STORE  // perf ablation: no output writes (the write barrier stays)
                    for (uint32_t j = 0; j < n_lo; ++j) {
                        noc_async_write(src + j * out_tile_bytes, out_acc.get_noc_addr(page_lo + j), out_tile_bytes);
                    }
                    if constexpr (fold) {
                        static_assert(!fold || hi_cols == 0, "fold: no split output");
                        if (i - blk.rem_r0 < blk.rem_nr) {
                            noc_async_write(
                                src + blk.vn * out_tile_bytes,
                                out_acc.get_noc_addr(row * split_cols + blk.rem_col),
                                out_tile_bytes);
                        }
                    }
                    if constexpr (hi_cols > 0) {
                        const uint32_t page_hi = row * hi_cols + blk.col0 - split_cols;  // + j, j >= n_lo
                        for (uint32_t j = n_lo; j < blk.vn; ++j) {
                            noc_async_write(
                                src + j * out_tile_bytes, out_hi_acc.get_noc_addr(page_hi + j), out_tile_bytes);
                        }
                    }
#endif
                }
                noc_async_write_barrier();
                cb_pop_front(cb_finished, P);
                ++hand_p;
                continue;
            }
            const uint32_t d = pc.act;
            const uint32_t k = sent[d];
            invalidate_l1_cache();
            if (push_init[d] + *credits[d] < k + 1) {
                return;  // the port has not freed this core's next staging entry yet
            }
            MRS_ACC_START(acc_push);
            // valid tiles of the slot (row stride CN, or vn when compact)
            const uint32_t span =
                fold ? mrs::fold_span(blk, CN) : (compact ? blk.vm * blk.vn : (blk.vm - 1) * CN + blk.vn);
            const uint64_t dst = stage_noc[d] + ((k * push_n[d] + push_i[d]) % push_r[d]) * entry_bytes;
#ifdef MRS_ABLATE_GATHER  // perf ablation: one tile per push, same pushes, barriers and signals
            const uint32_t bytes = out_tile_bytes;
#else
            const uint32_t bytes = span * out_tile_bytes;
#endif
            if constexpr (push_async) {
                for (uint32_t off = 0; off < bytes; off += NOC_MAX_BURST_SIZE) {
                    const uint32_t n = bytes - off < NOC_MAX_BURST_SIZE ? bytes - off : NOC_MAX_BURST_SIZE;
                    noc_async_write_one_packet_with_trid(slot + off, dst + off, n, push_trid);
                }
                noc_async_write_set_trid(0);  // later writes (multicast, stores) untagged
                MRS_ACC_STOP(acc_push);
                pending = true;
                pend_d = d;
            } else {
                noc_async_write(slot, dst, bytes);
                noc_async_write_barrier();  // landed on the port before the mailbox says so
                MRS_ACC_STOP(acc_push);
                noc_semaphore_inc(mailbox_noc[d], 1);
                sent[d] = k + 1;
                cb_pop_front(cb_finished, P);
                ++hand_p;
            }
        }
    };

    // ---- feed_shared_block, software-pipelined on the sender like the stream feed: the next window's DRAM reads
    // (same CB, a real window, slot free on this core) are issued before this window is multicast, each window under
    // its own transaction id. Re-credited resident windows move no data.
    Noc noc;
    auto tx = mc.optional_sender(noc);
    auto rx = mc.optional_receiver(noc);
    constexpr uint32_t num_windows = NP * nkb;
    constexpr uint32_t chunks_shared = get_named_compile_time_arg_val("chunks_shared");
    constexpr uint32_t feed_ahead =
        get_named_compile_time_arg_val("feed_ahead");  // 0 none, 1 before / 2 after the barrier
    constexpr uint32_t cap_windows[2] = {chunks_shared * nkb_res, get_named_compile_time_arg_val("d_shared")};
    const uint32_t base[2] = {
        nkb_res > 0 ? get_write_ptr(cb_shared_res) : 0, nkb_res < nkb ? get_write_ptr(cb_shared_str) : 0};
    uint32_t pushed[2] = {0, 0};  // windows pushed per CB (resident prefix, streamed suffix)
    constexpr bool rd_split = get_named_compile_time_arg_val("rd_split") != 0;  // dynamic NoC mode
    // fill_split_sd1: fs_n of every fs_d tiles of a window on NoC 0 (the round start: 1 of 2)
    constexpr uint32_t fs_n = get_named_compile_time_arg_val("fs_n");
    constexpr uint32_t fs_d = get_named_compile_time_arg_val("fs_d");
    static_assert(fs_d >= 1 && fs_n <= fs_d, "fs_n of fs_d tiles on NoC 0");
    constexpr uint8_t other_noc = 1 - noc_index;
    const bool other_ok = rd_split && ((core >> core_word::W_OTHER_OK_SHIFT) & 1) != 0;
    auto trid_of = [](uint32_t w) { return (rd_split ? 5 : 1) + (w & 3); };
    // packed4_feed knobs (host plan): res_spread = the resident K-blocks spread over the K loop (mrs::res_block);
    // sh_ahead = D > 0: the streamed K-suffix (cb_shared_str) is software-pipelined like the stream feed: its
    // multicast returns once issued (the previous send's source read is waited before the next send, which also
    // frees that slot for a read), and after each streamed window's push the DRAM reads of up to D next streamed
    // windows are issued into their slots once those are free on this core. Dedicated NoC mode only (scatter -1).
    constexpr bool res_spread = get_named_compile_time_arg_val("res_spread") != 0;
    constexpr uint32_t sh_ahead = get_named_compile_time_arg_val("sh_ahead");
    static_assert(sh_ahead == 0 || (feed_ahead == 0 && !rd_split), "sh_ahead: dedicated NoC mode, no feed_ahead");
    static_assert(
        sh_ahead < get_named_compile_time_arg_val("d_shared") && sh_ahead <= 3, "a slot + trid per window ahead");
    auto is_res = [](uint32_t w) { return mrs::res_block(w % nkb, nkb, nkb_res, res_spread); };
    // sh_ahead: transaction ids (this RISC alone on its NoC): resident windows 1-2, streamed windows 3-6 by ordinal
    auto trid_sh = [](uint32_t ci, uint32_t k) { return ci == 0 ? 1 + (k & 1) : 3 + (k & 3); };
    auto is_real = [&](uint32_t w) { return !is_res(w) || mrs::read_piece(T0, w / nkb).fill; };
    // DRAM reads of window w (piece w / nkb, K-block w % nkb) into dst: valid tiles only
    auto issue_k = [&](uint32_t w, uint32_t dst, uint32_t trid, uint32_t k0, uint32_t k1) {
        const uint32_t p = w / nkb, b = w % nkb;
        const mrs::Piece pc = mrs::read_piece(T0, p);
        const mrs::CoreBlock blk = mrs::core_block<fold>(T0, NP, chunks_m, pc, n_row, n_col, i_r, i_c);
        noc_async_read_set_trid(trid);
        if constexpr (rd_split) {
            noc_async_read_set_trid(trid, other_noc);
        }
        // tile ordinal t of the window: the last fs_n of every fs_d tiles on NoC 0 when split (1 / 2: the odd tiles)
        auto rd = [&](uint32_t page, uint32_t l1, uint32_t t) {
            const uint8_t n = (other_ok && (t % fs_d) >= fs_d - fs_n) ? other_noc : noc_index;
            noc_async_read(shared_acc.get_noc_addr(page, 0, n), l1, t_shared, n);
        };
#ifndef MRS_ABLATE_DRAM  // perf ablation: stub the DRAM reads, keep the multicast
        uint32_t t = 0;
        if constexpr (sd_m2) {  // W window: kb rows x CN (the shared operand's columns: global)
            for (uint32_t kk = k0; kk < k1; ++kk) {
                for (uint32_t j = 0; j < blk.vn; ++j) {
                    rd((b * kb + kk) * Nt + blk.col0 + j, dst + (kk * CN + j) * t_shared, t++);
                }
            }
        } else {  // A window: CM rows x kb (rows: global)
            for (uint32_t i = 0; i < blk.vm; ++i) {
                for (uint32_t kk = k0; kk < k1; ++kk) {
                    rd((blk.row0 + i) * Kt + b * kb + kk, dst + (i * kb + kk) * t_shared, t++);
                }
            }
        }
#endif
    };
    auto issue = [&](uint32_t w, uint32_t dst, uint32_t trid) { issue_k(w, dst, trid, 0, kb); };
    // fill_granularity: sub-window s of a fill window = K-tiles [s kf, (s + 1) kf): its bytes in the window and pages
    constexpr uint32_t ff = get_named_compile_time_arg_val("ff");
    // sub-windows whose reads may be issued past the one being sent (each its own transaction id)
    constexpr uint32_t ff_ahead = get_named_compile_time_arg_val("ff_ahead");
    static_assert(ff_ahead <= 3, "a read trid per fill sub-window in flight");
    static_assert(ff >= 1 && kb % ff == 0, "fill sub-windows divide the window's K");
    static_assert(ff == 1 || sd_m2 || CM == 1, "a K sub-range of an A window is contiguous only with one row");
    static_assert(ff == 1 || (sh_ahead == 0 && feed_ahead == 0), "fill sub-windows: no other window look-ahead");
    constexpr uint32_t kf = kb / ff;
    // resident windows per CB pass (ff > 1 only with a resident prefix: the host's ff_ok); 1 keeps the dead path's
    // modulus defined when there is none
    constexpr uint32_t cap_res = cap_windows[0] > 0 ? cap_windows[0] : 1;
    constexpr uint32_t sub_pages = sd_m2 ? kf * CN : kf;
    constexpr uint32_t sub_bytes = sub_pages * t_shared;
    auto trid_ff = [](uint32_t q) { return (rd_split ? 5 : 1) + (q & 3); };
    uint32_t fq = 0, fq_issued = 0;  // fill sub-windows sent / whose reads are issued (sender)
    uint32_t cw = 0, cs = 0;         // the next fill sub-window to issue: window cw, sub-window cs
    uint32_t ahead = num_windows;    // window whose reads were issued as look-ahead (none)
    MRS_ACC(acc_slot);               // waiting for a free window slot (compute has not consumed the window it replaces)
    MRS_ACC(acc_dram);               // sender: DRAM read issue + barrier of the window
    MRS_ACC(acc_mcast);  // sender: multicast incl. the receivers' handshake; receiver: waiting for the window
    MRS_ACC(acc_ahead);  // sender (sh_ahead): issuing the look-ahead window's DRAM reads
    // sh_ahead: streamed windows (ordinal k in cb_shared_str) whose reads are issued: [0, sh_issued); sh_next = the
    // window index of ordinal sh_issued (num_windows: none left)
    auto next_streamed = [&](uint32_t w) {
        while (w < num_windows && is_res(w)) {
            ++w;
        }
        return w;
    };
    uint32_t sh_issued = 0;
    uint32_t sh_next = sh_ahead != 0 ? next_streamed(0) : num_windows;
    auto sh_issue_next = [&]() {
        issue(sh_next, base[1] + (sh_issued % cap_windows[1]) * win_bytes, trid_sh(1, sh_issued));
        ++sh_issued;
        sh_next = next_streamed(sh_next + 1);
    };
    // after the push of streamed ordinal k (pushed[1] == k + 1): ordinals k + 1 .. k + sh_ahead, slot free on this core
    auto sh_look_ahead = [&]() {
        const uint32_t k = pushed[1] - 1;
        while (sh_next < num_windows && sh_issued <= k + sh_ahead &&
               cb_pages_reservable_at_back(cb_shared_str, (sh_issued - k) * win)) {
            MRS_ACC_START(acc_ahead);
            sh_issue_next();
            MRS_ACC_STOP(acc_ahead);
        }
    };
    // first_pass_merge (host plan merge, whole K resident): compute runs pieces 0 and 1 in one pass that pops each
    // resident window once, so piece 1's re-credit of the resident windows is skipped
    constexpr bool merge = get_named_compile_time_arg_val("merge") != 0;
    static_assert(!merge || nkb_res == nkb, "first-pass merge: the whole K of the shared operand resident");
    for (uint32_t p = 0; p < NP; ++p) {
        if (merge && p == 1) {
            continue;
        }
        MaybeDeviceZoneScope("wr_piece");
        for (uint32_t bb = 0; bb < nkb; ++bb) {
            const uint32_t w = p * nkb + bb;
            const uint32_t ci = is_res(w) ? 0 : 1;
            const uint32_t cb = ci == 0 ? cb_shared_res : cb_shared_str;
            MRS_ACC_START(acc_slot);
            while (!cb_pages_reservable_at_back(cb, win)) {
                try_handoff();
            }
            cb_reserve_back(cb, win);
            MRS_ACC_STOP(acc_slot);
            if (ff > 1 && ci == 0 && is_real(w)) {
                // fill_granularity: the fill window in ff sub-windows (see the file header)
                const uint32_t dst = base[0] + (pushed[0] % cap_res) * win_bytes;
                for (uint32_t s = 0; s < ff; ++s) {
#ifdef MRS_ABLATE_MCAST  // perf ablation: no multicast (windows pushed locally)
                    if (false) {
#else
                    if (tx) {
#endif
                        MRS_ACC_START(acc_dram);
                        // issue the fill sub-window at the cursor: in window w, or in a later window when every
                        // window from w to it is a fill window of the resident CB whose slot is free on this core
                        auto issue_next = [&]() -> bool {
                            if (cw != w) {
                                for (uint32_t x = w + 1; x <= cw; ++x) {
                                    if (x >= num_windows || !is_res(x) || !is_real(x)) {
                                        return false;
                                    }
                                }
                                if (!cb_pages_reservable_at_back(cb_shared_res, (cw - w + 1) * win)) {
                                    return false;
                                }
                            }
                            const uint32_t d = base[0] + ((pushed[0] + cw - w) % cap_res) * win_bytes;
                            issue_k(cw, d, trid_ff(fq_issued), cs * kf, (cs + 1) * kf);
                            ++fq_issued;
                            if (++cs == ff) {
                                cs = 0;
                                ++cw;
                            }
                            return true;
                        };
                        if (fq_issued == fq) {  // nothing issued ahead: this sub-window first
                            cw = w;
                            cs = s;
                            issue_next();
                        }
                        while (fq_issued <= fq + ff_ahead && issue_next()) {
                        }
                        noc_async_read_barrier_with_trid(trid_ff(fq));
                        if constexpr (rd_split) {
                            noc_async_read_barrier_with_trid(trid_ff(fq), other_noc);
                        }
                        MRS_ACC_STOP(acc_dram);
                        MRS_ACC_START(acc_mcast);
                        const uint32_t src = dst + s * sub_bytes;
                        if constexpr (rd_split) {
                            tx->template send<SourceL1Guard::CallerManaged>(src, src, sub_bytes);
                            noc_async_writes_flushed();
                        } else {
                            tx->send(src, src, sub_bytes);
                        }
                        MRS_ACC_STOP(acc_mcast);
                    } else if (rx) {
#ifndef MRS_ABLATE_MCAST
                        MRS_ACC_START(acc_mcast);
                        rx->receive();
                        MRS_ACC_STOP(acc_mcast);
#endif
                    }
                    cb_push_back(cb, sub_pages);
                    ++fq;
                    try_handoff();
                }
                ++pushed[0];
                continue;
            }
            if (is_real(w)) {
                const uint32_t dst = base[ci] + (pushed[ci] % cap_windows[ci]) * win_bytes;
#ifdef MRS_ABLATE_MCAST  // perf ablation: no multicast (windows pushed locally)
                if (false) {
#else
                if (tx) {
#endif
                    MRS_ACC_START(acc_dram);
                    const uint32_t trid = sh_ahead ? trid_sh(ci, pushed[ci]) : trid_of(w);
                    if (sh_ahead != 0 && ci == 1) {
                        if (sh_issued == pushed[1]) {  // not issued ahead
                            sh_issue_next();
                        }
                    } else if (ahead != w) {
                        issue(w, dst, trid);
                    }
                    // look-ahead: the next window (same CB, a real window, slot free on this core), its reads issued
                    // before (feed_ahead 1) or after (feed_ahead 2) this window's read barrier
                    const uint32_t nw = w + 1;
                    auto look_ahead = [&]() {
                        if (nw < num_windows && is_res(nw) == (ci == 0) && is_real(nw) &&
                            cb_pages_reservable_at_back(cb, 2 * win)) {
                            issue(nw, base[ci] + ((pushed[ci] + 1) % cap_windows[ci]) * win_bytes, trid_of(nw));
                            ahead = nw;
                        }
                    };
                    if constexpr (feed_ahead == 1) {
                        look_ahead();
                    }
                    noc_async_read_barrier_with_trid(trid);
                    if constexpr (rd_split) {
                        noc_async_read_barrier_with_trid(trid, other_noc);
                    }
                    if constexpr (feed_ahead == 2) {
                        look_ahead();
                    }
                    MRS_ACC_STOP(acc_dram);
                    MRS_ACC_START(acc_mcast);
                    const bool piped = sh_ahead != 0 && ci == 1;
                    if (piped) {
                        // the previous send has read its source (it frees that slot for a later read)
                        if constexpr (rd_split) {
                            noc_async_writes_flushed();  // dynamic NoC mode: the trid-0 flush is dedicated-mode only
                        } else {
                            detail::wait_write_sources_read(noc);
                        }
                        tx->template send<SourceL1Guard::CallerManaged>(dst, dst, win_bytes);
                    } else if constexpr (rd_split) {
                        // dynamic NoC mode: the helper's Guard (a trid-0 writes-flushed) is dedicated-mode only; the
                        // same guard by hand: return once the NoC has read the window's source
                        tx->template send<SourceL1Guard::CallerManaged>(dst, dst, win_bytes);
                        noc_async_writes_flushed();
                    } else {
                        tx->send(dst, dst, win_bytes);
                    }
                    MRS_ACC_STOP(acc_mcast);
                } else if (rx) {
#ifndef MRS_ABLATE_MCAST
                    MRS_ACC_START(acc_mcast);
                    rx->receive();
                    MRS_ACC_STOP(acc_mcast);
#endif
                }
            }
            cb_push_back(cb, win);
            ++pushed[ci];
#ifndef MRS_ABLATE_MCAST  // the ablation drops the sender's reads with its multicast
            if constexpr (sh_ahead != 0) {
                if (ci == 1 && tx) {
                    sh_look_ahead();
                }
            }
#endif
            try_handoff();
        }
        MRS_ACC_EMIT("wr_slot_cyc", acc_slot);
        MRS_ACC_EMIT("wr_dram_cyc", acc_dram);
        MRS_ACC_EMIT("wr_mcast_cyc", acc_mcast);
        MRS_ACC_EMIT("wr_push_cyc", acc_push);
        if constexpr (sh_ahead != 0) {
            MRS_ACC_EMIT("wr_ahead_cyc", acc_ahead);
        }
    }
    {
        MaybeDeviceZoneScope("wr_tail");  // hand-offs / stores still pending after the last window
        while (hand_p < NP) {
            try_handoff();
        }
    }
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    if constexpr (rd_split) {  // dynamic NoC mode: the read command buffers also carry this RISC's atomics
        noc_async_read_set_trid(0);
        noc_async_read_set_trid(0, other_noc);
    }
}
