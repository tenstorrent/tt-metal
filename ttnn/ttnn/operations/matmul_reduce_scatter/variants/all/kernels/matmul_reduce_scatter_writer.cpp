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
// Hand-offs are POLLED inside every feed wait (try_handoff), so a finished piece reaches its port as soon as compute
// packs it and its staging entry is free, whatever the feed is waiting for.
// Owner tail (host plan "ot_d" > 0, perf_experiments/owner_tail): compute finishes the call's last piece (an owner
// piece) row group by row group and pushes cb_finished a whole number of rows (CN tiles each) at a time; the store
// writes each row as soon as it is pushed (no barrier between rows), so the owner-block store runs under the matmul of
// the later rows; one write barrier and one pop of the slot once every row is stored.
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
// Split shared reads (rd_split, scatter_dim -2): the row sender reads every other tile of a window on NoC 0 and the
// rest on its own NoC 1 (the multicast's NoC): the fill's DRAM traffic leaves through two NIU paths instead of one.
// Dynamic NoC mode (host): the reads on NoC 0 use transaction ids 5..8 (the reader's stream reads use 1..4 on NoC 0),
// the window barrier waits each NoC's id. Never on a core whose reader multicasts linked on NoC 0 (the top core of
// each half column, or its staggered row, other_ok = 0): a non-multicast transaction issued while a linked transaction
// is pending on the same NoC from the same core deadlocks the NIU (sanitize.h).
//
// A feed on NoC 0 (perf_experiments/a_feed_noc, scatter -1, host A_FEED_NOC / A_FEED_STAG): the same dynamic-NoC
// mechanism with rd_mode 2 (every shared read on NoC 0; rd_mode 1 = alternate tiles as above, 0 = all on this RISC's
// NoC 1) and the row senders on the diagonal. With sh_ahead the look-ahead reads use trids 10..11 (resident) and 5..8
// (streamed) in dynamic mode, clear of the reader's 1..4 / 9 on NoC 0 and the push's 12 on NoC 1. A row sender that
// is a stream column sender (other_ok = 0) keeps every read on NoC 1.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/variants/all/kernels/matmul_reduce_scatter_common.hpp"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/variants/all/kernels/matmul_reduce_scatter_zones.hpp"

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
    constexpr auto shared_args = TensorAccessorArgs<0>();
    constexpr auto out_args = TensorAccessorArgs<shared_args.next_compile_time_args_offset()>();
    // output hi of a split (no split: the output's own args, never addressed)
    [[maybe_unused]] constexpr auto out_hi_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto mc = McastArgs<
        get_named_compile_time_arg_val("shared_ct_offset"),
        get_named_compile_time_arg_val("shared_rt_offset")>();
    constexpr uint32_t T0 = 4;  // piece table base in the common args
    // remainder fold (scatter -1, perf_experiments/remainder_split): slot tiles (r, vn) for this core's remainder rows
    // are the remainder column's tiles (mrs::block_of); the shared A window is unchanged
    constexpr bool fold = get_named_compile_time_arg_val("fold") != 0;
    constexpr bool rem_first = get_named_compile_time_arg_val("rem_first") != 0;  // remainder columns first (this half)
    constexpr uint32_t win = sd_m2 ? kb * CN : CM * kb;
    constexpr uint32_t win_bytes = win * t_shared;

    const uint32_t shared_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t mailbox_addr = get_common_arg_val<uint32_t>(2);
    const uint32_t out_hi_addr = get_common_arg_val<uint32_t>(3);
    const uint32_t i_r = get_arg_val<uint32_t>(0);
    const uint32_t i_c = get_arg_val<uint32_t>(1);
    // per direction d: [mailbox offset, port xy, push word (i | n_c << 8 | R << 16)]
    uint64_t mailbox_noc[2];
    uint64_t stage_noc[2];
    uint32_t push_i[2], push_n[2], push_r[2], push_init[2];
    constexpr uint32_t entry_bytes = P * out_tile_bytes;
    // the port's staging ring ends where cb_finished ends (the port core holds no matmul CB below it: free L1)
    const uint32_t fin_end = get_read_ptr(cb_finished) + d_fin * P * out_tile_bytes;
    for (uint32_t d = 0; d < 2; ++d) {
        const uint32_t off = get_arg_val<uint32_t>(2 + 3 * d);
        const uint32_t xy = get_arg_val<uint32_t>(3 + 3 * d);
        const uint32_t pw = get_arg_val<uint32_t>(4 + 3 * d);
        mailbox_noc[d] = get_noc_addr(xy & 0xFFFF, xy >> 16, mailbox_addr + off);
        push_i[d] = pw & 0xFF;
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
    // owner tail: the last piece's rows stored so far (compute pushes them a row group at a time)
    constexpr bool ot = get_named_compile_time_arg_val("ot_d") > 0;
    uint32_t ot_stored = 0;
    // row i of the core block (slot base slot): its main tiles and, with the fold, its remainder tile
    auto store_row = [&](const mrs::CoreBlock& blk, uint32_t slot, uint32_t i) {
        const uint32_t n_lo =
            blk.col0 >= split_cols ? 0 : (blk.vn < split_cols - blk.col0 ? blk.vn : split_cols - blk.col0);
        [[maybe_unused]] const uint32_t row = blk.row0 + i;
        [[maybe_unused]] const uint32_t src = slot + i * CN * out_tile_bytes;
        [[maybe_unused]] const uint32_t page_lo = row * split_cols + blk.col0;
#ifndef MRS_ABLATE_STORE
        for (uint32_t j = 0; j < n_lo; ++j) {
            noc_async_write(src + j * out_tile_bytes, out_acc.get_noc_addr(page_lo + j), out_tile_bytes);
        }
        if constexpr (hi_cols > 0) {
            const uint32_t page_hi = row * hi_cols + blk.col0 - split_cols;  // + j, j >= n_lo
            for (uint32_t j = n_lo; j < blk.vn; ++j) {
                noc_async_write(src + j * out_tile_bytes, out_hi_acc.get_noc_addr(page_hi + j), out_tile_bytes);
            }
        }
        if constexpr (fold) {
            if (i - blk.rem_r0 < blk.rem_nr) {
                const uint32_t col = blk.rem_col;
                const uint32_t rsrc = src + blk.vn * out_tile_bytes;
                if (col < split_cols) {
                    noc_async_write(rsrc, out_acc.get_noc_addr(row * split_cols + col), out_tile_bytes);
                } else {
                    noc_async_write(rsrc, out_hi_acc.get_noc_addr(row * hi_cols + col - split_cols), out_tile_bytes);
                }
            }
        }
#endif
    };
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
            if constexpr (ot) {
                const mrs::Piece pc = mrs::read_piece(T0, hand_p);
                if (hand_p == NP - 1 && pc.act == mrs::ACT_STORE && pc.n_arr <= 1) {
                    const uint32_t slot = finished_base + (hand_p % d_fin) * P * out_tile_bytes;
                    const mrs::CoreBlock blk =
                        mrs::core_block<fold>(T0, NP, chunks_m, pc, n_row, n_col, i_r, i_c, rem_first);
                    while (ot_stored < blk.vm && cb_pages_available_at_front(cb_finished, (ot_stored + 1) * CN)) {
                        MaybeDeviceZoneScope("wr_ot_row");
                        store_row(blk, slot, ot_stored);
                        ++ot_stored;
                    }
                    if (ot_stored < blk.vm || !cb_pages_available_at_front(cb_finished, P)) {
                        return;
                    }
                    {
                        MaybeDeviceZoneScope("wr_store");  // the last rows' writes landing
                        noc_async_write_barrier();
                    }
                    cb_pop_front(cb_finished, P);
                    ++hand_p;
                    continue;
                }
            }
            if (!cb_pages_available_at_front(cb_finished, P)) {
                return;
            }
            const mrs::Piece pc = mrs::read_piece(T0, hand_p);
            const uint32_t slot = finished_base + (hand_p % d_fin) * P * out_tile_bytes;
            const mrs::CoreBlock blk = mrs::core_block<fold>(T0, NP, chunks_m, pc, n_row, n_col, i_r, i_c, rem_first);
            if (pc.act == mrs::ACT_STORE) {
                MaybeDeviceZoneScope("wr_store");
                // the core block's columns [col0, col0 + vn) cut at the split: the first n_lo to output lo
                const uint32_t n_lo =
                    blk.col0 >= split_cols ? 0 : (blk.vn < split_cols - blk.col0 ? blk.vn : split_cols - blk.col0);
                for (uint32_t i = 0; i < blk.vm; ++i) {
                    [[maybe_unused]] const uint32_t row = blk.row0 + i;
                    [[maybe_unused]] const uint32_t src = slot + i * CN * out_tile_bytes;
                    [[maybe_unused]] const uint32_t page_lo = row * split_cols + blk.col0;
#ifndef MRS_ABLATE_STORE  // perf ablation: no output writes (the write barrier stays)
                    for (uint32_t j = 0; j < n_lo; ++j) {
                        noc_async_write(src + j * out_tile_bytes, out_acc.get_noc_addr(page_lo + j), out_tile_bytes);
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
                if constexpr (fold) {  // the remainder tiles: slot (r, vn) -> output column rem_col
#ifndef MRS_ABLATE_STORE
                    const uint32_t col = blk.rem_col;
                    for (uint32_t i = blk.rem_r0; i < blk.rem_r0 + blk.rem_nr; ++i) {
                        const uint32_t row = blk.row0 + i;
                        const uint32_t src = slot + (i * CN + blk.vn) * out_tile_bytes;
                        if (col < split_cols) {
                            noc_async_write(src, out_acc.get_noc_addr(row * split_cols + col), out_tile_bytes);
                        } else {
                            noc_async_write(
                                src, out_hi_acc.get_noc_addr(row * hi_cols + col - split_cols), out_tile_bytes);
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
            const uint32_t span = mrs::span_of(blk, CN);  // valid tiles of the slot (row stride CN)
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
    // a_feed_noc read mode (dynamic NoC mode): 0 every read on this RISC's own NoC (the control), 1 alternate tiles on
    // the other NoC (scatter -2 today), 2 every read on the other NoC (NoC 0)
    constexpr uint32_t rd_mode = get_named_compile_time_arg_val("rd_mode");
    constexpr uint8_t other_noc = 1 - noc_index;
    const bool other_ok = rd_split && rd_mode != 0 && get_arg_val<uint32_t>(8) != 0;
    auto trid_of = [](uint32_t w) { return (rd_split ? 5 : 1) + (w & 3); };
    // packed4_feed knobs (host plan): res_spread = the resident K-blocks spread over the K loop (mrs::res_block);
    // sh_ahead = D > 0: the streamed K-suffix (cb_shared_str) is software-pipelined like the stream feed: its
    // multicast returns once issued (the previous send's source read is waited before the next send, which also
    // frees that slot for a read), and after each streamed window's push the DRAM reads of up to D next streamed
    // windows are issued into their slots once those are free on this core. Dedicated NoC mode only (scatter -1).
    constexpr bool res_spread = get_named_compile_time_arg_val("res_spread") != 0;
    constexpr uint32_t sh_ahead = get_named_compile_time_arg_val("sh_ahead");
    static_assert(sh_ahead == 0 || feed_ahead == 0, "sh_ahead: no feed_ahead");
    static_assert(
        sh_ahead < get_named_compile_time_arg_val("d_shared") && sh_ahead <= 3, "a slot + trid per window ahead");
    auto is_res = [](uint32_t w) { return mrs::res_block(w % nkb, nkb, nkb_res, res_spread); };
    // sh_ahead: transaction ids. Dedicated NoC mode (this RISC alone on its NoC): resident windows 1-2, streamed
    // windows 3-6 by ordinal. Dynamic NoC mode (a_feed_noc: the reads may use NoC 0, where the reader's window reads
    // use 1..4 and its landing 9): resident 10-11, streamed 5-8 (the push uses 12 on NoC 1)
    auto trid_sh = [](uint32_t ci, uint32_t k) {
        if constexpr (rd_split) {
            return ci == 0 ? 10 + (k & 1) : 5 + (k & 3);
        } else {
            return ci == 0 ? 1 + (k & 1) : 3 + (k & 3);
        }
    };
    auto is_real = [&](uint32_t w) { return !is_res(w) || mrs::read_piece(T0, w / nkb).fill; };
    // DRAM reads of window w (piece w / nkb, K-block w % nkb) into dst: valid tiles only
    auto issue = [&](uint32_t w, uint32_t dst, uint32_t trid) {
        const uint32_t p = w / nkb, b = w % nkb;
        const mrs::Piece pc = mrs::read_piece(T0, p);
        const mrs::CoreBlock blk = mrs::core_block(T0, NP, chunks_m, pc, n_row, n_col, i_r, i_c);
        noc_async_read_set_trid(trid);
        if constexpr (rd_split) {
            noc_async_read_set_trid(trid, other_noc);
        }
        // tile ordinal t of the window: odd tiles on NoC 0 when split (rd_mode 1), every tile when rd_mode 2
        auto rd = [&](uint32_t page, uint32_t l1, uint32_t t) {
            const uint8_t n = (other_ok && (rd_mode == 2 || (t & 1))) ? other_noc : noc_index;
            noc_async_read(shared_acc.get_noc_addr(page, 0, n), l1, t_shared, n);
        };
#ifndef MRS_ABLATE_DRAM  // perf ablation: stub the DRAM reads, keep the multicast
        uint32_t t = 0;
        if constexpr (sd_m2) {  // W window: kb rows x CN (the shared operand's columns: global)
            for (uint32_t kk = 0; kk < kb; ++kk) {
                for (uint32_t j = 0; j < blk.vn; ++j) {
                    rd((b * kb + kk) * Nt + blk.col0 + j, dst + (kk * CN + j) * t_shared, t++);
                }
            }
        } else {  // A window: CM rows x kb (rows: global)
            for (uint32_t i = 0; i < blk.vm; ++i) {
                for (uint32_t kk = 0; kk < kb; ++kk) {
                    rd((blk.row0 + i) * Kt + b * kb + kk, dst + (i * kb + kk) * t_shared, t++);
                }
            }
        }
#endif
    };
    uint32_t ahead = num_windows;  // window whose reads were issued as look-ahead (none)
    MRS_ACC(acc_slot);             // waiting for a free window slot (compute has not consumed the window it replaces)
    MRS_ACC(acc_dram);             // sender: DRAM read issue + barrier of the window
    MRS_ACC(acc_mcast);            // sender: multicast incl. the receivers' handshake; receiver: waiting for the window
    MRS_ACC(acc_ahead);            // sender (sh_ahead): issuing the look-ahead window's DRAM reads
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
    for (uint32_t p = 0; p < NP; ++p) {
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
