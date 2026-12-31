// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul-core reader (NCRISC, NoC0): feed_stream_block + land_block.
//
// feed_stream_block: per piece, nkb K-block windows of the streamed operand (W kb x CN on scatter -1, A CM x kb on
// scatter -2), each read from DRAM by the first core of its grid column (valid tiles only; the nominal window keeps
// its CM x CN shape so ragged cores push / pop the same counts) and multicast down the column (Mcast "stream").
// land_block: every arrival this core consumes, in consumption order, is credited into cb_land once this core's own
// arrival counter for its stream reaches the host threshold (L1 landing: the router already wrote the bytes into
// this core's land-all slot; DRAM landing: read the slot's page from the scratch tensor). Cut-through arrivals (Perf 1,
// bucket all, perf_experiments/subunit_arrival): the upstream port's fused increment on THIS core's last packet bumps
// the counter (a per-stream global semaphore on the matmul rectangle), so the core finishes as soon as its own block
// landed instead of after the whole unit; threshold = the core's stream ordinal + 1 (the piece table's thr). The
// counters are re-armed at the end by decrementing what this call consumed (never stored to 0: the next call's first
// increment may already be there).
// Several stream senders per line (MRS_MS = ms > 1, perf_experiments/stream_multi_sender): each window is read and
// multicast in ms parts by ms senders of the line (channels "stream", "stream1", ...), see the MRS_MS section.
// narrow (balanced_blocks, scatter -1 with valid-width compute): a W window holds its column's valid vn columns of
// the piece at row stride vn, so the sender's DRAM reads AND multicast bytes scale with the valid width (kb x vn
// tiles; with several senders each multicasts its rows of that narrower window); the slot keeps kb x CN pages.
// Arrivals are POLLED in every wait of the feed (try_land), so a late arrival never blocks the next piece's windows
// and compute, which may be waiting for that arrival before it frees a window, is never starved of its credit.
//
// Raw-API note (op_design.md "Helpers considered and rejected"): landing credits are a semaphore poll + CB credit of
// bytes a remote chip wrote; no helper covers it. The multicast uses the kernel-lib Mcast helper.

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
    constexpr uint32_t cb_stream = get_named_compile_time_arg_val("cb_stream");
    constexpr uint32_t cb_land = get_named_compile_time_arg_val("cb_land");
    constexpr bool sd_m2 = get_named_compile_time_arg_val("sd_m2") != 0;  // streamed operand is A (rows)
    constexpr uint32_t CM = get_named_compile_time_arg_val("CM");
    constexpr uint32_t CN = get_named_compile_time_arg_val("CN");
    constexpr uint32_t P = get_named_compile_time_arg_val("P");
    constexpr uint32_t kb = get_named_compile_time_arg_val("kb");
    constexpr uint32_t nkb = get_named_compile_time_arg_val("nkb");
    constexpr uint32_t Kt = get_named_compile_time_arg_val("Kt");
    constexpr uint32_t Nt = get_named_compile_time_arg_val("Nt");
    constexpr uint32_t blk_rows = get_named_compile_time_arg_val("blk_rows");
    constexpr uint32_t blk_cols = get_named_compile_time_arg_val("blk_cols");
    constexpr uint32_t NP = get_named_compile_time_arg_val("NP");
    constexpr uint32_t chunks_m = get_named_compile_time_arg_val("chunks_m");
    constexpr uint32_t n_row = get_named_compile_time_arg_val("n_row");
    constexpr uint32_t n_col = get_named_compile_time_arg_val("n_col");
    constexpr uint32_t L = get_named_compile_time_arg_val("L");
    constexpr uint32_t t_stream = get_named_compile_time_arg_val("t_stream");
    constexpr bool land_dram = get_named_compile_time_arg_val("land_dram") != 0;
    constexpr uint32_t n_land_slots = get_named_compile_time_arg_val("n_land_slots");
    constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("tile_bytes");  // landed partials: bf16
    constexpr auto stream_args = TensorAccessorArgs<0>();
    [[maybe_unused]] constexpr auto scratch_args = TensorAccessorArgs<stream_args.next_compile_time_args_offset()>();
    constexpr auto mc = McastArgs<
        get_named_compile_time_arg_val("stream_ct_offset"),
        get_named_compile_time_arg_val("stream_rt_offset")>();
    constexpr bool dyn_noc = get_named_compile_time_arg_val("dyn_noc") != 0;  // dynamic NoC mode (split shared reads)
    constexpr uint32_t T0 = mrs::table_base(mrs_args::reader_common::TABLE);  // piece table base
    constexpr uint32_t trid_land = 9;  // landing read-back (window reads use 1..4; the writer's split reads 5..8)
    constexpr uint32_t win = sd_m2 ? CM * kb : kb * CN;
    constexpr uint32_t win_bytes = win * t_stream;
    // balanced_blocks (host plan vw, scatter -1): the W window holds the column's VALID vn columns at row stride vn
    // (the slot keeps its nominal kb x CN pages), so its DRAM reads and multicast bytes scale with the piece's valid
    // width; compute reads it with in1_k_stride vn
    constexpr bool narrow = get_named_compile_time_arg_val("narrow") != 0;
    static_assert(!narrow || !sd_m2, "narrow windows: the scatter -1 W stream");
    // s1fix remainder fold: the W window's column vn carries this grid column's remainder column (mrs::core_block)
    constexpr bool fold = get_named_compile_time_arg_val("fold") != 0;
    static_assert(!fold || (!narrow && !sd_m2), "fold: scatter -1, full-width W windows");
    // first_pass_merge (host plan merge): pieces 0 and 1 are computed in one K-interleaved pass, so their windows go
    // out in pass order: window w < 2 nkb is piece w % 2's K-block w / 2 (then piece 2's K-block 0, ... as before)
    constexpr bool merge = get_named_compile_time_arg_val("merge") != 0;
    auto piece_of = [](uint32_t w) { return (merge && w < 2 * nkb) ? (w & 1) : w / nkb; };
    auto kblock_of = [](uint32_t w) { return (merge && w < 2 * nkb) ? (w >> 1) : w % nkb; };

    const uint32_t stream_addr = get_common_arg_val<uint32_t>(mrs_args::reader_common::STREAM_ADDR);
    const uint32_t scratch_addr = get_common_arg_val<uint32_t>(mrs_args::reader_common::SCRATCH_ADDR);
    constexpr uint32_t chips = get_named_compile_time_arg_val("chips");
    const uint32_t chip = get_common_arg_val<uint32_t>(mrs_args::reader_common::CHIP);
    mrs::set_chip(mrs_args::reader_common::CHIP);
    auto owner_of = [chip](const mrs::Piece& pc) {  // the table holds the owner relative to this chip
        const uint32_t o = pc.o + chip;
        return o >= chips ? o - chips : o;
    };
    namespace core_word = mrs_args::core_word;
    const uint32_t core = get_arg_val<uint32_t>(mrs_args::reader_rt::CORE);
    const uint32_t i_r = core & core_word::FIELD_MASK;
    const uint32_t i_c = (core >> core_word::I_C_SHIFT) & core_word::FIELD_MASK;
    [[maybe_unused]] const uint32_t k_global = (core >> core_word::K_GLOBAL_SHIFT) & core_word::FIELD_MASK;

    const auto stream_acc = TensorAccessor(stream_args, stream_addr, t_stream);
    // this core's arrival counters, one per stream (global semaphores: same L1 address on every matmul core)
    const uint32_t landed_addr[2] = {
        get_common_arg_val<uint32_t>(mrs_args::reader_common::LANDED0),
        get_common_arg_val<uint32_t>(mrs_args::reader_common::LANDED1)};
    volatile tt_l1_ptr uint32_t* landed[2] = {
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(landed_addr[0]),
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(landed_addr[1])};

    // ---- land_block, polled: credit every arrival (in consumption order) whose threshold is reached
    uint32_t land_p = 0, land_a = 0, landed_count = 0;
    uint32_t consumed[2] = {0, 0};  // arrivals credited per stream: the re-arm amount
    auto try_land = [&]() {
        while (land_p < NP) {
            const mrs::Piece pc = mrs::read_piece(T0, land_p);
            if (land_a >= pc.n_arr) {
                ++land_p;
                land_a = 0;
                continue;
            }
            const uint32_t d = land_a == 0 ? pc.d0 : pc.d1;
            const uint32_t thr = land_a == 0 ? pc.thr0 : pc.thr1;
            invalidate_l1_cache();
#ifndef MRS_ABLATE_LAND  // perf ablation: credit arrivals without waiting for them
            if (*landed[d] < thr) {
                return;
            }
#endif
            if constexpr (land_dram) {
                if (!cb_pages_reservable_at_back(cb_land, P)) {
                    return;
                }
                cb_reserve_back(cb_land, P);
                const auto scratch_acc = TensorAccessor(scratch_args, scratch_addr, P * tile_bytes);
                noc_async_read_set_trid(trid_land);  // own id: never waits on a look-ahead window read
                noc_async_read(
                    scratch_acc.get_noc_addr(k_global * n_land_slots + landed_count),
                    get_write_ptr(cb_land),
                    P * tile_bytes);
                noc_async_read_barrier_with_trid(trid_land);
            } else {
                cb_reserve_back(cb_land, P);  // land-all region: always free
            }
            cb_push_back(cb_land, P);
            ++land_a;
            ++landed_count;
            ++consumed[d];
        }
    };

    // ---- feed_stream_block, software-pipelined on the sender: window w + 1's DRAM reads are issued (when its slot
    // is free on this core) before window w is multicast, each window under its own transaction id, so the reads of
    // one window overlap the multicast of the previous one. Receivers take the windows in order.
    Noc noc;
    auto tx = mc.optional_sender(noc);
    [[maybe_unused]] auto rx = mc.optional_receiver(noc);
    constexpr uint32_t num_windows = NP * nkb;
    constexpr uint32_t cap_windows = get_named_compile_time_arg_val("d_stream");
    constexpr uint32_t feed_ahead =
        get_named_compile_time_arg_val("feed_ahead");       // 0 none, 1 before / 2 after the barrier
    const uint32_t stream_base = get_write_ptr(cb_stream);  // slot 0 (nothing pushed yet)
    // packed4_feed knob (host plan st_ahead): look-ahead depth = windows past w whose DRAM reads may be in flight
    // after w's push (0: the default, 1 with a 3rd window slot); each needs its own slot (< d_stream) and trid (<= 3)
    constexpr uint32_t st_ahead = get_named_compile_time_arg_val("st_ahead");
    constexpr uint32_t st_depth = st_ahead > 0 ? st_ahead : (cap_windows > 2 ? 1 : 0);
    static_assert(st_depth < cap_windows && st_depth <= 3, "one free slot and one read trid per window ahead");
    auto trid_of = [](uint32_t w) { return 1 + (w & 3); };
    auto slot_of = [&](uint32_t w) { return stream_base + (w % cap_windows) * win_bytes; };
    // DRAM reads of window w (piece piece_of(w), K-block kblock_of(w)) into its slot: valid tiles only
    [[maybe_unused]] auto issue = [&](uint32_t w) {
        const uint32_t p = piece_of(w), b = kblock_of(w);
        const mrs::Piece pc = mrs::read_piece(T0, p);
        const mrs::CoreBlock blk = mrs::core_block<fold>(T0, NP, chunks_m, pc, n_row, n_col, i_r, i_c);
        const uint32_t dst = slot_of(w);
        noc_async_read_set_trid(trid_of(w));
#ifndef MRS_ABLATE_DRAM         // perf ablation: stub the DRAM reads, keep the multicast
        if constexpr (sd_m2) {  // A window: CM rows x kb, row-major; global row (the owner picks the row block)
            const uint32_t grow = owner_of(pc) * blk_rows + blk.row0;
            for (uint32_t i = 0; i < blk.vm; ++i) {
                for (uint32_t kk = 0; kk < kb; ++kk) {
                    noc_async_read(
                        stream_acc.get_noc_addr((grow + i) * Kt + b * kb + kk),
                        dst + (i * kb + kk) * t_stream,
                        t_stream);
                }
            }
        } else {  // W window: kb rows x CN (narrow: x vn), row-major; global column (the owner picks the block)
            const uint32_t gcol = owner_of(pc) * blk_cols + blk.col0;
            const uint32_t rs = narrow ? blk.vn : CN;
            for (uint32_t kk = 0; kk < kb; ++kk) {
                for (uint32_t j = 0; j < blk.vn; ++j) {
                    noc_async_read(
                        stream_acc.get_noc_addr((b * kb + kk) * Nt + gcol + j),
                        dst + (kk * rs + j) * t_stream,
                        t_stream);
                }
                if constexpr (fold) {
                    if (blk.has_rem) {  // the remainder column, at window column vn
                        noc_async_read(
                            stream_acc.get_noc_addr((b * kb + kk) * Nt + owner_of(pc) * blk_cols + blk.rem_col),
                            dst + (kk * rs + blk.vn) * t_stream,
                            t_stream);
                    }
                }
            }
        }
#endif
    };
    // bytes of window w in its slot (narrow: the column's valid kb x vn tiles of piece piece_of(w))
    [[maybe_unused]] auto bytes_of = [&](uint32_t w) {
        if constexpr (narrow) {
            const mrs::Piece pc = mrs::read_piece(T0, piece_of(w));
            return kb * mrs::core_block<fold>(T0, NP, chunks_m, pc, n_row, n_col, i_r, i_c).vn * t_stream;
        } else {
            return win_bytes;
        }
    };
    uint32_t issued = 0;  // windows whose reads are issued (sender)
    MRS_ACC(acc_slot);    // waiting for a free window slot (compute has not consumed window w - d_stream)
    MRS_ACC(acc_dram);    // sender: DRAM read issue + barrier of the window
    MRS_ACC(acc_mcast);   // sender: multicast incl. the receivers' handshake; receiver: waiting for the window
#if !defined(MRS_MS) || MRS_MS == 1
    for (uint32_t p = 0; p < NP; ++p) {
        MaybeDeviceZoneScope("rd_piece");
        for (uint32_t b = 0; b < nkb; ++b) {
            const uint32_t w = p * nkb + b;
            MRS_ACC_START(acc_slot);
            while (!cb_pages_reservable_at_back(cb_stream, win)) {
                try_land();
            }
            cb_reserve_back(cb_stream, win);
            MRS_ACC_STOP(acc_slot);
#ifdef MRS_ABLATE_MCAST  // perf ablation: no multicast (windows pushed locally)
            if (false) {
#else
            if (tx) {
#endif
                MRS_ACC_START(acc_dram);
                if (issued == w) {
                    issue(w);
                    ++issued;
                }
                if (feed_ahead == 1 && issued == w + 1 && w + 1 < num_windows &&
                    cb_pages_reservable_at_back(cb_stream, 2 * win)) {
                    issue(w + 1);  // look-ahead into the next slot, free on this core
                    ++issued;
                }
                noc_async_read_barrier_with_trid(trid_of(w));
                if (feed_ahead == 2 && issued == w + 1 && w + 1 < num_windows &&
                    cb_pages_reservable_at_back(cb_stream, 2 * win)) {
                    issue(w + 1);  // look-ahead after this window's reads landed: overlaps its multicast only
                    ++issued;
                }
                MRS_ACC_STOP(acc_dram);
                MRS_ACC_START(acc_mcast);
                // unguarded multicast: send() returns once issued; the previous window's multicast is flushed first
                // (it has read its source), which frees every slot but w's for a later read
                if constexpr (dyn_noc) {
                    noc_async_writes_flushed();  // dynamic NoC mode: the helper's trid-0 flush is dedicated-mode only
                } else {
                    detail::wait_write_sources_read(noc);
                }
                tx->template send<SourceL1Guard::CallerManaged>(slot_of(w), slot_of(w), bytes_of(w));
                MRS_ACC_STOP(acc_mcast);
                cb_push_back(cb_stream, win);
                // look-ahead: window w + 1's reads into its slot as soon as this core freed it (d_stream 3 makes that
                // the common case); they overlap w's multicast drain, the next handshake and the next slot wait
                // Only with a 3rd window slot: with 2 the look-ahead read competes with the multicast it should hide
                // behind (measured, kimi_k3_dense_ffn_down_packed4_ring, d_stream 2: slowest chip +1.3 to +3.2 %)
                if constexpr (feed_ahead == 0) {
                    // windows w + 1 .. w + st_depth, each once its slot is free on this core (their previous
                    // multicasts were flushed before w's send)
                    while (issued <= w + st_depth && issued < num_windows &&
                           cb_pages_reservable_at_back(cb_stream, (issued - w) * win)) {
                        issue(issued);
                        ++issued;
                    }
                }
            } else if (rx) {
#ifndef MRS_ABLATE_MCAST
                MRS_ACC_START(acc_mcast);
                rx->receive();
                MRS_ACC_STOP(acc_mcast);
#endif
                cb_push_back(cb_stream, win);
            } else {
                cb_push_back(cb_stream, win);
            }
            try_land();
        }
        MRS_ACC_EMIT("rd_slot_cyc", acc_slot);
        MRS_ACC_EMIT("rd_dram_cyc", acc_dram);
        MRS_ACC_EMIT("rd_mcast_cyc", acc_mcast);
    }
#else  // MRS_MS > 1
    // ---- several stream senders per line (perf_experiments/stream_multi_sender). Channel s ("stream", "stream1",
    // "stream2") has its own fixed sender, s * len / ms further along the line (staggered like the single sender), its
    // own data-ready flag and readiness counter; every core of the line is the sender of at most one channel and a
    // receiver of the others. Window w is cut into ms contiguous parts (whole rows of the slot: W K-rows, or K-columns
    // of a one-row A window); sender s reads part s from DRAM into its slot and multicasts those bytes on channel s.
    // Every core posts its readiness to every other channel's sender once slot w is reserved, then waits for every
    // other channel's flag. The column sender is issue-bound on its RISC (~48 cycles per tile read: kimi_k3_dense_ffn_
    // down_ring 28 us of DRAM issue + barrier per piece on one sender, 16-17 us on each of two), so the reads of a
    // window spread over ms RISCs, within the same slots (no extra L1). Look-ahead of the own part of windows
    // w + 1 .. w + st_depth, as the single sender.
    // Raw receive (helper bypass, dataflow_kernel_lib ReceiverPipe::receive): the helper's receive() posts readiness to
    // ONE sender and blocks on ONE flag; here a core posts readiness to several channels' senders and waits for several
    // flags, polling the arrival credits meanwhile. Same protocol, same semaphores: readiness +1 on the channel's
    // sender, wait for the flag >= VALID, clear it. The send stays the helper's (CallerManaged, as the single sender).
    constexpr uint32_t ms = MRS_MS;
    static_assert(!fold, "fold: one stream sender per line");
    static_assert(ms >= 2 && ms <= 3, "2 or 3 stream senders per line");
    static_assert(feed_ahead == 0, "multi-sender feed: look-ahead by free slot only");
    constexpr uint32_t ct0 = get_named_compile_time_arg_val("stream_ct_offset");
    constexpr uint32_t ct1 = get_named_compile_time_arg_val("stream1_ct_offset");
    constexpr auto mc1 = McastArgs<ct1, get_named_compile_time_arg_val("stream1_rt_offset")>();
    auto tx1 = mc1.optional_sender(noc);
#if MRS_MS >= 3
    constexpr uint32_t ct2 = get_named_compile_time_arg_val("stream2_ct_offset");
    constexpr auto mc2 = McastArgs<ct2, get_named_compile_time_arg_val("stream2_rt_offset")>();
    auto tx2 = mc2.optional_sender(noc);
#endif
    const uint32_t flag_id[ms] = {
        detail::positional_mcast_semaphore<ct0, mcast_wire::DATA_READY>(),
        detail::positional_mcast_semaphore<ct1, mcast_wire::DATA_READY>(),
#if MRS_MS >= 3
        detail::positional_mcast_semaphore<ct2, mcast_wire::DATA_READY>(),
#endif
    };
    const uint32_t ready_id[ms] = {
        detail::positional_mcast_semaphore<ct0, mcast_wire::CONSUMER_READY>(),
        detail::positional_mcast_semaphore<ct1, mcast_wire::CONSUMER_READY>(),
#if MRS_MS >= 3
        detail::positional_mcast_semaphore<ct2, mcast_wire::CONSUMER_READY>(),
#endif
    };
    const bool can_rx[ms] = {
        mc.can_receive(),
        mc1.can_receive(),
#if MRS_MS >= 3
        mc2.can_receive(),
#endif
    };
    const uint32_t snd_x[ms] = {
        can_rx[0] ? mc.sender_x() : 0u,
        can_rx[1] ? mc1.sender_x() : 0u,
#if MRS_MS >= 3
        can_rx[2] ? mc2.sender_x() : 0u,
#endif
    };
    const uint32_t snd_y[ms] = {
        can_rx[0] ? mc.sender_y() : 0u,
        can_rx[1] ? mc1.sender_y() : 0u,
#if MRS_MS >= 3
        can_rx[2] ? mc2.sender_y() : 0u,
#endif
    };
#if MRS_MS >= 3
    const uint32_t my_ch = tx ? 0u : (tx1 ? 1u : (tx2 ? 2u : ms));
#else
    const uint32_t my_ch = tx ? 0u : (tx1 ? 1u : ms);
#endif
    auto ready_up = [&](uint32_t s) { Semaphore<>(ready_id[s]).up(noc, snd_x[s], snd_y[s], 1); };
    auto flag_up = [&](uint32_t s) { return Semaphore<>(flag_id[s]).value() >= VALID; };
    auto flag_clear = [&](uint32_t s) { Semaphore<>(flag_id[s]).set(INVALID); };
    auto send_own = [&](uint32_t src, uint32_t bytes) {
        if (tx) {
            tx->template send<SourceL1Guard::CallerManaged>(src, src, bytes);
        } else if (tx1) {
            tx1->template send<SourceL1Guard::CallerManaged>(src, src, bytes);
        }
#if MRS_MS >= 3
        else if (tx2) {
            tx2->template send<SourceL1Guard::CallerManaged>(src, src, bytes);
        }
#endif
    };
    // Window layout in the slot: `outer` rows of `inner` tiles (W: kb K-rows x CN columns; A: CM rows x kb K-columns).
    // Part s = rows [s * outer / ms, (s + 1) * outer / ms) (one contiguous byte range), or, for a one-row A window,
    // K-columns [s * kb / ms, (s + 1) * kb / ms).
    constexpr uint32_t outer = sd_m2 ? CM : kb;
    constexpr uint32_t inner = sd_m2 ? kb : CN;
    constexpr bool part_rows = outer >= ms;
    static_assert(part_rows || outer == 1, "window parts must be contiguous");
    struct Part {
        uint32_t o0, o1, n0, n1;
    };
    auto part = [](uint32_t s) {
        if constexpr (part_rows) {
            return Part{(s * outer) / ms, ((s + 1) * outer) / ms, 0u, inner};
        } else {
            return Part{0u, 1u, (s * inner) / ms, ((s + 1) * inner) / ms};
        }
    };
    const Part mine = my_ch < ms ? part(my_ch) : Part{0u, 0u, 0u, 0u};
    // this sender's part of a window of row width iw (inner, or the valid vn when narrow): offset / bytes in the slot
    auto mine_off = [&](uint32_t iw) { return (mine.o0 * iw + mine.n0) * t_stream; };
    auto mine_bytes = [&](uint32_t iw) {
        return (part_rows ? (mine.o1 - mine.o0) * iw : mine.n1 - mine.n0) * t_stream;
    };
    // row width of window w's slot: the valid vn of the column's piece when narrow
    auto inner_of = [&](uint32_t w) {
        if constexpr (narrow) {
            const mrs::Piece pc = mrs::read_piece(T0, piece_of(w));
            return mrs::core_block<fold>(T0, NP, chunks_m, pc, n_row, n_col, i_r, i_c).vn;
        } else {
            return inner;
        }
    };
    // DRAM reads of this sender's part of window w into its slot, valid tiles only: the single sender's loop body
    // (the issue rate is the bound: a generic per-tile cursor loop measured +43 % issue time)
    auto issue_mine = [&](uint32_t w) {
        const uint32_t p = piece_of(w), b = kblock_of(w);
        const mrs::Piece pc = mrs::read_piece(T0, p);
        const mrs::CoreBlock blk = mrs::core_block<fold>(T0, NP, chunks_m, pc, n_row, n_col, i_r, i_c);
        const uint32_t dst = slot_of(w);
        noc_async_read_set_trid(trid_of(w));
#ifndef MRS_ABLATE_DRAM  // perf ablation: stub the DRAM reads, keep the multicast
        if constexpr (sd_m2) {
            const uint32_t grow = owner_of(pc) * blk_rows + blk.row0;
            const uint32_t oe = mine.o1 < blk.vm ? mine.o1 : blk.vm;
            for (uint32_t i = mine.o0; i < oe; ++i) {
                for (uint32_t kk = mine.n0; kk < mine.n1; ++kk) {
                    noc_async_read(
                        stream_acc.get_noc_addr((grow + i) * Kt + b * kb + kk),
                        dst + (i * kb + kk) * t_stream,
                        t_stream);
                }
            }
        } else {
            const uint32_t gcol = owner_of(pc) * blk_cols + blk.col0;
            const uint32_t ne = mine.n1 < blk.vn ? mine.n1 : blk.vn;
            const uint32_t rs = narrow ? blk.vn : CN;
            for (uint32_t kk = mine.o0; kk < mine.o1; ++kk) {
                for (uint32_t j = mine.n0; j < ne; ++j) {
                    noc_async_read(
                        stream_acc.get_noc_addr((b * kb + kk) * Nt + gcol + j),
                        dst + (kk * rs + j) * t_stream,
                        t_stream);
                }
            }
        }
#endif
    };
    for (uint32_t p = 0; p < NP; ++p) {
        MaybeDeviceZoneScope("rd_piece");
        for (uint32_t b = 0; b < nkb; ++b) {
            const uint32_t w = p * nkb + b;
            MRS_ACC_START(acc_slot);
            while (!cb_pages_reservable_at_back(cb_stream, win)) {
                try_land();
            }
            cb_reserve_back(cb_stream, win);
            MRS_ACC_STOP(acc_slot);
#ifdef MRS_ABLATE_MCAST  // perf ablation: no multicast (windows pushed locally)
            cb_push_back(cb_stream, win);
#else
            for (uint32_t s = 0; s < ms; ++s) {
                if (s != my_ch && can_rx[s]) {
                    ready_up(s);  // slot w is free here for channel s's part
                }
            }
            if (my_ch < ms) {
                MRS_ACC_START(acc_dram);
                if (issued == w) {
                    issue_mine(w);
                    ++issued;
                }
                noc_async_read_barrier_with_trid(trid_of(w));
                MRS_ACC_STOP(acc_dram);
                MRS_ACC_START(acc_mcast);
                // non-waiting send: the previous multicast has read its source
                if constexpr (dyn_noc) {
                    noc_async_writes_flushed();  // dynamic NoC mode: the helper's trid-0 flush is dedicated-mode only
                } else {
                    detail::wait_write_sources_read(noc);
                }
                {
                    const uint32_t iw = inner_of(w);
                    send_own(slot_of(w) + mine_off(iw), mine_bytes(iw));
                }
                MRS_ACC_STOP(acc_mcast);
                // own parts of windows w + 1 .. w + st_depth, each once its slot is free on this core (slot w is
                // reserved, not pushed: windows w .. issued must fit)
                while (issued <= w + st_depth && issued < num_windows &&
                       cb_pages_reservable_at_back(cb_stream, (issued - w + 1) * win)) {
                    issue_mine(issued);
                    ++issued;
                }
            }
            MRS_ACC_START(acc_mcast);
            for (uint32_t s = 0; s < ms; ++s) {
                if (s != my_ch && can_rx[s]) {
                    while (!flag_up(s)) {
                        try_land();
                    }
                    flag_clear(s);
                }
            }
            MRS_ACC_STOP(acc_mcast);
            cb_push_back(cb_stream, win);
#endif
            try_land();
        }
        MRS_ACC_EMIT("rd_slot_cyc", acc_slot);
        MRS_ACC_EMIT("rd_dram_cyc", acc_dram);
        MRS_ACC_EMIT("rd_mcast_cyc", acc_mcast);
    }
#endif  // MRS_MS
    {
        MaybeDeviceZoneScope("rd_wait_land_tail");  // arrivals still to credit after the last window
        while (land_p < NP) {  // try_land steps past a piece once all its arrivals are credited
            try_land();
        }
    }
    if constexpr (dyn_noc) {
        noc_async_read_set_trid(0);  // dynamic NoC mode: the read command buffer also carries this RISC's atomics
    }
    // re-arm this core's counters: wait until every increment of this call is here (an ablated, unwaited landing must
    // not decrement early), then decrement by what was consumed
    for (uint32_t d = 0; d < 2; ++d) {
        if (consumed[d] > 0) {
            noc_semaphore_wait_min(landed[d], consumed[d]);
            noc_semaphore_inc(get_noc_addr(landed_addr[d]), 0u - consumed[d]);
        }
    }
    // The last window's multicast is only issued above (CallerManaged), never waited for. In dynamic NoC mode the
    // firmware restarts this core's software write count from the NoC's own count at the next launch, and a preloaded
    // launch does that before the other cores of this program have finished: a write still leaving then is counted by
    // the NoC only, and the next call's first noc_async_writes_flushed() never returns.
    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
