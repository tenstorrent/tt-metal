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
// Arrivals are POLLED in every wait of the feed (try_land), so a late arrival never blocks the next piece's windows
// and compute, which may be waiting for that arrival before it frees a window, is never starved of its credit.
//
// Raw-API note (op_design.md "Helpers considered and rejected"): landing credits are a semaphore poll + CB credit of
// bytes a remote chip wrote; no helper covers it. The multicast uses the kernel-lib Mcast helper.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/variants/all/kernels/matmul_reduce_scatter_common.hpp"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/variants/all/kernels/matmul_reduce_scatter_zones.hpp"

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
    constexpr uint32_t n_arr_total = get_named_compile_time_arg_val("n_arr_total");
    constexpr uint32_t tile_bytes = get_named_compile_time_arg_val("tile_bytes");  // landed partials: bf16
    constexpr auto stream_args = TensorAccessorArgs<0>();
    [[maybe_unused]] constexpr auto scratch_args = TensorAccessorArgs<stream_args.next_compile_time_args_offset()>();
    constexpr auto mc = McastArgs<
        get_named_compile_time_arg_val("stream_ct_offset"),
        get_named_compile_time_arg_val("stream_rt_offset")>();
    constexpr bool dyn_noc = get_named_compile_time_arg_val("dyn_noc") != 0;  // dynamic NoC mode (split shared reads)
    constexpr uint32_t T0 = 2;                                                // piece table base in the common args
    // remainder fold (scatter -1, perf_experiments/remainder_split): the W window's column vn carries this grid
    // column's remainder column (mrs::block_of)
    constexpr bool fold = get_named_compile_time_arg_val("fold") != 0;
    constexpr bool rem_first = get_named_compile_time_arg_val("rem_first") != 0;  // remainder columns first (this half)
    constexpr bool rem_skip = get_named_compile_time_arg_val("rem_skip") != 0;    // no remainder read where unused
    constexpr uint32_t trid_land = 9;  // landing read-back (window reads use 1..4; the writer's split reads 5..8)
    constexpr uint32_t win = sd_m2 ? CM * kb : kb * CN;
    constexpr uint32_t win_bytes = win * t_stream;

    const uint32_t stream_addr = get_common_arg_val<uint32_t>(0);
    const uint32_t scratch_addr = get_common_arg_val<uint32_t>(1);
    const uint32_t i_r = get_arg_val<uint32_t>(0);
    const uint32_t i_c = get_arg_val<uint32_t>(1);
    const uint32_t link = get_arg_val<uint32_t>(2);
    const uint32_t k_global = get_arg_val<uint32_t>(3);

    const auto stream_acc = TensorAccessor(stream_args, stream_addr, t_stream);
    // this core's arrival counters, one per stream (global semaphores: same L1 address on every matmul core)
    const uint32_t landed_addr[2] = {get_arg_val<uint32_t>(4), get_arg_val<uint32_t>(5)};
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
    auto rx = mc.optional_receiver(noc);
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
    // DRAM reads of window w (piece w / nkb, K-block w % nkb) into its slot: valid tiles only
    auto issue = [&](uint32_t w) {
        const uint32_t p = w / nkb, b = w % nkb;
        const mrs::Piece pc = mrs::read_piece(T0, p);
        const mrs::CoreBlock blk =
            mrs::core_block<fold>(T0, NP, chunks_m, pc, n_row, n_col, i_r, i_c, rem_first, rem_skip);
        const uint32_t dst = slot_of(w);
        noc_async_read_set_trid(trid_of(w));
#ifndef MRS_ABLATE_DRAM         // perf ablation: stub the DRAM reads, keep the multicast
        if constexpr (sd_m2) {  // A window: CM rows x kb, row-major; global row (the owner picks the row block)
            const uint32_t grow = pc.o * blk_rows + blk.row0;
            for (uint32_t i = 0; i < blk.vm; ++i) {
                for (uint32_t kk = 0; kk < kb; ++kk) {
                    noc_async_read(
                        stream_acc.get_noc_addr((grow + i) * Kt + b * kb + kk),
                        dst + (i * kb + kk) * t_stream,
                        t_stream);
                }
            }
        } else {  // W window: kb rows x CN, row-major; global column (the owner picks the column block)
            const uint32_t gcol = pc.o * blk_cols + blk.col0;
            for (uint32_t kk = 0; kk < kb; ++kk) {
                for (uint32_t j = 0; j < blk.vn; ++j) {
                    noc_async_read(
                        stream_acc.get_noc_addr((b * kb + kk) * Nt + gcol + j),
                        dst + (kk * CN + j) * t_stream,
                        t_stream);
                }
                if (fold && blk.has_rem) {  // the remainder column, at window column vn
                    noc_async_read(
                        stream_acc.get_noc_addr((b * kb + kk) * Nt + pc.o * blk_cols + blk.rem_col),
                        dst + (kk * CN + blk.vn) * t_stream,
                        t_stream);
                }
            }
        }
#endif
    };
    uint32_t issued = 0;  // windows whose reads are issued (sender)
    MRS_ACC(acc_slot);    // waiting for a free window slot (compute has not consumed window w - d_stream)
    MRS_ACC(acc_dram);    // sender: DRAM read issue + barrier of the window
    MRS_ACC(acc_mcast);   // sender: multicast incl. the receivers' handshake; receiver: waiting for the window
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
                tx->template send<SourceL1Guard::CallerManaged>(slot_of(w), slot_of(w), win_bytes);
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
    {
        MaybeDeviceZoneScope("rd_wait_land_tail");  // arrivals still to credit after the last window
        while (landed_count < n_arr_total) {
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
    noc_async_atomic_barrier();
}
