// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul-core reader (NCRISC, NoC0): load_resident_operand + stream_operand_block.
//
// Per item of this core's half (transport order) and per K-block of kb tiles, one window of each operand:
//   A window: nom_m x kb tiles (m-major, the core's core_m rows valid at the front)
//   W window: kb x nom_n tiles (k-major, row stride nom_n, the core's core_n columns valid)
// Every window is pushed at its NOMINAL size, so every core of the rectangle walks the same push sequence, the CB
// FIFO wraps exactly (streamed: D_stream windows; resident: the exact slab set) and a line's senders and receivers
// always sit at the same write pointer (the multicast destination is the sender's own write pointer).
//   LOAD   (item flag): the line's sender reads the window from DRAM and multicasts it along its line; receivers
//          receive. A line whose extent in this piece is 0 skips the round (every member agrees).
//   REUSE: credit-only re-push of a resident slab (no NoC traffic): the CB capacity is exactly the slab set, so
//          the FIFO wraps onto the data a previous LOAD left there (op_design "Resident operand reuse").
//
// Design deviation (recorded in the commit): both operand families are produced by this kernel. op_design puts the
// resident operand on the writer; there it would interleave blocking multicast rounds with the writer's landing /
// hand-off duties, whose progress other chips wait on. The reference ttnn op (matmul_reduce_scatter_prefill reader)
// keeps both families on the reader for the same reason.
//
// Raw-API note: no helper expresses "read the line's tile set then multicast it"; the multicast half is the
// kernel_lib McastArgs pipe, the read is a TensorAccessor loop tagged with kernel_lib read trids.
//
// Read / multicast pipeline (Refinement 2): a LOAD window is sent in rounds (A: a_round_tiles tiles of the dense
// window, W: w_round_rows k-rows; host knob MCAST_ROUND_TILES). The sender issues the reads of round r + 1 under the
// other id of a two-deep transaction-id ring, retires round r's id only, and multicasts round r while round r + 1 is
// still on the wire; receivers receive() once per round. One round per window is the old read-all / barrier / send
// schedule.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/perf_experiments/split_line_senders/mrs/kernels/matmul_reduce_scatter_common.hpp"

using namespace dataflow_kernel_lib;

// One LOAD window of `rows` rows (row stride STRIDE tiles, the first `valid` tiles of a row read from DRAM), sent
// in rounds of ROUND_ROWS rows. Receiver: one receive() per round. `read_rows(r0, r1)` issues the DRAM reads of
// window rows [r0, r1) into their window slots (row i at dst + i * STRIDE tiles).
// Sender:
//   * rounds > 1: the reads of round r + 1 (trid ring of 2) are on the wire while round r is multicast; one round
//     is the plain read-all / barrier / send (untagged reads).
//   * ASYNC_MCAST: the multicast is issued SourceL1Guard::CallerManaged (send() returns once it is issued), so the
//     next window's / round's reads overlap it. The caller-managed guard is a writes-flushed wait before the NEXT
//     send (that previous multicast had a whole read to drain) and, when the family's CB holds a single window
//     (SINGLE_SLOT: the next LOAD reads into the region the last multicast sourced), before the reads too.
template <
    uint32_t ROUND_ROWS,
    uint32_t STRIDE,
    bool ASYNC_MCAST,
    bool SINGLE_SLOT,
    typename Mc,
    typename Tx,
    typename Rx,
    typename ReadRows>
FORCE_INLINE void stream_window(
    const Noc& noc,
    bool sender,
    const Mc& mc,
    Tx& tx,
    Rx& rx,
    uint32_t dst,
    uint32_t rows,
    uint32_t tile_bytes,
    ReadRows read_rows) {
    const uint32_t rounds = (rows + ROUND_ROWS - 1) / ROUND_ROWS;
    if (!sender) {
        if constexpr (Mc::active && !mrs::ablate::NO_MCAST) {
            for (uint32_t r = 0; r < rounds; ++r) {
                rx->receive();
            }
        }
        return;
    }
    if constexpr (ASYNC_MCAST && SINGLE_SLOT) {
        noc_async_writes_flushed();  // the last multicast sourced this region
    }
    const bool tagged = rounds > 1;
    auto issue = [&](uint32_t r) {
        if (tagged) {
            set_read_trid(noc, (r & 1) + 1);
        }
        const uint32_t r0 = r * ROUND_ROWS;
        const uint32_t r1 = r0 + ROUND_ROWS < rows ? r0 + ROUND_ROWS : rows;
        if constexpr (!mrs::ablate::NO_DRAM) {
            read_rows(r0, r1);
        }
    };
    issue(0);
    for (uint32_t r = 0; r < rounds; ++r) {
        if (r + 1 < rounds) {
            issue(r + 1);
        }
        if (tagged) {
            async_read_barrier_with_trid(noc, (r & 1) + 1);
        } else {
            noc_async_read_barrier();
        }
        const uint32_t r0 = r * ROUND_ROWS;
        const uint32_t n_rows = r0 + ROUND_ROWS < rows ? ROUND_ROWS : rows - r0;
        const uint32_t addr = dst + r0 * STRIDE * tile_bytes;
        if constexpr (Mc::active && !mrs::ablate::NO_MCAST) {
            if constexpr (ASYNC_MCAST) {
                noc_async_writes_flushed();  // the previous multicast's source may be re-read into next
                tx->template send<SourceL1Guard::CallerManaged>(addr, addr, n_rows * STRIDE * tile_bytes);
            } else {
                tx->send(addr, addr, n_rows * STRIDE * tile_bytes);
            }
        }
    }
    if (tagged) {
        set_read_trid(noc, 0);  // restore untagged
    }
}

// ---- split_line_senders (perf experiment) ----
// Distributed line senders: the window's rows are cut into rounds of ROUND_ROWS rows and round r (absolute,
// counted across windows by `round`) is read from DRAM and multicast by line member r % line_len (the kernel_lib
// rotating-sender McastArgs: should_send(round) / receive(round)). Every member first issues the DRAM reads of ITS
// rounds of this window into their own window slots (no NoC traffic to anyone else), then walks the rounds in order:
// its own round -> wait its reads once, multicast the slice to the line; another member's round -> receive it.
// The multicast rounds stay serialized by the per-round handshake (receivers ack the round's sender), but the DRAM
// reads of a window are spread over the whole line and are all in flight before the first multicast.
// Helper bypassed: none (the multicast is still the McastArgs pipe); the read is the same TensorAccessor loop.
template <
    uint32_t ROUND_ROWS,
    uint32_t STRIDE,
    bool ASYNC_MCAST,
    bool SINGLE_SLOT,
    typename Mc,
    typename Tx,
    typename Rx,
    typename ReadRows>
FORCE_INLINE void split_window(
    const Noc& noc,
    const Mc& mc,
    Tx& tx,
    Rx& rx,
    uint32_t dst,
    uint32_t rows,
    uint32_t tile_bytes,
    uint32_t& round,
    ReadRows read_rows) {
    const uint32_t rounds = (rows + ROUND_ROWS - 1) / ROUND_ROWS;
    if constexpr (ASYNC_MCAST && SINGLE_SLOT) {
        noc_async_writes_flushed();  // the last multicast sourced this region
    }
    bool mine_any = false;
    for (uint32_t r = 0; r < rounds; ++r) {
        if (mc.should_send(round + r)) {
            mine_any = true;
            if constexpr (!mrs::ablate::NO_DRAM) {
                const uint32_t r0 = r * ROUND_ROWS;
                read_rows(r0, r0 + ROUND_ROWS < rows ? r0 + ROUND_ROWS : rows);
            }
        }
    }
    bool waited = false;
    for (uint32_t r = 0; r < rounds; ++r) {
        if (mc.should_send(round + r)) {
            if (!waited) {
                noc_async_read_barrier();
                waited = true;
            }
            if constexpr (Mc::active && !mrs::ablate::NO_MCAST) {
                const uint32_t r0 = r * ROUND_ROWS;
                const uint32_t n_rows = r0 + ROUND_ROWS < rows ? ROUND_ROWS : rows - r0;
                const uint32_t addr = dst + r0 * STRIDE * tile_bytes;
                if constexpr (ASYNC_MCAST) {
                    noc_async_writes_flushed();
                    tx->template send<SourceL1Guard::CallerManaged>(addr, addr, n_rows * STRIDE * tile_bytes);
                } else {
                    tx->send(addr, addr, n_rows * STRIDE * tile_bytes);
                }
            }
        } else {
            if constexpr (Mc::active && !mrs::ablate::NO_MCAST) {
                rx->receive(round + r);
            }
        }
    }
    if (mine_any && !waited) {
        noc_async_read_barrier();
    }
    round += rounds;
}

// Parallel variant (SLS_PAR): no per-round handshake. Two rotating Counter channels per line, no pre-handshake:
//   free (Fc): every member announces "my window slot is reserved" once per window (send_signal: +1 on every line
//              member incl. itself); a member multicasts into the line only after the counter shows all n members
//              reserved this window (cumulative count n * windows).
//   data (Mc): each round's owner multicasts its slice and bumps every member's counter (+1 incl. itself, after a
//              write barrier inside send()); a member's window is complete when its counter reaches the cumulative
//              round count. Different owners' multicasts of one window run concurrently.
// `phase` = rotation phase (staggered start), `cnt` = absolute round count (counter target), `wins` = windows done.
template <
    uint32_t ROUND_ROWS,
    uint32_t STRIDE,
    uint32_t LINE,
    typename Mc,
    typename Tx,
    typename Rx,
    typename Fc,
    typename FTx,
    typename FRx,
    typename ReadRows>
FORCE_INLINE void split_window_par(
    const Mc& mc,
    Tx& tx,
    Rx& rx,
    const Fc& fc,
    FTx& ftx,
    FRx& frx,
    uint32_t dst,
    uint32_t rows,
    uint32_t tile_bytes,
    uint32_t& phase,
    uint32_t& cnt,
    uint32_t& wins,
    ReadRows read_rows) {
    const uint32_t rounds = (rows + ROUND_ROWS - 1) / ROUND_ROWS;
    noc_async_writes_flushed();
    if constexpr (Fc::active) {
        ftx->send_signal();  // my slot of this window is reserved
    }
    bool mine_any = false;
    for (uint32_t r = 0; r < rounds; ++r) {
        if (mc.should_send(phase + r)) {
            mine_any = true;
            if constexpr (!mrs::ablate::NO_DRAM) {
                const uint32_t r0 = r * ROUND_ROWS;
                read_rows(r0, r0 + ROUND_ROWS < rows ? r0 + ROUND_ROWS : rows);
            }
        }
    }
    wins += 1;
    if (mine_any) {
        if constexpr (Fc::active) {
            frx->receive_signal(LINE * wins - 1);  // every member reserved this window
        }
        noc_async_read_barrier();
        for (uint32_t r = 0; r < rounds; ++r) {
            if (mc.should_send(phase + r)) {
                if constexpr (Mc::active && !mrs::ablate::NO_MCAST) {
                    const uint32_t r0 = r * ROUND_ROWS;
                    const uint32_t n_rows = r0 + ROUND_ROWS < rows ? ROUND_ROWS : rows - r0;
                    const uint32_t addr = dst + r0 * STRIDE * tile_bytes;
                    tx->send(addr, addr, n_rows * STRIDE * tile_bytes);
                }
            }
        }
    }
    cnt += rounds;
    phase += rounds;
    if constexpr (Mc::active && !mrs::ablate::NO_MCAST) {
        rx->receive(cnt - 1);  // the counter covers every round of this window
    }
}

void kernel_main() {
    constexpr uint32_t Kt = get_compile_time_arg_val(0);
    constexpr uint32_t kb = get_compile_time_arg_val(1);
    constexpr uint32_t nkb = get_compile_time_arg_val(2);
    constexpr uint32_t nom_m = get_compile_time_arg_val(3);
    constexpr uint32_t nom_n = get_compile_time_arg_val(4);
    constexpr uint32_t lines_m = get_compile_time_arg_val(5);
    constexpr uint32_t lines_n = get_compile_time_arg_val(6);
    constexpr uint32_t blk_rows = get_compile_time_arg_val(7);
    constexpr uint32_t blk_cols = get_compile_time_arg_val(8);
    constexpr uint32_t Nt = get_compile_time_arg_val(9);
    constexpr bool scatter_rows = get_compile_time_arg_val(10) != 0;
    constexpr uint32_t C = get_compile_time_arg_val(11);
    constexpr uint32_t NI = get_compile_time_arg_val(12);
    constexpr uint32_t a_tile_bytes = get_compile_time_arg_val(13);
    constexpr uint32_t w_tile_bytes = get_compile_time_arg_val(14);
    constexpr uint32_t a_round_tiles = get_compile_time_arg_val(15);   // A window tiles per multicast round
    constexpr uint32_t w_round_rows = get_compile_time_arg_val(16);    // W window k-rows per multicast round
    constexpr bool async_mcast = get_compile_time_arg_val(17) != 0;    // multicast issued, not awaited
    constexpr bool a_single_slot = get_compile_time_arg_val(18) != 0;  // cb_act_window holds one window
    constexpr bool w_single_slot = get_compile_time_arg_val(19) != 0;  // cb_weight_window holds one window
    constexpr bool w_interleaved = get_compile_time_arg_val(20) != 0;  // W is DRAM interleaved
    constexpr bool w_first = get_compile_time_arg_val(21) != 0;  // W windows before A windows (A resident, W streamed)
    constexpr auto a_args = TensorAccessorArgs<22>();
    constexpr auto w_args = TensorAccessorArgs<a_args.next_compile_time_args_offset()>();
    static_assert(nkb * kb == Kt, "K-blocks must tile Kt");
    static_assert(a_round_tiles >= 1 && a_round_tiles <= NOC_MAX_TRANSACTION_ID_COUNT, "A round exceeds a trid");
    static_assert(w_round_rows >= 1 && w_round_rows * nom_n <= NOC_MAX_TRANSACTION_ID_COUNT, "W round exceeds a trid");

    constexpr auto mc_a =
        McastArgs<get_named_compile_time_arg_val("a_ct_offset"), get_named_compile_time_arg_val("a_rt_offset")>();
    constexpr auto mc_w =
        McastArgs<get_named_compile_time_arg_val("w_ct_offset"), get_named_compile_time_arg_val("w_rt_offset")>();

    constexpr uint32_t a_push = nom_m * kb;  // pages per A window
    constexpr uint32_t w_push = kb * nom_n;  // pages per W window
    constexpr uint32_t pieces_idx = mrs::common::COUNT;
    constexpr uint32_t items_idx = pieces_idx + 2 * C * 2;

    const uint32_t a_addr = get_common_arg_val<uint32_t>(mrs::common::A_ADDR);
    const uint32_t w_addr = get_common_arg_val<uint32_t>(mrs::common::W_ADDR);
    const uint32_t m_idx = get_arg_val<uint32_t>(mrs::mm_rt::M_IDX);
    const uint32_t n_idx = get_arg_val<uint32_t>(mrs::mm_rt::N_IDX);
    const uint32_t half = get_arg_val<uint32_t>(mrs::mm_rt::HALF);

    const auto a_acc = TensorAccessor(a_args, a_addr, a_tile_bytes);
    const auto w_acc = TensorAccessor(w_args, w_addr, w_tile_bytes);
    // W bank-column fast path (interleaved W only: the accessor's pages round-robin over contiguous_page_stride()
    // banks, pages p and p + stride sitting get_aligned_page_size() apart in one bank)
    constexpr bool w_bank_columns = w_interleaved && (Nt % NUM_DRAM_BANKS == 0);
    // bytes between pages p and p + NUM_DRAM_BANKS in their bank, measured (not assumed) on bank 0
    const uint32_t w_row_step =
        static_cast<uint32_t>(w_acc.get_noc_addr(NUM_DRAM_BANKS) - w_acc.get_noc_addr(0)) * (Nt / NUM_DRAM_BANKS);
    uint64_t w_col_base[nom_n];

    Noc noc;
    CircularBuffer a_buf(mrs::cb::ACT_WINDOW), w_buf(mrs::cb::WEIGHT_WINDOW);
    auto a_tx = mc_a.optional_sender(noc);
    auto a_rx = mc_a.optional_receiver(noc);
    auto w_tx = mc_w.optional_sender(noc);
    auto w_rx = mc_w.optional_receiver(noc);
    const bool a_sender = mc_a.can_send();
    const bool w_sender = mc_w.can_send();

    // rotation phase starts at the line's id (staggered): at any round the lines' senders sit on different
    // cells, so their DRAM reads do not stack on one NoC column (the Uniform-placement problem)
#ifdef SLS_W_SPLIT
    uint32_t w_round = SLS_STAGGER ? half * lines_n + n_idx : 0;
#ifdef SLS_PAR
    uint32_t w_cnt = 0, w_wins = 0;
    constexpr auto mc_wf =
        McastArgs<get_named_compile_time_arg_val("wf_ct_offset"), get_named_compile_time_arg_val("wf_rt_offset")>();
    auto wf_tx = mc_wf.optional_sender(noc);
    auto wf_rx = mc_wf.optional_receiver(noc);
#endif
#endif
#ifdef SLS_A_SPLIT
    uint32_t a_round = SLS_STAGGER ? half * lines_m + m_idx : 0;
#endif
#ifdef SLS_LOOK
    bool w_pref = false;
    uint32_t w_wn = 0;
    const uint32_t w_fifo_limit = get_local_cb_interface(mrs::cb::WEIGHT_WINDOW).fifo_limit;
    const uint32_t w_fifo_size = get_local_cb_interface(mrs::cb::WEIGHT_WINDOW).fifo_size;
    // item i's W window: LOAD flag / first column / valid columns of this core (same decode as the item loop)
    auto w_win_cols = [&](uint32_t it, uint32_t& c0, uint32_t& cn) -> bool {
        const uint32_t word = get_common_arg_val<uint32_t>(items_idx + half * NI + it);
        const uint32_t o = mrs::item::owner(word), ch = mrs::item::chunk(word), rn = mrs::item::rot_n(word);
        const uint32_t dims = get_common_arg_val<uint32_t>(pieces_idx + (half * C + ch) * 2);
        const uint32_t orig = get_common_arg_val<uint32_t>(pieces_idx + (half * C + ch) * 2 + 1);
        const uint32_t pc = dims >> 16;
        cn = mrs::line_extent(pc, lines_n, n_idx, rn);
        c0 = (scatter_rows ? 0 : o * blk_cols) + (orig >> 16) + mrs::line_offset(pc, lines_n, n_idx, rn);
        return !mrs::ablate::NO_READ && (word & mrs::item::LOAD_W) && cn > 0;
    };
    auto w_win_loads = [&](uint32_t it) {
        uint32_t c0, cn;
        return w_win_cols(it, c0, cn);
    };
    // issue this member's rounds (rotation phase `ph`) of window (it, bb) into `wdst`
    auto w_issue = [&](uint32_t ph, uint32_t it, uint32_t bb, uint32_t wdst) {
        if constexpr (mrs::ablate::NO_DRAM) {
            return;
        }
        uint32_t c0, cn;
        w_win_cols(it, c0, cn);
        const uint32_t kk0 = bb * kb;
        constexpr uint32_t rounds = (kb + SLS_W_ROWS - 1) / SLS_W_ROWS;
        for (uint32_t r = 0; r < rounds; ++r) {
            if (!mc_w.should_send(ph + r)) {
                continue;
            }
            const uint32_t r0 = r * SLS_W_ROWS;
            const uint32_t r1 = r0 + SLS_W_ROWS < kb ? r0 + SLS_W_ROWS : kb;
            if constexpr (w_bank_columns) {
                for (uint32_t n = 0; n < cn; ++n) {
                    w_col_base[n] = w_acc.get_noc_addr(kk0 * Nt + c0 + n);
                }
                for (uint32_t k = r0; k < r1; ++k) {
                    const uint32_t d = wdst + k * nom_n * w_tile_bytes;
                    for (uint32_t n = 0; n < cn; ++n) {
                        noc_async_read(w_col_base[n] + k * w_row_step, d + n * w_tile_bytes, w_tile_bytes);
                    }
                }
            } else {
                for (uint32_t k = r0; k < r1; ++k) {
                    for (uint32_t n = 0; n < cn; ++n) {
                        noc_async_read_page((kk0 + k) * Nt + c0 + n, w_acc, wdst + (k * nom_n + n) * w_tile_bytes);
                    }
                }
            }
        }
    };
#endif
    for (uint32_t i = 0; i < NI; ++i) {
        const uint32_t word = get_common_arg_val<uint32_t>(items_idx + half * NI + i);
        const uint32_t o = mrs::item::owner(word);
        const uint32_t ch = mrs::item::chunk(word);
        const uint32_t rot_m = mrs::item::rot_m(word), rot_n = mrs::item::rot_n(word);
        const uint32_t dims = get_common_arg_val<uint32_t>(pieces_idx + (half * C + ch) * 2);
        const uint32_t orig = get_common_arg_val<uint32_t>(pieces_idx + (half * C + ch) * 2 + 1);
        const uint32_t pr = dims & 0xFFFF, pc = dims >> 16;
        const uint32_t core_m = mrs::line_extent(pr, lines_m, m_idx, rot_m);
        const uint32_t core_n = mrs::line_extent(pc, lines_n, n_idx, rot_n);
        // global A row / W column of this core's first tile in the piece
        const uint32_t row0 =
            (scatter_rows ? o * blk_rows : 0) + (orig & 0xFFFF) + mrs::line_offset(pr, lines_m, m_idx, rot_m);
        const uint32_t col0 =
            (scatter_rows ? 0 : o * blk_cols) + (orig >> 16) + mrs::line_offset(pc, lines_n, n_idx, rot_n);
        const bool load_a = !mrs::ablate::NO_READ && (word & mrs::item::LOAD_A) && core_m > 0;
        const bool load_w = !mrs::ablate::NO_READ && (word & mrs::item::LOAD_W) && core_n > 0;

        for (uint32_t b = 0; b < nkb; ++b) {
            const uint32_t k0 = b * kb;
            auto a_window = [&]() {
                // ---- A window (A-line multicast) ----
                {
                    MaybeDeviceZoneScope("rd_a_reserve");  // back-pressure from the matmul
                    a_buf.reserve_back(a_push);
                }
                if (load_a) {
                    MaybeDeviceZoneScope("rd_a_load");  // sender: DRAM read + multicast; receiver: wait the line
                    const uint32_t dst = a_buf.get_write_ptr();
                    // the A window is dense (core_m x kb, m-major): rounds are flat tile ranges ("rows" of one tile)
                    auto a_read = [&](uint32_t t0, uint32_t t1) {
                        for (uint32_t t = t0; t < t1; ++t) {
                            noc_async_read_page((row0 + t / kb) * Kt + k0 + t % kb, a_acc, dst + t * a_tile_bytes);
                        }
                    };
#ifdef SLS_A_SPLIT
                    split_window<SLS_A_TILES, 1, async_mcast, a_single_slot>(
                        noc, mc_a, a_tx, a_rx, dst, core_m * kb, a_tile_bytes, a_round, a_read);
#else
                    stream_window<a_round_tiles, 1, async_mcast, a_single_slot>(
                        noc, a_sender, mc_a, a_tx, a_rx, dst, core_m * kb, a_tile_bytes, a_read);
#endif
                }
                a_buf.push_back(a_push);
            };
            auto w_window = [&]() {
                // ---- W window (W-line multicast) ----
                {
                    MaybeDeviceZoneScope("rd_w_reserve");  // back-pressure from the matmul
                    w_buf.reserve_back(w_push);
                }
                if (load_w) {
                    MaybeDeviceZoneScope("rd_w_load");  // sender: DRAM read + multicast; receiver: wait the line
                    const uint32_t dst = w_buf.get_write_ptr();
#ifdef SLS_LOOK
                    // Rotating line senders with one-window lookahead: this member's rounds of the NEXT W window are
                    // read (tagged trid) into the CB's next window slot while this window is multicast, when that slot
                    // is free now (non-blocking check; the W CB holds D_STREAM = 2 windows). The member that sends
                    // window w + 1 therefore reads it while another member multicasts window w: DRAM reads and
                    // multicasts no longer serialize on one sender core.
                    constexpr uint32_t rounds = (kb + SLS_W_ROWS - 1) / SLS_W_ROWS;
                    constexpr uint32_t win_bytes = w_push * w_tile_bytes;
                    const uint32_t cur_trid = (w_wn & 1) + 1, nxt_trid = ((w_wn + 1) & 1) + 1;
                    if (!w_pref) {
                        set_read_trid(noc, cur_trid);
                        w_issue(w_round, i, b, dst);
                    }
                    // next LOAD window = (i, b + 1) or (i + 1, 0)
                    w_pref = false;
                    {
                        uint32_t ni = i, nb = b + 1;
                        if (nb == nkb) {
                            nb = 0;
                            ni = i + 1;
                        }
                        if (ni < NI && w_win_loads(ni) && w_buf.pages_reservable_at_back(2 * w_push)) {
                            uint32_t ndst = dst + win_bytes;
                            if (ndst >= w_fifo_limit) {
                                ndst -= w_fifo_size;
                            }
                            set_read_trid(noc, nxt_trid);
                            w_issue(w_round + rounds, ni, nb, ndst);
                            w_pref = true;
                        }
                    }
                    set_read_trid(noc, 0);
                    bool waited = false;
                    for (uint32_t r = 0; r < rounds; ++r) {
                        if (mc_w.should_send(w_round + r)) {
                            if (!waited) {
                                async_read_barrier_with_trid(noc, cur_trid);
                                waited = true;
                            }
                            if constexpr (!mrs::ablate::NO_MCAST) {
                                const uint32_t r0 = r * SLS_W_ROWS;
                                const uint32_t n_rows = r0 + SLS_W_ROWS < kb ? SLS_W_ROWS : kb - r0;
                                const uint32_t addr = dst + r0 * nom_n * w_tile_bytes;
                                noc_async_writes_flushed();
                                w_tx->template send<SourceL1Guard::CallerManaged>(
                                    addr, addr, n_rows * nom_n * w_tile_bytes);
                            }
                        } else if constexpr (!mrs::ablate::NO_MCAST) {
                            w_rx->receive(w_round + r);
                        }
                    }
                    if (!waited) {
                        async_read_barrier_with_trid(noc, cur_trid);  // (no own round: nothing was tagged)
                    }
                    w_round += rounds;
                    w_wn += 1;
#else
                    // window rows = kb k-rows, row = nom_n tiles (the core's core_n valid; the whole row is multicast).
                    // Bank-column fast path: when Nt is a multiple of the bank count, W column n stays on one bank and
                    // row k + 1 sits w_row_step bytes after row k there: the page -> bank / address math (a divide and
                    // two table loads per tile) runs once per column per window.
                    if constexpr (w_bank_columns) {
#ifdef SLS_W_SPLIT
                        if (true) {
#else
                        if (w_sender) {
#endif
                            for (uint32_t n = 0; n < core_n; ++n) {
                                w_col_base[n] = w_acc.get_noc_addr(k0 * Nt + col0 + n);
                                // row stepping stays inside the low address word
                                ASSERT(
                                    static_cast<uint64_t>(static_cast<uint32_t>(w_col_base[n])) +
                                        static_cast<uint64_t>(kb) * w_row_step <=
                                    0xFFFFFFFFull);
                            }
                        }
                    }
                    auto w_read = [&](uint32_t r0, uint32_t r1) {
                        if constexpr (w_bank_columns) {
                            // row-major (the core's banks interleaved: a column-major walk sits on one bank at a
                            // time and measured slower)
                            for (uint32_t k = r0; k < r1; ++k) {
                                const uint32_t d = dst + k * nom_n * w_tile_bytes;
                                for (uint32_t n = 0; n < core_n; ++n) {
                                    noc_async_read(w_col_base[n] + k * w_row_step, d + n * w_tile_bytes, w_tile_bytes);
                                }
                            }
                        } else {
                            for (uint32_t k = r0; k < r1; ++k) {
                                for (uint32_t n = 0; n < core_n; ++n) {
                                    noc_async_read_page(
                                        (k0 + k) * Nt + col0 + n, w_acc, dst + (k * nom_n + n) * w_tile_bytes);
                                }
                            }
                        }
                    };
#endif
#ifndef SLS_LOOK
#if defined(SLS_W_SPLIT) && defined(SLS_PAR)
                    split_window_par<SLS_W_ROWS, nom_n, SLS_W_LINE>(
                        mc_w, w_tx, w_rx, mc_wf, wf_tx, wf_rx, dst, kb, w_tile_bytes, w_round, w_cnt, w_wins, w_read);
#elif defined(SLS_W_SPLIT)
                    split_window<SLS_W_ROWS, nom_n, async_mcast, w_single_slot>(
                        noc, mc_w, w_tx, w_rx, dst, kb, w_tile_bytes, w_round, w_read);
#else
                    stream_window<w_round_rows, nom_n, async_mcast, w_single_slot>(
                        noc, w_sender, mc_w, w_tx, w_rx, dst, kb, w_tile_bytes, w_read);
#endif
#endif
                }
                w_buf.push_back(w_push);
            };
            // The credit-only (resident) family goes LAST: its CB holds exactly the slab set, so its re-push for
            // item i + 1 waits for the matmul of item i; pushed first it would hold the streamed family's next read
            // behind that matmul (reader and matmul in lockstep).
            if constexpr (w_first) {
                w_window();
                a_window();
            } else {
                a_window();
                w_window();
            }
        }
    }
    if constexpr (async_mcast) {
        noc_async_write_barrier();  // the last caller-managed multicast completes before the kernel ends
    }
}
