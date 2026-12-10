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
#include "ttnn/ttnn/operations/matmul_reduce_scatter/perf_experiments/end_chip_feed/opcopy/kernels/matmul_reduce_scatter_common.hpp"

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
    // end_chip_feed: half stagger on Line end chips. 0 = off. Else half 0 signals its mirror core in half 1 (same x,
    // y + half_h) once it has loaded item (gate - 1)'s windows; half 1 waits for that before its first window, so the
    // first item of half 0 gets the operand path (DRAM + NoC0 links) to itself and the link starts sooner.
    constexpr uint32_t gate = get_compile_time_arg_val(22);
    // end_chip_feed: A slab prefetch. On item 0 of a resident A (the CB holds the whole slab and is empty), the A-line
    // sender issues the DRAM reads of EVERY K-block window up front (trid PF_TRID0 + b % 4), so a window's multicast
    // waits only on its own reads, not on a read issued after the previous W window arrived (the per-K-block
    // W(b) -> A(b) -> W(b+1) chain then carries no DRAM latency for A).
    constexpr bool a_prefetch = get_compile_time_arg_val(23) != 0;
    constexpr uint32_t PF_TRID0 = 3;  // stream_window's round ring uses 1, 2
    static_assert(!a_prefetch || PF_TRID0 + 3 <= NOC_MAX_TRANSACTION_ID, "prefetch trids");
    static_assert(!a_prefetch || nom_m * kb <= NOC_MAX_TRANSACTION_ID_COUNT, "a prefetched window exceeds a trid");
    constexpr auto a_args = TensorAccessorArgs<24>();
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
    uint32_t gate_sem = 0, gate_xy = 0;
    if constexpr (gate != 0) {
        const uint32_t gi = mrs::mm_rt::COUNT + get_arg_val<uint32_t>(mrs::mm_rt::N_FOLLOW_FWD) +
                            get_arg_val<uint32_t>(mrs::mm_rt::N_FOLLOW_BWD);
        gate_sem = get_semaphore(get_arg_val<uint32_t>(gi));
        gate_xy = get_arg_val<uint32_t>(gi + 1);
        if (half == 1) {
            MaybeDeviceZoneScope("rd_gate");
            volatile tt_l1_ptr uint32_t* g = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(gate_sem);
            noc_semaphore_wait_min(g, 1);
            *g = 0;  // re-arm for the next call (one increment per call)
        }
    }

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

        const bool pf = a_prefetch && i == 0 && load_a && a_sender;
        if (pf) {
            a_buf.reserve_back(a_push * nkb);  // the whole slab: the CB is empty at the call's first item
            const uint32_t base = a_buf.get_write_ptr();
            for (uint32_t b = 0; b < nkb; ++b) {
                dataflow_kernel_lib::set_read_trid(noc, PF_TRID0 + (b & 3));
                const uint32_t dst = base + b * a_push * a_tile_bytes;
                if constexpr (!mrs::ablate::NO_DRAM) {
                    for (uint32_t t = 0; t < core_m * kb; ++t) {
                        noc_async_read_page((row0 + t / kb) * Kt + b * kb + t % kb, a_acc, dst + t * a_tile_bytes);
                    }
                }
            }
            dataflow_kernel_lib::set_read_trid(noc, 0);
        }
        for (uint32_t b = 0; b < nkb; ++b) {
            const uint32_t k0 = b * kb;
            auto a_window = [&]() {
                // ---- A window (A-line multicast) ----
                {
                    MaybeDeviceZoneScope("rd_a_reserve");  // back-pressure from the matmul
                    a_buf.reserve_back(a_push);
                }
                if (pf) {
                    MaybeDeviceZoneScope("rd_a_load");  // prefetched sender: this window's reads + multicast
                    const uint32_t dst = a_buf.get_write_ptr();
                    dataflow_kernel_lib::async_read_barrier_with_trid(noc, PF_TRID0 + (b & 3));
                    if constexpr (decltype(mc_a)::active && !mrs::ablate::NO_MCAST) {
                        if constexpr (async_mcast) {
                            noc_async_writes_flushed();
                            a_tx->template send<SourceL1Guard::CallerManaged>(dst, dst, core_m * kb * a_tile_bytes);
                        } else {
                            a_tx->send(dst, dst, core_m * kb * a_tile_bytes);
                        }
                    }
                } else if (load_a) {
                    MaybeDeviceZoneScope("rd_a_load");  // sender: DRAM read + multicast; receiver: wait the line
                    const uint32_t dst = a_buf.get_write_ptr();
                    // the A window is dense (core_m x kb, m-major): rounds are flat tile ranges ("rows" of one tile)
                    stream_window<a_round_tiles, 1, async_mcast, a_single_slot>(
                        noc, a_sender, mc_a, a_tx, a_rx, dst, core_m * kb, a_tile_bytes, [&](uint32_t t0, uint32_t t1) {
                            for (uint32_t t = t0; t < t1; ++t) {
                                noc_async_read_page((row0 + t / kb) * Kt + k0 + t % kb, a_acc, dst + t * a_tile_bytes);
                            }
                        });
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
                    // window rows = kb k-rows, row = nom_n tiles (the core's core_n valid; the whole row is multicast).
                    // Bank-column fast path: when Nt is a multiple of the bank count, W column n stays on one bank and
                    // row k + 1 sits w_row_step bytes after row k there: the page -> bank / address math (a divide and
                    // two table loads per tile) runs once per column per window.
                    if constexpr (w_bank_columns) {
                        if (w_sender) {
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
                    stream_window<w_round_rows, nom_n, async_mcast, w_single_slot>(
                        noc, w_sender, mc_w, w_tx, w_rx, dst, kb, w_tile_bytes, [&](uint32_t r0, uint32_t r1) {
                            if constexpr (w_bank_columns) {
                                // row-major (the core's banks interleaved: a column-major walk sits on one bank at a
                                // time and measured slower)
                                for (uint32_t k = r0; k < r1; ++k) {
                                    const uint32_t d = dst + k * nom_n * w_tile_bytes;
                                    for (uint32_t n = 0; n < core_n; ++n) {
                                        noc_async_read(
                                            w_col_base[n] + k * w_row_step, d + n * w_tile_bytes, w_tile_bytes);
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
                        });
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
        if constexpr (gate != 0) {
            if (half == 0 && i + 1 == gate) {
                noc_semaphore_inc(get_noc_addr(gate_xy & 0xFFFF, gate_xy >> 16, gate_sem), 1);
            }
        }
    }
    if constexpr (async_mcast) {
        noc_async_write_barrier();  // the last caller-managed multicast completes before the kernel ends
    }
}
