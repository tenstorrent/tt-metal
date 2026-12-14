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
//
// W multicast hand-off (Perf 2, w_mcast_brisc_noc1): on a W-line sender this kernel only READS the W window (NoC0)
// and posts each landed round (addr, bytes) to its core's writer, which multicasts it on NoC1 (read_window_post).
// Reads of the next window and the multicast of this one then run on two RISCs and two NoCs (operand path alone
// 92.9 -> 73.2 us on the focus stand-in). A keeps the read + multicast on this kernel.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/kernels/matmul_reduce_scatter_common.hpp"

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

// Split feed (MRS_SPLIT_A / MRS_SPLIT_W, host FEED_SPLIT): every LOAD window is cut in two parts, each read and
// multicast by its own sender of the line (families "a" + "a2", "w" + "w2"; the second sender sits half a line
// away), so one core never serializes a whole window's DRAM read issue (stage ablation: the DRAM reads were the
// larger half of the operand feed). Receivers ack both parts as soon as their slot is reserved and only then wait:
// each part's sender is a receiver of the other part, so a fused ack + wait would order the two senders' reads one
// behind the other. Only round 0 of a part is acked early; later rounds keep the fused receive (an ack must follow
// the previous round's data, or the sender's consumer-ready count would run ahead of its reset).
// Raw-API note: rx_ack / rx_wait are the two halves of ReceiverPipe::receive (Flag signal, pre-handshake, fixed
// sender), issued separately; the helper fuses them.
template <uint32_t CT_BASE, uint32_t RT_BASE>
FORCE_INLINE void rx_ack(const McastArgs<CT_BASE, RT_BASE>& mc, const Noc& noc) {
    using MC = McastArgs<CT_BASE, RT_BASE>;
    if constexpr (MC::active && MC::receiver_available && !mrs::ablate::NO_MCAST) {
        static_assert(MC::pre_handshake && MC::signal == DataReadySignal::Flag && !MC::rotating);
        detail::make_mcast_semaphore<McastSemaphoreBinding{
            detail::positional_mcast_semaphore<CT_BASE, mcast_wire::CONSUMER_READY>()}>()
            .up(noc, mc.sender_x(), mc.sender_y(), 1);
    }
}
// round 0's data (acked early by rx_ack), then the fused receive of every later round of the part
template <uint32_t CT_BASE, uint32_t RT_BASE, typename Rx>
FORCE_INLINE void rx_part(const McastArgs<CT_BASE, RT_BASE>&, Rx& rx, uint32_t rounds) {
    using MC = McastArgs<CT_BASE, RT_BASE>;
    if constexpr (MC::active && MC::receiver_available && !mrs::ablate::NO_MCAST) {
        auto sem = detail::make_mcast_semaphore<McastSemaphoreBinding{
            detail::positional_mcast_semaphore<CT_BASE, mcast_wire::DATA_READY>()}>();
        sem.wait(VALID);
        sem.set(INVALID);
        for (uint32_t r = 1; r < rounds; ++r) {
            rx->receive();
        }
    }
}

// w_mcast_brisc_noc1: the W sender core's reader only READS (NoC0) and posts each landed round to the writer
// (BRISC, NoC1), which issues that round's multicast from its polling loop. Same two-deep trid pipeline as
// stream_window; `post(addr, bytes, last)` hands one round over (last = the window's final round).
template <uint32_t ROUND_ROWS, uint32_t STRIDE, typename ReadRows, typename Post>
FORCE_INLINE void read_window_post(
    const Noc& noc, uint32_t dst, uint32_t rows, uint32_t tile_bytes, ReadRows read_rows, Post post) {
    const uint32_t rounds = (rows + ROUND_ROWS - 1) / ROUND_ROWS;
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
        if constexpr (!mrs::ablate::NO_MCAST) {
            post(dst + r0 * STRIDE * tile_bytes, n_rows * STRIDE * tile_bytes, r + 1 == rounds);
        }
    }
    if (tagged) {
        set_read_trid(noc, 0);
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
    auto& w_tx = a_tx;  // never sent on: stream_window only sends from a W sender, which takes read_window_post
    auto w_rx = mc_w.optional_receiver(noc);
    const bool a_sender = mc_a.can_send();
    const bool w_sender = mc_w.can_send();
#if MRS_SPLIT_A
    constexpr auto mc_a2 =
        McastArgs<get_named_compile_time_arg_val("a2_ct_offset"), get_named_compile_time_arg_val("a2_rt_offset")>();
    auto a2_tx = mc_a2.optional_sender(noc);
    auto a2_rx = mc_a2.optional_receiver(noc);
    const bool a2_sender = mc_a2.can_send();
#endif
#if MRS_SPLIT_W
    constexpr auto mc_w2 =
        McastArgs<get_named_compile_time_arg_val("w2_ct_offset"), get_named_compile_time_arg_val("w2_rt_offset")>();
    auto w2_rx = mc_w2.optional_receiver(noc);
    const bool w2_sender = mc_w2.can_send();
    static_assert(kb >= 2, "split W needs two k-rows per window");
#else
    constexpr bool w2_sender = false;
#endif
    // reader -> writer hand-off of the W rounds (w_mcast_brisc_noc1): ring of (addr, bytes | LAST) entries in a
    // scratch CB, `ready` = entries posted (reader), `freed` = W windows whose multicast left L1 (writer)
    constexpr uint32_t WMC_RING = MRS_WMC_RING;
    constexpr uint32_t WMC_LAST = 1u << 31;
    volatile tt_l1_ptr uint32_t* wmc_ring = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(MRS_WMC_CB));
    volatile tt_l1_ptr uint32_t* wmc_ready =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(MRS_WMC_SEM_READY));
    volatile tt_l1_ptr uint32_t* wmc_freed =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(MRS_WMC_SEM_FREED));
    uint32_t wmc_posted = 0;      // entries posted
    uint32_t wmc_win = 0;         // W LOAD windows posted
    uint32_t wmc_pos = 0;         // W windows pushed (LOAD or credit-only): the CB slot sequence
    uint32_t wmc_last_pos = ~0u;  // position of the last LOAD window
    auto wmc_post = [&](uint32_t addr, uint32_t bytes, bool last) {
        // ring space: at most two windows' rounds + the sentinel are ever outstanding (host sizes the ring)
        wmc_ring[2 * (wmc_posted % WMC_RING)] = addr;
        wmc_ring[2 * (wmc_posted % WMC_RING) + 1] = bytes | (last ? WMC_LAST : 0u);
        ++wmc_posted;
        *wmc_ready = wmc_posted;
    };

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
#if MRS_SPLIT_A
                    // part 0 = tiles [0, s) from the "a" sender, part 1 = [s, n) from the "a2" sender. Every member
                    // of the line has the same core_m, so all agree on whether part 1 exists.
                    const uint32_t n = core_m * kb;
                    const uint32_t s = (n + 1) / 2;
                    const bool two = n > s;
                    if (!a_sender) {
                        rx_ack(mc_a, noc);
                    }
                    if (two && !a2_sender) {
                        rx_ack(mc_a2, noc);
                    }
                    if (a_sender) {
                        stream_window<a_round_tiles, 1, async_mcast, a_single_slot>(
                            noc, true, mc_a, a_tx, a_rx, dst, s, a_tile_bytes, a_read);
                    }
                    if (two && a2_sender) {
                        stream_window<a_round_tiles, 1, async_mcast, a_single_slot>(
                            noc,
                            true,
                            mc_a2,
                            a2_tx,
                            a2_rx,
                            dst + s * a_tile_bytes,
                            n - s,
                            a_tile_bytes,
                            [&](uint32_t t0, uint32_t t1) { a_read(t0 + s, t1 + s); });
                    }
                    if (!a_sender) {
                        rx_part(mc_a, a_rx, (s + a_round_tiles - 1) / a_round_tiles);
                    }
                    if (two && !a2_sender) {
                        rx_part(mc_a2, a2_rx, (n - s + a_round_tiles - 1) / a_round_tiles);
                    }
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
                    // window rows = kb k-rows, row = nom_n tiles (the core's core_n valid; the whole row is multicast).
                    // Bank-column fast path: when Nt is a multiple of the bank count, W column n stays on one bank and
                    // row k + 1 sits w_row_step bytes after row k there: the page -> bank / address math (a divide and
                    // two table loads per tile) runs once per column per window.
                    if constexpr (w_bank_columns) {
                        if (w_sender || w2_sender) {  // both W parts' senders read through the column bases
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
                    auto w_read_rows = [&](uint32_t r0, uint32_t r1) {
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
                    // the slot this window reads into last sourced an earlier multicast: wait until it left L1.
                    // The window right after the previous LOAD sits in another slot (CB holds >= 2 windows),
                    // so only the LOAD before that one must be done; otherwise every earlier one.
                    auto wait_freed = [&]() {
                        const uint32_t need =
                            (!w_single_slot && wmc_pos == wmc_last_pos + 1) ? (wmc_win > 0 ? wmc_win - 1 : 0) : wmc_win;
                        if constexpr (!mrs::ablate::NO_MCAST) {  // ablated: nothing is posted, nothing is freed
                            MaybeDeviceZoneScope("rd_w_freed");
                            do {
                                invalidate_l1_cache();
                            } while (*wmc_freed < need);
                        }
                    };
#if MRS_SPLIT_W
                    // part 0 = k-rows [0, sw) from the "w" sender, part 1 = [sw, kb) from the "w2" sender; each
                    // sender's writer multicasts its part (one family per core: the senders sit half a line apart)
                    constexpr uint32_t sw = (kb + 1) / 2;
                    if (!w_sender) {
                        rx_ack(mc_w, noc);
                    }
                    if (!w2_sender) {
                        rx_ack(mc_w2, noc);
                    }
                    if (w_sender || w2_sender) {
                        wait_freed();
                        if (w_sender) {
                            read_window_post<w_round_rows, nom_n>(noc, dst, sw, w_tile_bytes, w_read_rows, wmc_post);
                        } else {
                            read_window_post<w_round_rows, nom_n>(
                                noc,
                                dst + sw * nom_n * w_tile_bytes,
                                kb - sw,
                                w_tile_bytes,
                                [&](uint32_t r0, uint32_t r1) { w_read_rows(r0 + sw, r1 + sw); },
                                wmc_post);
                        }
                        ++wmc_win;
                        wmc_last_pos = wmc_pos;
                    }
                    if (!w_sender) {
                        rx_part(mc_w, w_rx, (sw + w_round_rows - 1) / w_round_rows);
                    }
                    if (!w2_sender) {
                        rx_part(mc_w2, w2_rx, (kb - sw + w_round_rows - 1) / w_round_rows);
                    }
#else
                    if (w_sender) {
                        wait_freed();
                        read_window_post<w_round_rows, nom_n>(noc, dst, kb, w_tile_bytes, w_read_rows, wmc_post);
                        ++wmc_win;
                        wmc_last_pos = wmc_pos;
                    } else {
                        stream_window<w_round_rows, nom_n, async_mcast, w_single_slot>(
                            noc, w_sender, mc_w, w_tx, w_rx, dst, kb, w_tile_bytes, w_read_rows);
                    }
#endif
                }
                ++wmc_pos;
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
    if (w_sender || w2_sender) {
        wmc_post(0, 0, false);  // sentinel: no more W rounds this call
    }
    if constexpr (async_mcast) {
        noc_async_write_barrier();  // the last caller-managed multicast completes before the kernel ends
    }
}
