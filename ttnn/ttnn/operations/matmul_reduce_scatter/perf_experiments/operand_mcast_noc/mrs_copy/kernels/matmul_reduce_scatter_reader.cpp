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
// operand_mcast_noc: local McastArgs copy whose sender pipe runs on the host multicast NoC (MRS_A/W_MCAST_NOC)
#include "ttnn/ttnn/operations/matmul_reduce_scatter/perf_experiments/operand_mcast_noc/mrs_copy/kernels/mcast_args.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/perf_experiments/operand_mcast_noc/mrs_copy/kernels/matmul_reduce_scatter_common.hpp"

using namespace dataflow_kernel_lib;

// operand_mcast_noc: the NoC each operand family multicasts on (the DRAM reads stay on the kernel NoC, NoC0).
// Any value != noc_index needs the kernel in DM_DYNAMIC_NOC mode (host sets it).
#ifndef MRS_A_MCAST_NOC
#define MRS_A_MCAST_NOC noc_index
#endif
#ifndef MRS_W_MCAST_NOC
#define MRS_W_MCAST_NOC noc_index
#endif
// the DRAM-read NoC (variant k1: the kernel's default NoC is the multicast NoC 1, the reads are pinned to NoC0)
#ifndef MRS_READ_NOC
#define MRS_READ_NOC noc_index
#endif
constexpr uint8_t RD_NOC = MRS_READ_NOC;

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
    uint8_t mnoc,  // the multicast NoC (writes flushed there)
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
        noc_async_writes_flushed(mnoc);  // the last multicast sourced this region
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
            noc_async_read_barrier(noc.get_noc_id());
        }
        const uint32_t r0 = r * ROUND_ROWS;
        const uint32_t n_rows = r0 + ROUND_ROWS < rows ? ROUND_ROWS : rows - r0;
        const uint32_t addr = dst + r0 * STRIDE * tile_bytes;
        if constexpr (Mc::active && !mrs::ablate::NO_MCAST) {
            if constexpr (ASYNC_MCAST) {
                noc_async_writes_flushed(mnoc);  // the previous multicast's source may be re-read into next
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
        static_cast<uint32_t>(w_acc.get_noc_addr(NUM_DRAM_BANKS, 0, RD_NOC) - w_acc.get_noc_addr(0, 0, RD_NOC)) *
        (Nt / NUM_DRAM_BANKS);
    uint64_t w_col_base[nom_n];

    Noc noc(RD_NOC);  // DRAM reads
    constexpr uint8_t a_mnoc = MRS_A_MCAST_NOC, w_mnoc = MRS_W_MCAST_NOC;
    Noc noc_a(a_mnoc), noc_w(w_mnoc);  // multicast + its handshakes
    CircularBuffer a_buf(mrs::cb::ACT_WINDOW), w_buf(mrs::cb::WEIGHT_WINDOW);
    auto a_tx = mc_a.optional_sender(noc_a);
    auto a_rx = mc_a.optional_receiver(noc_a);
    auto w_tx = mc_w.optional_sender(noc_w);
    auto w_rx = mc_w.optional_receiver(noc_w);
    const bool a_sender = mc_a.can_send();
    const bool w_sender = mc_w.can_send();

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
                    stream_window<a_round_tiles, 1, async_mcast, a_single_slot>(
                        noc,
                        a_mnoc,
                        a_sender,
                        mc_a,
                        a_tx,
                        a_rx,
                        dst,
                        core_m * kb,
                        a_tile_bytes,
                        [&](uint32_t t0, uint32_t t1) {
                            for (uint32_t t = t0; t < t1; ++t) {
                                noc_async_read_page(
                                    (row0 + t / kb) * Kt + k0 + t % kb, a_acc, dst + t * a_tile_bytes, 0, RD_NOC);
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
                                w_col_base[n] = w_acc.get_noc_addr(k0 * Nt + col0 + n, 0, RD_NOC);
                                // row stepping stays inside the low address word
                                ASSERT(
                                    static_cast<uint64_t>(static_cast<uint32_t>(w_col_base[n])) +
                                        static_cast<uint64_t>(kb) * w_row_step <=
                                    0xFFFFFFFFull);
                            }
                        }
                    }
                    stream_window<w_round_rows, nom_n, async_mcast, w_single_slot>(
                        noc, w_mnoc, w_sender, mc_w, w_tx, w_rx, dst, kb, w_tile_bytes, [&](uint32_t r0, uint32_t r1) {
                            if constexpr (w_bank_columns) {
                                // row-major (the core's banks interleaved: a column-major walk sits on one bank at a
                                // time and measured slower)
                                for (uint32_t k = r0; k < r1; ++k) {
                                    const uint32_t d = dst + k * nom_n * w_tile_bytes;
                                    for (uint32_t n = 0; n < core_n; ++n) {
                                        noc_async_read(
                                            w_col_base[n] + k * w_row_step, d + n * w_tile_bytes, w_tile_bytes, RD_NOC);
                                    }
                                }
                            } else {
                                for (uint32_t k = r0; k < r1; ++k) {
                                    for (uint32_t n = 0; n < core_n; ++n) {
                                        noc_async_read_page(
                                            (k0 + k) * Nt + col0 + n,
                                            w_acc,
                                            dst + (k * nom_n + n) * w_tile_bytes,
                                            0,
                                            RD_NOC);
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
    }
    if constexpr (async_mcast) {
        noc_async_write_barrier(a_mnoc);  // the last caller-managed multicast completes before the kernel ends
        if constexpr (w_mnoc != a_mnoc) {
            noc_async_write_barrier(w_mnoc);
        }
    }
}
