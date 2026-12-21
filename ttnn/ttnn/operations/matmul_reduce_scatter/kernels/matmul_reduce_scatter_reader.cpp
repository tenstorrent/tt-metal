// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter reader (NCRISC, NoC0). Two roles, one source:
//
// matmul core (default): the W feed of the 2D multicast matmul. Per step and K-block, the column's first core reads
//   KB x n_t W tiles of the step's columns (a window padded to NMAX columns, so every window has the same stride in
//   cb_w) and multicasts the window down the grid column through the kernel_lib Mcast channel "w" (McastArgs,
//   handshake per window). The A feed runs on the writer RISC (NoC1), in parallel. Step 0's windows come as units of
//   KB x G0 columns (unit-major; window 0's units in two k-halves) that compute consumes as they land.
//   The column sender pipelines its pieces (a piece: a step-0 unit part, or a whole window at steps >= 1): piece i+1's
//   reads (read transaction id 1 / 2, alternating) are issued while piece i's are still in flight, when cb_w has room
//   for both; piece i is multicast and pushed as soon as its transaction id has no read outstanding (polled between
//   k-rows of piece i+1's issue), so DRAM reads stay in flight through the read latency and the multicast (Perf 2,
//   startup_feed_pipeline `wpre`: -1.85 us fastest chip, bit-identical). The multicast returns once issued
//   (SourceL1Guard::CallerManaged); the next one first waits until its source has been read (writes flushed), so a
//   region is never refilled under a multicast. A pending piece is pushed late, so a piece reserves its tiles plus the
//   pending piece's (the CB counts only pushed tiles), and pieces are addressed from the sender's own count of placed
//   windows (the CB's write pointer advances on push).
//
// port core (MRS_PORT): gathers its direction's runs from its 55 matmul cores' send slots into cb_stage, each as soon
//   as its core has signalled the step (its field of the port's step counters, program semaphores STEP_SEM ..), for
//   the port sender (writer kernel) to put on the fabric. Runs are packed back to back in readiness order (no fixed
//   slots; an order table names each run's core); this kernel runs on NoC1 on the port cores.

#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/kernels/mrs_schedule.hpp"

#ifndef MRS_PORT
#include "api/dataflow/noc.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/noc_semaphore.h"
#include "api/dataflow/endpoints.h"
#include "api/tensor/noc_traits.h"
#include "hostdevcommon/common_values.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"

using namespace dataflow_kernel_lib;

void kernel_main() {
    constexpr uint32_t W_SENDS = get_compile_time_arg_val(0);  // first core of its grid column
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t KB = get_compile_time_arg_val(2);
    constexpr uint32_t B = get_compile_time_arg_val(3);
    constexpr uint32_t H = get_compile_time_arg_val(4);
    constexpr uint32_t WN = get_compile_time_arg_val(5);
    constexpr uint32_t NT = get_compile_time_arg_val(6);
    constexpr uint32_t G = get_compile_time_arg_val(7);
    constexpr uint32_t NMAX = get_compile_time_arg_val(8);
    constexpr uint32_t cb_w = get_compile_time_arg_val(9);
    constexpr auto w_args = TensorAccessorArgs<10>();
    constexpr auto mc_w =
        McastArgs<get_named_compile_time_arg_val("w_ct_offset"), get_named_compile_time_arg_val("w_rt_offset")>();
    constexpr uint32_t NKB = Kt / KB;
    constexpr uint32_t W_WIN = KB * NMAX;

    const uint32_t w_addr = get_arg_val<uint32_t>(0);
    const uint32_t s = get_arg_val<uint32_t>(1);   // ring position of this chip
    const uint32_t wk = get_arg_val<uint32_t>(2);  // column-worker index

    const uint32_t w_tile = get_tile_size(cb_w);
    const auto wt = TensorAccessor(w_args, w_addr, w_tile);

    Noc noc;
    CircularBuffer w_buf(cb_w);
    auto w_tx = mc_w.optional_sender(noc);
    auto w_rx = mc_w.optional_receiver(noc);

    // cb_w holds whole windows, so a window never wraps: window m sits at (m W_WIN mod the CB's tiles).
    const uint32_t cb_base = get_local_cb_interface(cb_w).fifo_limit - get_local_cb_interface(cb_w).fifo_size;
    const uint32_t cb_tiles = get_local_cb_interface(cb_w).fifo_size / w_tile;
    uint32_t placed = 0;  // tiles of the windows started so far

    // Column sender: the piece whose reads are in flight and not yet multicast / pushed.
    uint32_t p_addr = 0, p_tiles = 0, p_trid = 0;
    bool p_valid = false;
    uint32_t trid = 1;  // the current piece's read transaction id
    [[maybe_unused]] uint32_t rows_issued = 0;  // reads (at most NMAX per k-row) issued in the current piece

    auto send_piece = [&](uint32_t addr, uint32_t tiles) {
        if constexpr (mc_w.active) {
            MaybeDeviceZoneScope("RD-W-MC");
            noc_async_writes_flushed();  // the previous multicast has read its source
            w_tx->template send<SourceL1Guard::CallerManaged>(
                addr, addr, MRS_DO_WMC ? tiles * w_tile : MRS_STUB_MCAST_BYTES);
        }
        w_buf.push_back(tiles);
    };
    auto complete_pending = [&]() {
        if (p_valid) {
            {
                MaybeDeviceZoneScope("RD-W-BAR");
                noc_async_read_barrier_with_trid(p_trid);
            }
            p_valid = false;
            send_piece(p_addr, p_tiles);
        }
    };
    // After each k-row of the current piece's issue: send the pending piece once its reads are in, and keep the current
    // piece's outstanding reads under its transaction id counter's capacity (only a window that can exceed it polls,
    // and only near the limit: a status-register read per k-row slows the issue).
    auto poll = [&]() {
        if (p_valid && ncrisc_noc_read_with_transaction_id_flushed(noc_index, p_trid)) {
            p_valid = false;
            send_piece(p_addr, p_tiles);
        }
        if constexpr (W_WIN + NMAX > NOC_MAX_TRANSACTION_ID_COUNT) {
            rows_issued += NMAX;
            if (rows_issued > NOC_MAX_TRANSACTION_ID_COUNT - NMAX) {
                while (NOC_STATUS_READ_REG(noc_index, NIU_MST_REQS_OUTSTANDING_ID(trid)) >
                       NOC_MAX_TRANSACTION_ID_COUNT - NMAX) {
                }
            }
        }
    };
    // One piece at dst: reserve, then read (column sender; issue() issues its reads, calling poll() after each k-row)
    // or receive, then push.
    auto piece = [&](uint32_t dst, uint32_t tiles, auto issue) {
        if constexpr (W_SENDS) {
            // Read ahead only into free space: when this piece does not fit beside the pending one, the pending piece
            // goes out first (it may be what compute needs to free the space).
            if (p_valid && !w_buf.pages_reservable_at_back(tiles + p_tiles)) {
                complete_pending();
            }
        }
        {
            MaybeDeviceZoneScope("RD-W-RSV");
            w_buf.reserve_back(tiles + (p_valid ? p_tiles : 0));
        }
        if constexpr (W_SENDS) {
            while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
            }
            noc_async_read_set_trid(trid);
            rows_issued = 0;
            {
                MaybeDeviceZoneScope("RD-W-ISSUE");
                issue();
            }
            complete_pending();
            p_addr = dst;
            p_tiles = tiles;
            p_trid = trid;
            p_valid = true;
            trid = 3 - trid;
        } else {
            {
                MaybeDeviceZoneScope("RD-W-RX");
                w_rx->receive();
            }
            w_buf.push_back(tiles);
        }
    };

    for (uint32_t t = 0; t < G; ++t) {
        const mrs::StepCols sc = mrs::step_cols(wk, t, B, H, WN);
        const uint32_t nw = mrs::wcols_of(sc);               // whole cols + the half column's W col
        const uint32_t e_blk = (s + 2 * G - 1 - t % G) % G;  // owner of the East piece: s - 1 - t
        const uint32_t w_blk = (s + 1 + t) % G;              // owner of the West piece: s + 1 + t
        if (t == 0) {
            // Step 0: each K-block's window comes as units of KB x G0 (G0 of the step's columns, unit-major: tile
            // k * G0 + jj of unit g at g * KB * G0), each read and multicast on its own, and compute waits per unit,
            // so the first matmul waits for one unit instead of a whole window. Window 0's units come in two k-halves
            // (all first halves, then all second halves), matching compute's split first K-block. Units past the
            // worker's columns are pad (pushed, not sent): every window keeps its KB x NMAX size and place in cb_w.
            constexpr uint32_t G0 = MRS_G0;
            constexpr uint32_t U = KB * G0;
            constexpr uint32_t UNITS = NMAX / G0;
            const uint32_t units = (nw + G0 - 1) / G0;
            for (uint32_t kb = 0; kb < NKB; ++kb) {
                const uint32_t wbase = cb_base + (placed % cb_tiles) * w_tile;
                placed += W_WIN;
                const uint32_t parts = (kb == 0 && KB >= 2) ? 2 : 1;
                for (uint32_t h = 0; h < parts; ++h) {
                    const uint32_t k_lo = h == 0 ? 0 : KB / 2;
                    const uint32_t k_hi = parts == 1 ? KB : (h == 0 ? KB / 2 : KB);
                    for (uint32_t g = 0; g < units; ++g) {
                        const uint32_t j0 = g * G0;
                        const uint32_t nc = nw - j0 < G0 ? nw - j0 : G0;
                        const uint32_t dst = wbase + (g * U + k_lo * G0) * w_tile;
                        piece(dst, (k_hi - k_lo) * G0, [&]() {
                            for (uint32_t k = k_lo; k < k_hi; ++k) {
                                const uint32_t row = (kb * KB + k) * NT;
                                for (uint32_t jj = 0; jj < nc; ++jj) {
                                    const uint32_t f = mrs::frame_col(sc, j0 + jj, WN);
                                    const uint32_t col = (f < H ? e_blk : w_blk) * B + f;
                                    if constexpr (MRS_DO_WREAD) {
                                        noc_async_read(
                                            wt.get_noc_addr(row + col), dst + ((k - k_lo) * G0 + jj) * w_tile, w_tile);
                                    }
                                }
                                poll();
                            }
                        });
                    }
                }
                if (units < UNITS) {
                    if constexpr (W_SENDS) {
                        complete_pending();  // pads are pushed after the window's last real unit
                    }
                    for (uint32_t g = units; g < UNITS; ++g) {
                        w_buf.reserve_back(U);
                        w_buf.push_back(U);
                    }
                }
            }
            continue;
        }
        // Zones per K-block (Kt / KB per step): the wait for space (compute back-pressure), the read issue (with the
        // previous window's multicast inside it), the read barrier, the multicast (incl. the receivers' ready
        // handshake) / the receive.
        for (uint32_t kb = 0; kb < NKB; ++kb) {
            const uint32_t dst = cb_base + (placed % cb_tiles) * w_tile;
            placed += W_WIN;
            piece(dst, W_WIN, [&]() {
                for (uint32_t k = 0; k < KB; ++k) {
                    const uint32_t row = (kb * KB + k) * NT;
                    for (uint32_t j = 0; j < nw; ++j) {
                        const uint32_t f = mrs::frame_col(sc, j, WN);
                        const uint32_t col = (f < H ? e_blk : w_blk) * B + f;
                        if constexpr (MRS_DO_WREAD) {
                            noc_async_read(wt.get_noc_addr(row + col), dst + (k * NMAX + j) * w_tile, w_tile);
                        }
                    }
                    poll();
                }
            });
        }
    }
    if constexpr (W_SENDS) {
        complete_pending();
        while (!noc_cmd_buf_ready(noc_index, read_cmd_buf)) {
        }
        noc_async_read_set_trid(0);
        noc_async_write_barrier();
    }
}

#else  // MRS_PORT

// Port gather (NCRISC on NoC1, runs packed back to back), per-core readiness. Each matmul core of my link signals a
// packed step by adding 1 << (FB * (i % PER)) to word i / PER of my step counters (program semaphores STEP_SEM ..,
// i = its index in the link): field i counts the steps the core has packed that have a run my way (<= G - 1 < 2^FB, so
// no field carries into the next). Per step, read a core's run as soon as THAT core's field says the step is packed,
// in readiness order (a scan over the cores still to gather), instead of waiting for all of them: the link starts on
// the step with its first ready core, and the cores that finish late (the step's extra-column workers, and the
// workers that had theirs at an earlier step) are gathered while the others are already on the link. Each run's core
// goes into the order table (cb_order, a ring of OCAP words) before its tiles are pushed, for the sender to address
// its packets. Runs stay packed back to back in cb_stage (a read split where it wraps), at most BATCH per barrier, and
// a scan pass pushes what it gathered before scanning again. Steps stay in order (all of step t before step t + 1):
// the sender's one flushed notify per step still means the whole step has landed.
void kernel_main() {
    constexpr uint32_t B = get_compile_time_arg_val(0);
    constexpr uint32_t H = get_compile_time_arg_val(1);
    constexpr uint32_t WN = get_compile_time_arg_val(2);
    constexpr uint32_t MC = get_compile_time_arg_val(3);
    constexpr uint32_t G = get_compile_time_arg_val(4);
    constexpr uint32_t CAP = get_compile_time_arg_val(5);  // cb_stage tiles
    constexpr uint32_t STEP_SEM = get_compile_time_arg_val(6);
    constexpr uint32_t cb_send = get_compile_time_arg_val(7);
    constexpr uint32_t cb_stage = get_compile_time_arg_val(8);
    constexpr uint32_t ROWS = get_compile_time_arg_val(9);
    constexpr uint32_t FB = get_compile_time_arg_val(10);  // bits per core in a step-counter word
    constexpr uint32_t cb_order = get_compile_time_arg_val(11);
    constexpr uint32_t OCAP = get_compile_time_arg_val(12);  // order-table words (> CAP: runs in cb_stage + 1)
    constexpr uint32_t BATCH = 4;                            // runs per read barrier
    constexpr uint32_t PER = 32 / FB;
    constexpr uint32_t FMASK = (1u << FB) - 1;
    constexpr uint32_t MAXC = ROWS * WN;
    constexpr uint32_t MAXS = (MAXC + PER - 1) / PER;

    size_t a = 0;
    const uint32_t d = get_arg_val<uint32_t>(a++);
    const uint32_t y0 = get_arg_val<uint32_t>(a++);
    const uint32_t y1 = get_arg_val<uint32_t>(a++);
    uint32_t vx[WN], vy[ROWS];
    for (uint32_t i = 0; i < WN; ++i) {
        vx[i] = get_arg_val<uint32_t>(a++);
    }
    for (uint32_t i = 0; i < ROWS; ++i) {
        vy[i] = get_arg_val<uint32_t>(a++);
    }

    const uint32_t tile = get_tile_size(cb_send);
    const uint32_t send_base = get_write_ptr(cb_send);  // same address on every core of the program
    const uint32_t base = get_write_ptr(cb_stage);
    volatile tt_l1_ptr uint32_t* order = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_order));
    const uint32_t ncores = (y1 - y0) * WN;
    const uint32_t nsems = (ncores + PER - 1) / PER;
    volatile tt_l1_ptr uint32_t* sem[MAXS];
    for (uint32_t k = 0; k < nsems; ++k) {
        sem[k] = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(STEP_SEM + k));
    }
    uint8_t need[MAXC];  // steps core i must have signalled for the current step
    uint8_t todo[MAXC];  // core i's run of the current step is still to gather
    for (uint32_t i = 0; i < ncores; ++i) {
        need[i] = 0;
    }
    const auto ready = [&](uint32_t i) { return ((*sem[i / PER] >> (FB * (i % PER))) & FMASK) >= need[i]; };

    uint32_t wpos = 0;    // tiles pushed so far
    uint32_t kg = 0;      // runs gathered so far (order-table position)
    uint32_t ptiles = 0;  // tiles gathered, not pushed yet
    uint32_t pruns = 0;
    const auto push = [&]() {
        if (ptiles == 0) {
            return;
        }
        {
            MrsZoneSum2("PR-BAR");
            noc_async_read_barrier();
        }
        asm volatile("fence" ::: "memory");  // the order-table entries are in L1 before the push
        const uint32_t room = CAP - wpos % CAP;
        if (mrs::RING_SPLIT && ptiles > room) {  // dev builds split a push at the ring's end (mrs_schedule.hpp)
            cb_push_back(cb_stage, room);
            cb_push_back(cb_stage, ptiles - room);
        } else {
            cb_push_back(cb_stage, ptiles);
        }
        wpos += ptiles;
        ptiles = 0;
        pruns = 0;
    };
    for (uint32_t t = 0; t + 1 < G; ++t) {
        uint32_t left = 0;
        for (uint32_t i = 0; i < ncores; ++i) {
            const bool has = mrs::run_of(mrs::step_cols(i % WN, t, B, H, WN), d, MC).count > 0;
            todo[i] = has ? 1 : 0;
            if (has) {
                ++need[i];
                ++left;
            }
        }
        const auto gather = [&](uint32_t i) {
            const uint32_t w = i % WN;
            const uint32_t yy = y0 + i / WN;
            const mrs::Run run = mrs::run_of(mrs::step_cols(w, t, B, H, WN), d, MC);
            const uint32_t off = mrs::tiles_before(w, t, B, H, WN, MC) + run.first;
            {
                MrsZoneSum1("PR-RSV");
                cb_reserve_back(cb_stage, ptiles + run.count);
            }
            order[kg % OCAP] = i;  // within OCAP of the sender's read position: the run fits in cb_stage
            ++kg;
            if constexpr (MRS_DO_GATHER) {
                const uint32_t p0 = (wpos + ptiles) % CAP;
                const uint32_t first = run.count < CAP - p0 ? run.count : CAP - p0;
                const uint64_t src = get_noc_addr(vx[w], vy[yy], send_base + off * tile);
                noc_async_read(src, base + p0 * tile, first * tile);
                if (first < run.count) {
                    noc_async_read(src + first * tile, base, (run.count - first) * tile);
                }
            }
            ptiles += run.count;
            todo[i] = 0;
            --left;
            if (++pruns == BATCH) {
                push();
            }
        };
        {
            MaybeDeviceZoneScope("PR-WAIT");  // until the step's first core is ready
            bool any = false;
            while (!any) {
                invalidate_l1_cache();
                for (uint32_t i = 0; i < ncores && !any; ++i) {
                    any = todo[i] && ready(i);
                }
            }
        }
        MaybeDeviceZoneScope("PR-GATHER");
        while (left > 0) {
            invalidate_l1_cache();
            for (uint32_t i = 0; i < ncores; ++i) {
                if (todo[i] && ready(i)) {
                    gather(i);
                }
            }
            push();  // do not hold gathered runs while scanning for the late cores
        }
        push();
    }
}

#endif
