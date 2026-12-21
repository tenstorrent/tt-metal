// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — writer (BRISC, NoC1) of a matmul core (r, g).
//
// First (pass 0's A load, before compute's first window): this grid row's rt x Kt A strip into the resident
// cb_a_strip, as a row all-gather on NoC1. K-window b of grid row r is read from DRAM by the core in grid column
// (b + a_off) mod Gc of the row (a_off = the row's stagger, so the cores reading at one time sit in different grid
// columns) and multicast across the row by that core (ttnn.Mcast row channel "a", rotating senders: round b's sender
// is the one whose phase is (b + a_off) mod Gc). A core issues the DRAM reads of a window it sends A_LOOKAHEAD rounds
// before it sends it (A_LOOKAHEAD >= nkb: every read at kernel start), each window on its own NoC transaction id so
// the send waits only for its own window. Rounds go in window order, so window b is pushed to compute as soon as
// round b lands. The A load runs beside the reader's W feed (NCRISC, NoC0), on the other RISC and the other NoC.
//
// Grid row 0 (W_FEED_SENDER): this RISC is also the sender of the W column multicast (ttnn.Mcast channel "w", NoC1).
// The core's reader (NCRISC, NoC0) reads each W window from DRAM into its cb_w_window slot and publishes it (local
// semaphore w_landed = i + 1); this RISC multicasts window i from that slot to the same slot down the column and
// publishes that the payload left the slot (w_sent = i + 1), so the reader may refill it. Pass 0's windows are the
// reader's own (channel "w0", NoC0; with fused leading passes, all of the fused group's windows): this RISC runs the
// A all-gather then, and a NoC1 column multicast beside it
// stalled the gather. After the A load the pass duty below and the W windows are polled, never blocked on: a window
// is multicast only once it landed AND every receiver of the column acknowledged readiness, so this RISC never sits
// in send() while a pass output is due at its port (a blocked send waits on the column's relay arrivals, which wait
// on the previous chip's mailboxes: a cross-chip convoy, measured pass 3 stalled 45-80 us). Why the split
// (perf_experiments/w_feed_split): with read issue, read responses and multicast on one RISC and one NoC the W feed
// ran at ~26 us per pass (math stubbed), co-limiting the ~25 us matmul pass.
//
// Helper gap (raw read of a helper semaphore): SenderPipe has no non-blocking readiness query, so the readiness test
// reads the channel's CONSUMER_READY semaphore (id from dataflow_kernel_lib::detail::positional_mcast_semaphore)
// against the column's receiver count before calling send(), whose own wait then returns at once.
//
// Then per pass j, once compute packed its rt x ct bf16 tiles into stage slot j:
//   * final pass (this chip's own block, every chip's partial already summed in DEST): write the tiles to the
//     output, rows row0.., columns col0.. of this chip's block;
//   * any other pass: tell the port of the pass's direction (and this grid row's link) that slot j is ready, by
//     writing j + 1 into this core's word of the port's mailbox. The port reads the slot over the NoC and sends it
//     to the next chip. A stage slot is never reused within a call, so popping it here does not race the port.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
// Stage zones are permanent; the host compiles them in (MRS_STAGE_ZONES) only for a per-stage breakdown run
// (TT_MRS_STAGE_ZONES=1): the whole-op perf protocol traces 600 programs per profiler read, which leaves ~2 zones per
// RISC per program in the device profiler's DRAM buffer.
#ifndef MaybeDeviceZoneScope
#ifdef MRS_STAGE_ZONES
#include <api/debug/kernel_profiler.hpp>
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#else
#define MaybeDeviceZoneScope(name)
#endif
#endif

using namespace dataflow_kernel_lib;

void kernel_main() {
    constexpr uint32_t cb_stage = get_compile_time_arg_val(0);
    constexpr uint32_t slot_tiles = get_compile_time_arg_val(1);
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(2);
    constexpr uint32_t cb_a_strip = get_compile_time_arg_val(3);
    constexpr uint32_t m_max = get_compile_time_arg_val(4);    // rows per core (A window row stride)
    constexpr uint32_t kb = get_compile_time_arg_val(5);       // K tiles per window
    constexpr uint32_t nkb = get_compile_time_arg_val(6);      // K-windows
    constexpr uint32_t a_tile_bytes = get_compile_time_arg_val(7);
    constexpr uint32_t A_LOOKAHEAD = get_compile_time_arg_val(8);  // rounds between an A read's issue and its send
    constexpr auto out_args = TensorAccessorArgs<9>();
    constexpr auto a_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    constexpr auto mc_a = McastArgs<get_named_compile_time_arg_val("a_ct_offset"), get_named_compile_time_arg_val("a_rt_offset")>();
    constexpr uint32_t a_window_tiles = m_max * kb;
    constexpr uint32_t a_window_bytes = a_window_tiles * a_tile_bytes;
#ifdef W_FEED_SENDER
    constexpr uint32_t wo = a_args.next_compile_time_args_offset();
    constexpr uint32_t cb_w_window = get_compile_time_arg_val(wo);
    constexpr uint32_t n_max = get_compile_time_arg_val(wo + 1);
    constexpr uint32_t w_depth = get_compile_time_arg_val(wo + 2);
    constexpr uint32_t w_tile_bytes = get_compile_time_arg_val(wo + 3);
    constexpr uint32_t w_landed_sem = get_compile_time_arg_val(wo + 4);
    constexpr uint32_t w_sent_sem = get_compile_time_arg_val(wo + 5);
    constexpr uint32_t w_acks = get_compile_time_arg_val(wo + 6);  // receivers of the column (their ready acks)
    constexpr uint32_t w_ready_sem = detail::positional_mcast_semaphore<get_named_compile_time_arg_val("w_ct_offset"),
                                                                        mcast_wire::CONSUMER_READY>();
    constexpr uint32_t w_window_bytes = kb * n_max * w_tile_bytes;
    constexpr auto mc_w = McastArgs<get_named_compile_time_arg_val("w_ct_offset"), get_named_compile_time_arg_val("w_rt_offset")>();
#endif

    uint32_t arg = 0;
    const uint32_t out_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t out_nt = get_arg_val<uint32_t>(arg++);   // output width in tiles (N / G)
    const uint32_t row0 = get_arg_val<uint32_t>(arg++);
    const uint32_t rt = get_arg_val<uint32_t>(arg++);
    const uint32_t mailbox_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t mailbox_word = get_arg_val<uint32_t>(arg++);  // this core's word in its ports' mailboxes
    const uint32_t port_e_x = get_arg_val<uint32_t>(arg++);
    const uint32_t port_e_y = get_arg_val<uint32_t>(arg++);
    const uint32_t port_w_x = get_arg_val<uint32_t>(arg++);
    const uint32_t port_w_y = get_arg_val<uint32_t>(arg++);
    const uint32_t n_passes = get_arg_val<uint32_t>(arg++);
    const uint32_t a_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t Kt = get_arg_val<uint32_t>(arg++);
    const uint32_t a_off = get_arg_val<uint32_t>(arg++);  // this grid row's A sender stagger (round offset)
    [[maybe_unused]] const uint32_t n_fused = get_arg_val<uint32_t>(arg++);  // leading passes fused (windows on "w0")
    const uint32_t pass_args = arg;  // per pass: ct | final << 8 | dir << 9 | col0 << 16

    Noc noc;
#ifdef W_FEED_SENDER
    auto w_pipe = mc_w.sender(noc);
    const uint32_t w_base = get_write_ptr(cb_w_window);
    volatile tt_l1_ptr uint32_t* const w_landed =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(w_landed_sem));
    volatile tt_l1_ptr uint32_t* const w_sent = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(w_sent_sem));
    volatile tt_l1_ptr uint32_t* const w_ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(w_ready_sem));
    const uint32_t total_windows = n_passes * nkb;
    // next W window to multicast (pass 0's / the fused group's windows go out on the reader's channel "w0")
    uint32_t wi = (n_fused > 1 ? n_fused : 1) * nkb;
    // Multicast W window wi if the reader has landed it and the column is ready for it; else return at once.
    auto w_try_send = [&]() -> bool {
        if (wi >= total_windows) {
            return false;
        }
        invalidate_l1_cache();
        if (*w_landed <= wi || *w_ready < w_acks) {
            return false;
        }
        const uint32_t ct = get_arg_val<uint32_t>(pass_args + wi / nkb) & 0xFF;
        const uint32_t l1 = w_base + (wi % w_depth) * w_window_bytes;
        w_pipe.send(l1, l1, kb * ct * w_tile_bytes);  // guarded: returns once the payload left the slot
        noc_semaphore_set(w_sent, ++wi);
        return true;
    };
#endif

    // ---- pass 0's A load: the row all-gather ----
    {
        MaybeDeviceZoneScope("wr_a_load");
        const auto a_acc = TensorAccessor(a_args, a_addr, a_tile_bytes);
        auto a_sender = mc_a.sender(noc);
        auto a_receiver = mc_a.receiver(noc);
        constexpr uint32_t A_TRID0 = 1;
        constexpr uint32_t A_TRIDS = NOC_MAX_TRANSACTION_ID + 1 - A_TRID0;
        constexpr uint32_t a_span = mc_a.num_senders;  // Gc: the rotating senders of a row
        auto a_owns = [&](uint32_t w) { return mc_a.should_send(w + a_off); };
        auto a_trid = [&](uint32_t w) { return A_TRID0 + (w / a_span) % A_TRIDS; };
        const uint32_t a_base = get_write_ptr(cb_a_strip);
        auto a_slot = [&](uint32_t w) { return a_base + w * a_window_bytes; };
        // DRAM reads of window w (if this core sends it): A tile (m, k) -> slot (m * kb + kk), tagged with w's id.
        auto issue_a = [&](uint32_t w) {
            if (w < nkb && a_owns(w)) {
                set_read_trid(noc, a_trid(w));
                uint32_t dst = a_slot(w);
                for (uint32_t m = 0; m < rt; ++m) {
                    const uint32_t page = (row0 + m) * Kt + w * kb;
                    for (uint32_t kk = 0; kk < kb; ++kk) {
                        noc_async_read(a_acc.get_noc_addr(page + kk), dst + kk * a_tile_bytes, a_tile_bytes);
                    }
                    dst += kb * a_tile_bytes;
                }
            }
        };
        // The resident A strip is free at kernel start: claim all of it, then read the windows due first.
        cb_reserve_back(cb_a_strip, nkb * a_window_tiles);
        for (uint32_t w = 0; w < A_LOOKAHEAD && w < nkb; ++w) {
            issue_a(w);
        }
        for (uint32_t b = 0; b < nkb; ++b) {
            if constexpr (A_LOOKAHEAD < nkb) {
                issue_a(b + A_LOOKAHEAD);  // the window due A_LOOKAHEAD rounds from now, if this core sends it
            }
            if (a_owns(b)) {
                {
                    MaybeDeviceZoneScope("wr_a_read_wait");
                    async_read_barrier_with_trid(noc, a_trid(b));  // this core's window b has landed
                }
                MaybeDeviceZoneScope("wr_a_send");
                a_sender.send(a_slot(b), a_slot(b), rt * kb * a_tile_bytes);
            } else {
                MaybeDeviceZoneScope("wr_a_recv");
                a_receiver.receive(b + a_off);
            }
            cb_push_back(cb_a_strip, a_window_tiles);
        }
        set_read_trid(noc, 0);  // the read command buffer's id outlives the kernel: leave it at the default
    }

    const auto out = TensorAccessor(out_args, out_addr, tile_bytes);
    const uint64_t mbox_e = get_noc_addr(port_e_x, port_e_y, mailbox_addr + 4 * mailbox_word);
    const uint64_t mbox_w = get_noc_addr(port_w_x, port_w_y, mailbox_addr + 4 * mailbox_word);

    // Pass j's output (already packed into stage slot j): final pass -> DRAM, else -> its port's mailbox.
    auto write_pass = [&](uint32_t j) {
        const uint32_t word = get_arg_val<uint32_t>(pass_args + j);
        const uint32_t ct = word & 0xFF;
        const bool final_pass = (word >> 8) & 1;
        const bool west = (word >> 9) & 1;
        const uint32_t col0 = word >> 16;
        if (final_pass) {
            MaybeDeviceZoneScope("wr_output");
            uint32_t src = get_read_ptr(cb_stage);
            for (uint32_t m = 0; m < rt; ++m) {
                const uint32_t page = (row0 + m) * out_nt + col0;
                for (uint32_t n = 0; n < ct; ++n) {
                    noc_async_write(src, out.get_noc_addr(page + n), tile_bytes);
                    src += tile_bytes;
                }
            }
            noc_async_writes_flushed();
        } else {
            noc_inline_dw_write(west ? mbox_w : mbox_e, j + 1);
        }
        cb_pop_front(cb_stage, slot_tiles);
    };

#ifdef W_FEED_SENDER
    {
        MaybeDeviceZoneScope("wr_w_feed");
        uint32_t j = 0;
        while (wi < total_windows || j < n_passes) {
            if (j < n_passes && cb_pages_available_at_front(cb_stage, slot_tiles)) {
                write_pass(j++);  // a pass output due at its port goes first
                continue;
            }
            w_try_send();
        }
    }
#else
    for (uint32_t j = 0; j < n_passes; ++j) {
        {
            MaybeDeviceZoneScope("wr_stage_wait");
            cb_wait_front(cb_stage, slot_tiles);
        }
        write_pass(j);
    }
#endif
    noc_async_write_barrier();
}
