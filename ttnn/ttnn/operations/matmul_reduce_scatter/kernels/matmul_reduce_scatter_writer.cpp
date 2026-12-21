// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul-core writer + A feed (BRISC, NoC1).
//
// A feed (Perf 1, perf_experiments/a_feed_other_risc: on this RISC, not the W reader's, so the A windows and the W
// rounds progress concurrently; the W reader on NCRISC/NoC0 used to run both in one serial loop):
//   A ("a_mc", kernel_lib multicast channel on NoC1): one group per grid row; the row's LAST core (east end: a NoC1
//   multicast travels west) reads this core-row's A tiles (h rows x kb K-tiles per K-window) from DRAM and multicasts
//   them across the row, every step (the host passes the first A tile row of the step's owner block). cb_act holds
//   a_steps steps of windows (the compute keeps a step's rows for all its chunks); window g sits in slot g mod a_depth.
//   The sender reads window g+1 from DRAM while it multicasts window g (never across a pause of the feed).
//   Pacing: step 0's window g only after W's K-window g-1 has landed in cb_weight (C = 1: cb_weight fills in K order;
//   C > 1 fills it chunk by chunk, so there the step-0 windows go first), the later steps' windows only after the
//   core's whole W slice has landed: A's DRAM reads stay out of the burst of the first W rounds. The waits on cb_weight
//   only observe (compute pops cb_weight once, at the very end of the call; if that changes, these waits must too).
//   Then after the last chunk of step t the windows of step t + a_steps (step t's slot is free once compute packed t).
//   Measured on the 1x4 Galaxy ring (fastest chip): 115.3 -> 105.8 (unpaced) -> 102.0 us (paced), W feed unchanged.
//
// Handoff priority (Perf 2, perf_experiments/writer_priority): a finished chunk is handed to the port (or stored) as
// soon as compute has packed it, even while this RISC is in the middle of the A feed. Without it, step 0's handoff
// waited behind step 1's four A windows, which every core of the grid row must join (a multicast window starts when
// the row's slowest core is ready): cores waited up to ~8 us after their compute ended. Before each A window, and
// inside every A handshake wait, the writer checks cb_out (non-blocking) and, when its port slot is free, hands the
// chunk off. The handshake waits are split (helper bypass below) so that a core's handoff never delays the row's
// multicast. The arrival pushes moved to the reader (idle after its W feed). Measured on the 1x4 Galaxy ring:
// step-0 handoff starts 1.1 us after the core's compute ends on every core (was up to 8-15 us), slowest chip
// 106.8 -> 104.8 us, fastest flat (92.9: the fastest chip is at its step-0 end + 3 compute steps).
//
// HELPER BYPASS (kernel_lib mcast, ttnn/cpp/ttnn/kernel_lib/mcast/kernel/pipes/mcast_pipe.inl): ReceiverPipe::receive()
// acks the sender and then waits for the data in one call, and SenderPipe::send() waits for every ack and then
// multicasts in one call; neither lets the caller do other work while it waits. This kernel replicates their
// fixed-sender Flag handshake (receive(): consumer-ready up on the sender, wait data-ready >= VALID, set INVALID;
// send(): wait for the acks, which send() then re-checks and clears itself) with the waits split so the handoff runs
// inside them. A static_assert pins the channel kind (fixed sender, handshake, Flag signal). What the helper lacks: a
// split receive (ack now, wait later / try_receive) and a non-blocking "all acked?" query on the sender pipe.
//
// Per entry e = t * C + c (step t, chunk c), the finished chunk (h x wc bf16 tiles) from compute:
//   t < G-1: hand it to this core's port: wait until staging slot c is free (FREE >= e + 1: the port frees all C
//           slots at its start, then one per entry it has sent), write the chunk into the slot (port core L1),
//           barrier, then my mailbox word on the port ++ (the port sends my chunk as soon as it sees it).
//   t = G-1: the chip's own block: write the tiles to the output pages.
// (The landed upstream partial of entry e >= C is pushed to compute by the reader.)

#include <cstdint>
#include <optional>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/kernels/zones.hpp"

using namespace dataflow_kernel_lib;

void kernel_main() {
    constexpr uint32_t cb_arrival = get_compile_time_arg_val(0);
    constexpr uint32_t cb_out = get_compile_time_arg_val(1);
    constexpr uint32_t cb_staging = get_compile_time_arg_val(2);
    constexpr uint32_t chunk_slot = get_compile_time_arg_val(3);  // tiles per chunk slot
    constexpr uint32_t num_steps = get_compile_time_arg_val(4);   // G
    constexpr uint32_t tile_bytes = get_compile_time_arg_val(5);
    constexpr uint32_t out_row_tiles = get_compile_time_arg_val(6);  // output width in tiles (page row stride)
    constexpr uint32_t cb_mailbox = get_compile_time_arg_val(7);  // port cores: one word per matmul core
    constexpr uint32_t free_sem_id = get_compile_time_arg_val(8);
    constexpr uint32_t C = get_compile_time_arg_val(9);  // chunks per core per step
    constexpr uint32_t mailbox_stride = get_compile_time_arg_val(10);
    // A feed
    constexpr uint32_t cb_act = get_compile_time_arg_val(11);
    constexpr uint32_t kb = get_compile_time_arg_val(12);   // K tiles per window
    constexpr uint32_t nkb = get_compile_time_arg_val(13);  // windows over K
    constexpr uint32_t Kt = get_compile_time_arg_val(14);   // A row width in tiles
    constexpr uint32_t a_tile_bytes = get_compile_time_arg_val(15);
    constexpr uint32_t a_steps = get_compile_time_arg_val(16);  // steps of A rows cb_act holds
    constexpr uint32_t cb_weight = get_compile_time_arg_val(17);
    constexpr uint32_t a_acks = get_compile_time_arg_val(18);  // receivers of an A multicast (grid row - 1)
    constexpr auto out_args = TensorAccessorArgs<19>();
    constexpr auto a_args = TensorAccessorArgs<out_args.next_compile_time_args_offset()>();
    // Step-0 fill (compute kernel head), G = 4: the forward half's step-2 owner block is the backward half's step-0
    // block and vice versa. Each row's A sender, after multicasting its step-0 window g, copies it into the OTHER half's
    // sender of the same grid row (unicast into that core's step-2 slot of cb_act, A_STEPS = 3; write barrier; SEM_X
    // += 1 there). That sender multicasts it along its own row as one more window of its A channel (X_g, right after its
    // own step-0 window g). The receivers announce X_g to compute (cb_fill_tok: step 0 fills step 2's first p columns
    // with it) and push the step-2 windows to cb_act after step 1's; nobody reads step 2's A rows from DRAM.
    // Measured slower (perf_experiments/step0_fill): a direct cross-half NoC1 multicast into the other row (~26 us:
    // the two halves' multicasts crossing each other's rows stalled the own-row A multicasts); X_g after window g + 1
    // with a fill lag of 2 rounds (+0.9 us: the fill waited for X windows); reading step 1's rows from DRAM during
    // step 0 to fill step 1 instead (flat: the W feed is DRAM-bound).
    constexpr uint32_t fo = a_args.next_compile_time_args_offset();
    constexpr bool xfill = get_compile_time_arg_val(fo + 0) != 0;
    constexpr uint32_t x_tokens = get_compile_time_arg_val(fo + 1);  // X windows announced to compute (fill rounds)
    constexpr uint32_t sem_x_id = get_compile_time_arg_val(fo + 2);
    constexpr uint32_t cb_fill_tok = get_compile_time_arg_val(fo + 3);
    constexpr auto a_mc = McastArgs<
        get_named_compile_time_arg_val("a_mc_ct_offset"),
        get_named_compile_time_arg_val("a_mc_rt_offset")>();
    constexpr uint32_t slot_bytes = chunk_slot * tile_bytes;
    constexpr uint32_t num_entries = num_steps * C;
    constexpr uint32_t relay_entries = (num_steps - 1) * C;
    constexpr uint32_t a_depth = a_steps * nkb;  // windows cb_act holds

    size_t a = 0;
    const uint32_t out_addr = get_arg_val<uint32_t>(a++);
    const uint32_t h = get_arg_val<uint32_t>(a++);     // rows of tiles in my block
    const uint32_t w = get_arg_val<uint32_t>(a++);     // columns of tiles in my block
    const uint32_t row0 = get_arg_val<uint32_t>(a++);  // my first tile row inside a block (= output tile row)
    const uint32_t col0 = get_arg_val<uint32_t>(a++);  // my first N tile column (my columns are col0 .. col0 + w)
    const uint32_t port_x = get_arg_val<uint32_t>(a++);
    const uint32_t port_y = get_arg_val<uint32_t>(a++);
    const uint32_t port_slot = get_arg_val<uint32_t>(a++);  // my staging slots on the port: port_slot * C + c
    a++;  // arrival_addr: the reader pushes the arrivals
    const uint32_t a_addr = get_arg_val<uint32_t>(a++);
    const uint32_t rows_idx = a;  // num_steps words: first A tile row of my rows at step t
    const uint32_t x_idx = rows_idx + num_steps;  // fill: the other half's A sender (x, y)

    const auto out = TensorAccessor(out_args, out_addr, tile_bytes);
    const auto a_acc = TensorAccessor(a_args, a_addr, a_tile_bytes);
    Noc noc;

    // ---- finished chunks: hand off (relay) or store (own block), in entry order ----
    const uint32_t staging_base = get_write_ptr(cb_staging) + port_slot * C * slot_bytes;
    const uint64_t mailbox_noc = get_noc_addr(port_x, port_y, get_write_ptr(cb_mailbox) + port_slot * mailbox_stride);
    volatile tt_l1_ptr uint32_t* freed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(free_sem_id));
    auto chunk_cols = [&](uint32_t c) { return w / C + (c < w % C ? 1 : 0); };
    auto chunk_col0 = [&](uint32_t c) { return c * (w / C) + (c < w % C ? c : w % C); };
    uint32_t out_next = 0;  // next entry to hand off or store
    auto do_out = [&]() {   // cb_out holds entry out_next; a relay entry's staging slot is free
        const uint32_t e = out_next;
        const uint32_t c = e % C;
        const uint32_t src = get_read_ptr(cb_out);
        const uint32_t wc = chunk_cols(c);
        if (e < relay_entries) {
            MaybeDeviceZoneScope("WR_HANDOFF");
            if constexpr (!kAblateHandoff) {
                noc_async_write(src, get_noc_addr(port_x, port_y, staging_base + c * slot_bytes), h * wc * tile_bytes);
            }
            noc_async_write_barrier();
            noc_semaphore_inc(mailbox_noc, 1);
        } else {
            MaybeDeviceZoneScope("WR_STORE");
            const uint32_t first_col = col0 + chunk_col0(c);
            for (uint32_t r = 0; r < h; ++r) {
                for (uint32_t j = 0; j < wc; ++j) {
                    if constexpr (!kAblateStore) {
                        noc_async_write_page((row0 + r) * out_row_tiles + first_col + j, out, src + (r * wc + j) * tile_bytes);
                    }
                }
            }
            noc_async_write_barrier();
        }
        cb_pop_front(cb_out, chunk_slot);
        ++out_next;
    };
    // fill (sender): the other half's step-0 windows copied into my step-2 slot (SEM_X = count)
    volatile tt_l1_ptr uint32_t* x_sem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_x_id));
    auto try_out = [&]() {  // non-blocking: hand off / store the next chunk if compute has packed it and its slot is free
        if (out_next < num_entries && cb_pages_available_at_front(cb_out, chunk_slot)) {
            if (out_next < relay_entries) {
                invalidate_l1_cache();
                if (*freed < out_next + 1) {
                    return;
                }
            }
            do_out();
        }
    };

    // ---- A: every step, the step's owner rows, window by window ----
    const uint32_t a_window = h * kb;
    const uint32_t window_bytes = a_window * a_tile_bytes;
    constexpr uint32_t total = num_steps * nkb;
    const bool a_sender = a_mc.can_send();
    auto a_send = a_mc.optional_sender(noc);
    // Split handshake of the A channel (helper bypass, see the head comment): the channel's own semaphores.
    static_assert(decltype(a_mc)::pre_handshake && decltype(a_mc)::signal == DataReadySignal::Flag &&
                      !decltype(a_mc)::rotating,
                  "the split A handshake replicates the fixed-sender Flag channel with a handshake only");
    constexpr uint32_t a_ct_base = get_named_compile_time_arg_val("a_mc_ct_offset");
    using ADataReady = dataflow_kernel_lib::detail::McastSemaphoreToken<dataflow_kernel_lib::McastSemaphoreBinding{
        dataflow_kernel_lib::detail::positional_mcast_semaphore<a_ct_base, mcast_wire::DATA_READY>()}>;
    using AConsumerReady = dataflow_kernel_lib::detail::McastSemaphoreToken<dataflow_kernel_lib::McastSemaphoreBinding{
        dataflow_kernel_lib::detail::positional_mcast_semaphore<a_ct_base, mcast_wire::CONSUMER_READY>()}>;
    auto a_data_ready = dataflow_kernel_lib::detail::make_mcast_semaphore<ADataReady{}>();
    auto a_consumer_ready = dataflow_kernel_lib::detail::make_mcast_semaphore<AConsumerReady{}>();
    const uint32_t a_sx = a_sender ? 0u : a_mc.sender_x();
    const uint32_t a_sy = a_sender ? 0u : a_mc.sender_y();
    cb_reserve_back(cb_act, a_window);
    const uint32_t a_base = get_write_ptr(cb_act);  // slot 0: nothing pushed yet
    auto read_window = [&](uint32_t g) {
        const uint32_t a_row = get_arg_val<uint32_t>(rows_idx + g / nkb);
        uint32_t l1 = a_base + (g % a_depth) * window_bytes;
        for (uint32_t r = 0; r < h; ++r) {
            const uint32_t page = (a_row + r) * Kt + (g % nkb) * kb;
            for (uint32_t k = 0; k < kb; ++k) {
                if constexpr (!kAblateADram) {
                    noc_async_read_page(page + k, a_acc, l1);
                }
                l1 += a_tile_bytes;
            }
        }
    };
    uint32_t a_next = 0;  // next window to feed
    uint32_t a_read = 0;  // windows whose DRAM reads were issued (sender)
    auto feed_a_until = [&](uint32_t end) {
        for (; a_next < end; ++a_next) {
            const uint32_t g = a_next;
            try_out();
            MaybeDeviceZoneScope("RD_A_WINDOW");
            if (a_sender) {
                if (a_read == g) {
                    cb_reserve_back(cb_act, a_window);
                    read_window(g);
                    ++a_read;
                }
                noc_async_read_barrier();  // window g has landed
                if (g + 1 < end) {
                    // Read window g + 1 before multicasting g (its slot is free too). On this RISC (NoC1 reads,
                    // NoC1 multicast) this order measured 1.7 us faster than issuing it after the send.
                    cb_reserve_back(cb_act, 2 * a_window);
                    read_window(g + 1);
                    ++a_read;
                }
                const uint32_t cur = a_base + (g % a_depth) * window_bytes;
                // Hand off while the receivers ack. Bounded: send() still waits for the helper's own ack count.
                for (uint32_t spin = 0; a_consumer_ready.value() < a_acks && spin < (1u << 16); ++spin) {
                    try_out();
                }
                a_send->send(cur, cur, kAblateMcast ? 64u : window_bytes);
            } else {
                cb_reserve_back(cb_act, a_window);
                a_consumer_ready.up(noc, a_sx, a_sy, 1);  // ack: my slot is free
                while (a_data_ready.value() < VALID) {    // hand off while the window lands
                    try_out();
                }
                a_data_ready.set(INVALID);
            }
            cb_push_back(cb_act, a_window);
        }
    };
    constexpr uint32_t first_windows = a_depth < total ? a_depth : total;
    if constexpr (xfill) {
        // Own-row A channel sequence (every core of the row, the same): s0w0, X0 | W K-window 0 landed: s0w1, X1 | ...
        // | whole W slice: step 1's windows. Step-0 windows: DRAM -> my row, then a copy into the other half's sender.
        // X windows: (sender) wait until the other half's copy landed, then multicast it. No cycle: my copy g is sent
        // before I wait for the other half's copy g, and the other half's window g needs only its row's acks.
        const uint32_t ohx = get_arg_val<uint32_t>(x_idx), ohy = get_arg_val<uint32_t>(x_idx + 1);  // other sender
        auto feed_x = [&](uint32_t g) {  // the other half's step-0 window g, into my row's step-2 slot
            const uint32_t id = 2 * nkb + g;
            try_out();
            MaybeDeviceZoneScope("RD_A_XWINDOW");
            const uint32_t cur = a_base + (id % a_depth) * window_bytes;
            if (a_sender) {
                for (;;) {
                    invalidate_l1_cache();
                    if (*x_sem >= g + 1) {
                        break;
                    }
                    try_out();
                }
                for (uint32_t spin = 0; a_consumer_ready.value() < a_acks && spin < (1u << 16); ++spin) {
                    try_out();
                }
                a_send->send(cur, cur, kAblateMcast ? 64u : window_bytes);
            } else {
                a_consumer_ready.up(noc, a_sx, a_sy, 1);  // my step-2 slot is free all through steps 0 and 1
                while (a_data_ready.value() < VALID) {
                    try_out();
                }
                a_data_ready.set(INVALID);
            }
            if (g < x_tokens) {
                cb_reserve_back(cb_fill_tok, 1);
                cb_push_back(cb_fill_tok, 1);
            }
        };
        auto copy_out = [&](uint32_t g) {  // sender: my step-0 window g -> the other half's sender, step-2 slot
            const uint32_t src = a_base + (g % a_depth) * window_bytes;
            const uint32_t dst = a_base + ((2 * nkb + g) % a_depth) * window_bytes;
            noc_async_write(src, get_noc_addr(ohx, ohy, dst), kAblateMcast ? 64u : window_bytes);
            noc_async_write_barrier();
            noc_semaphore_inc(get_noc_addr(ohx, ohy, get_semaphore(sem_x_id)), 1);
        };
        for (uint32_t g = 0; g < nkb; ++g) {
            if (g > 0) {
                cb_wait_front(cb_weight, g * kb * w);  // W K-window g-1 has landed (observer only)
            }
            feed_a_until(g + 1);
            if (a_sender) {
                copy_out(g);
            }
            feed_x(g);
        }
        cb_wait_front(cb_weight, Kt * w);  // the whole W slice landed (observer only)
        feed_a_until(2 * nkb);             // step 1 from DRAM
        cb_push_back(cb_act, nkb * a_window);  // step 2's windows (in their slots already), after step 1's
        a_next = a_read = 3 * nkb;
    } else if constexpr (C == 1) {
        for (uint32_t g = 0; g < nkb; ++g) {
            if (g > 0) {
                cb_wait_front(cb_weight, g * kb * w);  // W K-window g-1 has landed (observer only)
            }
            feed_a_until(g + 1);
        }
    } else {
        feed_a_until(nkb);
    }
    if constexpr (!xfill) {
        cb_wait_front(cb_weight, Kt * w);  // the whole W slice landed (observer only)
        feed_a_until(first_windows);
    }

    for (uint32_t e = 0; e < num_entries; ++e) {
        const uint32_t c = e % C;
        if (out_next == e) {  // not handed off during the A feed already
            {
                MaybeDeviceZoneScope("WR_WAIT_OUT");
                cb_wait_front(cb_out, chunk_slot);
            }
            if (e < relay_entries) {
                MaybeDeviceZoneScope("WR_WAIT_FREE");
                noc_semaphore_wait_min(freed, e + 1);
            }
            do_out();
        }
        if (c == C - 1) {
            // step t's A slot is free once compute has packed step t: feed step t + a_steps
            const uint32_t t = e / C;
            const uint32_t end = (t + 1 + a_steps) * nkb;
            feed_a_until(end < total ? end : total);
        }
    }
    if constexpr (xfill) {
        noc_async_atomic_barrier();
        *x_sem = 0;  // re-arm: the next call starts only after every core finished this one
    }
    noc_async_atomic_barrier();
    noc_async_read_barrier();
}
