// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — reader (NCRISC, NoC0) of a matmul core (r, g) of the Gc x R matmul region.
//
// Feeds the compute kernel, window by window, in the core's pass order (A is loaded by the writer, on BRISC / NoC1):
//   * W (every pass): the unit's K-window (kb x ct bf8b tiles) into cb_w_window, multicast down each grid column by
//     grid row 0 (W_FEED_SENDER); the other rows only receive. Grid row 0 reads every window from DRAM here (NoC0).
//     Pass 0 (windows < nkb): this reader also multicasts the window (column channel "w0", NoC0), issuing the next
//     window's reads before it sends this one, because the writers (BRISC, NoC1) are busy with the A all-gather and
//     a NoC1 column multicast beside it stalled the gather (perf_experiments/w_feed_split: pass 0 113 us vs 52).
//     Later passes: the feed is split over the two RISCs. This reader waits the window's reads, pushes it to its own
//     compute and publishes it to the core's writer (local semaphore w_landed = i + 1), which multicasts it (column
//     channel "w", NoC1); the reads of window i + 1 go into the slot of window i + 1 - w_depth once compute popped
//     it and, if the writer sent it, its multicast left the slot (w_sent). With read issue, read responses and
//     multicast on one RISC and one NoC the steady feed ran at ~26 us per pass (math stubbed), co-limiting the
//     matmul pass; split, ~21 us.
//   Fused leading passes (perf_experiments/pass01_fusion): the column's first n_fused passes are computed together,
//     window by window, so their windows go unit-interleaved (pass 0 window 0, pass 1 window 0, pass 0 window 1, ..)
//     and all of them on pass 0's channel "w0" (n_w0 = n_fused * nkb windows).
//   * Landed partials (relay / final passes): after handing over the pass's last window, waits until the pass's
//     partial has landed (its direction's arrival counter, one ordered sender per counter) and hands its landing slot
//     to compute, which adds it to DEST after the windows (the arrival has a whole pass of slack).
//   * The seed's identity tile (cb_ident), built once at kernel start.

#include <cstdint>
#include <type_traits>

#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/l1_helpers.hpp"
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
    constexpr uint32_t cb_w_window = get_compile_time_arg_val(0);
    constexpr uint32_t cb_landing = get_compile_time_arg_val(1);
    constexpr uint32_t m_max = get_compile_time_arg_val(2);
    constexpr uint32_t kb = get_compile_time_arg_val(3);
    constexpr uint32_t nkb = get_compile_time_arg_val(4);
    constexpr uint32_t n_max = get_compile_time_arg_val(5);
    constexpr uint32_t w_depth = get_compile_time_arg_val(6);
    constexpr uint32_t w_tile_bytes = get_compile_time_arg_val(7);
    constexpr uint32_t land_tile_bytes = get_compile_time_arg_val(8);
    [[maybe_unused]] constexpr uint32_t w_landed_sem = get_compile_time_arg_val(9);  // grid row 0: reader -> writer
    [[maybe_unused]] constexpr uint32_t w_sent_sem = get_compile_time_arg_val(10);   // grid row 0: writer -> reader
    constexpr auto w_args = TensorAccessorArgs<11>();
    constexpr uint32_t cb_ident = get_compile_time_arg_val(w_args.next_compile_time_args_offset());  // the seed's identity tile
    constexpr auto mc_w0 = McastArgs<get_named_compile_time_arg_val("w0_ct_offset"), get_named_compile_time_arg_val("w0_rt_offset")>();
#ifndef W_FEED_SENDER
    constexpr auto mc_w = McastArgs<get_named_compile_time_arg_val("w_ct_offset"), get_named_compile_time_arg_val("w_rt_offset")>();
#endif

    constexpr uint32_t slot_tiles = m_max * n_max;
    constexpr uint32_t w_window_tiles = kb * n_max;
    constexpr uint32_t w_window_bytes = w_window_tiles * w_tile_bytes;
    (void)land_tile_bytes;

    uint32_t arg = 0;
    const uint32_t w_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t Nt = get_arg_val<uint32_t>(arg++);      // W width in tiles (full partial product)
    const uint32_t arr_e_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t arr_w_addr = get_arg_val<uint32_t>(arg++);
    const uint32_t n_arr_e = get_arg_val<uint32_t>(arg++);
    const uint32_t n_arr_w = get_arg_val<uint32_t>(arg++);
    const uint32_t n_passes = get_arg_val<uint32_t>(arg++);
    const uint32_t n_fused = get_arg_val<uint32_t>(arg++);  // leading passes fused (their windows interleave)
    const uint32_t n_seeded = get_arg_val<uint32_t>(arg++);  // passes with a landed partial (0: no identity tile)
    // per pass: W column start; ct | has_arrival << 8 | dir << 9 | threshold << 16
    const uint32_t pass_args = arg;

    Noc noc;
#ifdef W_FEED_SENDER
    auto w0_pipe = mc_w0.sender(noc);
    const auto w_acc = TensorAccessor(w_args, w_addr, w_tile_bytes);
    volatile tt_l1_ptr uint32_t* const w_landed =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(w_landed_sem));
    volatile tt_l1_ptr uint32_t* const w_sent = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(w_sent_sem));
#else
    auto w0_pipe = mc_w0.receiver(noc);
    auto w_pipe = mc_w.receiver(noc);
#endif

    // Every push is one whole window and each CB holds whole windows, so window i sits in slot i mod depth.
    const uint32_t w_base = get_write_ptr(cb_w_window);
    auto w_slot = [&](uint32_t i) { return w_base + (i % w_depth) * w_window_bytes; };
    auto pass_ct = [&](uint32_t j) { return get_arg_val<uint32_t>(pass_args + 2 * j + 1) & 0xFF; };
    const uint32_t n_w0 = (n_fused > 1 ? n_fused : 1) * nkb;  // windows on channel w0 (pass 0 or the fused group)
    // Window i -> (pass, K-window): unit-interleaved inside the fused group, pass-major after it.
    auto win_pass = [&](uint32_t i) { return (n_fused > 1 && i < n_w0) ? i % n_fused : i / nkb; };
    auto win_k = [&](uint32_t i) { return (n_fused > 1 && i < n_w0) ? i / n_fused : i % nkb; };

#ifdef W_FEED_SENDER
    // DRAM reads of one window: W tile (k, n) -> slot (kk * ct + n).
    auto read_w_window = [&](uint32_t i) {
        const uint32_t j = win_pass(i);
        const uint32_t b = win_k(i);
        const uint32_t n0 = get_arg_val<uint32_t>(pass_args + 2 * j);
        const uint32_t ct = pass_ct(j);
        uint32_t dst = w_slot(i);
        for (uint32_t kk = 0; kk < kb; ++kk) {
            const uint32_t page = (b * kb + kk) * Nt + n0;
            for (uint32_t n = 0; n < ct; ++n) {
                noc_async_read(w_acc.get_noc_addr(page + n), dst, w_tile_bytes);
                dst += w_tile_bytes;
            }
        }
    };

#endif

    if (n_seeded > 0) {
        // The seed's identity tile (bf16, 32 x 32 in four 16 x 16 faces): 1.0 on the diagonal (faces 0 and 3),
        // 0 elsewhere. Zeroed by the NoC (kernel_lib zero_tile) before any W read is issued: RISC stores of the whole
        // tile took ~5 us at kernel start and delayed the first W windows (+4 us on the whole op).
        CircularBuffer ident(cb_ident);
        ident.reserve_back(1);
        zero_tile(ident);
        volatile tt_l1_ptr uint16_t* half = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(ident.get_write_ptr());
        for (uint32_t r = 0; r < 16; ++r) {
            half[r * 17] = 0x3F80;        // face 0, (r, r)
            half[768 + r * 17] = 0x3F80;  // face 3, (r, r)
        }
        ident.push_back(1);
    }

    const uint32_t total_windows = n_passes * nkb;
#ifdef W_FEED_SENDER
    cb_reserve_back(cb_w_window, w_window_tiles);
    read_w_window(0);
#endif

    // A pass's landed partial: wait for its arrival counter, hand its landing slot to compute.
    auto pass_word = [&](uint32_t j) { return get_arg_val<uint32_t>(pass_args + 2 * j + 1); };
    auto arrival = [&](uint32_t word) {
        MaybeDeviceZoneScope("rd_arrival_wait");
        const uint32_t addr = ((word >> 9) & 1) ? arr_w_addr : arr_e_addr;
        cb_reserve_back(cb_landing, slot_tiles);
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr), word >> 16);
        cb_push_back(cb_landing, slot_tiles);
    };
    auto arrival_after = [&](uint32_t i) {  // window i was handed over: its pass's partial is due if it was the last
        if (win_k(i) + 1 == nkb) {
            const uint32_t word = pass_word(win_pass(i));
            if ((word >> 8) & 1) {
                arrival(word);
            }
        }
    };

    MaybeDeviceZoneScope("rd_feed");
    for (uint32_t i = 0; i < total_windows; ++i) {
        const uint32_t j = win_pass(i);
        if (i > 0) {
            arrival_after(i - 1);
        }
#ifdef W_FEED_SENDER
        noc_async_read_barrier();  // window i's DRAM reads (issued one window ago) have landed
        if (i < n_w0) {
            // Pass 0 (or the fused group): issue the next window's reads, multicast this one, then hand it to this
            // core's compute.
            if (i + 1 < total_windows) {
                cb_reserve_back(cb_w_window, 2 * w_window_tiles);
                read_w_window(i + 1);
            }
            w0_pipe.send(w_slot(i), w_slot(i), kb * pass_ct(j) * w_tile_bytes);
            cb_push_back(cb_w_window, w_window_tiles);
        } else {
            cb_push_back(cb_w_window, w_window_tiles);  // this core's compute may start on it
            noc_semaphore_set(w_landed, i + 1);         // ... and the writer multicasts it down the column
            if (i + 1 < total_windows) {
                cb_reserve_back(cb_w_window, w_window_tiles);  // compute popped window k = i + 1 - w_depth
                if (i + 1 >= n_w0 + w_depth) {
                    noc_semaphore_wait_min(w_sent, i + 2 - w_depth);  // ... and the writer's multicast of k left
                }
                read_w_window(i + 1);
            }
        }
#else
        cb_reserve_back(cb_w_window, w_window_tiles);
        if (i < n_w0) {
            w0_pipe.receive();
        } else {
            w_pipe.receive();
        }
        cb_push_back(cb_w_window, w_window_tiles);
#endif
    }

    if (total_windows > 0) {
        arrival_after(total_windows - 1);
    }

    // Re-arm the arrival counters: subtract what this call consumed (every expected arrival was waited for above).
    if (n_arr_e > 0) {
        noc_semaphore_inc(get_noc_addr(arr_e_addr), 0u - n_arr_e);
    }
    if (n_arr_w > 0) {
        noc_semaphore_inc(get_noc_addr(arr_w_addr), 0u - n_arr_w);
    }
    noc_async_atomic_barrier();
}
