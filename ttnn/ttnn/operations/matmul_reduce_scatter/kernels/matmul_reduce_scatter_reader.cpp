// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul-core reader (NCRISC, NoC0): the W multicast feed (eval/prompts/matmul.txt).
// The A feed runs concurrently on the writer RISC (kernels/matmul_reduce_scatter_writer.cpp, NoC1).
//
// W ("w_mc", kernel_lib multicast channel, McastArgs; host side ttnn.Mcast): one group per column of a ring half, one
// FIXED sender per group, its top core: it reads every round of the half-column's W slice from DRAM and multicasts it
// down the column. Step 0 only: cb_weight keeps the core's whole slice resident (scatter_dim -2: every row block needs
// all of it), chunk-major ([chunk][k][wc]), pushed round by round in K order, so the compute starts on the first
// K-window instead of waiting for all of W. Every core of a group pushes the same counts, so the CB write pointers (the
// landing addresses) agree.
//
// Why the top core (Perf 2, perf_experiments/w_feed_stream): a NoC0 multicast travels +y, so a sender inside its
// column rectangle reaches the rectangle's top row only by wrapping around the whole column ring; with rotating
// senders 4 of 5 rounds wrapped, and both halves' wrapped multicasts shared every NoC0 link of the column with the W
// DRAM read responses (the binding resource of the feed: the reads alone take as long as the whole feed). From the
// top core the multicast is 4 hops, and the two halves use disjoint links.
// No receiver handshake (McastConfig handshake=False, Counter signal): every round lands at its own place of the
// resident slice, reserved once and never reused within the call, and the dispatcher starts a call on a core only
// after every core finished the previous call; one sender sends the rounds in K order, so receive(r) (count >= r + 1)
// means rounds 0..r landed.
// Read issue: the sender keeps W_AHEAD rounds in flight, each tagged with its own read transaction id
// (kernel_lib set_read_trid / async_read_barrier_with_trid) so a send waits only for its own round; round r is issued
// when the feed reaches round r - W_LEAD.
// Measured on the 1x4 Galaxy ring (fastest / slowest chip, us; same session): rotating senders with the per-round
// handshake 92.9 / 107.4 -> 91.4 / 104.3 (lead 1, 2 rounds in flight). Measured slower: no handshake with rotating
// senders (Counter) 113.4 (wrapped multicasts stall 8-22 us), a split ack-before-issue receive 96.0, a Flag stream
// from the top core 94.5, cheaper page-read issue (bank-major 95.4, precomputed addresses 92.2): every change that
// makes the feed more aggressive loads NoC0 / DRAM unevenly and delays the slowest column, which gates its rows' A
// feed (the A receivers ack a window only after their own W window before it).

#include <cstdint>
#include <optional>
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/local_copy_helpers_dataflow.hpp"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/kernels/zones.hpp"

using namespace dataflow_kernel_lib;

void kernel_main() {
    constexpr uint32_t nkb = get_compile_time_arg_val(0);  // K-windows of the compute (the feed's zone groups)
    constexpr uint32_t Kt = get_compile_time_arg_val(1);
    constexpr uint32_t cb_weight = get_compile_time_arg_val(2);
    constexpr uint32_t w_rounds = get_compile_time_arg_val(3);     // W multicast rounds per chunk (divides Kt)
    constexpr uint32_t w_row_tiles = get_compile_time_arg_val(4);  // W width in tiles (page row stride)
    constexpr uint32_t w_tile_bytes = get_compile_time_arg_val(5);
    constexpr uint32_t C = get_compile_time_arg_val(6);       // chunks per core per step
    constexpr uint32_t w_lead = get_compile_time_arg_val(7);  // round r is read when the feed reaches round r - w_lead
    constexpr uint32_t w_ahead = get_compile_time_arg_val(8);  // own rounds in flight (read transaction ids 1..w_ahead)
    constexpr uint32_t cb_zero = get_compile_time_arg_val(9);  // the compute's zero tile (W's format)
    constexpr auto w_args = TensorAccessorArgs<10>();
    constexpr uint32_t ao = w_args.next_compile_time_args_offset();
    constexpr uint32_t cb_arrival = get_compile_time_arg_val(ao + 0);
    constexpr uint32_t chunk_slot = get_compile_time_arg_val(ao + 1);  // tiles per chunk slot
    constexpr uint32_t num_steps = get_compile_time_arg_val(ao + 2);   // G
    constexpr auto w_mc = McastArgs<
        get_named_compile_time_arg_val("w_mc_ct_offset"),
        get_named_compile_time_arg_val("w_mc_rt_offset")>();
    static_assert(w_ahead >= 1 && w_ahead <= 4, "W_AHEAD: 1..4 (read transaction ids 1..4)");

    size_t a = 0;
    const uint32_t w_addr = get_arg_val<uint32_t>(a++);
    const uint32_t w = get_arg_val<uint32_t>(a++);
    const uint32_t col0 = get_arg_val<uint32_t>(a++);  // my first N tile column (my columns are col0 .. col0 + w)
    const uint32_t arrival_addr = get_arg_val<uint32_t>(a++);  // ARRIVAL (global semaphore, same address everywhere)

    const auto w_acc = TensorAccessor(w_args, w_addr, w_tile_bytes);
    Noc noc;

    // ---- W (step 0): rounds over (chunk, K-rows), landing at their place in the chunk-major slice ----
    constexpr uint32_t k_rows = Kt / w_rounds;
    constexpr uint32_t total_rounds = C * w_rounds;
    auto chunk_cols = [&](uint32_t c) { return w / C + (c < w % C ? 1 : 0); };
    auto chunk_col0 = [&](uint32_t c) { return c * (w / C) + (c < w % C ? c : w % C); };
    cb_reserve_back(cb_weight, Kt * w);  // the whole resident slice; pushed round by round
    const uint32_t w_base = get_write_ptr(cb_weight);
    auto round_tiles = [&](uint32_t r) { return k_rows * chunk_cols(r / w_rounds); };
    auto round_addr = [&](uint32_t r) {
        const uint32_t c = r / w_rounds;
        return w_base + (Kt * chunk_col0(c) + (r % w_rounds) * k_rows * chunk_cols(c)) * w_tile_bytes;
    };
    auto read_round = [&](uint32_t r) {
        const uint32_t c = r / w_rounds;
        const uint32_t wc = chunk_cols(c), first_col = col0 + chunk_col0(c);
        uint32_t l1 = round_addr(r);
        for (uint32_t kk = 0; kk < k_rows; ++kk) {
            const uint32_t page = ((r % w_rounds) * k_rows + kk) * w_row_tiles + first_col;
            for (uint32_t j = 0; j < wc; ++j) {
                if constexpr (!kAblateWDram) {
                    noc_async_read_page(page + j, w_acc, l1);
                }
                l1 += w_tile_bytes;
            }
        }
    };
    if (w_mc.can_send()) {
        // The group's top core: every round is mine.
        auto w_send = w_mc.sender(noc);
        uint32_t issued = 0;  // rounds whose reads are in flight or done; round r carries id 1 + r % w_ahead
        // Issue while fewer than w_ahead rounds are in flight (retired = rounds already barriered) and the next round
        // is due (the feed is at round >= it - w_lead).
        auto top_up = [&](uint32_t at, uint32_t retired) {
            while (issued < total_rounds && issued < retired + w_ahead && issued <= at + w_lead) {
                MaybeDeviceZoneScope("RD_W_ISSUE");  // issuing the round's page reads (RISC-serial)
                set_read_trid(noc, 1 + issued % w_ahead);
                read_round(issued);
                ++issued;
            }
        };
        top_up(0, 0);
        uint32_t r = 0;
        for (uint32_t g = 0; g < nkb; ++g) {
            MaybeDeviceZoneScope("RD_W_ROUNDS");  // one zone per K-window's share of the rounds
            for (const uint32_t end = ((g + 1) * total_rounds) / nkb; r < end; ++r) {
                top_up(r, r);
                {
                    MaybeDeviceZoneScope("RD_W_BARRIER");  // round r has landed (DRAM latency left)
                    async_read_barrier_with_trid(noc, 1 + r % w_ahead);
                }
                {
                    MaybeDeviceZoneScope("RD_W_SEND");  // the multicast, then the count (data landed first)
                    w_send.send(round_addr(r), round_addr(r), kAblateMcast ? 64u : round_tiles(r) * w_tile_bytes);
                }
                top_up(r, r + 1);
                cb_push_back(cb_weight, round_tiles(r));
            }
        }
        set_read_trid(noc, 0);  // untagged reads for whatever runs next on this RISC
    } else {
        auto w_recv = w_mc.receiver(noc);
        uint32_t r = 0;
        for (uint32_t g = 0; g < nkb; ++g) {
            MaybeDeviceZoneScope("RD_W_ROUNDS");
            for (const uint32_t end = ((g + 1) * total_rounds) / nkb; r < end; ++r) {
                {
                    MaybeDeviceZoneScope("RD_W_RECV");  // rounds 0..r have landed (the count is >= r + 1)
                    w_recv.receive(r);
                }
                cb_push_back(cb_weight, round_tiles(r));
            }
        }
    }
    noc_async_read_barrier();

    // The zero tile of the compute's arrival add (srcA operand of DEST += 0 + arrival), written once after the W
    // feed: this RISC is idle from here, and the first add is a whole step later. All-zero bytes are 0.0 in every
    // float tile format (Bfp8_b included). (Perf 2, perf_experiments/step_transition)
    cb_reserve_back(cb_zero, 1);
    volatile tt_l1_ptr uint32_t* zero = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_zero));
    for (uint32_t i = 0; i < w_tile_bytes / 4; ++i) {
        zero[i] = 0;
    }
    cb_push_back(cb_zero, 1);

    // ---- arrival pushes (Perf 2, perf_experiments/writer_priority): entry e >= C adds the partial the upstream
    // chip's port landed in slot e - C. This RISC is idle after its W feed; the writer is busy with the A feed and the
    // handoffs, so the add never waits on it. No NoC reads here (the writer reads A on NoC1). ----
    constexpr uint32_t num_entries = num_steps * C;
    constexpr uint32_t relay_entries = (num_steps - 1) * C;
    volatile tt_l1_ptr uint32_t* arrived = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(arrival_addr);
    for (uint32_t e = C; e < num_entries; ++e) {
        {
            MaybeDeviceZoneScope("WR_WAIT_ARRIVAL");
            noc_semaphore_wait_min(arrived, e - C + 1);
        }
        cb_reserve_back(cb_arrival, chunk_slot);  // write pointer = slot e - C, where the data already is
        cb_push_back(cb_arrival, chunk_slot);
    }
    // re-arm ARRIVAL (decrement by what was consumed, never set: blackhole-ccl-kernels.md §5.2)
    noc_semaphore_inc(get_noc_addr(arrival_addr), 0u - relay_entries);
    noc_async_atomic_barrier();
}
