// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// rms_norm combine, the self-rings form: the cross-core combine of a row's statistic with NO ring.
// One thread on every core of a combine group; core 0 of the group is the combiner (rms_norm_combine.cpp has the
// protocol this kernel keeps: the in-flight row slots, the per-slot gather counts, the ordered rinv broadcast).
//
// What is different: this kernel binds no DataflowBuffer. The compute keeps one scratch ring as a self-loop and
// publishes its L1 address in the `ring_base` semaphore word (the ring has the same address on every core of the
// program: one allocation); this kernel reads and writes the ring's tiles by address and hands over through
// semaphore words. Scratch layout, in tiles (the host's, rms_norm_program_artifacts.py SELF_RINGS):
//     [0, Wt)                gamma (the weight reader's; no tiles without a weight: Wt reads 0 below)
//     Wt + 3 s               slot s: the core's partial of a row r with r mod D == s (row form, face 0 rows 7 and 8)
//     Wt + 3 s + 1           slot s: the group's gather tile (written on the combiner only)
//     Wt + 3 s + 2           slot s: the row's rinv tile (packed by the combiner's compute, multicast to the others)
//     [Wt + 3 D, 2 Wt + 3 D) the row's x * gamma run (the compute's own)
//
// Per tile-row r:
//   send_partial    every core: once `partial_ready` reads r + 1 (the compute's pack thread raises it once the
//                   packed partial has landed in L1), one NoC write of the partial's 32 values into face-rows
//                   2 * group_index and 2 * group_index + 1 of the combiner's gather tile of slot r mod D, then the
//                   combiner's `partials_arrived` word of that slot up by one. The combiner's COMPUTE waits for that
//                   word to read G (its unpack thread polls it) and sets it back to 0: this kernel does not gather.
//   broadcast_rinv  combiner: once `rinv_ready` reads r + 1 (its compute packed rinv of r into its own slot, which
//                   it reads itself: no loopback), the count r + 1 stored in the tile's LAST WORD and the tile by ONE
//                   multicast a rectangle to every other core's slot (the count rides its tile). A `* rinv` multiply is
//                   a column broadcast and reads column 0 only, and no receiver's compute writes its rinv slot, so the
//                   word is free; it is the last of the packet to land. Every other core's COMPUTE clears the word of
//                   each of its slots before it publishes `ring_base` (no tile of this run arrives before the core's
//                   own send) and waits for it to read exactly r + 1.
// A core that is not the combiner has nothing to do after its last send.
//
// The hand-overs behind a wait run code the hart has run before: the write, its flush and the count are one copy of
// code (`fire`, noinline) run once ahead of the first partial's wait on a harmless payload (the core's own two
// face-rows of the gather tile take whatever its partial tile holds and are counted as 0; the real rows follow on the
// same path before the count that completes the group), and the multicast is one copy (`cast`) run once ahead of the
// first rinv wait on one word of the gather tile of slot 0, which no core but the combiner reads. The rectangles are
// one runtime argument each (`rect_word`), read ahead of the first rinv wait.
//
// Words left at 0 for the next run: `partial_ready` and (combiner) `rinv_ready` here, after the last value was read;
// `ring_base`, `partials_arrived` by the compute.
//
// Protocol: every NoC transfer carries the user transaction id 0; the read and write tags are set to the user id first
// and handed back last.

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/semaphore.h"
#include "experimental/kernel_args.h"

#ifdef RMS_NORM_SR_ZONES
#include "api/debug/kernel_profiler.hpp"
#define SR_ZONE(name) DeviceZoneScopedN(name)
#else
#define SR_ZONE(name)
#endif

namespace {

constexpr uint32_t D = RMS_NORM_ROWS_IN_FLIGHT;
static_assert(D >= 1 && D <= 4, "COMBINE_ROWS_IN_FLIGHT_MAX: four gather semaphores at most");

}  // namespace

void kernel_main() {
    constexpr uint32_t G = get_arg(args::group_cores);
    constexpr uint32_t slots_at = get_arg(args::slots_at);  // the row slots' first tile: behind gamma's
    constexpr uint32_t tile_bytes = get_arg(args::tile_bytes);
    constexpr uint32_t face_bytes = tile_bytes / 4;
    constexpr uint32_t row_bytes = face_bytes / 16;  // one face row: 16 values
    static_assert(get_arg(args::rows_in_flight) == D, "one lookahead for the host, the define and the kernel");
    static_assert(G <= 32, "row partials: one gather tile holds the group's 32 pairs of face-rows");
    static_assert(sem::ring_base.id == get_arg(args::sr_sem_base), "semaphore ids: the order of the host's list");
    static_assert(sem::ring_base.scope != SemScope::DM_LOCAL_CACHED, "the compute reads the word in L1, not in the cached pool");
    static_assert(sem::partial_ready.scope != SemScope::DM_LOCAL_CACHED, "the compute reads the word in L1, not in the cached pool");
    static_assert(sem::partials_arrived_0.scope != SemScope::DM_LOCAL_CACHED, "the compute reads the word in L1, not in the cached pool");
    constexpr bool one_group = get_arg(args::groups) == 1;
    constexpr uint32_t mcast_rects = get_arg(args::mcast_rects);
    constexpr NocOptVals user_txn = {.trid = 0};

    const uint32_t send_word = get_arg(args::send_word);
    const uint32_t group_index = send_word & 0xff;
    const uint32_t combiner_x = (send_word >> 8) & 0xff;  // core 0 of the group
    const uint32_t combiner_y = (send_word >> 16) & 0xff;
    const bool is_combiner = (send_word >> 24) != 0;
    Noc noc;
    noc_async_read_set_trid(0, noc.get_noc_id());
    noc_async_write_set_trid(0, noc.get_noc_id());

    Semaphore<> partials_arrived[D] = {
        Semaphore<>(sem::partials_arrived_0),
#if RMS_NORM_ROWS_IN_FLIGHT > 1
        Semaphore<>(sem::partials_arrived_1),
#endif
#if RMS_NORM_ROWS_IN_FLIGHT > 2
        Semaphore<>(sem::partials_arrived_2),
#endif
#if RMS_NORM_ROWS_IN_FLIGHT > 3
        Semaphore<>(sem::partials_arrived_3),
#endif
    };
    Semaphore<> partial_ready(sem::partial_ready);
    Semaphore<> ring_base(sem::ring_base);

    {
        SR_ZONE("C-BASE");
        ring_base.wait_min(1);                // the compute's first statement
    }
    const uint32_t base = ring_base.value();  // the scratch ring's L1 address: the same on every core
    auto part_at = [&](uint32_t row) { return base + (slots_at + 3 * (row % D)) * tile_bytes; };
    auto gath_at = [&](uint32_t row) { return base + (slots_at + 3 * (row % D) + 1) * tile_bytes; };
    auto rinv_at = [&](uint32_t row) { return base + (slots_at + 3 * (row % D) + 2) * tile_bytes; };

    // The face-rows after the last core's in its face: zero for the whole run (the column sum's identity). No core
    // writes them; the combiner's compute reads the tile only after its own partial was counted, which follows this.
    if (is_combiner && G % 8 != 0) {
        for (uint32_t slot = 0; slot < D; ++slot) {
            noc.async_write_zeros(
                CoreLocalMem<uint8_t>(gath_at(slot)), (8 - G % 8) * 2 * row_bytes, {.offset_bytes = G * 2 * row_bytes});
        }
        noc.write_zeros_l1_barrier();
    }

    // The partial's write, its flush and its count: ONE copy of the code, so that its run behind a wait is not its
    // first (the head comment).
    auto fire = [&](uint32_t row, uint32_t count) __attribute__((noinline)) {
        // rows 7 and 8 of face 0 (sums 0-15, then 16-31), one write of 32 values
        noc_async_write_one_packet_with_trid_with_state(
            part_at(row) + 7 * row_bytes, gath_at(row) + group_index * 2 * row_bytes, 2 * row_bytes, user_txn.trid);
        // Departed before it is counted: the increment follows the write to the same core on the same NoC and
        // virtual channel, so it lands behind it.
        noc.async_writes_flushed<NocOptions::TXN_ID>(user_txn);
        partials_arrived[row % D].up(noc, combiner_x, combiner_y, count);
    };
    auto send_partial = [&](uint32_t row, bool first) __attribute__((always_inline)) {
        // The destination's state ahead of the wait, per send: the combiner's multicasts and the zero pass program the
        // same command buffer in between.
        noc_async_write_one_packet_with_trid_set_state(
            get_noc_addr(combiner_x, combiner_y, 0, noc.get_noc_id()), write_cmd_buf, noc.get_noc_id());
        if (first) {
            fire(row, 0);  // row 0 only: nothing of the group is counted complete before this core's real count
        }
        {
            SR_ZONE("C-PART-WAIT");
            partial_ready.wait_min(row + 1);
        }
        SR_ZONE("C-SEND");
        fire(row, 1);
    };

    send_partial(0, true);

    const uint32_t rows = get_arg(args::num_rows);
    if (!is_combiner) {
        for (uint32_t row = 1; row < rows; ++row) {
            send_partial(row, false);  // gated by the compute: it makes the partial of r + D after it read rinv of r
        }
    } else {
        Semaphore<> rinv_ready(sem::rinv_ready);
        // The group's rectangles, read once ahead of the first rinv wait: one runtime argument each (the host's
        // rect_word: the NoC coordinates six bits each, the cores without the combiner above them).
        const uint32_t rect_base = one_group ? 0u : get_arg(args::group_id) * mcast_rects;
        uint32_t rect[mcast_rects];
        for (uint32_t r = 0; r < mcast_rects; ++r) {
            rect[r] = get_arg(args::rect_word)[rect_base + r];
        }
        // `bytes` at `addr` to the same address on every other core of the group: ONE copy of the multicast's code.
        auto cast = [&](uint32_t addr, uint32_t bytes) __attribute__((noinline)) {
            for (uint32_t r = 0; r < mcast_rects; ++r) {
                const uint32_t w = rect[r];
                const uint32_t n = w >> 24;
                if (n == 0) {
                    continue;  // a range holding only the combiner, or a group's padding entry
                }
                const noc_dst_args_mcast_t<MulticastEndpoint> to = {
                    .noc_x_start = w & 0x3f,
                    .noc_y_start = (w >> 6) & 0x3f,
                    .noc_x_end = (w >> 12) & 0x3f,
                    .noc_y_end = (w >> 18) & 0x3f,
                    .addr = addr};
                noc.async_write_multicast(CoreLocalMem<uint8_t>(addr), MulticastEndpoint{}, bytes, n, {}, to);
            }
        };
        // Its first run, ahead of the first rinv wait: one word of the gather tile of slot 0, which only the
        // combiner reads.
        cast(gath_at(0), sizeof(uint32_t));
        uint32_t sent = 1;
        for (uint32_t row = 0; row < rows; ++row) {
            for (; sent < rows && sent < row + D; ++sent) {
                send_partial(sent, false);
            }
            {
                SR_ZONE("C-RINV-WAIT");
                rinv_ready.wait_min(row + 1);
            }
            SR_ZONE("C-BCAST");
            const uint32_t slot = rinv_at(row);
            // The count rides the tile: its last word, stored now that the compute's pack has landed.
            *reinterpret_cast<volatile uint32_t*>(
                static_cast<uintptr_t>(MEM_L1_UNCACHED_BASE) + slot + tile_bytes - sizeof(uint32_t)) = row + 1;
            cast(slot, tile_bytes);
            noc.async_writes_flushed();  // the rinv tile read by the NoC before it changes
        }
        rinv_ready.set(0);
    }
    // The compute wrote its last count before the last send read it: nothing writes the word again.
    partial_ready.set(0);

    noc_async_read_set_trid(0, noc.get_noc_id());
    noc_async_write_set_trid(0, noc.get_noc_id());
}
