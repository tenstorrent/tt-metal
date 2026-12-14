// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// The hub as the chip's only multicaster of activation tiles (fused/moe/program.py fin_count="relay").
//
// Why. With every finisher multicasting its own slots, a slot's multicast takes 0.6 us to reach all cores when no
// other finisher's is in flight and 5 to 63 us in 14 to 22 % of the cases when two to four are (one chip, union of
// 48, per-multicast stamps, the counter issued only after the tiles were acknowledged: log mlpt_rt_fcwf); the
// finisher's next packet waits behind it. That, not the weight stream, ends the expert phase: the last finisher at
// 88 us (median) to 127 against 61 for the stream. A single finisher never waits (log mlpt_rt_ev1), but one core
// cannot do the six finishers' work. So the work stays on six cores and the multicasts move to one:
//
//   finisher f   slot n's P tiles by a UNICAST write into the hub's copy of the activation buffer (the slot's own
//                address there), then its running total of delivered tiles by a second unicast write into the hub's
//                copy of its delivery counter (same command buffer, same core: the count lands after the tiles)
//   hub          after the release it polls the six totals; what is new of finisher f it multicasts from its own
//                copy to every core (the tiles, then the counter's value from a staging word), one finisher after
//                the other: one core's multicasts, back to back
//   down cores   unchanged: they wait for counter f >= (n + 1) P and read the tiles in their own L1
//
// The staging words: a NoC write takes its data at the destination's offset in the 16-byte word, so the source is
// the destination's address modulo 16 inside the core's meta scratch. A finisher does not send from its own copy of
// the counter: the hub's multicast lands there too.

#pragma once

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "moe_dm.hpp"

namespace hy4moe {

// A word of this core's meta scratch at the destination's offset in the 16-byte word.
// (the scratch is 64 bytes on a 16-byte boundary: bytes 32..50 of it, clear of the 8 to 23 that report() and
// report_timing() use at its start)
FORCE_INLINE uint32_t relay_stage(uint32_t meta_l1, uint32_t dst) {
    return ((meta_l1 + META_SCRATCH) & ~15u) + 32u + (dst & 15u);
}
static_assert(META_SCRATCH % 16 == 0, "the meta scratch starts on a 16-byte word");

#ifdef FIN_RELAY_HUB
// The hub's loop: forward U slots (P tiles each) of NF finishers. Returns false when the totals did not all arrive
// within HY4_SPIN_LIMIT polls without progress, or a send could not be issued.
// stats (measurement, may be null): [forwards, the longest forward in cycles, forwards over 5 us, slots in the
// largest forward].
inline bool relay_activations(
    uint32_t meta_l1,
    uint32_t act_l1,
    uint32_t NF,
    uint32_t SL,
    uint32_t P,
    uint32_t U,
    uint32_t x0,
    uint32_t y0,
    uint32_t x1,
    uint32_t y1,
    uint32_t dests,
    [[maybe_unused]] volatile tt_l1_ptr uint32_t* stats) {
    volatile tt_l1_ptr uint32_t* inbox = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_l1 + META_CTR_ACT);
    uint32_t fwd[NF];
    for (uint32_t f = 0; f < NF; ++f) {
        fwd[f] = 0;
    }
    const uint32_t total = U * P;
    uint32_t done = 0;
    uint32_t spins = 0;
#ifdef HY4_TIMING
    uint32_t n_fwd = 0, longest = 0, slow = 0, largest = 0;
#endif
#ifdef HY4_EVENTS
    // Measurement only (probe "events"), this core's probe words: [f] tiles multicast for finisher f in this launch
    // (from the byte counts handed to the multicast), [16 + f] its multicasts in this launch, [32 + f] the tiles
    // summed over the launches since the host cleared the buffer, [48] launches.
    volatile tt_l1_ptr uint32_t* ev = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(HY4_EVENTS);
    for (uint32_t f = 0; f < NF && f < 16; ++f) {
        ev[f] = 0;
        ev[16 + f] = 0;
    }
    ev[48] = ev[48] + 1;
#endif
    while (done < total && spins < HY4_SPIN_LIMIT) {
        ++spins;
        for (uint32_t f = 0; f < NF; ++f) {
            invalidate_l1_cache();
            const uint32_t have = inbox[f];
            if (have <= fwd[f] || have > SL * P) {
                continue;
            }
#ifdef HY4_TIMING
            const uint32_t t_start = now();
#endif
            const uint32_t tiles = act_l1 + (f * SL * P + fwd[f]) * ROW_TILE_BYTES;
            const uint32_t bytes = (have - fwd[f]) * ROW_TILE_BYTES;
#ifdef FIN_RELAY_RECTS
            // (program.py role_buffers) The activation buffer exists on the down cores' rectangles and on this core
            // only: the tiles, and below the counter's value, go to each rectangle in turn instead of to the grid
            // (compile-time arguments from FIN_RELAY_RECT_ARG: NoC x0, y0, x1, y1 and the cores of each). A down core
            // gets the tiles and then the counter over the same rectangle from this core's one command buffer.
            for (uint32_t rect = 0; rect < FIN_RELAY_RECTS; ++rect) {
                const uint32_t a = FIN_RELAY_RECT_ARG + 5 * rect;
                if (!grid_mcast_write(
                        tiles,
                        kernel_compile_time_args[a],
                        kernel_compile_time_args[a + 1],
                        kernel_compile_time_args[a + 2],
                        kernel_compile_time_args[a + 3],
                        tiles,
                        bytes,
                        kernel_compile_time_args[a + 4])) {
                    return false;
                }
            }
#else
            if (!grid_mcast_write(tiles, x0, y0, x1, y1, tiles, bytes, dests)) {
                return false;
            }
#endif
#ifdef HY4_EVENTS
            if (f < 16) {
                ev[f] = ev[f] + bytes / ROW_TILE_BYTES;
                ev[16 + f] = ev[16 + f] + 1;
                ev[32 + f] = ev[32 + f] + bytes / ROW_TILE_BYTES;
            }
#endif
            if (!write_buf_free()) {
                return false;
            }
            const uint32_t counter = meta_l1 + META_CTR_ACT + 4 * f;
            const uint32_t stage = relay_stage(meta_l1, counter);
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage)[0] = have;
#ifdef FIN_RELAY_RECTS
            for (uint32_t rect = 0; rect < FIN_RELAY_RECTS; ++rect) {  // (the same value to every rectangle)
                const uint32_t a = FIN_RELAY_RECT_ARG + 5 * rect;
                if (!write_buf_free()) {
                    return false;
                }
                noc_async_write_multicast_one_packet(
                    stage,
                    grid_mcast_addr(
                        kernel_compile_time_args[a],
                        kernel_compile_time_args[a + 1],
                        kernel_compile_time_args[a + 2],
                        kernel_compile_time_args[a + 3],
                        counter),
                    4,
                    kernel_compile_time_args[a + 4]);
            }
#else
            noc_async_write_multicast_one_packet(stage, grid_mcast_addr(x0, y0, x1, y1, counter), 4, dests);
#endif
            if (!write_buf_free()) {  // (the staging word is free for the next finisher)
                return false;
            }
#ifdef HY4_TIMING
            const uint32_t took = now() - t_start;
            ++n_fwd;
            longest = took > longest ? took : longest;
            slow += took > 6750;  // 5 us
            largest = (have - fwd[f]) / P > largest ? (have - fwd[f]) / P : largest;
#endif
            done += have - fwd[f];
            fwd[f] = have;
            spins = 0;
            HY4_MARK(1, done | (total << 16));  // tiles forwarded | expected
        }
    }
#ifdef HY4_TIMING
    if (stats != nullptr) {
        stats[0] = n_fwd;
        stats[1] = longest;
        stats[2] = slow;
        stats[3] = largest;
    }
#endif
    return writes_flushed() && done == total;
}
#endif  // FIN_RELAY_HUB

}  // namespace hy4moe
