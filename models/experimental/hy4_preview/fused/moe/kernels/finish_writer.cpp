// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Finisher control of the Hy4 decode MoE program (BRISC, NOC1) (fused/moe/program.py). This core finishes the union
// slots f, f + NF, ... in order, each as its P units (pairs of gate / up tile columns).
//
// 1. Wait (bounded) for the hub's release; the unit count and the first plain slot go to the compute threads
//    (mailboxes).
// 2. Unit u = slot * P + pair is ready when its counter in the meta page reached S (the gate|up cores wrote its S
//    partials into the partial buffer and incremented it). Then its partials, and with a slot's first unit the
//    slot's scale tile (row r = w[r][slot], FP32), are handed to compute.
// 3. The activation tiles of every slot compute has finished are multicast together to every core of the chip
//    (this finisher's n-th slot is tiles (f * SL + n) * P .. of the activation buffer, the same address everywhere),
//    then this finisher's delivery counter in the meta page is incremented by the tile count, by multicast: the
//    down cores start on slot f + n * NF when it reached (n + 1) * P.
//
// This core's finisher index f is its sync word CFG_INDEX.
// compile-time args: [cb_meta, cb_part, cb_sc, cb_act_out, cb_act, S, P, NF, mc_x0, mc_y0, mc_x1, mc_y1, mc_dests,
//                     hub_x, hub_y, status_addr, SL, ring_slots]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ckernel.h"
#include "ckernel_defs.h"
#include "moe_dm.hpp"
#ifdef FIN_RELAY
#include "fin_relay.hpp"
#endif

#ifdef FIN_COUNT_WRITE
// (program.py fin_count="write") This finisher's delivery counter goes to every core as a multicast WRITE of its
// new value instead of a multicast atomic increment. This core is the counter's only writer, so the value is its
// own running total; the down cores only compare it (>=).
// Why (one chip, union of 48, per-multicast stamps): with six finishers 68 multicasts in 24 replays took 5 to 65 us
// to issue, every one of them in the wait for the atomic command buffer (the increment before it had not left),
// while the other finishers issued 3 to 22 multicasts of their own; the writes of the tiles, from the same cores
// over the same rectangle, never waited (0 of 1107), and with a single finisher nothing waits (0 of 360). The
// lagging finisher sets the end of the chip's expert phase: median 88, up to 127 us against 61 for the stream
// (logs mlpt_rt_ev6, mlpt_rt_ev1, mlpt_hist). What in the NoC holds a multicast atomic back behind other cores'
// multicasts is not known; an atomic needs all four memory ports of a recipient at once
// (noc_nonblocking_api.h noc_fast_multicast_atomic_increment), which a plain write does not.
// The source is this core's own copy of the counter (the same address as the destination: a NoC write takes its
// data at the destination's offset in the 16-byte word). It is rewritten only once the write command buffer is
// free again, i.e. after the write before it has taken its data.
FORCE_INLINE bool fin_count_write(
    uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t counter_addr, uint32_t total, uint32_t dests) {
    if (!hy4moe::write_buf_free()) {  // (the tiles of this batch have left this core's L1)
        return false;
    }
#ifdef FIN_COUNT_FLUSH  // (fin_count="write_flush") only once every core has acknowledged the tiles
    if (!hy4moe::writes_flushed()) {
        return false;
    }
#endif
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(counter_addr)[0] = total;
    noc_async_write_multicast_one_packet(counter_addr, hy4moe::grid_mcast_addr(x0, y0, x1, y1, counter_addr), 4, dests);
    return true;
}
#endif

#ifdef FIN_RELAY
// (program.py fin_count="relay"; kernels/fin_relay.hpp) A batch of this finisher's slots to the hub, which
// multicasts them: the tiles into the hub's copy of the activation buffer, then this core's running total into the
// hub's copy of its delivery counter, both by unicast writes through the one command buffer. False when a write
// could not be issued in time.
FORCE_INLINE bool fin_relay_tiles(uint32_t src, uint32_t hub_x, uint32_t hub_y, uint32_t dst, uint32_t bytes) {
    if (!hy4moe::write_buf_free()) {
        return false;
    }
    noc_async_write(src, get_noc_addr(hub_x, hub_y, dst), bytes);
    return true;
}
FORCE_INLINE bool fin_relay_count(uint32_t meta_l1, uint32_t hub_x, uint32_t hub_y, uint32_t counter, uint32_t total) {
    if (!hy4moe::write_buf_free()) {  // (the tiles have left this core's L1, and the count before has left the stage)
        return false;
    }
    const uint32_t stage = hy4moe::relay_stage(meta_l1, counter);
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(stage)[0] = total;
    noc_async_write(stage, get_noc_addr(hub_x, hub_y, counter), 4);
    return true;
}
#endif

void kernel_main() {
#ifdef HY4_LAUNCH_ONLY  // measurement only: what launching this program costs
    return;
#endif
    invalidate_l1_cache();
    const uint32_t f = hy4moe::cfg(hy4moe::CFG_INDEX);

    constexpr uint32_t cb_meta = get_compile_time_arg_val(0);
    constexpr uint32_t cb_part = get_compile_time_arg_val(1);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(2);
    constexpr uint32_t cb_act_out = get_compile_time_arg_val(3);
    constexpr uint32_t cb_act = get_compile_time_arg_val(4);
    constexpr uint32_t S = get_compile_time_arg_val(5);
    constexpr uint32_t P = get_compile_time_arg_val(6);
    constexpr uint32_t NF = get_compile_time_arg_val(7);
    constexpr uint32_t mc_x0 = get_compile_time_arg_val(8);
    constexpr uint32_t mc_y0 = get_compile_time_arg_val(9);
    constexpr uint32_t mc_x1 = get_compile_time_arg_val(10);
    constexpr uint32_t mc_y1 = get_compile_time_arg_val(11);
    constexpr uint32_t mc_dests = get_compile_time_arg_val(12);
    constexpr uint32_t hub_x = get_compile_time_arg_val(13);
    constexpr uint32_t hub_y = get_compile_time_arg_val(14);
    constexpr uint32_t status_addr = get_compile_time_arg_val(15);
    constexpr uint32_t SL =
        get_compile_time_arg_val(16);  // slots a finisher can own (its part of the activation buffer)
    constexpr uint32_t ring_slots = get_compile_time_arg_val(17);  // slots of activation tiles cb_act_out holds

    const uint32_t meta_l1 = get_write_ptr(cb_meta);
    const uint32_t act_l1 = get_write_ptr(cb_act);  // the same address on every core
    volatile tt_l1_ptr uint16_t* meta16 = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(meta_l1);
    volatile tt_l1_ptr uint16_t* w = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(meta_l1 + hy4moe::META_W);
    volatile tt_l1_ptr uint32_t* ctr_part =
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_l1 + hy4moe::META_CTR_PART);

    uint32_t U = 0;
    HY4_MARK(3, get_write_ptr(cb_part));  // (program.py role_buffers: every role's large buffer starts at one address)
    HY4_MARK(0, 0xF001);                  // waiting for the release
    const bool released = hy4moe::wait_release();
    HY4_MARK(0, 0xF002 | (static_cast<uint32_t>(released) << 16));
    if (released) {
        U = meta16[0];
        if (U > hy4moe::MAX_SLOTS) {
            U = 0;
        }
    }
    const uint32_t n_slots = U > f ? (U - f + NF - 1) / NF : 0;  // slots f, f + NF, ...
    const uint32_t n_units = n_slots * P;
    // compute works out its units from U; the last n_plain slots get no clamp
    const uint32_t n_plain = released ? meta16[hy4moe::META_N_PLAIN / 2] : 0;
#ifdef HY4_PLAIN_EARLY
    const uint32_t first_plain = n_plain;  // (the plain slots are the first ones: HY4_IS_PLAIN)
#else
    const uint32_t first_plain = U > n_plain ? U - n_plain : 0;
#endif
    for (const auto thread :
         {ckernel::ThreadId::UnpackThreadId, ckernel::ThreadId::MathThreadId, ckernel::ThreadId::PackThreadId}) {
        ckernel::mailbox_write(thread, n_units);
        ckernel::mailbox_write(thread, first_plain);
    }
    bool timed_out = !released;

    uint32_t pushed = 0;
    uint32_t sent = 0;
    uint32_t spins = 0;
#ifdef FIN_SCALE_EARLY
    uint32_t scaled = 0;  // slots of this core whose scale tile is in the buffer
#endif
    bool send_failed = false;
#if defined(FIN_COUNT_WRITE) || defined(FIN_RELAY)
    uint32_t delivered = 0;  // activation tiles this core has delivered: its counter's value on every core
#endif
#ifdef HY4_TIMING
    const uint32_t t0 = hy4moe::now();
    uint32_t t_first = t0;
#endif
#if defined(HY4_FIN_PROF) && defined(HY4_TIMING)
// Measurement only: where this loop's time goes, in cycles, left in this core's own sync words 12..15 (nothing
// is sent): in the multicast of activation tiles (the wait for the command buffers included), waiting for a
// unit's partial sums, waiting for compute (nothing to push, nothing to send); the rest is the pushes.
#define HY4_FIN_PROF_ON 1
    uint32_t prof[3] = {0, 0, 0};  // multicast, partials, compute
    uint32_t prof_batches = 0;
    uint32_t prof_largest = 0;
    uint32_t prof_last = t0;
    uint32_t prof_kind = 3;  // what the iteration that just ended was: 0..2 as above, 3 a push
#define HY4_FIN_PROF_MARK(kind)                      \
    {                                                \
        const uint32_t prof_now = hy4moe::now();     \
        if (prof_kind < 3) {                         \
            prof[prof_kind] += prof_now - prof_last; \
        }                                            \
        prof_last = prof_now;                        \
        prof_kind = (kind);                          \
    }
#else
#define HY4_FIN_PROF_MARK(kind)
#endif
#if defined(HY4_EVENTS) && defined(HY4_TIMING)
    // Measurement only: the wall clock of every multicast of this core, in cycles after its release, left in this
    // core's words of the probe buffer at HY4_EVENTS (64 words a core, local stores): [count | per multicast: the
    // slot's tiles seen ready, the write issued, the increment issued, slots in it].
    volatile tt_l1_ptr uint32_t* events = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(HY4_EVENTS);
    uint32_t n_events = 0;
    events[0] = 0;
    events[62] = meta_l1;  // (for counter_dump.cpp: the meta page is at the same address in its program)
#endif
    // Neither hand-over to compute may block here: compute needs this loop to take its activation tiles (cb_act_out)
    // before it can free a scale tile (cb_sc), so both are only attempted when they cannot wait.
    // Unit n of this core is pair n % P of slot f + (n / P) * NF. A slot's P activation tiles go out together.
    while (sent < n_units) {
        if (sent < pushed && cb_pages_available_at_front(cb_act_out, P)) {
            HY4_FIN_PROF_MARK(0)
            // Every slot compute has finished goes out in one multicast (as far as the tiles are contiguous in the
            // ring), so a busy NOC makes the batches larger instead of the queue longer. This finisher's n-th slot
            // is slot f + n * NF; its tiles are tiles (f * SL + n) * P .. of the activation buffer.
            const uint32_t n0 = sent / P;
            uint32_t k = 1;
            const uint32_t k_max =
                ring_slots - n0 % ring_slots < (pushed - sent) / P ? ring_slots - n0 % ring_slots : (pushed - sent) / P;
            while (k < k_max && cb_pages_available_at_front(cb_act_out, (k + 1) * P)) {
                ++k;
            }
            // (bounded: a finisher that cannot send stops sending; the down cores give up on their own. The
            // increment follows the tiles on the same NOC and virtual channel, so it lands after them.)
#if defined(HY4_EVENTS) && defined(HY4_TIMING)
            const uint32_t ev_ready = hy4moe::now() - t0;
            uint32_t ev_write = ev_ready;
#ifdef FIN_RELAY
            if (!send_failed) {
                send_failed = !fin_relay_tiles(
                    get_read_ptr(cb_act_out),
                    hub_x,
                    hub_y,
                    act_l1 + (f * SL + n0) * P * hy4moe::ROW_TILE_BYTES,
                    k * P * hy4moe::ROW_TILE_BYTES);
                ev_write = hy4moe::now() - t0;
                delivered += k * P;
                send_failed =
                    send_failed ||
                    !fin_relay_count(meta_l1, hub_x, hub_y, meta_l1 + hy4moe::META_CTR_ACT + 4 * f, delivered);
            }
#else
            if (!send_failed) {
                send_failed = !hy4moe::grid_mcast_write(
                    get_read_ptr(cb_act_out),
                    mc_x0,
                    mc_y0,
                    mc_x1,
                    mc_y1,
                    act_l1 + (f * SL + n0) * P * hy4moe::ROW_TILE_BYTES,
                    k * P * hy4moe::ROW_TILE_BYTES,
                    mc_dests);
                ev_write = hy4moe::now() - t0;
#ifdef FIN_COUNT_WRITE
                delivered += k * P;
                send_failed =
                    send_failed ||
                    !fin_count_write(
                        mc_x0, mc_y0, mc_x1, mc_y1, meta_l1 + hy4moe::META_CTR_ACT + 4 * f, delivered, mc_dests);
#else
#ifdef FIN_COUNT_FLUSH  // (fin_count="atomic_flush") the increment only once every core has acknowledged the tiles
                send_failed = send_failed || !hy4moe::writes_flushed();
#endif
                send_failed = send_failed ||
                              !hy4moe::grid_mcast_inc(
                                  mc_x0, mc_y0, mc_x1, mc_y1, meta_l1 + hy4moe::META_CTR_ACT + 4 * f, k * P, mc_dests);
#endif
            }
#endif  // FIN_RELAY
            if (n_events < 15) {
                events[1 + 4 * n_events] = ev_ready;
                events[2 + 4 * n_events] = ev_write;
                events[3 + 4 * n_events] = hy4moe::now() - t0;
                events[4 + 4 * n_events] = k;
                events[0] = ++n_events;
            }
#else
#ifdef FIN_RELAY
            if (!send_failed) {
                delivered += k * P;
                send_failed =
                    !fin_relay_tiles(
                        get_read_ptr(cb_act_out),
                        hub_x,
                        hub_y,
                        act_l1 + (f * SL + n0) * P * hy4moe::ROW_TILE_BYTES,
                        k * P * hy4moe::ROW_TILE_BYTES) ||
                    !fin_relay_count(meta_l1, hub_x, hub_y, meta_l1 + hy4moe::META_CTR_ACT + 4 * f, delivered);
            }
#else
            if (!send_failed) {
#ifdef FIN_COUNT_WRITE
                delivered += k * P;
                send_failed =
                    !hy4moe::grid_mcast_write(
                        get_read_ptr(cb_act_out),
                        mc_x0,
                        mc_y0,
                        mc_x1,
                        mc_y1,
                        act_l1 + (f * SL + n0) * P * hy4moe::ROW_TILE_BYTES,
                        k * P * hy4moe::ROW_TILE_BYTES,
                        mc_dests) ||
                    !fin_count_write(
                        mc_x0, mc_y0, mc_x1, mc_y1, meta_l1 + hy4moe::META_CTR_ACT + 4 * f, delivered, mc_dests);
#else
                send_failed = !hy4moe::grid_mcast_write(
                                  get_read_ptr(cb_act_out),
                                  mc_x0,
                                  mc_y0,
                                  mc_x1,
                                  mc_y1,
                                  act_l1 + (f * SL + n0) * P * hy4moe::ROW_TILE_BYTES,
                                  k * P * hy4moe::ROW_TILE_BYTES,
                                  mc_dests) ||
#ifdef FIN_COUNT_FLUSH
                              !hy4moe::writes_flushed() ||
#endif
                              !hy4moe::grid_mcast_inc(
                                  mc_x0, mc_y0, mc_x1, mc_y1, meta_l1 + hy4moe::META_CTR_ACT + 4 * f, k * P, mc_dests);
#endif
            }
#endif  // FIN_RELAY
#endif
            cb_pop_front(cb_act_out, k * P);
            HY4_MARK(1, (sent + k * P) | (n_units << 16));  // units sent | units of this core
#ifdef HY4_FIN_PROF_ON
            ++prof_batches;
            prof_largest = k > prof_largest ? k : prof_largest;
#endif
#ifdef HY4_TIMING
            if (sent == 0) {
                t_first = hy4moe::now();
            }
#endif
            sent += k * P;
            continue;
        }
#ifdef FIN_SCALE_EARLY
        // (program.py fin_scale_early) The scale tile of this core's next slot is built as soon as the buffer has
        // room for it: the weights are known since the release, and the 256 word stores (3.4 us) otherwise stand
        // between the slot's first partial sum and its first unit. Last in the chip's expert phase that is the last
        // slot's: its finisher has been idle for tens of microseconds when its partial sums come.
        if (scaled < n_slots && cb_pages_reservable_at_back(cb_sc, 1)) {
            const uint32_t slot = f + scaled * NF;
            volatile tt_l1_ptr uint32_t* t = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_sc));
            for (uint32_t r = 0; r < ROWS; ++r) {
                const uint32_t v = static_cast<uint32_t>(w[r * hy4moe::MAX_SLOTS + slot]) << 16;  // BF16 -> FP32
                for (uint32_t c = 0; c < 16; ++c) {
                    t[r * 16 + c] = v;           // face 0, row r
                    t[(ROWS + r) * 16 + c] = v;  // face 1, row r
                }
            }
            cb_push_back(cb_sc, 1);
            ++scaled;
            continue;
        }
        if (pushed < n_units && pushed / P < scaled) {
#else
        if (pushed < n_units && (pushed % P != 0 || cb_pages_reservable_at_back(cb_sc, 1))) {
#endif
            const uint32_t slot = f + (pushed / P) * NF;
            const uint32_t u = slot * P + pushed % P;
            invalidate_l1_cache();
            // after one timeout nothing is waited for any more: the program only has to end
            if (ctr_part[u] >= S || timed_out || spins >= HY4_SPIN_LIMIT) {
                HY4_FIN_PROF_MARK(3)
                timed_out = timed_out || ctr_part[u] < S;
                spins = 0;
#ifndef FIN_SCALE_EARLY
                if (pushed % P == 0) {  // the slot's scale tile: row r = w[r][slot]
                    volatile tt_l1_ptr uint32_t* t =
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_sc));
                    for (uint32_t r = 0; r < ROWS; ++r) {
                        const uint32_t v = static_cast<uint32_t>(w[r * hy4moe::MAX_SLOTS + slot])
                                           << 16;  // BF16 -> FP32
                        for (uint32_t c = 0; c < 16; ++c) {
                            t[r * 16 + c] = v;           // face 0, row r
                            t[(ROWS + r) * 16 + c] = v;  // face 1, row r
                        }
                    }
                    cb_push_back(cb_sc, 1);
                }
#endif
                cb_push_back(cb_part, 2 * S);
                ++pushed;
                continue;
            }
            ++spins;  // waiting for the unit's partials
            HY4_FIN_PROF_MARK(1)
        } else {
            HY4_FIN_PROF_MARK(2)
        }
    }
#ifdef HY4_FIN_PROF_ON
    HY4_FIN_PROF_MARK(3) {
        volatile tt_l1_ptr uint32_t* words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(hy4moe::sem(12));
        words[0] = prof[0];
        words[1] = prof[1];
        words[2] = prof[2];
        words[3] = prof_batches | (prof_largest << 16);
    }
#endif
#if defined(FIN_COUNT_WRITE) || defined(FIN_RELAY)
    send_failed = !hy4moe::writes_flushed() || send_failed;  // (the last counter write is acknowledged)
#else
    send_failed = !hy4moe::atomics_flushed() || send_failed;
#endif
#ifdef HY4_TIMING
    hy4moe::report_timing(hub_x, hub_y, status_addr, t_first - t0, hy4moe::now() - t0, meta_l1 + hy4moe::META_SCRATCH);
#endif
    if (timed_out || send_failed) {
        hy4moe::report(
            hub_x,
            hub_y,
            status_addr,
            hy4moe::ST_FINISH,
            send_failed ? 3 : (released ? 2 : 1),
            meta_l1 + hy4moe::META_SCRATCH);
    }
    HY4_MARK(0, 0xF0FF);  // ended
}
