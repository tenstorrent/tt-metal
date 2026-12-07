// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Control and output of one projection unit of the Hy4 decode projection programs (BRISC, NOC1)
// (fused/projections/program.py).
//
// 1. Wait (bounded) for the hub's release (the go word): the left operand buffer and the meta page are in this
//    core's L1. The block count goes to the compute threads (mailboxes); the weight streamer runs on its own from
//    the start of the kernel.
// 2. The unit's constant page for the SFPU (proj_sfpu.hpp) is built from the meta page's parameters.
// 3. A unit of a second stage reads its left operand from the activation buffer, which first-stage units fill by
//    multicast: it waits (bounded) until its group's counter in the meta page reached `wait_need`.
// 4. The unit's output tiles go either to the output buffer in the hub's L1 (then word `done_word` of the hub's go
//    tensor is incremented: word 1 unless the unit was given another done group; the units of a group have all
//    written when the word equals their number), or by multicast to every core's activation buffer (then the group's
//    counter is incremented by multicast). A statistic tile (FIN_STAT) goes to the hub's statistic buffer.
//
// HY4_UNIT_SCALE_ONE (a define; fused/layer_attn sets it: its hubs give every unit a row scale of 1, the input
// arrives normalised): the constant page is built BEFORE the wait for the release, with 1.0 for the scales and zero
// lanes, so that after the release only the 64 lane sums of a FIN_NORM / FIN_NORM_ROPE unit are copied (the page's
// 512 word stores are otherwise between the release and the unit's matmul: about 3 us).
//
// Unicast hand-over (ProjProgram(act_unicast=True); runtime argument 9 = the number of consumers, then their NoC
// x | y << 16): a unit that feeds the activation buffer writes its tiles to the cores that read them and counts on
// those cores only, instead of a multicast over the group's rectangle. Several first-stage units end together, and
// a multicast issued while other cores multicast over the same rectangle can take 5 to 60 us to be acknowledged
// (fused/README.md, the multicast lesson): in the layer's query group one of a chip's four nope units was seen
// 5 us behind the others, and its head's absorption with it.
//
// The lane sums on two units (FIN_STAT_HEAD / FIN_STAT_TAIL, proj_common.hpp; program.py pre_units(qa_split=True)):
// the head unit's statistic tile does not go to the hub: its rows of lane sums go into rows 8 .. of the TAIL unit's
// constant page (one write, issued before the head's own tiles go out), and the address they were written to into
// counter word STAT_CTR of the tail's meta page (a second write on the same path, so it lands behind the sums). The
// two units have the same buffers, so the head takes its own constant page's address for the tail's; the tail
// compares the word with its page (it reports code 4 otherwise). The tail unit starts its matmul at the release
// like any first-stage unit, waits (bounded) for that word and only then hands its constant page to its compute
// kernel, which copies it behind the matmul (proj_compute.cpp late_const); its own statistic tile, the whole chain
// of sums, goes to the hub as a FIN_STAT unit's does. Runtime argument 9 of the head = 1, argument 10 the tail's
// core.
//
// HY4_RD_STAMP (measurement; the L1 address, the same on every unit core, of 4 persistent words; words 0, 1 are
// proj_reader.cpp's): wall clock, low word: 2 the release seen, 3 the unit's last hand-over flushed.
//
// Every wait on another core and on the NOC is bounded (proj_dm.hpp): a unit that times out reports in the hub's
// status words and carries on with what it has, so the program always ends.
//
// runtime args: [out_tile0, out_addr, status_addr, wait_idx, wait_need, ctr_idx, stat_addr, go_addr, done_word,
//                consumers (0: the multicast), then per consumer its NoC x | y << 16]
// compile-time args: [cb_in, cb_meta, cb_ctl (unused), cb_sc, cb_out, cb_stat, cb_act, in_push, n_blocks, fin, ct,
// dst_act,
//                     hub_x, hub_y, mc_x0, mc_y0, mc_x1, mc_y1, mc_dests]

#include <stdint.h>

#include "api/dataflow/dataflow_api.h"
#include "ckernel.h"
#include "ckernel_defs.h"
#include "proj_dm.hpp"

void kernel_main() {
#ifdef HY4_EMPTY  // measurement only: the launch floor of the program
    return;
#endif
    const uint32_t out_tile0 = get_arg_val<uint32_t>(0);
    const uint32_t out_addr = get_arg_val<uint32_t>(1);
    const uint32_t status_addr = get_arg_val<uint32_t>(2);
    const uint32_t wait_idx = get_arg_val<uint32_t>(3);
    const uint32_t wait_need = get_arg_val<uint32_t>(4);
    const uint32_t ctr_idx = get_arg_val<uint32_t>(5);
    const uint32_t stat_addr = get_arg_val<uint32_t>(6);
    const uint32_t go_addr = get_arg_val<uint32_t>(7);
    const uint32_t done_word = get_arg_val<uint32_t>(8);

    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_meta = get_compile_time_arg_val(1);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(3);
    constexpr uint32_t cb_out = get_compile_time_arg_val(4);
    constexpr uint32_t cb_stat = get_compile_time_arg_val(5);
    constexpr uint32_t cb_act = get_compile_time_arg_val(6);
    constexpr uint32_t in_push = get_compile_time_arg_val(7);
    constexpr uint32_t n_blocks = get_compile_time_arg_val(8);
    constexpr uint32_t fin = get_compile_time_arg_val(9);
    constexpr uint32_t ct = get_compile_time_arg_val(10);
    constexpr uint32_t dst_act = get_compile_time_arg_val(11);
    constexpr uint32_t hub_x = get_compile_time_arg_val(12);
    constexpr uint32_t hub_y = get_compile_time_arg_val(13);
    constexpr uint32_t mc_x0 = get_compile_time_arg_val(14);
    constexpr uint32_t mc_y0 = get_compile_time_arg_val(15);
    constexpr uint32_t mc_x1 = get_compile_time_arg_val(16);
    constexpr uint32_t mc_y1 = get_compile_time_arg_val(17);
    constexpr uint32_t mc_dests = get_compile_time_arg_val(18);
    constexpr bool has_const = hy4proj::fin_has_const(fin);
    constexpr uint32_t out_bytes = ct * hy4proj::ROW_TILE_BYTES;
    constexpr bool stat_head = fin == hy4proj::FIN_STAT_HEAD;
    constexpr bool stat_tail = fin == hy4proj::FIN_STAT_TAIL;
    static_assert(!(stat_head || stat_tail) || (ROWS == 8 && !dst_act), "lane sums on two units: 8 rows, output units");

    const uint32_t meta_l1 = get_write_ptr(cb_meta);
    const uint32_t scratch = meta_l1 + hy4proj::META_SCRATCH;
    volatile tt_l1_ptr uint32_t* go = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(go_addr);
    volatile tt_l1_ptr uint32_t* ctr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_l1 + hy4proj::META_CTR);

#ifdef HY4_UNIT_SCALE_ONE
    constexpr bool has_lanes = fin == hy4proj::FIN_NORM || fin == hy4proj::FIN_NORM_ROPE;
    if constexpr (has_const) {
        volatile tt_l1_ptr uint32_t* page = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_sc));
#if ROWS == 8
        for (uint32_t i = 0; i < ROWS * 16; ++i) {
            page[i] = 0x3F800000u;  // 1.0f: face 0 row r = scale[r]
        }
        for (uint32_t i = ROWS * 16; i < 2 * ROWS * 16; ++i) {
            page[i] = 0;  // rows 8 + r: the lane sums (below, for the units that read them)
        }
#else
        for (uint32_t i = 0; i < ROWS * 16; ++i) {
            page[i] = 0x3F800000u;
        }
        for (uint32_t i = 0; i < ROWS * 16; ++i) {
            page[512 + i] = 0;
        }
#endif
    }
#endif
    const bool released = hy4proj::wait_ge(go, 1);
    if (released) {
        go[0] = 0;  // consumed: the word is zero again for the next run
    }
    for (const auto thread :
         {ckernel::ThreadId::UnpackThreadId, ckernel::ThreadId::MathThreadId, ckernel::ThreadId::PackThreadId}) {
        ckernel::mailbox_write(thread, released ? n_blocks : 0);
    }
    if (!released) {
        hy4proj::report(hub_x, hub_y, status_addr, hy4proj::ST_UNIT, 1, scratch);
        return;
    }
#ifdef HY4_TIMING
    const uint32_t t0 = hy4proj::now();
#endif
#ifdef HY4_RD_STAMP
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(HY4_RD_STAMP)[2] = get_timestamp_32b();
#endif

#ifdef HY4_UNIT_SCALE_ONE
    if constexpr (has_const) {
        if constexpr (has_lanes) {
            volatile tt_l1_ptr uint32_t* page = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_sc));
            volatile tt_l1_ptr uint32_t* lanes =
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_l1 + hy4proj::PARAM_LANES);
            for (uint32_t r = 0; r < ROWS; ++r) {
                for (uint32_t l = 0; l < hy4proj::LANES; ++l) {
#if ROWS == 8
                    page[(8 + r) * 16 + 2 * l] = lanes[r * hy4proj::LANES + l];
#else
                    page[512 + r * 16 + 2 * l] = lanes[r * hy4proj::LANES + l];
#endif
                }
            }
        }
        if constexpr (!stat_tail) {
            cb_push_back(cb_sc, 1);
        }
    }
#else
    if constexpr (has_const) {
        // FP32 [32, 32] page: face 0 row r = scale[r] on all 16 columns; row 8 + r = the lane sums of token row r on
        // the even columns
        volatile tt_l1_ptr uint32_t* page = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(cb_sc));
        volatile tt_l1_ptr uint32_t* scale =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_l1 + hy4proj::PARAM_SCALE);
        volatile tt_l1_ptr uint32_t* lanes =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(meta_l1 + hy4proj::PARAM_LANES);
        for (uint32_t r = 0; r < ROWS; ++r) {
            const uint32_t s = scale[r];
            for (uint32_t c = 0; c < 16; ++c) {
                page[r * 16 + c] = s;
            }
#if ROWS == 8
            if constexpr (stat_tail) {
                continue;  // (rows 8 .. are the head unit's lane sums: its write must find nothing of ours behind it)
            }
            for (uint32_t l = 0; l < hy4proj::LANES; ++l) {
                page[(8 + r) * 16 + 2 * l] = lanes[r * hy4proj::LANES + l];
                page[(8 + r) * 16 + 2 * l + 1] = 0;
            }
#else
            // (16 token rows: the scales fill face 0; the lane sums of token row r are row r of face 2, which starts
            // 512 words into the FP32 page)
            for (uint32_t l = 0; l < hy4proj::LANES; ++l) {
                page[512 + r * 16 + 2 * l] = lanes[r * hy4proj::LANES + l];
                page[512 + r * 16 + 2 * l + 1] = 0;
            }
#endif
        }
        if constexpr (!stat_tail) {
            cb_push_back(cb_sc, 1);
        }
    }
#endif

    bool timed_out = false;
    bool misplaced = false;
    if constexpr (stat_tail) {
        // the matmul starts now; the constant page follows when the head unit's lane sums are in it (the word holds
        // the address they went to). A wait that runs out hands the page over as it is: the program ends.
        cb_push_back(cb_in, in_push);
        timed_out = !hy4proj::wait_ge(&ctr[hy4proj::STAT_CTR], 1);
        misplaced = !timed_out && ctr[hy4proj::STAT_CTR] != get_write_ptr(cb_sc) + hy4proj::STAT_LANE_OFFSET;
        cb_push_back(cb_sc, 1);
    } else {
        if (wait_idx != hy4proj::NO_WAIT) {
            timed_out = !hy4proj::wait_ge(&ctr[wait_idx], wait_need);
        }
        cb_push_back(cb_in, in_push);  // written by the hub's multicast, or by the first-stage units'
    }

    cb_wait_front(cb_out, ct);
    bool send_failed = !hy4proj::write_buf_free();
    if constexpr (stat_head) {
        // the lane sums first: the tail unit's finishing waits for them
        cb_wait_front(cb_stat, 1);
        const uint32_t tail = get_arg_val<uint32_t>(10);
        const uint32_t lane_addr = get_write_ptr(cb_sc) + hy4proj::STAT_LANE_OFFSET;
        // (the word's copy in the scratch: the same place in a 64-byte line as the counter word it goes to)
        constexpr uint32_t word_at = (hy4proj::META_CTR + 4 * hy4proj::STAT_CTR) % 64;
        static_assert(hy4proj::META_SCRATCH % 64 == 0 && word_at >= 8, "the scratch's first words are the reports'");
        volatile tt_l1_ptr uint32_t* word = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch + word_at);
        word[0] = lane_addr;
        if (!send_failed) {
            noc_async_write(
                get_read_ptr(cb_stat), get_noc_addr(tail & 0xFFFF, tail >> 16, lane_addr), hy4proj::STAT_LANE_BYTES);
            noc_async_write(
                scratch + word_at,
                get_noc_addr(tail & 0xFFFF, tail >> 16, meta_l1 + hy4proj::META_CTR + 4 * hy4proj::STAT_CTR),
                4);
        }
        cb_pop_front(cb_stat, 1);
    }
    if constexpr (dst_act) {
        const uint32_t act_l1 = get_write_ptr(cb_act);  // the same address on every core
        const uint32_t consumers = get_arg_val<uint32_t>(9);
        if (!send_failed && consumers != 0) {
            for (uint32_t i = 0; i < consumers; ++i) {
                const uint32_t core = get_arg_val<uint32_t>(10 + i);
                noc_async_write(
                    get_read_ptr(cb_out),
                    get_noc_addr(core & 0xFFFF, core >> 16, act_l1 + out_tile0 * hy4proj::ROW_TILE_BYTES),
                    out_bytes);
            }
            send_failed = !hy4proj::writes_flushed();
            for (uint32_t i = 0; !send_failed && i < consumers; ++i) {
                const uint32_t core = get_arg_val<uint32_t>(10 + i);
                noc_semaphore_inc(
                    get_noc_addr(core & 0xFFFF, core >> 16, meta_l1 + hy4proj::META_CTR + 4 * ctr_idx), 1);
            }
        } else if (!send_failed) {
            send_failed = !hy4proj::grid_mcast_write(
                              get_read_ptr(cb_out),
                              mc_x0,
                              mc_y0,
                              mc_x1,
                              mc_y1,
                              act_l1 + out_tile0 * hy4proj::ROW_TILE_BYTES,
                              out_bytes,
                              mc_dests) ||
                          !hy4proj::writes_flushed() ||
                          !hy4proj::grid_mcast_inc(
                              mc_x0, mc_y0, mc_x1, mc_y1, meta_l1 + hy4proj::META_CTR + 4 * ctr_idx, mc_dests);
        }
    } else {
#ifdef HY4_OUT_SPLIT
        // HY4_OUT_SPLIT (16 rows; the define's value: the bytes of an 8-row payload): the hub's output buffer holds
        // two 8-row payloads, rows 0..7 and rows 8..15, each as [8, 32] row tiles, instead of [16, 32] tiles: the
        // layer program's two sites take F apart by row block (fused/layer_attn AttnLayer at 16 rows; fused/moe
        // down_writer.cpp does the same for the MLP half). A [16, 32] tile is two [16, 16] faces of 512 B whose
        // first half is rows 0..7: its four half faces go to their places, 256 B each.
        static_assert(ROWS == 16, "HY4_OUT_SPLIT: 16 token rows");
        if (!send_failed) {
            constexpr uint32_t HALF_FACE = hy4proj::ROW_TILE_BYTES / 4;
            const uint32_t src = get_read_ptr(cb_out);
            for (uint32_t i = 0; i < ct; ++i) {
                for (uint32_t piece = 0; piece < 4; ++piece) {  // (face, row block)
                    const uint32_t face = piece >> 1, block = piece & 1u;
                    noc_async_write(
                        src + i * hy4proj::ROW_TILE_BYTES + piece * HALF_FACE,
                        get_noc_addr(
                            hub_x,
                            hub_y,
                            out_addr + block * HY4_OUT_SPLIT + (out_tile0 + i) * 2 * HALF_FACE + face * HALF_FACE),
                        HALF_FACE);
                }
            }
            send_failed = !hy4proj::writes_flushed() || !hy4proj::atomic_buf_free();
        }
#else
        if (!send_failed) {
            noc_async_write(
                get_read_ptr(cb_out),
                get_noc_addr(hub_x, hub_y, out_addr + out_tile0 * hy4proj::ROW_TILE_BYTES),
                out_bytes);
            send_failed = !hy4proj::writes_flushed() || !hy4proj::atomic_buf_free();
        }
#endif
        // the consumer of the output buffer (the cross-chip step's sender) counts the units here: a word of the
        // hub's go tensor (1, or 1 + the unit's done group), which the hub zeroes at its start
        if (!send_failed) {
            noc_semaphore_inc(get_noc_addr(hub_x, hub_y, go_addr + 4 * done_word), 1);
        }
    }
    cb_pop_front(cb_out, ct);

    if constexpr (fin == hy4proj::FIN_STAT || stat_tail) {
        cb_wait_front(cb_stat, 1);
        if (!send_failed && hy4proj::write_buf_free()) {
            noc_async_write(get_read_ptr(cb_stat), get_noc_addr(hub_x, hub_y, stat_addr), hy4proj::ROW_TILE_BYTES_F32);
            send_failed = !hy4proj::writes_flushed();
        } else {
            send_failed = true;
        }
        cb_pop_front(cb_stat, 1);
    }
    send_failed = !hy4proj::atomics_flushed() || send_failed;
#ifdef HY4_RD_STAMP
    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(HY4_RD_STAMP)[3] = get_timestamp_32b();
#endif
#ifdef HY4_TIMING
    hy4proj::report_timing(hub_x, hub_y, status_addr, 0, hy4proj::now() - t0, scratch);
#endif
    if (timed_out || send_failed || misplaced) {
        hy4proj::report(hub_x, hub_y, status_addr, hy4proj::ST_UNIT, send_failed ? 3 : (misplaced ? 4 : 2), scratch);
    }
}
