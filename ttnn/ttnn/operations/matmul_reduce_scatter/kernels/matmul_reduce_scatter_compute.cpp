// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul-core compute (TRISCs). fp32 DEST, full sync (8 fp32 tiles).
//
// Per step t (0..G-1; owner block chosen by the host) the core's h x w output is cut into C chunks of columns
// (chunk c: wc = split(w, C)[c] columns). Entry e = t * C + c: the chunk's h x wc tiles stay in DEST for the whole of
// K, then, on a relay or owner step (t > 0), the arrived upstream partial of the same chunk (bf16, landed in
// cb_arrival by the fabric) is added into DEST in fp32 (ELWADD with dest accumulation, DEST += 0 + arrival: srcA = a
// zero tile in W's format, srcB = the arrival in A's format, so neither source changes format and the partial never
// leaves DEST), and the chunk is packed bf16 into cb_out (the writer hands it to the port, or stores the owner block).
// Measured (perf_experiments/step_transition, Perf 2, 1x4 Galaxy ring, HiFi4): the previous DEST_TO_SRCA add (DEST ->
// srcA at tf32 width, two format round trips) cost 0.34 us per step on every core's chain; this add 0.23 us; whole op
// fastest chip -0.42..-0.49 us; the add is exact in fp32 (rel RMS 0.002719 -> 0.002645).
// The step's A rows (h x Kt) stay in cb_act for all C chunks; W (Kt x w) is resident for the whole call, laid out
// chunk-major ([chunk][k][wc]) so that in step 0 chunk 0 starts as soon as its columns' K-rows have arrived.
// Step 0 waits for W and multiplies ROUND BY ROUND (k_rows = Kt / w_rounds K-rows per W multicast round), not per
// K-window: after the last W round lands only one round's matmul is left (Perf 2, perf_experiments/combo2: fastest
// chip -0.48 us on top of the round's other changes; same K order, bit-identical).
//
// RAW LLK — helper bypass (do NOT "fix" back to compute_kernel_lib::matmul_block):
//  * compute_kernel_lib::matmul_block (ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.inl:307, tile_regs_acquire
//    inside the K-block loop) acquires and packs DEST per (K-block, subblock): a subblock cannot stay in DEST across
//    K-blocks; every K-block would spill/reload (or L1-accumulate) the partial, and its last-block reload passes the
//    fp32 partial through srcA. Here the whole K accumulates in DEST once, the A rows are re-read by every chunk
//    without being popped, and W (never popped between steps) is waited progressively in step 0.
//  * The arrival add runs on a DEST the matmul already filled, without acquiring or packing: the eltwise helpers
//    (compute_kernel_lib::add / eltwise_chain, kernel_lib/eltwise/api/convenience.hpp) own the DEST lifecycle
//    (acquire, op, pack, release per tile batch) and cannot accumulate onto a caller-held DEST; the add uses the
//    compute API (add_init(.., acc_to_dest = true) / add_tiles), no raw LLK.
//
// STEP-0 FILL (Perf 2, perf_experiments/step0_fill): step 0 waits for W round by round (DRAM-bound feed), while DEST
// (8 fp32 tiles, full sync) holds only h x w of the step's tiles. The spare DEST tiles take STEP 2's first p columns:
// after step 0's round r the core multiplies step 2's A rows of round r - fill_lag by W's first p columns of those
// K-rows into DEST[h w ..] (a second matmul_block_k, ct = p). Step 2's A rows cost no DRAM read: with G = 4 the forward
// half's step-2 owner block is the backward half's step-0 block and vice versa, and the writer forwards each step-0
// window to the other half's row (writer kernel head). At the end of step 0 the h x p partials are packed in fp32 to
// cb_park (exact); step 2 multiplies the other w - p columns over the whole K, then reloads the parked partials into
// DEST (unpack-to-dest fp32, exact: cb_park is UnpackToDestFp32), multiplies the p columns over the K-rows the fill
// did not reach (none when it covered all of K), and adds the arrival as every step. Each output tile accumulates K
// in order in fp32 DEST: bit-identical to the plain path.
// Measured on the 1x4 Galaxy ring (fastest / slowest chip, us, same session): 90.26 / 99.54 -> 85.79 / 95.59 (fill of
// all 8 W rounds, lag 0, p = 2); step 2 17.5 -> ~13.7 us; the step-1 A windows now land before step 1 (no A waits).
// Filling step 1 instead (its A rows read from DRAM during step 0) measured flat (89.7): the W feed is DRAM-bound, and
// the extra A reads delayed it by as much as the fill saved.
// fill_cols == 0 (no spare DEST: h w_max = 8, or G != 4, or C > 1, or too little matmul per step: the descriptor's
// FILL_MIN_STEP_WORK carve-out, a measured regression where the chain after step 0 is transport-bound): the plain
// path.
// The switch between ct = w and ct = p inside one DEST section reprograms only the math row MOP (raw LLK
// matmul_configure_mop): the unpack MOP, the address mods and the replay buffer do not depend on ct while ct >= rt,
// and the full matmul_block_init re-runs the unpack init, whose MOP sync drains the unpacker behind the math thread
// (measured 1.23 -> ~0.95 us per fill round).

#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/cb_api.h"
#include "api/compute/reg_api.h"
#include "api/compute/tile_move_copy.h"
#include "ttnn/ttnn/operations/matmul_reduce_scatter/kernels/zones.hpp"

void kernel_main() {
    constexpr uint32_t cb_act = get_compile_time_arg_val(0);
    constexpr uint32_t cb_weight = get_compile_time_arg_val(1);
    constexpr uint32_t cb_arrival = get_compile_time_arg_val(2);
    constexpr uint32_t cb_out = get_compile_time_arg_val(3);
    constexpr uint32_t cb_zero = get_compile_time_arg_val(4);  // one zero tile in W's format: srcA of the arrival add
    constexpr uint32_t kb = get_compile_time_arg_val(5);
    constexpr uint32_t nkb = get_compile_time_arg_val(6);
    constexpr uint32_t chunk_slot = get_compile_time_arg_val(7);  // tiles per chunk slot (cb_out, cb_arrival)
    constexpr uint32_t num_steps = get_compile_time_arg_val(8);
    // Blackhole row MOP: one MOP per inner-dimension step (bit-identical to the per-tile MOP).
    constexpr bool row_mop = get_compile_time_arg_val(9) != 0;
    constexpr uint32_t C = get_compile_time_arg_val(10);  // chunks per core per step
    // K-rows per W multicast round (Kt / w_rounds; divides kb). Step 0 waits for W and multiplies round by round, so
    // after the last W round lands only one round's matmul is left (not a whole K-window's).
    constexpr uint32_t k_rows = get_compile_time_arg_val(11);
    static_assert(kb % k_rows == 0, "a W round must not straddle a K-window");
    constexpr uint32_t Kt = kb * nkb;
    // step-0 fill (head comment)
    constexpr uint32_t fill_cols = get_compile_time_arg_val(12);    // p: the filled step's columns accumulated in step 0
    constexpr uint32_t fill_lag = get_compile_time_arg_val(13);     // the fill of round j runs at step-0 round j + lag
    constexpr uint32_t fill_rounds = get_compile_time_arg_val(14);  // F: rounds (of k_rows K-rows) filled in step 0
    constexpr uint32_t cb_park = get_compile_time_arg_val(15);      // fp32 partials, step 0 -> filled step (UnpackToDestFp32)
    constexpr uint32_t cb_fill_tok = get_compile_time_arg_val(16);  // one page per fill A window landed in step 0
    // The step whose first p columns step 0 fills (2: its A rows are the other ring half's step-0 rows, head comment).
    constexpr uint32_t fill_step = get_compile_time_arg_val(17);
    constexpr uint32_t w_rounds = Kt / k_rows;
    constexpr uint32_t rpw = kb / k_rows;  // W rounds per K-window
    constexpr bool fill = fill_cols > 0 && fill_rounds > 0 && C == 1 && num_steps > 1;
    static_assert(!fill || fill_lag + fill_rounds <= w_rounds, "a fill round must run inside step 0");
    static_assert(!fill || (fill_step >= 1 && fill_step < num_steps), "the filled step follows step 0");

    const uint32_t h = get_arg_val<uint32_t>(0);
    const uint32_t w = get_arg_val<uint32_t>(1);
    const uint32_t a_window = h * kb;

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act, cb_weight, cb_out);

    // ct switch inside one DEST section (head comment): math row MOP only.
    auto mm_switch = [&](uint32_t ct) {
        MATH((matmul_configure_mop<MATH_FIDELITY, matmul_runs_row_mop<MM_THROTTLE, row_mop>()>(ct, h)));
    };
    const uint32_t p = fill ? fill_cols : 0;
    const uint32_t hw = h * w;
    // DEST tile of output (row i, column j) at the filled step: the reloaded h x p block first, then the
    // h x (w - p) block of the other columns (each matmul block is row-major in DEST).
    auto dst_fill_step = [&](uint32_t i, uint32_t j) { return j < p ? i * p + j : h * p + i * (w - p) + (j - p); };

    for (uint32_t t = 0; t < num_steps; ++t) {
        if constexpr (fill) {
            if (t == 0) {
                // ---- step 0 with the fill: DEST[0, hw) = step 0, DEST[hw, hw + h p) = the filled step's first p columns ----
                tile_regs_acquire();
                {
                    MaybeDeviceZoneScope("MM_CHUNK");
                    ckernel::matmul_block_init<row_mop>(cb_act, cb_weight, false, w, h, kb);
                    for (uint32_t r = 0; r < w_rounds; ++r) {
                        const uint32_t kblk = r / rpw, k0 = (r % rpw) * k_rows;
                        {
                            MaybeDeviceZoneScope("MM_WAIT_IN");
                            if (k0 == 0) {
                                cb_wait_front(cb_act, (kblk + 1) * a_window);
                            }
                            cb_wait_front(cb_weight, (r + 1) * k_rows * w);
                        }
                        if constexpr (!kAblateMatmul) ckernel::matmul_block_k<row_mop>(
                            cb_act, cb_weight, kblk * a_window + k0, r * k_rows * w, 0, false, w, h, kb, k_rows, w);
                        if (r >= fill_lag && r - fill_lag < fill_rounds) {
                            MaybeDeviceZoneScope("MM_FILL");
                            const uint32_t j = r - fill_lag;  // the filled step's round
                            const uint32_t gj = j / rpw, kj0 = (j % rpw) * k_rows;
                            if (kj0 == 0) {
                                MaybeDeviceZoneScope("MM_FILL_WAIT");
                                cb_wait_front(cb_fill_tok, gj + 1);  // the filled step's A window gj has landed
                            }
                            mm_switch(p);
                            if constexpr (!kAblateMatmul) ckernel::matmul_block_k<row_mop>(
                                cb_act,
                                cb_weight,
                                fill_step * h * Kt + gj * a_window + kj0 /*the filled step's rows in cb_act*/,
                                j * k_rows * w /*W columns 0 .. p-1 of the round's K-rows*/,
                                hw /*idst: the spare DEST tiles*/,
                                false,
                                p,
                                h,
                                kb,
                                k_rows,
                                w);
                            mm_switch(w);
                        }
                    }
                }
                tile_regs_commit();
                {
                    MaybeDeviceZoneScope("MM_WAIT_OUTSPACE");
                    cb_reserve_back(cb_out, chunk_slot);
                    cb_reserve_back(cb_park, h * p);
                }
                tile_regs_wait();
                {
                    MaybeDeviceZoneScope("MM_PACK");
                    for (uint32_t i = 0; i < hw; ++i) {
                        pack_tile(i, cb_out);
                    }
                    cb_push_back(cb_out, chunk_slot);  // the handoff starts before the park pack
                    pack_reconfig_data_format(cb_out, cb_park);
                    for (uint32_t i = 0; i < h * p; ++i) {
                        pack_tile(hw + i, cb_park);  // fp32 DEST -> fp32 L1: exact
                    }
                    pack_reconfig_data_format(cb_park, cb_out);
                    tile_regs_release();
                    cb_push_back(cb_park, h * p);
                }
                cb_pop_front(cb_fill_tok, (fill_rounds + rpw - 1) / rpw);  // every early window's token
                cb_pop_front(cb_act, h * Kt);
                continue;
            }
            if (t == fill_step) {
                // ---- the filled step: reload the parked partials, then the rest of the step ----
                tile_regs_acquire();
                {
                    MaybeDeviceZoneScope("MM_CHUNK");
                    // The parked K-rows [0, k_done) of the p columns are reloaded after the w - p columns' matmul (the
                    // park has long been packed by then, so the unpacker does not wait for step 0's pack) and before
                    // the p columns' remaining K-rows accumulate (same K order as the plain path).
                    if (w > p) {
                        if (fill_step == 1) {
                            mm_switch(w - p);  // the matmul is configured from step 0 (ct = w)
                        } else {
                            ckernel::matmul_block_init<row_mop>(cb_act, cb_weight, false, w - p, h, kb);  // after an add
                        }
                    }
                    for (uint32_t kblk = 0; kblk < nkb; ++kblk) {
                        {
                            MaybeDeviceZoneScope("MM_WAIT_IN");
                            cb_wait_front(cb_act, (kblk + 1) * a_window);
                        }
                        if (w > p) {
                            if constexpr (!kAblateMatmul) ckernel::matmul_block_k<row_mop>(
                                cb_act, cb_weight, kblk * a_window, kblk * kb * w + p, h * p, false, w - p, h, kb, kb, w);
                        }
                    }
                    constexpr uint32_t k_done = fill_rounds * k_rows;  // K-rows the fill already accumulated
                    {
                        MaybeDeviceZoneScope("MM_RELOAD");
                        cb_wait_front(cb_park, h * p);
                        reconfig_data_format_srca(cb_weight, cb_park);
                        copy_init(cb_park);
                        for (uint32_t i = 0; i < h * p; ++i) {
                            copy_tile(cb_park, i, i);  // unpack-to-dest fp32: exact
                        }
                        cb_pop_front(cb_park, h * p);
                        reconfig_data_format_srca(cb_park, cb_weight);
                    }
                    if constexpr (k_done < Kt) {
                        ckernel::matmul_block_init<row_mop>(cb_act, cb_weight, false, p, h, kb);
                        for (uint32_t kblk = k_done / kb; kblk < nkb; ++kblk) {
                            const uint32_t k_start = (kblk * kb > k_done) ? kblk * kb : k_done;
                            if constexpr (!kAblateMatmul) ckernel::matmul_block_k<row_mop>(
                                cb_act, cb_weight, kblk * a_window + (k_start - kblk * kb), k_start * w, 0, false, p,
                                h, kb, (kblk + 1) * kb - k_start, w);
                        }
                    }
                }
                {
                    MaybeDeviceZoneScope("MM_ADD_ARRIVAL");
                    {
                        MaybeDeviceZoneScope("MM_WAIT_ARR");
                        cb_wait_front(cb_arrival, chunk_slot);
                    }
                    cb_wait_front(cb_zero, 1);  // (already waited for when step 1 is a plain step: idempotent)
                    reconfig_data_format_srcb(cb_act, cb_arrival);
                    add_init(cb_zero, cb_arrival, true /*acc_to_dest*/);
                    for (uint32_t i = 0; i < h; ++i) {
                        for (uint32_t j = 0; j < w; ++j) {
                            if constexpr (!kAblateAdd) {
                                add_tiles(cb_zero, cb_arrival, 0, i * w + j, dst_fill_step(i, j));
                            }
                        }
                    }
                    cb_pop_front(cb_arrival, chunk_slot);
                }
                tile_regs_commit();
                reconfig_data_format_srcb(cb_arrival, cb_act);
                {
                    MaybeDeviceZoneScope("MM_WAIT_OUTSPACE");
                    cb_reserve_back(cb_out, chunk_slot);
                }
                tile_regs_wait();
                {
                    MaybeDeviceZoneScope("MM_PACK");
                    for (uint32_t i = 0; i < h; ++i) {
                        for (uint32_t j = 0; j < w; ++j) {
                            pack_tile(dst_fill_step(i, j), cb_out);  // output order: row-major h x w
                        }
                    }
                    tile_regs_release();
                    cb_push_back(cb_out, chunk_slot);
                }
                cb_pop_front(cb_act, h * Kt);
                continue;
            }
        }
        uint32_t w_off = 0;  // chunk c's first tile in the chunk-major W layout
        for (uint32_t c = 0; c < C; ++c) {
            const uint32_t wc = w / C + (c < w % C ? 1 : 0);
            const uint32_t out_tiles = h * wc;
            ckernel::matmul_block_init<row_mop>(cb_act, cb_weight, false, wc, h, kb);
            tile_regs_acquire();
            {
                MaybeDeviceZoneScope("MM_CHUNK");
                // step 0: W arrives round by round (k_rows K-rows each): multiply each round as it lands; later
                // steps: whole K-windows (W resident).
                const uint32_t k_step = (t == 0) ? k_rows : kb;
                for (uint32_t kblk = 0; kblk < nkb; ++kblk) {
                    for (uint32_t k0 = 0; k0 < kb; k0 += k_step) {
                        {
                            MaybeDeviceZoneScope("MM_WAIT_IN");  // unpack: starved on A / W (wait only, no work)
                            if (c == 0 && k0 == 0) {
                                cb_wait_front(cb_act, (kblk + 1) * a_window);  // the step's A rows, window by window
                            }
                            if (t == 0) {
                                // resident W, arriving in order, round by round
                                cb_wait_front(cb_weight, w_off + (kblk * kb + k0 + k_step) * wc);
                            }
                        }
                        if constexpr (!kAblateMatmul) ckernel::matmul_block_k<row_mop>(
                            cb_act,
                            cb_weight,
                            kblk * a_window + k0 /*in0_tile_index: window kblk, h rows of kb tiles, from K-row k0*/,
                            w_off + (kblk * kb + k0) * wc /*in1_tile_index*/,
                            0 /*idst*/,
                            false /*transpose*/,
                            wc /*ct_dim*/,
                            h /*rt_dim*/,
                            kb /*kt_dim: in0 row stride inside a window*/,
                            k_step /*k_steps*/,
                            wc /*in1_k_stride*/);
                    }
                }
            }
            if (t > 0) {
                MaybeDeviceZoneScope("MM_ADD_ARRIVAL");
                {
                    MaybeDeviceZoneScope("MM_WAIT_ARR");  // unpack: the writer has not pushed the landed partial yet
                    cb_wait_front(cb_arrival, chunk_slot);
                }
                if (t == 1 && c == 0) {
                    cb_wait_front(cb_zero, 1);  // pushed once by the reader, popped at the end
                }
                // DEST[i] += 0 + arrival_i: srcA = the zero tile (W's format, as the matmul left srcA), srcB = the
                // arrival (no-op reconfig when it has A's format, as in SUPPORTED); the step's matmul_block_init
                // restores the matmul MOPs.
                reconfig_data_format_srcb(cb_act, cb_arrival);
                add_init(cb_zero, cb_arrival, true /*acc_to_dest*/);
                for (uint32_t i = 0; i < out_tiles; ++i) {
                    if constexpr (!kAblateAdd) {
                        add_tiles(cb_zero, cb_arrival, 0, i, i);
                    }
                }
                cb_pop_front(cb_arrival, chunk_slot);
            }
            tile_regs_commit();
            if (t > 0) {
                reconfig_data_format_srcb(cb_arrival, cb_act);  // after the commit: off the math -> pack handoff
            }
            {
                MaybeDeviceZoneScope("MM_WAIT_OUTSPACE");  // pack: the writer has not freed a cb_out slot
                cb_reserve_back(cb_out, chunk_slot);
            }
            tile_regs_wait();
            {
                MaybeDeviceZoneScope("MM_PACK");  // pack: the chunk's tiles, after math committed DEST
                for (uint32_t i = 0; i < out_tiles; ++i) {
                    pack_tile(i, cb_out);
                }
                tile_regs_release();
                cb_push_back(cb_out, chunk_slot);
            }
            w_off += Kt * wc;
        }
        cb_pop_front(cb_act, h * Kt);
    }
    cb_pop_front(cb_weight, Kt * w);
    if (num_steps > 1) {
        cb_pop_front(cb_zero, 1);
    }
}
