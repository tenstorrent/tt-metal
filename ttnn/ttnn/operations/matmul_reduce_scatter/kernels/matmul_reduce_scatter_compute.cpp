// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// matmul_reduce_scatter — matmul-core compute.
//
// Per slot (one stripe piece, block_m x block_n output tiles, K = Kt):
//   matmul : DEST-resident K accumulation per tile-row. The data movement delivers A / W in kb-tile K-blocks (cb_act,
//            cb_wgt); the compute takes them in windows of `win` blocks: each tile-row's 1 x block_n subblock is held
//            in fp32 DEST across the whole window (row 0 fronts the window's blocks as they land, the later rows reuse
//            them) and packed once per window into cb_sum (fp32; packer L1-acc from the second window on).
//   combine: role START: cast cb_sum -> cb_item (bf16)                 [eltwise copy helper]
//            role RELAY: cb_sum + relay arrival -> cb_item             [add_bias_bcast_rows<Elementwise>]
//            role OWN  : cb_sum + fwd arrival -> cb_sum2, + bwd arrival -> cb_item
//   row hand-off (Perf 2, row_handoff): the combine runs one tile-row at a time, each row right after its
//            last-window pack and before the next row's last-window pass (the matmul is re-initialised after each
//            early combine, ~0.07 us). The writer hands each row to its port (or writes it to DRAM: own slot) as it
//            lands, so a slot's first fabric bytes leave about half a window earlier and the own row 0's DRAM write
//            overlaps row 1's pass. Arrivals are consumed per row: relay [row], own [fwd row | bwd row].
//            Measured (glm53_dense_ffn_down, harness fastest / slowest us): 115.49 / 129.97 -> 113.19 / 123.95;
//            NODM 105.02 / 116.79 -> 102.60 / 112.43; NOFABRIC 114.76 / 115.96 -> 113.15 / 114.27.
// slot 0 shape (Perf 2, slot0_shape): slot 0 is the only slot whose A / W feed is slower than the compute (A and W share
//            the DRAM; first data ~4.4 us after the start, then a K-block every ~2.9 us). Its DEST windows ramp up
//            (K-blocks 1, 1, 2, 2, 3, 3, .., capped at `win`, the last the remainder): with 1-block windows row 1
//            follows each block as soon as it lands instead of waiting behind a row-0 pass that stalls on the feed,
//            and the larger later windows (the compute is behind the feed by then) amortize the packs. A single
//            tile-row (block_m 1) has nothing to fill the waits with: windows of `win` there. The first K-block arrives
//            in s0_split units of kb / s0_split K-tiles (A unit-major inside the block, W the unit's K rows), so the
//            compute starts on half a block; every slot runs block 0 as s0_split calls of kb / s0_split steps (the
//            same per-tile accumulation order, bit for bit).
//            Lean window boundary: cb_sum (one item) is reserved once per slot and every window packs its rows at
//            their own tiles (out-of-order index), so windows no longer push / pop it (the unpacker used to wait
//            ~0.6 us per window for the packer); the last window pushes row by row for the combine.
//            Measured (glm53_dense_ffn_down, harness fastest / slowest us, 2 runs each): 110.46 / 122.34, 110.38 /
//            121.51 -> 107.13 / 116.04, 107.12 / 118.78; NOFABRIC 110.12 / 111.66 -> 106.94 / 108.40; busiest core:
//            slot 0 34.2 -> 31.1 us (first data 4.4 -> 2.6 us, compute after the last unit landed 8.6 -> 5.8 us).
// Every cross-device addition happens in fp32 DEST (fp32_dest_acc_en) before the final bf16 pack.
//
// RAW LLK (helper bypass, measured — keep it): compute_kernel_lib::matmul_block ties the DEST accumulate window to the
// cb_wgt wait/pop granularity (one fronted K-block = one acquire -> kb FMAs -> fp32 L1-acc spill of every subblock),
// cannot hold a subblock in DEST across several fronted K-blocks, cannot address a W block that wraps the cb_wgt ring,
// and has no matmul_block_k / row-MOP path. Perf 1 (glm53_dense_ffn_down, kb 12): helper 117.3 us vs this loop
// 98.3 us on the 5-wide bench core (bit-identical output); op matmul alone (MRS_ABL=NOFABRIC,NODM) 121.2 -> 102.2 us.
// Row MOP (matmul_block_k<true>): Blackhole only (a build error elsewhere), documented bit-identical to the per-tile
// MOP; other architectures run the same loop with row_mop = false.
// Raw call (helper-owned prerequisite, not a substitution): pack_reconfig_l1_acc(0) before the combine — the combine
// helpers document the L1_ACC disable as the caller's job (kernel_lib/bias_add_helpers.hpp:103).
// add_bias_bcast_rows<Elementwise> is called once per tile-row (bias_offset = row * block_n): its bias index walks
// columns only (kernel_lib/bias_add_helpers.inl:141), so a multi-row item needs one call per row.

#include <cstdint>
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/pack.h"
#include "api/compute/matmul.h"
#include "api/compute/reconfig_data_format.h"
#include "ttnn/cpp/ttnn/kernel_lib/bias_add_helpers.hpp"
#include "ttnn/cpp/ttnn/kernel_lib/eltwise/api/convenience.hpp"
// Stage zones (permanent): compiled in when the host sets MRS_ZONES=1 (per-stage breakdown runs). Off by default:
// at this granularity (per K-block, per item) they overflow the device profiler's per-RISC buffer under the
// perf_measure protocol (600 calls per read), which then drops programs.
#if defined(MRS_ZONES)
#if __has_include("ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp")
#include "ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp"
#endif
#ifndef MaybeDeviceZoneScope
#include <api/debug/kernel_profiler.hpp>
#define MaybeDeviceZoneScope(name) DeviceZoneScopedN(name)
#endif
#else
#define MaybeDeviceZoneScope(name)
#endif

namespace ckl = compute_kernel_lib;

#if defined(ARCH_BLACKHOLE)
constexpr bool kRowMop = true;
#else
constexpr bool kRowMop = false;  // carve-out: the row MOP is inexpressible off Blackhole
#endif

void kernel_main() {
    constexpr uint32_t cb_act = get_compile_time_arg_val(0);
    constexpr uint32_t cb_wgt = get_compile_time_arg_val(1);
    constexpr uint32_t cb_item = get_compile_time_arg_val(2);
    constexpr uint32_t cb_sum = get_compile_time_arg_val(3);
    constexpr uint32_t cb_sum2 = get_compile_time_arg_val(4);
    constexpr uint32_t cb_recv = get_compile_time_arg_val(5);
    constexpr uint32_t block_m = get_compile_time_arg_val(6);
    constexpr uint32_t block_n = get_compile_time_arg_val(7);
    constexpr uint32_t kb = get_compile_time_arg_val(8);
    constexpr uint32_t num_kblocks = get_compile_time_arg_val(9);
    constexpr uint32_t num_slots = get_compile_time_arg_val(10);
    constexpr uint32_t win = get_compile_time_arg_val(11);        // K-blocks per DEST window
    constexpr uint32_t wgt_depth = get_compile_time_arg_val(12);  // K-blocks cb_wgt holds
    constexpr uint32_t s0_split = get_compile_time_arg_val(13);   // units of slot 0's first K-block
    constexpr uint32_t item_tiles = block_m * block_n;
    constexpr uint32_t at = block_m * kb;  // A tiles per K-block ([i][k])
    constexpr uint32_t bt = kb * block_n;  // W tiles per K-block ([k][n])
    constexpr uint32_t nwin = num_kblocks / win;
    constexpr uint32_t ROLE_START = 0, ROLE_RELAY = 1;
    static_assert(num_kblocks % win == 0, "the DEST window must divide the K-blocks of a slot");
    static_assert(win == 1 || win + 2 <= wgt_depth, "cb_wgt must hold the window plus the W read / multicast pipeline");
    static_assert(block_n <= 8, "1 x block_n subblock in fp32 full-sync DEST (8 tiles)");
    static_assert(s0_split >= 1 && kb % s0_split == 0, "slot 0's first K-block splits into whole K-tile units");
    // slot 0's DEST windows (K-blocks): 1, 1, 2, 2, 3, 3, .. capped at win, the last the remainder; block_m 1: win
    struct Windows {
        uint32_t n;
        uint32_t size[num_kblocks];
    };
    constexpr Windows s0_win = [] {
        Windows r{};
        for (uint32_t b = 0, i = 0; b < num_kblocks; ++i) {
            uint32_t sz = block_m < 2 ? win : 1 + i / 2;
            sz = sz < win ? sz : win;
            sz = sz < num_kblocks - b ? sz : num_kblocks - b;
            r.size[r.n++] = sz;
            b += sz;
        }
        return r;
    }();

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_act, cb_wgt, cb_item);

    DataflowBuffer item_buf(cb_item), sum_buf(cb_sum), sum2_buf(cb_sum2), recv_buf(cb_recv);
    constexpr auto row_shape = ckl::BiasAddShape::of(1, 1, 1, block_n);

    auto mm_init = [&]() {
        reconfig_data_format(cb_wgt, cb_act);  // srcA <- in1 (W), srcB <- in0 (A)
        ckernel::matmul_block_init<kRowMop>(cb_act, cb_wgt, false, block_n, 1, kb);
        pack_reconfig_data_format(cb_sum);
    };
    // one tile-row: cb_sum's front block_n tiles (+ this row's arrivals) -> cb_item (+block_n). Every arrival is
    // added in fp32 DEST; the per-tile math and order are those of the per-item combine (bit-identical output).
    auto combine_row = [&](uint32_t role) {
        MaybeDeviceZoneScope("combine");
        pack_reconfig_l1_acc(0);
        if (role == ROLE_START) {
            ckl::copy<ckl::input(cb_sum), ckl::output(cb_item)>(ckl::IterationShape::tiles(block_n), sum_buf, item_buf);
        } else if (role == ROLE_RELAY) {
            recv_buf.wait_front(block_n);
            ckl::add_bias_bcast_rows<ckl::BiasBroadcast::Elementwise>(sum_buf, recv_buf, item_buf, row_shape, {}, 0);
            recv_buf.pop_front(block_n);
        } else {
            recv_buf.wait_front(2 * block_n);  // [fwd row | bwd row]
            ckl::add_bias_bcast_rows<ckl::BiasBroadcast::Elementwise>(sum_buf, recv_buf, sum2_buf, row_shape, {}, 0);
            ckl::add_bias_bcast_rows<ckl::BiasBroadcast::Elementwise>(
                sum2_buf, recv_buf, item_buf, row_shape, {}, block_n);
            recv_buf.pop_front(2 * block_n);
        }
    };

    uint32_t wpos = 0;  // cb_wgt K-blocks consumed so far: the read pointer sits at block slot wpos % wgt_depth
    for (uint32_t slot = 0; slot < num_slots; ++slot) {
        const uint32_t role = get_arg_val<uint32_t>(slot);
        MaybeDeviceZoneScope("mm");
        mm_init();
        const uint32_t nw = slot == 0 ? s0_win.n : nwin;
        uint32_t b0 = 0;  // the window's first K-block
        for (uint32_t w = 0; w < nw; ++w) {
            const uint32_t wsz = slot == 0 ? s0_win.size[w] : win;
            const uint32_t rd = wpos % wgt_depth;
            const bool last = w + 1 == nw;
            for (uint32_t row = 0; row < block_m; ++row) {
                tile_regs_acquire();
                for (uint32_t j = 0; j < wsz; ++j) {
                    // block j of the window, addressed from the read pointer (wraps the ring: uint32 arithmetic);
                    // block 0 of the slot goes as sp units of ks K-tiles (A: [unit][row][ks], W: the unit's K rows)
                    const int32_t off_blocks = (int32_t)((wpos + j) % wgt_depth) - (int32_t)rd;
                    const uint32_t sp = b0 + j == 0 ? s0_split : 1;
                    const uint32_t ks = kb / sp;
                    for (uint32_t h = 0; h < sp; ++h) {
                        if (row == 0) {
                            // unpack-thread starvation on the A / W feed (the only thread that waits on tiles)
                            MaybeDeviceZoneScope("mm-wait");
                            cb_wait_front(cb_act, j * at + (h + 1) * (at / sp));
                            cb_wait_front(cb_wgt, j * bt + (h + 1) * (bt / sp));
                        }
#if !defined(MRS_ABL_SKIPMM)  // perf-only ablation: no unpack / FMA, all CB traffic and packs kept
                        ckernel::matmul_block_k<kRowMop>(
                            cb_act, cb_wgt, j * at + h * (at / sp) + row * ks,
                            (uint32_t)(off_blocks * (int32_t)bt) + h * (bt / sp), 0, false, block_n, 1, kb, ks,
                            block_n);
#else
                        (void)off_blocks;
#endif
                    }
                }
                tile_regs_commit();
                // lean window boundary: the slot's item is reserved once (cb_sum holds exactly one item) and each
                // window packs row `row` at its own tiles (out-of-order index from the write pointer); only the last
                // window pushes, row by row (after r pushes, row r sits at index 0)
                if (w == 0 && row == 0) {
                    cb_reserve_back(cb_sum, item_tiles);
                }
                tile_regs_wait();
                pack_reconfig_l1_acc(w == 0 ? 0 : 1);
                const uint32_t ro = last ? 0 : row * block_n;
                for (uint32_t t = 0; t < block_n; ++t) {
                    pack_tile<true>(t, cb_sum, ro + t);
                }
                tile_regs_release();
                if (last) {
                    cb_push_back(cb_sum, block_n);
                    if (row + 1 == block_m) {
                        // the window's A / W blocks are done: free them before the last combine (the writer re-pushes
                        // the resident A for the next slot as soon as the last row lands)
                        cb_pop_front(cb_act, wsz * at);
                        cb_pop_front(cb_wgt, wsz * bt);
                    }
                    // the row is final: its block_n tiles are cb_sum's front (earlier rows already consumed), and the
                    // next row's L1-acc pack lands on that row's own tiles (cb_sum holds exactly one item)
                    combine_row(role);
                    if (row + 1 < block_m) {
                        mm_init();
                    }
                }
            }
            if (!last) {
                cb_pop_front(cb_act, wsz * at);
                cb_pop_front(cb_wgt, wsz * bt);
            }
            wpos += wsz;
            b0 += wsz;
        }
    }
}
