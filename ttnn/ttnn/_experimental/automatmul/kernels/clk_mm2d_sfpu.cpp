// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul clock calibration (_clockcal.py; copy of stream/probes/fp/cp_mm2d.cpp): (outer pass loop, rt 0 active / 1 npass) of automatmul 2D compute: tt-metal's bmm_large_block_zm_fused_bias_activation.cpp reduced to what the 2D path uses
// (one output block per core, no bias / activation / transpose / untilize, batch 1), same compile-time and named
// arguments, so it is a drop-in. AMM_FAST_MM = 1 replaces the per-K-step matmul_block calls with the mm_fast.h row
// loop (one unpack call and one MOP run per subblock row and K-block).
// Spill (several K-blocks): every block's subblock is packed into fp32 partials; with PACKER_L1_ACC the packer adds
// it in L1 from the second block on, and the last block reloads the sum into Dst and packs the bf16 output (as
// tt-metal); without it every block after the first reloads the partials.
// CAL-1 role probe: clk_mm2d.cpp with the SFPU activation epilogue (amm_act.h, silu, form 4 as the op's default) on the
// pack thread: SFPU_ALL 0: the last K block's subblocks (as a fused activation); 1: every block's subblocks (partials
// too: the SFPU busy most of the time; calibrate.cpp sets it from CalibrateOptions::role). The activation's defines are
// written here.
#define AMM_SFPU_ACT 4
#define AMM_ACT_P0 0u
#define AMM_ACT_P1 0u
#define AMM_ACT_P2 0u
#define AMM_ACT_FAST 4
#ifndef SFPU_ALL
#define SFPU_ALL 0
#endif
#include <cstdint>
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/pack.h"
#include "api/debug/kernel_profiler.hpp"
#include "mm_fast.h"
#include "amm_act.h"
#ifndef AMM_FAST_MM
#define AMM_FAST_MM 0
#endif

void kernel_main() {
    if (get_arg_val<uint32_t>(0) == 0) {
        return;
    }
    const uint32_t npass = get_arg_val<uint32_t>(1);  // cp probe: the whole K loop npass times (resident operands)
    constexpr uint32_t in0_block_w = get_compile_time_arg_val(0);
    constexpr uint32_t in0_num_subblocks = get_compile_time_arg_val(1);
    constexpr uint32_t in0_block_num_tiles = get_compile_time_arg_val(2);
    constexpr uint32_t in0_subblock_num_tiles = get_compile_time_arg_val(3);
    constexpr uint32_t in1_num_subblocks = get_compile_time_arg_val(4);
    constexpr uint32_t in1_block_num_tiles = get_compile_time_arg_val(5);
    constexpr uint32_t in1_block_w = get_compile_time_arg_val(6);
    constexpr uint32_t num_blocks = get_compile_time_arg_val(7);
    constexpr uint32_t out_subblock_h = get_compile_time_arg_val(10);
    constexpr uint32_t out_subblock_w = get_compile_time_arg_val(11);
    constexpr uint32_t out_subblock_num_tiles = get_compile_time_arg_val(12);
    constexpr uint32_t out_block_num_tiles = get_compile_time_arg_val(14);
    constexpr uint32_t in0_cb = get_named_compile_time_arg_val("cb_in0");
    constexpr uint32_t in1_cb = get_named_compile_time_arg_val("cb_in1");
    constexpr uint32_t out_cb = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t part_cb = get_named_compile_time_arg_val("cb_intermed0");
    constexpr bool spill = num_blocks > 1;

    amm_act::init();
    compute_kernel_hw_startup<SrcOrder::Reverse>(in0_cb, in1_cb, part_cb);
    matmul_block_init(in0_cb, in1_cb, 0, out_subblock_w, out_subblock_h, in0_block_w);
    // the row loop reuses the activation tile along a subblock row: subblocks at least as wide as tall only (taller ones
    // keep matmul_block, which reuses the weight tile down a column)
    constexpr bool FAST = AMM_FAST_MM && out_subblock_w >= out_subblock_h;
    if constexpr (FAST) {
        MATH((amm::row_mop_init<MATH_FIDELITY, true>(out_subblock_w)));
    }
    for (uint32_t pass = 0; pass < npass; ++pass) {
    bool enable_reload = false;
#if defined FP32_DEST_ACC_EN or defined PACKER_L1_ACC
    if (pass > 0 && spill) {
        pack_reconfig_data_format(part_cb);
    }
#endif
    for (uint32_t block = 0; block < num_blocks; block++) {
        const bool last_out = block == (num_blocks - 1);
        {
            (void)("C_WAIT0");
            cb_wait_front(in0_cb, in0_block_num_tiles);
        }
        {
            (void)("C_WAIT1");
            cb_wait_front(in1_cb, in1_block_num_tiles);
        }
        uint32_t in0_off = 0;
        for (uint32_t sbr = 0; sbr < in0_num_subblocks; sbr++) {
            uint32_t in1_off = 0;
            for (uint32_t sbc = 0; sbc < in1_num_subblocks; sbc++) {
                tile_regs_acquire();
                if (enable_reload) {
                    reconfig_data_format_srca(in1_cb, part_cb);
                    copy_init(part_cb);
                    cb_wait_front(part_cb, out_subblock_num_tiles);
                    copy_block(part_cb, 0, 0, out_subblock_num_tiles);
                    cb_pop_front(part_cb, out_subblock_num_tiles);
                    reconfig_data_format_srca(part_cb, in1_cb);
                    matmul_block_init(in0_cb, in1_cb, 0, out_subblock_w, out_subblock_h, in0_block_w);
                    if constexpr (FAST) {
                        MATH((amm::row_mop_init<MATH_FIDELITY, true>(out_subblock_w)));
                    }
                }
#if defined AMM_SKIP_MM  // experiment: data movement and packing only
#else
                if constexpr (FAST) {
                    (void)("C_MM");
                    for (uint32_t t = 0; t < out_subblock_h; ++t) {
                        UNPACK((amm::unpack_row(
                            in0_cb,
                            in1_cb,
                            in0_off + t * in0_block_w,
                            in1_off,
                            out_subblock_w,
                            in0_block_w,
                            in1_block_w)));
                        MATH((amm::row_k_block(t * out_subblock_w, in0_block_w)));
                    }
                } else {
                    (void)("C_MM");
                    uint32_t in0_index = in0_off, in1_index = in1_off;
                    for (uint32_t k = 0; k < in0_block_w; ++k) {
                        matmul_block(
                            in0_cb, in1_cb, in0_index, in1_index, 0, false, out_subblock_w, out_subblock_h, in0_block_w);
                        in0_index++;
                        in1_index += in1_block_w;
                    }
                }
#endif
                tile_regs_commit();
                (void)("C_PACK");
                if (last_out) {
                    cb_reserve_back(out_cb, out_subblock_num_tiles);
#if defined FP32_DEST_ACC_EN or defined PACKER_L1_ACC
                    pack_reconfig_data_format(out_cb);
#endif
#ifdef PACKER_L1_ACC
                    pack_reconfig_l1_acc(0);
#endif
                    amm_act::epi_pack<1>(out_subblock_num_tiles, out_cb);
                    tile_regs_release();
                    cb_push_back(out_cb, out_subblock_num_tiles);
                } else {
                    cb_reserve_back(part_cb, out_subblock_num_tiles);
#ifdef PACKER_L1_ACC
                    if (block == 0) {
                        pack_reconfig_l1_acc(0);
                    } else if (block == 1) {
                        pack_reconfig_l1_acc(1);
                    }
#endif
#if SFPU_ALL
                    amm_act::epi_pack<1>(out_subblock_num_tiles, part_cb);
#else
                    tile_regs_wait();
                    pack_block(0, part_cb, out_subblock_num_tiles);
#endif
                    tile_regs_release();
                    cb_push_back(part_cb, out_subblock_num_tiles);
                }
                in1_off += out_subblock_w;
            }
            in0_off += in0_subblock_num_tiles;
        }
#ifdef PACKER_L1_ACC
        // the partials stay in place (the packer adds into them); the last block reloads their sum
        if (block < num_blocks - 2) {
            for (uint32_t s = 0; s < out_block_num_tiles; s += out_subblock_num_tiles) {
                cb_wait_front(part_cb, out_subblock_num_tiles);
                cb_pop_front(part_cb, out_subblock_num_tiles);
            }
        }
        if (block == num_blocks - 2) {
            enable_reload = true;
        }
#else
        if constexpr (spill) {
            enable_reload = true;
        }
#endif
        cb_pop_front(in0_cb, in0_block_num_tiles);
        cb_pop_front(in1_cb, in1_block_num_tiles);
    }
    }  // pass
}
