// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// all_to_all_matmul compute (TRISC0/1/2).
//
// Per head slot: for each of its n-blocks [nb0, nb1) (all of them, or one half under the tail split),
// matmul_slot_block(A slot [block_m x Kt], weight block [Kt x block_n]) -> cb_out in row groups of out_subblock_h x
// block_n tiles, row-major. One K-block: the K-sum stays in DEST. A is retained across the head's n-blocks and popped
// after the last one (release_slot); the weight block is waited and popped per call.

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/cb_api.h"
#include "api/compute/matmul.h"
#ifdef ARCH_BLACKHOLE
#include "api/compute/experimental/matmul_specialized.h"
#endif
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "ttnn/cpp/ttnn/kernel_lib/dest_helpers.hpp"

#include "ttnn/cpp/ttnn/operations/experimental/all_to_all_matmul/device/kernels/all_to_all_matmul_args.hpp"

using namespace all_to_all_matmul;

// One output block of a slot: A [n_msub * sub_h x Kt] (in cb_a, waited and RETAINED: the caller pops the slot after
// the head's last n-block) times one weight block [Kt x block_n] (in cb_w, waited and popped here), K in one block
// (summed in DEST). Output row groups of sub_h x block_n tiles, row-major inside the group: each (sub_h x sub_w)
// DEST subblock is packed tile by tile to its absolute position in the reserved row group.
template <uint32_t sub_h, uint32_t sub_w, uint32_t Kt, uint32_t block_n>
ALWI void matmul_slot_block(uint32_t cb_a, uint32_t cb_w, uint32_t cb_out, uint32_t n_msub) {
    static_assert(block_n % sub_w == 0, "the subblock width tiles the block");
    static_assert(sub_h * sub_w <= compute_kernel_lib::DEST_AUTO_LIMIT, "one subblock fits DEST");
    constexpr uint32_t row_group_tiles = sub_h * block_n;
    constexpr uint32_t w_block_tiles = Kt * block_n;

    reconfig_data_format(cb_w, cb_a);  // matmul: srcA = in1 (W), srcB = in0 (A)
    PACK((pack_reconfig_data_format(cb_out)));
#ifdef ARCH_BLACKHOLE
    ckernel::experimental::matmul_block_init<sub_w, sub_h, Kt, false, false, (Kt > 1)>(cb_a, cb_w);
#else
    matmul_block_init(cb_a, cb_w, /*transpose=*/false, sub_w, sub_h, Kt);
#endif

    cb_wait_front(cb_a, n_msub * sub_h * Kt);
    cb_wait_front(cb_w, w_block_tiles);
    for (uint32_t m = 0; m < n_msub; ++m) {
        cb_reserve_back(cb_out, row_group_tiles);
        for (uint32_t n0 = 0; n0 < block_n; n0 += sub_w) {
            tile_regs_acquire();
            const uint32_t a0 = m * sub_h * Kt;
#ifdef ARCH_BLACKHOLE
            ckernel::experimental::matmul_block_k<sub_w, sub_h, Kt, false, false, (Kt > 1)>(
                cb_a, cb_w, a0, n0, 0, Kt, block_n);
#else
            for (uint32_t k = 0; k < Kt; ++k) {
                matmul_block(cb_a, cb_w, a0 + k, (k * block_n) + n0, 0, /*transpose=*/false, sub_w, sub_h, Kt);
            }
#endif
            tile_regs_commit();
            tile_regs_wait();
            if constexpr (compute_kernel_lib::get_fp32_dest_acc_enabled()) {
                PACK((pack_reconfig_data_format(cb_out)));
            }
            for (uint32_t r = 0; r < sub_h; ++r) {
                for (uint32_t c = 0; c < sub_w; ++c) {
                    pack_tile<true>((r * sub_w) + c, cb_out, (r * block_n) + n0 + c);
                }
            }
            tile_regs_release();
        }
        cb_push_back(cb_out, row_group_tiles);
    }
    cb_pop_front(cb_w, w_block_tiles);
}

void kernel_main() {
    constexpr uint32_t cb_a_landed = get_compile_time_arg_val(compute_ct::CB_A_LANDED);
    constexpr uint32_t cb_weight = get_compile_time_arg_val(compute_ct::CB_WEIGHT);
    constexpr uint32_t cb_out = get_compile_time_arg_val(compute_ct::CB_OUT);
    constexpr uint32_t block_m = get_compile_time_arg_val(compute_ct::BLOCK_M);
    constexpr uint32_t Kt = get_compile_time_arg_val(compute_ct::KT);
    constexpr uint32_t block_n = get_compile_time_arg_val(compute_ct::BLOCK_N);
    [[maybe_unused]] constexpr uint32_t num_n_blocks = get_compile_time_arg_val(compute_ct::NUM_N_BLOCKS);
    constexpr uint32_t out_subblock_h = get_compile_time_arg_val(compute_ct::OUT_SUBBLOCK_H);
    constexpr uint32_t out_subblock_w = get_compile_time_arg_val(compute_ct::OUT_SUBBLOCK_W);
    constexpr uint32_t slot_tiles = block_m * Kt;
    static_assert(block_m % out_subblock_h == 0 && block_n % out_subblock_w == 0, "subblocks must tile the block");

    const uint32_t n_slots = get_arg_val<uint32_t>(compute_rt::N_SLOTS);
    // Row blocks: the slot loop runs once per block; the reader pads the landing ring after each block so the next
    // block's slots start at the landing base: pop that padding too.
    constexpr uint32_t row_blocks = get_compile_time_arg_val(compute_ct::ROW_BLOCKS);
    constexpr uint32_t cap_tiles = get_compile_time_arg_val(compute_ct::CAP_TILES);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a_landed, cb_weight, cb_out);
    // Tail M-split: a slot may hold only rows [m0, m1) of its head (at the slot's front); the A slot is still released
    // whole (the reader pushes slot_tiles per slot).

    for (uint32_t rb = 0; rb < row_blocks; ++rb) {
    for (uint32_t s = 0; s < n_slots; ++s) {
        // this core's n-blocks [nb0, nb1) and rows [m0, m1) of the slot's head, 8 bits each
        const uint32_t nbw = get_arg_val<uint32_t>(compute_rt::NBW_BASE + s);
        const uint32_t m0 = (nbw >> nbw_bits::M0_SHIFT) & nbw_bits::FIELD_MASK;
        const uint32_t m1 = (nbw >> nbw_bits::M1_SHIFT) & nbw_bits::FIELD_MASK;
        const uint32_t nb0 = (nbw >> nbw_bits::NB0_SHIFT) & nbw_bits::FIELD_MASK;
        const uint32_t nb1 = (nbw >> nbw_bits::NB1_SHIFT) & nbw_bits::FIELD_MASK;
        const uint32_t n_msub = (m1 - m0) / out_subblock_h;
        for (uint32_t nb = nb0; nb < nb1; ++nb) {
            matmul_slot_block<out_subblock_h, out_subblock_w, Kt, block_n>(cb_a_landed, cb_weight, cb_out, n_msub);
        }
        cb_pop_front(cb_a_landed, slot_tiles);  // release_slot
    }
    if constexpr (row_blocks > 1) {
        const uint32_t pad = cap_tiles - n_slots * slot_tiles;
        if (pad > 0) {
            cb_wait_front(cb_a_landed, pad);
            cb_pop_front(cb_a_landed, pad);
        }
    }
    }  // row blocks
}
