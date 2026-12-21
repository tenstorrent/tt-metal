// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// All-reduce reducer core, TRISC: sums the NS slots (compact 8x32 tiles) of the receive CB into Q output tiles.
// MODE 0: FPU dest-reuse adds (bf16 dest, truncating); MODE 1: fp32 DEST, SFPU fp32 adds (needs fp32_dest_acc_en), one
// rounding at the pack.

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"

#if defined(FT_RED_FAST) && FT_RED_FAST == 2 && defined(TRISC_MATH)
namespace ckernel::sfpu {
// DSV41_FT_RED_FAST=2: one SFPU call per slot for its Q tiles (accumulators 0..NQ-1, the slot's tiles copied to
// NQ..2NQ-1), row by row: acc[q] = acc[q] + slot[q], the add of calculate_sfpu_binary ADD (fp32 DEST), each element
// once per slot in the same slot order, so the same values.
template <int ITER, int NQ>
inline void ft_red_add_q(const uint32_t acc0, const uint32_t scr0, const uint32_t) {
    for (int d = 0; d < ITER; d++) {
#pragma GCC unroll 8
        for (int q = 0; q < NQ; q++) {
            sfpi::vFloat in0 = sfpi::dst_reg[(acc0 + q) * 32];
            sfpi::vFloat in1 = sfpi::dst_reg[(scr0 + q) * 32];
            sfpi::vFloat result = 0.0f;
            result = in0 + in1;
            sfpi::dst_reg[(acc0 + q) * 32] = result;
        }
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
#endif

void kernel_main() {
    constexpr uint32_t CB_RECV = get_compile_time_arg_val(0);
    constexpr uint32_t CB_OUT = get_compile_time_arg_val(1);
    constexpr uint32_t Q = get_compile_time_arg_val(2);
    constexpr uint32_t NS = get_compile_time_arg_val(3);
    constexpr uint32_t MODE = get_compile_time_arg_val(4);
    constexpr uint32_t CB_OWN =
        get_compile_time_arg_val(5);  // own chunk (Q tiles); CB_RECV holds the NS - 1 remote slots
    constexpr uint32_t NR = NS - 1;

    compute_kernel_hw_startup(CB_RECV, CB_RECV, CB_OUT);
    cb_wait_front(CB_OWN, Q);
    cb_wait_front(CB_RECV, NR * Q);
#if defined(FT_RED_BATCH) && defined(FT_RED_FAST) && FT_RED_FAST == 2
    // 24 rows (DSV41_RFL_CP24ONE): Q = 6 tiny tiles need 2 Q DEST tiles, more than one half of the half-sync fp32 DEST
    // (4 tiles; a batch past it would write the half the packer is still reading): the same adds in batches of
    // FT_RED_BATCH = 2 tiles (every element still gets own + slot 0 .. slot NR-1 in order, one rounding at the pack)
    static_assert(MODE == 1 && Q % FT_RED_BATCH == 0);
    constexpr uint32_t B = FT_RED_BATCH;
    for (uint32_t b0 = 0; b0 < Q; b0 += B) {
        tile_regs_acquire();
        copy_init(CB_OWN);
        add_binary_tile_init();
        for (uint32_t i = 0; i < B; ++i) {
            copy_tile(CB_OWN, b0 + i, i);
        }
        copy_init(CB_RECV);
        for (uint32_t s = 0; s < NR; ++s) {
            for (uint32_t i = 0; i < B; ++i) {
                copy_tile(CB_RECV, s * Q + b0 + i, B + i);
            }
            MATH((_llk_math_eltwise_binary_sfpu_params_(
                ckernel::sfpu::ft_red_add_q<FT_RED_ITER, B>, 0, B, 0, VectorMode::R)));
        }
        tile_regs_commit();
        cb_reserve_back(CB_OUT, B);
        tile_regs_wait();
        for (uint32_t i = 0; i < B; ++i) {
            pack_tile(i, CB_OUT);
        }
        tile_regs_release();
        cb_push_back(CB_OUT, B);
    }
    cb_pop_front(CB_OWN, Q);
    cb_pop_front(CB_RECV, NR * Q);
    return;
#endif
    tile_regs_acquire();
    copy_init(CB_OWN);
    if constexpr (MODE == 0) {
        for (uint32_t i = 0; i < Q; ++i) {
            copy_tile(CB_OWN, i, i);
        }
        add_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(CB_RECV);
        for (uint32_t s = 0; s < NR; ++s) {
            for (uint32_t i = 0; i < Q; ++i) {
                add_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(CB_RECV, s * Q + i, i);
            }
        }
    } else {
        // accumulator tiles 0..Q-1, one scratch tile Q (fp32 dest: 8 tiles); the own chunk first, then the remote slots
        // in chip order
        add_binary_tile_init();
        for (uint32_t i = 0; i < Q; ++i) {
            copy_tile(CB_OWN, i, i);
        }
        copy_init(CB_RECV);
        for (uint32_t s = 0; s < NR; ++s) {
#if defined(FT_RED_FAST) && FT_RED_FAST == 2
            for (uint32_t i = 0; i < Q; ++i) {
                copy_tile(CB_RECV, s * Q + i, Q + i);
            }
            MATH((_llk_math_eltwise_binary_sfpu_params_(
                ckernel::sfpu::ft_red_add_q<FT_RED_ITER, Q>, 0, Q, 0, VectorMode::R)));
            continue;
#endif
            for (uint32_t i = 0; i < Q; ++i) {
                copy_tile(CB_RECV, s * Q + i, Q);
#ifdef FT_RED_FAST
                // DSV41_FT_RED_FAST: the same SFPU fp32 add (calculate_sfpu_binary ADD, as add_binary_tile) over the
                // rows the compact tile holds: faces 0 and 1 (VectorMode::R), FT_RED_ITER SFPU rows of each (2 DEST
                // rows per row: 4 for the 8-row tile, 8 for the 16-row tile) instead of all 4 faces x 8. Faces 2 / 3
                // and the rows past the tile's height are never packed (pack of the 8x32 / 16x32 tile), so the packed
                // bytes are the same.
                MATH((SFPU_BINARY_CALL(
                    DST_SYNC_MODE,
                    DST_ACCUM_MODE,
                    calculate_sfpu_binary,
                    (APPROX, ckernel::BinaryOp::ADD, FT_RED_ITER, DST_ACCUM_MODE, ckernel::DstRoundingMode::Default),
                    i,
                    Q,
                    i,
                    VectorMode::R)));
#else
                add_binary_tile(i, Q, i);
#endif
            }
        }
    }
    tile_regs_commit();
    cb_reserve_back(CB_OUT, Q);
    tile_regs_wait();
    for (uint32_t i = 0; i < Q; ++i) {
        pack_tile(i, CB_OUT);
    }
    tile_regs_release();
    cb_push_back(CB_OUT, Q);
    cb_pop_front(CB_OWN, Q);
    cb_pop_front(CB_RECV, NR * Q);
}
