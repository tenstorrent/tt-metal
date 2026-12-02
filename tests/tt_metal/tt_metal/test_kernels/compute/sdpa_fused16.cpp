// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>

#include "api/compute/eltwise_unary/exp.h"
#include "api/compute/experimental/sdpa_fused16.h"
#include "api/compute/reconfig_data_format.h"
#include "tests/tt_metal/tt_metal/test_kernels/compute/sdpa_chunk_test_helpers.hpp"

// Runs fmla_fused16_chunk in the pipelined order of the FlashMLA long-context mode: QK of chunk n+1 runs
// before the rest of chunk n, K chunk n sits in cb_k when n % 3 < 2 and in cb_k2 when n % 3 == 2, and the
// scores and the corrections alternate between two DEST regions. The second region starts past DEST row 512.
void kernel_main() {
    constexpr std::uint32_t rounds = get_compile_time_arg_val(0);
    constexpr std::uint32_t chunks = get_compile_time_arg_val(1);
    constexpr std::uint32_t chunk_tiles = get_compile_time_arg_val(2);
    constexpr bool mask_last = get_compile_time_arg_val(3);
    constexpr std::uint32_t masked_ov_kt = get_compile_time_arg_val(4);
    constexpr std::uint32_t qk_tiles = 4;
    constexpr std::uint32_t v_tiles = 2;
    constexpr std::uint32_t scale = 0x3f000000;  // 0.5f
    constexpr auto cb_q0 = tt::CBIndex::c_0;
    constexpr auto cb_k = tt::CBIndex::c_1;
    constexpr auto cb_mask = tt::CBIndex::c_3;
    constexpr auto cb_q1 = tt::CBIndex::c_4;
    constexpr auto cb_k2 = tt::CBIndex::c_5;
    constexpr auto cb_out0 = tt::CBIndex::c_16;
    constexpr auto cb_stats0 = tt::CBIndex::c_17;
    constexpr auto cb_out1 = tt::CBIndex::c_18;
    constexpr auto cb_stats1 = tt::CBIndex::c_19;
    constexpr std::uint32_t packed_tile_size = 16;
    // Per Q tile t, at t * stats_stride: max (sum at +2), correction, scores. Then the two O blocks.
    constexpr std::uint32_t stats_stride = packed_tile_size * (2 + chunk_tiles);
    constexpr std::uint32_t o_offset = 2 * stats_stride;
    constexpr std::uint32_t alt_scores_offset = 640;
    // Odd chunks keep their correction after their scores, so the PACK can write the next chunk's correction
    // while the FPU still multiplies by this one.
    constexpr std::uint32_t alt_corr_offset = alt_scores_offset + packed_tile_size * chunk_tiles;
    static_assert(o_offset + 2 * packed_tile_size * v_tiles <= alt_scores_offset);
    static_assert(alt_corr_offset + stats_stride + packed_tile_size <= 1024);

    deepseek_compute_kernel_init();
    for (std::uint32_t round = 0; round < rounds; ++round) {
        reconfig_full_operand(cb_k, cb_q0);
        pack_reconfig_data_format(cb_out0);
        ckernel::test_helpers::init_sdpa_chunk_pack_reduce();
        exp_packthread_tile_init<true, scale>();
        sdpa_custom_mm_block_init_pack_short();
        pack_block_contiguous_init(cb_out0);
        if constexpr (mask_last) {
            cb_wait_front(cb_mask, 1);
        }
        cb_wait_front(cb_q0, qk_tiles);
        cb_wait_front(cb_q1, qk_tiles);
        cb_reserve_back(cb_out0, v_tiles);
        cb_reserve_back(cb_stats0, 1);
        cb_reserve_back(cb_out1, v_tiles);
        cb_reserve_back(cb_stats1, 1);
        tile_regs_acquire();
        auto chunk = [&](std::uint32_t n, std::uint32_t pipe) {
            const bool last = n == chunks - 1;
            ckernel::fmla_fused16_chunk<
                chunk_tiles,
                qk_tiles,
                v_tiles,
                scale,
                true,
                false,
                packed_tile_size,
                false,
                stats_stride>(
                cb_q0,
                cb_q1,
                n % 3 == 2 ? std::uint32_t(cb_k2) : std::uint32_t(cb_k),
                cb_mask,
                cb_out0,
                (n & 1) ? alt_scores_offset : 2 * packed_tile_size,
                o_offset,
                0,
                2,
                (n & 1) ? alt_corr_offset : packed_tile_size,
                n == 0,
                mask_last && last,
                last && mask_last ? masked_ov_kt : chunk_tiles,
                pipe);
        };
        chunk(0, ckernel::FMLA_PIPE_QK | ckernel::FMLA_PIPE_QK_POST);
        for (std::uint32_t n = 0; n < chunks; ++n) {
            const bool has_next = n + 1 < chunks;
            if (has_next) {
                chunk(
                    n + 1,
                    ckernel::FMLA_PIPE_QK | (n % 3 == 0 ? ckernel::FMLA_PIPE_K_SAME_CB : 0) |
                        (n >= 1 ? ckernel::FMLA_PIPE_QK_WAIT : 0));
            }
            chunk(
                n,
                ckernel::FMLA_PIPE_REST | (has_next ? ckernel::FMLA_PIPE_POST_NEXT : 0) |
                    (n + 2 < chunks ? ckernel::FMLA_PIPE_SUMS_TOKEN : 0));
        }
        // The posts the OV matmul makes with signal_output: one per O block.
        MATH((t6_semaphore_post<p_stall::MATH>(semaphore::FPU_SFPU)));
        MATH((t6_semaphore_post<p_stall::MATH>(semaphore::FPU_SFPU)));
        PACK((TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU)));
        pack_block_contiguous(0, cb_stats0, 1);
        cb_push_back(cb_stats0, 1);
        pack_block_contiguous(stats_stride / packed_tile_size, cb_stats1, 1);
        cb_push_back(cb_stats1, 1);
        PACK((t6_semaphore_wait_on_zero<p_stall::STALL_PACK>(semaphore::FPU_SFPU)));
        pack_block_contiguous(o_offset / packed_tile_size, cb_out0, v_tiles);
        PACK((t6_semaphore_get<p_stall::PACK>(semaphore::FPU_SFPU)));
        cb_push_back(cb_out0, v_tiles);
        PACK((t6_semaphore_wait_on_zero<p_stall::STALL_PACK>(semaphore::FPU_SFPU)));
        pack_block_contiguous(o_offset / packed_tile_size + v_tiles, cb_out1, v_tiles);
        PACK((t6_semaphore_get<p_stall::PACK>(semaphore::FPU_SFPU)));
        cb_push_back(cb_out1, v_tiles);
        tile_regs_commit();
        tile_regs_wait();
        tile_regs_release();
        sdpa_custom_mm_block_uninit();
        ckernel::test_helpers::wait_for_sdpa_chunk_pack();
        cb_pop_front(cb_q0, qk_tiles);
        cb_pop_front(cb_q1, qk_tiles);
        if constexpr (mask_last) {
            cb_pop_front(cb_mask, 1);
        }
    }
}
