// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// One FlashMLA chunk for two 8-row Q tiles: every K and V tile unpacked into SrcA serves both Q tiles.
// The softmax steps still run once per 8-row tile. FlashMLA uses it in its long-context mode, where each
// worker runs its own Q tile and its partner's Q tile. The QK and OV unpack and math are the sdpa_fused16 LLKs
// (llk_unpack_AB_sdpa_fused16.h, llk_math_sdpa_fused16.h): the sdpa custom-mm LLKs with a second Q tile added.
// This header orders them against the SFPU steps of sdpa.h. Blackhole only.
// Limits: K in bfp8, and the QK and exp signal granularity is the chunk size.

#pragma once

#include "api/compute/experimental/sdpa.h"
#ifdef TRISC_MATH
#include "experimental/llk_math_sdpa_fused16_api.h"
#endif
#ifdef TRISC_UNPACK
#include "experimental/llk_unpack_AB_sdpa_fused16_api.h"
#endif

namespace ckernel {

// Same steps as compute_sdpa_chunk's bcast preamble, without the wait for an idle SFPU: the SFPU runs on PACK here,
// and the SFPU_FPU token the caller takes is posted only after the SFPU has written the values the MOVD2Bs read.
ALWI void fmla_fused16_bcast_preamble(const std::uint32_t isrc) {
    UNPACK((llk_unpack_A_sdpa_set_srca_srcb_dummy_valid()));
    MATH((llk_math_sdpa_fused16_bcast_preamble(isrc)));
}

// The caller runs QK of chunk n+1 before the rest of chunk n, so the FPU computes the next scores while the SFPU
// runs this chunk's maxes and corrections. Each call runs the parts its flags select. Consecutive chunks need their own
// score region (mm1_dst_offset) and their own correction region (corr_exp_dst_offset): alternate both by chunk parity.
constexpr uint32_t FMLA_PIPE_QK = 1;           // QK: inits, K wait, scores
constexpr uint32_t FMLA_PIPE_REST = 2;         // max, sub, corr, mul, exp, OV, sums, K pop
constexpr uint32_t FMLA_PIPE_QK_POST = 4;      // QK posts its two FPU_SFPU tokens now (else the previous REST does)
constexpr uint32_t FMLA_PIPE_POST_NEXT = 8;    // REST posts the next chunk's two QK tokens after its end token
constexpr uint32_t FMLA_PIPE_SUMS_TOKEN = 16;  // REST posts one SFPU_FPU token after the sums (QK two chunks on)
constexpr uint32_t FMLA_PIPE_QK_WAIT = 32;     // QK takes that token: its score region held chunk n-2
constexpr uint32_t FMLA_PIPE_K_SAME_CB = 64;   // QK's chunk is the second one in cb_k, behind the REST chunk
#define FMLA_PIPE_HAS(flag) ((pipe & (flag)) != 0)

// ---------------- One chunk, two Q tiles ----------------
// Same steps as compute_sdpa_chunk run once per Q tile (qk/exp signal granularity = chunk_size,
// single-CB MLA layout; on the masked last chunk: mask in QK, OV over ov_kt_dim K tiles). Q tile 0 is
// the front of cb_q, Q tile 1 the front of cb_q1. Order:
//   math: QK(both) -> sub0, mul0 -> sub1, mul1 -> OV(both)
//   sfpu: max0, corr0, exp0 -> max1, corr1, exp1 -> sum0, sum1
// FPU_SFPU posts: QK, sub0, mul0 (or dummy), sub1, mul1 (or dummy); gets: max0, exp0, max1, exp1, chunk end.
// SFPU_FPU: corr0 -> mul0, corr1 -> mul1, exp1 (covers exp0) -> OV.
// corr_fidelity_sel sets the fidelity of the running-max correction multiply, as in compute_sdpa_chunk.
template <
    uint32_t chunk_size,
    uint32_t num_tiles_k,
    uint32_t num_tiles_v,
    uint32_t scale_fp32,
    bool transpose_k,
    bool transpose_v,
    uint32_t packed_tile_size,
    bool exp_approx_mode,
    uint32_t q_dst_stride,
    uint32_t corr_fidelity_sel = SDPA_FIDELITY_PROGRAM_DEFAULT>
// Two call sites per chunk: out of line so the chunk code is in the binary once.
[[gnu::noinline]]
void fmla_fused16_chunk(
    uint32_t cb_q,
    uint32_t cb_q1,
    uint32_t cb_k,
    uint32_t cb_mask,
    uint32_t cb_out,
    uint32_t mm1_dst_offset,
    uint32_t mm2_dst_offset,
    uint32_t max_dst_offset,
    uint32_t sum_dst_offset,
    uint32_t corr_exp_dst_offset,
    bool first_chunk,
    bool mask_chunk,
    uint32_t ov_kt_dim,
    uint32_t pipe) {
    constexpr uint16_t scale_bf16 = scale_fp32 >> 16;
    constexpr uint32_t o_dst_stride = packed_tile_size * num_tiles_v;
    static_assert(DST_ACCUM_MODE == false, "fmla_fused16_chunk: FP32 dest accumulation is not supported");
    static_assert(chunk_size >= 2 && chunk_size % 2 == 0 && chunk_size <= 9, "fmla_fused16_chunk: chunk_size");
    static_assert(num_tiles_k >= 2 && num_tiles_k % 2 == 0, "fmla_fused16_chunk: num_tiles_k");
    // V is the first num_tiles_v tiles of each K row (single-CB MLA layout), as in compute_sdpa_chunk.
    static_assert(num_tiles_v <= num_tiles_k, "fmla_fused16_chunk: V must fit inside the K row");
    static_assert(q_dst_stride % 16 == 0 && q_dst_stride - 8 < 1024, "fmla_fused16_chunk: q_dst_stride");
    static_assert(o_dst_stride - 8 < 1024, "fmla_fused16_chunk: o_dst_stride");
    static_assert(q_dst_stride + 16 * chunk_size < 2048, "fmla_fused16_chunk: mask MOVB2D dest offset");

    constexpr uint32_t k_chunk_tiles = num_tiles_k * chunk_size;
    if (FMLA_PIPE_HAS(FMLA_PIPE_QK)) {
        UNPACK((llk_unpack_AB_sdpa_fused16_qk_init<transpose_k>(chunk_size)));
        MATH((llk_math_sdpa_fused16_qk_init<transpose_k>(chunk_size, q_dst_stride)));
        cb_wait_front(cb_k, FMLA_PIPE_HAS(FMLA_PIPE_K_SAME_CB) ? 2 * k_chunk_tiles : k_chunk_tiles);
        if (FMLA_PIPE_HAS(FMLA_PIPE_QK_WAIT)) {
            // Ordered: the wait also blocks the Sync Unit, so the get cannot take the token before the sums post it.
            MATH((t6_semaphore_wait_on_zero<(p_stall::STALL_MATH | p_stall::STALL_SYNC)>(SFPU_FPU)));
            MATH((t6_semaphore_get<p_stall::NONE>(SFPU_FPU)));
        }
        // With K_SAME_CB the QK chunk is the second one in cb_k, behind the chunk that REST still reads.
        UNPACK((llk_unpack_AB_sdpa_fused16_qk(
            cb_q,
            cb_q1,
            cb_k,
            cb_mask,
            FMLA_PIPE_HAS(FMLA_PIPE_K_SAME_CB) ? k_chunk_tiles : 0,
            num_tiles_k,
            chunk_size,
            num_tiles_k,
            mask_chunk)));
        MATH((llk_math_sdpa_fused16_qk(
            mm1_dst_offset, q_dst_stride, num_tiles_k, chunk_size, mask_chunk, FMLA_PIPE_HAS(FMLA_PIPE_QK_POST))));
        // The second QK token (max1's); see the token order below.
        if (FMLA_PIPE_HAS(FMLA_PIPE_QK_POST)) {
            MATH((t6_semaphore_post<p_stall::NONE>(semaphore::FPU_SFPU)));
        }
    }
    if (!FMLA_PIPE_HAS(FMLA_PIPE_REST)) {
        return;
    }

    // SFPU order max0, corr0, max1, corr1, exp0, exp1; FPU order sub0, mul0, sub1, mul1. Both semaphores count
    // (SEMPOST ignores Max), so each side consumes the other's tokens in the order they were posted:
    //   FPU_SFPU: QK, QK (max0, max1), sub0 (exp0), sub1 (exp1), end (PACK after the sums).
    //   SFPU_FPU: max0 (sub0), corr0 (mul0), max1 (sub1), corr1 (mul1), exp (OV).
    // The FPU preambles do not wait for the SFPU to go idle: the tokens already order every DEST read.
    // A wait followed directly by a get also blocks the Sync Unit: SEMGET is a Sync instruction, so a wait that blocks
    // only MATH or SFPU lets the get run before the token is posted (the floored get drops it and the counts drift).
    // The pipelined calls keep both orders: the next chunk's two QK tokens follow this chunk's end token, and the QK
    // two chunks on takes one SFPU_FPU token that this chunk posts after its sums.
    PACK((ckernel::sfpu::_init_sdpa_reduce_max_row_8x32_replay_buffers_()));
#pragma GCC unroll 1
    for (uint32_t qt = 0; qt < 2; qt++) {
        PACK((sdpa_chunk_reduce_max_row<chunk_size, chunk_size>(
            mm1_dst_offset + qt * q_dst_stride, max_dst_offset + qt * q_dst_stride, !first_chunk)));
        PACK((t6_semaphore_post<p_stall::WAIT_SFPU>(SFPU_FPU)));
        if (!first_chunk) {
            PACK((sdpa_chunk_exp_mul_prev<exp_approx_mode, scale_bf16>(
                sum_dst_offset + qt * q_dst_stride, corr_exp_dst_offset + qt * q_dst_stride)));
            // corr0 rides on max1's token; the FPU takes it for sub1, before mul0.
            if (qt == 1) {
                PACK((t6_semaphore_post<p_stall::WAIT_SFPU>(SFPU_FPU)));
            }
        }
    }
    // FPU order sub0, sub1, mul0, mul1: one sub init and one mul init per chunk, and exp1 overlaps both muls.
    sdpa_sub_bcast_col_srca_srcb_reuse_tiles_init<chunk_size>(cb_q);
#pragma GCC unroll 1
    for (uint32_t qt = 0; qt < 2; qt++) {
        // Ordered: the wait also blocks Sync, so the get cannot run before the token is posted.
        MATH((t6_semaphore_wait_on_zero<(p_stall::STALL_MATH | p_stall::STALL_SYNC)>(SFPU_FPU)));
        MATH((t6_semaphore_get<p_stall::NONE>(SFPU_FPU)));
        fmla_fused16_bcast_preamble(max_dst_offset + qt * q_dst_stride);
        MATH((sdpa_chunk_sub_bcast<chunk_size, chunk_size>(mm1_dst_offset + qt * q_dst_stride)));
    }
    // The end token and the next chunk's QK tokens go before the muls, so the PACK can start the next chunk while the
    // FPU multiplies O by this chunk's corrections. The next chunk then writes its corrections while the muls may still
    // read these: the caller alternates corr_exp_dst_offset between two regions, as it does mm1_dst_offset.
    MATH((t6_semaphore_post<p_stall::NONE>(semaphore::FPU_SFPU)));
    if (FMLA_PIPE_HAS(FMLA_PIPE_POST_NEXT)) {
        // The next chunk's QK ran before these subs; its tokens go after the end token, in the PACK's order.
        MATH((t6_semaphore_post<p_stall::NONE>(semaphore::FPU_SFPU)));
        MATH((t6_semaphore_post<p_stall::NONE>(semaphore::FPU_SFPU)));
    }
    if (!first_chunk) {
#ifdef TRISC_MATH
        constexpr bool skip_addrmod = !is_high_fidelity(MATH_FIDELITY);
#else
        constexpr bool skip_addrmod = false;
#endif
        if constexpr (corr_fidelity_sel == SDPA_FIDELITY_PROGRAM_DEFAULT) {
            sdpa_mul_bcast_col_srca_srcb_reuse_tiles_init<num_tiles_v, skip_addrmod>(cb_q);
        } else {
            sdpa_mul_bcast_col_srca_srcb_reuse_tiles_init_fidelity<
                sdpa_fidelity_from_sel<corr_fidelity_sel>(),
                num_tiles_v>(cb_q);
        }
#pragma GCC unroll 1
        for (uint32_t qt = 0; qt < 2; qt++) {
            if (qt == 1) {
                // Ordered: the wait also blocks Sync, so the get cannot run before the token is posted.
                MATH((t6_semaphore_wait_on_zero<(p_stall::STALL_MATH | p_stall::STALL_SYNC)>(SFPU_FPU)));
                MATH((t6_semaphore_get<p_stall::NONE>(SFPU_FPU)));
            }
            fmla_fused16_bcast_preamble(corr_exp_dst_offset + qt * q_dst_stride);
            const uint32_t mm2 = mm2_dst_offset + qt * o_dst_stride;
            if constexpr (corr_fidelity_sel == SDPA_FIDELITY_PROGRAM_DEFAULT) {
                MATH((sdpa_chunk_mul_bcast<num_tiles_v>(mm2)));
            } else {
                sdpa_mul_bcast_col_srca_srcb_reuse_tiles_fidelity<
                    sdpa_fidelity_from_sel<corr_fidelity_sel>(),
                    num_tiles_v,
                    true,
                    1>(mm2);
            }
        }
    }
#pragma GCC unroll 1
    for (uint32_t qt = 0; qt < 2; qt++) {
        // Ordered: the get's own STALLWAIT queues behind this wait, so it runs only after the token is posted.
        PACK((t6_semaphore_wait_on_zero<p_stall::STALL_SFPU>(semaphore::FPU_SFPU)));
#pragma GCC unroll 1
        for (uint32_t i = 0; i < chunk_size; i++) {
            PACK((sdpa_chunk_exp(mm1_dst_offset + qt * q_dst_stride + i * packed_tile_size)));
        }
        PACK((t6_semaphore_get<p_stall::WAIT_SFPU>(semaphore::FPU_SFPU)));
    }
    PACK((t6_semaphore_post<p_stall::WAIT_SFPU>(SFPU_FPU)));

    // Unpack half only: llk_math_sdpa_fused16_ov_init rewrites every addr mod and the replay slots the math half sets.
    UNPACK((llk_unpack_AB_sdpa_custom_mm_reuse_dest_srcb_init(cb_q, cb_k, transpose_v, num_tiles_v)));
    MATH((llk_math_sdpa_fused16_ov_init(o_dst_stride)));
    UNPACK((llk_unpack_A_sdpa_set_srcb_dummy_valid()));
    UNPACK((llk_unpack_AB_sdpa_custom_mm_reuse_dest_srcb(cb_q, cb_k, 0, 0, ov_kt_dim, num_tiles_v, num_tiles_k)));
    MATH((llk_math_sdpa_fused16_ov<chunk_size>(mm1_dst_offset, q_dst_stride, mm2_dst_offset, ov_kt_dim, num_tiles_v)));

    PACK((ckernel::sfpu::_init_sdpa_reduce_sum_row_8x32_replay_buffers_()));
#pragma GCC unroll 1
    for (uint32_t qt = 0; qt < 2; qt++) {
        PACK((sdpa_chunk_reduce_sum_row<chunk_size>(
            mm1_dst_offset + qt * q_dst_stride, sum_dst_offset + qt * q_dst_stride, !first_chunk)));
    }
    if (FMLA_PIPE_HAS(FMLA_PIPE_SUMS_TOKEN)) {
        // WAIT_SFPU: the sums have left the score region before the QK that reuses it may start.
        PACK((t6_semaphore_post<p_stall::WAIT_SFPU>(SFPU_FPU)));
    }
    PACK((t6_semaphore_wait_on_zero<p_stall::NONE>(semaphore::FPU_SFPU)));
    PACK((t6_semaphore_get<p_stall::WAIT_SFPU>(semaphore::FPU_SFPU)));
    cb_pop_front(cb_k, k_chunk_tiles);
}

}  // namespace ckernel
