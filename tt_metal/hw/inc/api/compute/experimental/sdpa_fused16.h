// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// One FlashMLA chunk for two 8-row Q tiles: every K and V tile unpacked into SrcA serves both Q tiles.
// The softmax steps still run once per 8-row tile. FlashMLA uses it in its long-context mode, where each
// worker runs its own Q tile and its partner's Q tile. The unpack and math parts are local copies of the
// tt-llk custom-mm LLKs (llk_unpack_AB_custom_mm.h, llk_math_sdpa_custom_mm.h,
// llk_math_sdpa_custom_mm_reuse_dest_srcb.h) with a second Q tile added; tt-llk itself is unchanged.
// Limits: K in bfp8, and the QK and exp signal granularity is the chunk size.

#pragma once

#include "api/compute/experimental/sdpa.h"

namespace ckernel {

// ---------------- QK unpack ----------------
// SrcB rows per inner step: 0 = Q0 face 0, 16 = Q0 face 1, 32 = Q1 face 0, 48 = Q1 face 1.
// Q0 is read through config context 0, Q1 through context 1; both share the CH0 face counters.
// CH1 Y steps of 16 rows: +2 (0->32), +3 (32->16, wraps at 64), +2 (16->48), +1 (48->0).
#ifdef TRISC_UNPACK
inline std::uint32_t fmla_fused16_unpack_qk_len(const std::uint32_t ct_dim) { return 7 + 3 * (ct_dim - 1); }

template <bool transpose>
inline void fmla_fused16_unpack_qk_init(const std::uint32_t ct_dim) {
    cfg_reg_rmw_tensix<THCON_SEC0_REG2_Haloize_mode_RMW>(transpose ? 1 : 0);
    constexpr std::uint32_t unpA_x_end = TILE_NUM_FACES * FACE_R_DIM * FACE_C_DIM - 1;
    constexpr std::uint32_t unpB_x_end = 8 * FACE_C_DIM - 1;
    TTI_SETADCXX(p_setadc::UNP_A, unpA_x_end, 0x0);
    TTI_SETADCXX(p_setadc::UNP_B, unpB_x_end, 0x0);
    load_replay_buf(0, fmla_fused16_unpack_qk_len(ct_dim), [ct_dim] {
        TTI_UNPACR_COMMON(SrcA, 0b00000000, 1);
        TTI_UNPACR_COMMON_EXPLICIT_CONTEXT(SrcB, 0b00100000, 0, 0);  // Q0 f0 -> row 0, row += 32
        TTI_UNPACR_COMMON_EXPLICIT_CONTEXT(SrcB, 0b00110001, 1, 0);  // Q1 f0 -> row 32, face++, row -> 16
        TTI_UNPACR_COMMON_EXPLICIT_CONTEXT(SrcB, 0b00100000, 0, 0);  // Q0 f1 -> row 16, row += 32
        TTI_UNPACR_COMMON_EXPLICIT_CONTEXT(SrcB, 0b00010100, 1, 1);  // Q1 f1 -> row 48, face++, row -> 0
        if (ct_dim == 1) {
            TTI_CFGSHIFTMASK(1, 3, 32 - 1, 0, 1, THCON_SEC0_REG3_Base_address_ADDR32);
        } else {
            TTI_CFGSHIFTMASK(1, 3, 32 - 1, 0, 0, THCON_SEC0_REG3_Base_address_ADDR32);
        }
        TTI_NOP;
        for (std::uint32_t i = 1; i + 1 < ct_dim; i++) {
            TTI_UNPACR_COMMON(SrcA, 0b00000000, 1);
            TTI_CFGSHIFTMASK(1, 3, 32 - 1, 0, 0, THCON_SEC0_REG3_Base_address_ADDR32);
            TTI_NOP;
        }
        if (ct_dim > 1) {
            TTI_UNPACR_COMMON(SrcA, 0b00000000, 1);
            TTI_CFGSHIFTMASK(1, 3, 32 - 1, 0, 1, THCON_SEC0_REG3_Base_address_ADDR32);
            TTI_NOP;
        }
    });
    TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
    TTI_SETADCXY(0b011, 0, 0, 0, 0, 0b1010);
}

// K read transposed (row of in1 holds row_stride tiles), as _llk_unpack_AB_sdpa_custom_mm_<true>.
inline void fmla_fused16_unpack_qk(
    const std::uint32_t cb_q,
    const std::uint32_t cb_k,
    const std::uint32_t cb_q1,
    const std::uint32_t kt_dim,
    const std::uint32_t ct_dim,
    const std::uint32_t row_stride,
    const std::uint32_t cb_mask,
    const bool mask_chunk) {
    if (mask_chunk) {
        // As _llk_unpack_AB_sdpa_custom_mm_ with mask_chunk. Own transaction: context 1 then takes Q1.
        volatile std::uint32_t* cfg = get_cfg_pointer();
        wait_for_next_context(1);
        reset_config_context();
        cfg[THCON_SEC1_REG3_Base_cntx1_address_ADDR32] =
            get_local_cb_interface(get_operand_id(cb_mask)).fifo_rd_ptr - 1;
        semaphore_post(semaphore::UNPACK_SYNC);
        TT_SETADCXX(p_setadc::UNP_B, ct_dim * 2 * FACE_C_DIM - 1, 0x0);
        TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
        TTI_UNPACR_COMMON_EXPLICIT_CONTEXT(SrcB, 0b00000000, 1, 1);
        TTI_SETADCXX(p_setadc::UNP_B, 8 * FACE_C_DIM - 1, 0x0);
        t6_semaphore_get(semaphore::UNPACK_SYNC);
    }
    const std::uint32_t a_id = get_operand_id(cb_k);
    const std::uint32_t b_id = get_operand_id(cb_q);
    const std::uint32_t tile_size_a = get_local_cb_interface(a_id).fifo_page_size;
    const std::uint32_t address_a = get_local_cb_interface(a_id).fifo_rd_ptr - 1;
    const std::uint32_t address_b0 = get_local_cb_interface(b_id).fifo_rd_ptr - 1;
    const std::uint32_t address_b1 = get_local_cb_interface(get_operand_id(cb_q1)).fifo_rd_ptr - 1;
    const std::uint32_t block_increment = ct_dim > 1 ? row_stride * tile_size_a : tile_size_a;
    const std::uint32_t inner_increment = -(((ct_dim - 1) * row_stride) - 1) * tile_size_a;
    const std::uint32_t len = fmla_fused16_unpack_qk_len(ct_dim);

    volatile std::uint32_t* cfg = get_cfg_pointer();
    wait_for_next_context(1);
    reset_config_context();
    cfg[THCON_SEC1_REG3_Base_address_ADDR32] = address_b0;
    cfg[THCON_SEC1_REG3_Base_cntx1_address_ADDR32] = address_b1;
    cfg[THCON_SEC0_REG3_Base_address_ADDR32] = address_a;
    cfg[SCRATCH_SEC0_val_ADDR32] = block_increment;
    cfg[SCRATCH_SEC1_val_ADDR32] = inner_increment;
    semaphore_post(semaphore::UNPACK_SYNC);
    TTI_STALLWAIT(p_stall::STALL_UNPACK, p_stall::TRISC_CFG);
#pragma GCC unroll 1
    for (std::uint32_t k = 0; k < kt_dim; k++) {
        TT_REPLAY(0, len, 0, 0);
    }
    t6_semaphore_get(semaphore::UNPACK_SYNC);
    wait_for_next_context(1);
    reset_config_context();
    TTI_SETADCZW(0b011, 0, 0, 0, 0, 0b1111);
    TTI_SETADCXY(0b011, 0, 0, 0, 0, 0b1010);
}
#endif

// ---------------- QK math ----------------
// Per K tile: 4 MVMULs for Q0 into dest D, then 4 for Q1 into D + q_dst_stride.
#ifdef TRISC_MATH
// The QK and OV inits program ADDR_MOD_6 for their own strides. ADDR_MOD_6 is dest += 2 for every other SFPU op on
// this thread (_llk_math_hw_configure_ sets it), so each math function restores that invariant when it is done. Both
// inits run again before the next chunk's math, which reprograms the mode.
inline void fmla_fused16_restore_addrmod6() {
    addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);
}

template <bool transpose>
inline void fmla_fused16_math_qk_init(const std::uint32_t ct_dim, const std::uint32_t q_dst_stride) {
    constexpr std::uint32_t face_r_dim = 8;
    constexpr std::uint8_t srca0 = transpose ? 32 : 16;
    constexpr std::uint8_t srca1 = transpose ? (64 - 16) : 16;
    addr_mod_t{
        .srca = {.incr = srca0, .clr = 0, .cr = 0},
        .srcb = {.incr = 0, .clr = 0, .cr = 0},
        .dest = {.incr = face_r_dim, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_0);
    addr_mod_t{
        .srca = {.incr = srca1, .clr = 0, .cr = 0},
        .srcb = {.incr = 16, .clr = 0, .cr = 0},
        .dest = {.incr = 1024 - face_r_dim, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_1);
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 0},
        .srcb = {.incr = 0, .clr = 1, .cr = 0},
        .dest = {.incr = 2 * face_r_dim, .clr = 0, .cr = 1},
    }
        .set(ADDR_MOD_2);
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 0},
        .srcb = {.incr = 0, .clr = 1, .cr = 0},
        .dest = {.incr = 0, .clr = 1, .cr = 0},
    }
        .set(ADDR_MOD_3);
    // Q0 -> Q1: SrcA back to face 0, SrcB to row 32, dest to the Q1 score tile.
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 0},
        .srcb = {.incr = 16, .clr = 0, .cr = 0},
        .dest = {.incr = static_cast<std::int16_t>(q_dst_stride - face_r_dim), .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_6);
    addr_mod_t{
        .srca = {.incr = 0, .clr = 0, .cr = 0},
        .srcb = {.incr = 0, .clr = 0, .cr = 0},
        .dest = {.incr = 0, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_7);

    load_replay_buf(ckernel::math::replay_buf_offset, 7, [] {
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_6, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
    });
    const std::uint32_t mvmul_base = TT_OP_REPLAY(ckernel::math::replay_buf_offset, 7, 0, 0);
    const std::uint32_t mvmul_end_tile = TT_OP_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_2, 0);
    const std::uint32_t mvmul_end_block = TT_OP_MVMUL(p_setrwc::CLR_AB, 0, ADDR_MOD_3, 0);
    ckernel_template tmp = ckernel_template(1, ct_dim, mvmul_base, mvmul_end_tile);
    tmp.set_last_inner_loop_instr(mvmul_end_block);
    tmp.set_last_outer_loop_instr(mvmul_end_block);
    tmp.program();
    math::reset_counters(p_setrwc::SET_ABD_F);
}

inline void fmla_fused16_math_qk(
    const std::uint32_t dst_index,
    const std::uint32_t q_dst_stride,
    const std::uint32_t kt_dim,
    const std::uint32_t ct_dim,
    const bool mask_chunk,
    const bool post = true) {
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, dst_index + get_dest_buffer_base());
    if (mask_chunk) {
        // As _llk_math_sdpa_custom_mm_mask_dest_: SrcB row r fills dest rows 8r..8r+7, for both Q
        // tiles. Explicit offsets with ADDR_MOD_7 give the rows that ADDR_MOD_4 steps give there.
        TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::SRCB_VLD);
#pragma GCC unroll 1
        for (std::uint32_t r = 0; r < ct_dim * 2; r++) {
            TT_MOVB2D(0, r, ADDR_MOD_7, p_movb2d::MOV_8_ROW_BRCST, r * 8);
            TT_MOVB2D(0, r, ADDR_MOD_7, p_movb2d::MOV_8_ROW_BRCST, q_dst_stride + r * 8);
        }
        TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, p_setrwc::SET_ABD);
    } else {
        std::uint32_t face0 = dst_index / 16;
        std::uint32_t face1 = (dst_index + q_dst_stride) / 16;
        // ZEROACC's 16-row mode takes the DEST bank from (offset + block index), so with the offset at a score
        // region past row 512 an absolute block index clears 512 rows away, in the O blocks (tt-metal#53693).
        // Point the offset at the bank base and pass the block index within the bank, as the LLK clears do.
#pragma GCC unroll 1
        for (std::uint32_t i = 0; i < ct_dim; i++) {
            TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ((face0 + i) & ~31u) * 16 + get_dest_buffer_base());
            TT_ZEROACC(p_zeroacc::CLR_16, 0, 0, ADDR_MOD_7, (face0 + i) & 31);
            TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, ((face1 + i) & ~31u) * 16 + get_dest_buffer_base());
            TT_ZEROACC(p_zeroacc::CLR_16, 0, 0, ADDR_MOD_7, (face1 + i) & 31);
        }
        TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, dst_index + get_dest_buffer_base());
    }
#pragma GCC unroll 1
    for (std::uint32_t k = 0; k < kt_dim; k++) {
        TTI_MOP(1, 0, 0);
    }
    fmla_fused16_restore_addrmod6();
    if (post) {
        t6_semaphore_post<p_stall::MATH>(semaphore::FPU_SFPU);
    }
}

// ---------------- OV math ----------------
// SrcB rows 0-15 = Q0 score tile, 16-31 = Q1 score tile. Per V tile: 4 MVMULs into O0 at D, 4 into
// O1 at D + o_dst_stride.
inline void fmla_fused16_math_ov_init(const std::uint32_t o_dst_stride) {
    addr_mod_t{
        .srca = {.incr = 16, .clr = 0, .cr = 0},
        .srcb = {.incr = 0, .clr = 0, .cr = 0},
        .dest = {.incr = 8, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_0);
    addr_mod_t{
        .srca = {.incr = 16, .clr = 0, .cr = 0},
        .srcb = {.incr = 8, .clr = 0, .cr = 0},
        .dest = {.incr = 0, .clr = 0, .cr = 1},
    }
        .set(ADDR_MOD_1);
    addr_mod_t{
        .srca = {.incr = 0, .clr = 0, .cr = 0},
        .srcb = {.incr = 0, .clr = 0, .cr = 0},
        .dest = {.incr = 0, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_2);
    // End of a V tile: next V tile, Q0 output tile base + 16.
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 0},
        .srcb = {.incr = 0, .clr = 1, .cr = 0},
        .dest = {.incr = 16, .clr = 0, .cr = 1},
    }
        .set(ADDR_MOD_3);
    // Q0 -> Q1: SrcA back to face 0, SrcB to row 16, dest to the Q1 output tile.
    addr_mod_t{
        .srca = {.incr = 0, .clr = 1, .cr = 0},
        .srcb = {.incr = 8, .clr = 0, .cr = 0},
        .dest = {.incr = static_cast<std::int16_t>(o_dst_stride - 8), .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_5);
    // Inside the Q1 half: as ADDR_MOD_1, but dest goes back 8 rows (cr still holds the Q0 base).
    addr_mod_t{
        .srca = {.incr = 16, .clr = 0, .cr = 0},
        .srcb = {.incr = 8, .clr = 0, .cr = 0},
        .dest = {.incr = 1024 - 8, .clr = 0, .cr = 0},
    }
        .set(ADDR_MOD_6);
    load_replay_buf(ckernel::math::replay_buf_offset, 8, [] {
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_1, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_5, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_6, 0);
        TTI_MVMUL(p_setrwc::CLR_NONE, 0, ADDR_MOD_0, 0);
        TTI_MVMUL(p_setrwc::CLR_A, 0, ADDR_MOD_3, 0);
    });
}

// As _llk_math_sdpa_custom_mm_reuse_dest_srcb_ with signal_output = false.
template <std::uint32_t input_granularity>
inline void fmla_fused16_math_ov(
    const std::uint32_t src_index,
    const std::uint32_t q_src_stride,
    const std::uint32_t dst_index,
    const std::uint32_t kt_dim,
    const std::uint32_t nt_dim) {
    constexpr std::uint32_t SFPU_FPU_SEM = ckernel::semaphore::UNPACK_MATH_DONE;
    const std::uint32_t dest_buffer_base = get_dest_buffer_base();
    // The SFPU_FPU wait below orders the P reads; waiting for an idle SFPU would also wait for the sums.
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH | p_stall::SRCB_VLD);
#pragma GCC unroll 1
    for (std::uint32_t i = 0; i < kt_dim; i++) {
        TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, src_index + i * 16 + dest_buffer_base);
        math::reset_counters(p_setrwc::SET_ABD_F);
        if (i % input_granularity == 0) {
            t6_semaphore_wait_on_zero<p_stall::STALL_MATH>(SFPU_FPU_SEM);
        }
        TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 0, ADDR_MOD_2, p_movd2b::MOV_4_ROWS, 0);
        TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 4, ADDR_MOD_2, p_movd2b::MOV_4_ROWS, 4);
        TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 8, ADDR_MOD_2, p_movd2b::MOV_4_ROWS, 8);
        TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 12, ADDR_MOD_2, p_movd2b::MOV_4_ROWS, 12);
        TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, src_index + q_src_stride + i * 16 + dest_buffer_base);
        TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 16, ADDR_MOD_2, p_movd2b::MOV_4_ROWS, 0);
        TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 20, ADDR_MOD_2, p_movd2b::MOV_4_ROWS, 4);
        TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 24, ADDR_MOD_2, p_movd2b::MOV_4_ROWS, 8);
        TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 28, ADDR_MOD_2, p_movd2b::MOV_4_ROWS, 12);
        if (i % input_granularity == input_granularity - 1 || i == kt_dim - 1) {
            t6_semaphore_get<p_stall::MATH>(SFPU_FPU_SEM);
        }
        TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, dst_index + dest_buffer_base);
#pragma GCC unroll 1
        for (std::uint32_t j = 0; j < nt_dim; j++) {
            TT_REPLAY(ckernel::math::replay_buf_offset, 8, 0, 0);
        }
    }
    TTI_SETRWC(p_setrwc::CLR_B, 0, 0, 0, 0, p_setrwc::SET_ABD);
    fmla_fused16_restore_addrmod6();
}
#endif

// As sdpa_bcast_col_srca_srcb_reuse_preamble without the wait for an idle SFPU: the SFPU runs on PACK here, and
// the SFPU_FPU token the caller takes is posted only after the SFPU has written the values the MOVD2Bs read.
ALWI void fmla_fused16_bcast_preamble(const std::uint32_t isrc) {
    UNPACK((llk_unpack_A_sdpa_set_srca_srcb_dummy_valid()));
#ifdef TRISC_MATH
    TTI_STALLWAIT(p_stall::STALL_MATH, p_stall::MATH | p_stall::SRCA_VLD | p_stall::SRCB_VLD);
    TT_SETC16(DEST_TARGET_REG_CFG_MATH_Offset_ADDR32, isrc + get_dest_buffer_base());
    TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 0, ADDR_MOD_1, p_movd2b::MOV_4_ROWS, 0);
    TTI_MOVD2B(0, p_movd2b::SRC_ZERO_OFFSET + 4, ADDR_MOD_1, p_movd2b::MOV_4_ROWS, 4);
#endif
}

// The caller runs QK of chunk n+1 before the rest of chunk n, so the FPU computes the next scores while the SFPU
// runs this chunk's maxes and corrections. Each call runs the parts its flags select.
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
    static_assert(q_dst_stride % 16 == 0 && q_dst_stride - 8 < 1024, "fmla_fused16_chunk: q_dst_stride");
    static_assert(o_dst_stride - 8 < 1024, "fmla_fused16_chunk: o_dst_stride");
    static_assert(q_dst_stride + 16 * chunk_size < 2048, "fmla_fused16_chunk: mask MOVB2D dest offset");

    constexpr uint32_t k_chunk_tiles = num_tiles_k * chunk_size;
    if (FMLA_PIPE_HAS(FMLA_PIPE_QK)) {
        UNPACK((fmla_fused16_unpack_qk_init<transpose_k>(chunk_size)));
        MATH((fmla_fused16_math_qk_init<transpose_k>(chunk_size, q_dst_stride)));
        cb_wait_front(cb_k, FMLA_PIPE_HAS(FMLA_PIPE_K_SAME_CB) ? 2 * k_chunk_tiles : k_chunk_tiles);
        if (FMLA_PIPE_HAS(FMLA_PIPE_QK_WAIT)) {
            // Ordered: the wait also blocks the Sync Unit, so the get cannot take the token before the sums post it.
            MATH((t6_semaphore_wait_on_zero<(p_stall::STALL_MATH | p_stall::STALL_SYNC)>(SFPU_FPU)));
            MATH((t6_semaphore_get<p_stall::NONE>(SFPU_FPU)));
        }
#ifdef TRISC_UNPACK
        // The QK chunk sits one chunk behind the read pointer: move the pointer there for the QK unpack only.
        auto& k_if = get_local_cb_interface(get_operand_id(cb_k));
        const uint32_t k_rd_ptr = k_if.fifo_rd_ptr;
        if (FMLA_PIPE_HAS(FMLA_PIPE_K_SAME_CB)) {
            k_if.fifo_rd_ptr += k_chunk_tiles * k_if.fifo_page_size;
            if (k_if.fifo_rd_ptr >= k_if.fifo_limit) {
                k_if.fifo_rd_ptr -= k_if.fifo_size;
            }
        }
#endif
        UNPACK((fmla_fused16_unpack_qk(cb_q, cb_k, cb_q1, num_tiles_k, chunk_size, num_tiles_k, cb_mask, mask_chunk)));
#ifdef TRISC_UNPACK
        k_if.fifo_rd_ptr = k_rd_ptr;
#endif
        MATH((fmla_fused16_math_qk(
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

    // Unpack half only: fmla_fused16_math_ov_init rewrites every addr mod and the replay slots the math half sets.
    UNPACK((llk_unpack_AB_sdpa_custom_mm_reuse_dest_srcb_init(cb_q, cb_k, transpose_v, num_tiles_v)));
    MATH((fmla_fused16_math_ov_init(o_dst_stride)));
    UNPACK((llk_unpack_A_sdpa_set_srcb_dummy_valid()));
    UNPACK((llk_unpack_AB_sdpa_custom_mm_reuse_dest_srcb(cb_q, cb_k, 0, 0, ov_kt_dim, num_tiles_v, num_tiles_k)));
    MATH((fmla_fused16_math_ov<chunk_size>(mm1_dst_offset, q_dst_stride, mm2_dst_offset, ov_kt_dim, num_tiles_v)));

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
