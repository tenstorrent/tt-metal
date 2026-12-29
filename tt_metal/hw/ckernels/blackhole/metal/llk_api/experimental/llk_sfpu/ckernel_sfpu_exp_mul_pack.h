// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "ckernel_addrmod.h"
#include "ckernel_defs.h"
#include "ckernel_ops.h"
#include "cmath_common.h"
#include "cpack_common.h"
#include "llk_assert.h"
#include "llk_math_eltwise_unary_sfpu_init.h"
#include "sfpi.h"
#include "sfpu/ckernel_sfpu_converter.h"
#include "sfpu/ckernel_sfpu_load_config.h"
#include "sfpu/common.h"

namespace ckernel {

namespace exp_mul_pack_detail {

constexpr uint32_t kDestTileRows = TILE_NUM_FACES * FACE_R_DIM;
constexpr uint32_t kVectorsPerTile = llk::sfpu::DEST_TILE_SIZE_VECTORS;
static_assert(kVectorsPerTile * llk::sfpu::DEST_VECTOR_STRIDE == kDestTileRows);

constexpr uint32_t kReplayStart = 0U;
constexpr uint32_t kReplayLen = 16U;
static_assert(kReplayLen <= ckernel::packer::replay_buf_offset, "replay body exceeds packer replay_buf_offset");

constexpr float kInvLn2 = 1.4426950408889634F;
constexpr float kExpBias = 127.0F;
// exp_21f quadratic minimax coefficients for 2^f on [0, 2^23).
constexpr float kExp21fC0 = 1.0017248F;
constexpr float kExp21fC1 = 7.839635491371155e-08F;
constexpr float kExp21fC2 = 4.791750143340323e-15F;

}  // namespace exp_mul_pack_detail

template <uint32_t ScaleBits, bool Fp32DestAccEn>
ALWI void llk_pack_exp_mul_21f_init() {
    LLK_ASSERT_FP32_DEST_ACC_EN_MATCHES(Fp32DestAccEn);
    static_assert((ScaleBits & 0x7F800000U) != 0x7F800000U, "ScaleBits must be a finite IEEE-754 float32");
    constexpr float kScale = __builtin_bit_cast(float, ScaleBits);
    constexpr float kScaledInvLn2 = kScale * exp_mul_pack_detail::kInvLn2;
    static_assert(
        (sfpu::Converter::as_uint(kScaledInvLn2) & 0x7F800000U) != 0x7F800000U, "scale / ln(2) must be finite");
    static_assert(
        (ScaleBits & 0x7FFFFFFFU) == 0U || (sfpu::Converter::as_uint(kScaledInvLn2) & 0x7F800000U) != 0U,
        "Nonzero scale / ln(2) must be a normal float32; SFPMAD flushes subnormal operands to zero");

    TTI_STALLWAIT(p_stall::STALL_CFG | p_stall::STALL_SFPU, p_stall::WAIT_SFPU);
    ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>([=] {
        sfpu::_sfpu_load_config32_(
            p_sfpu::LREG12, sfpu::Converter::hi16(kScaledInvLn2), sfpu::Converter::lo16(kScaledInvLn2));
        sfpu::_sfpu_load_config32_(
            p_sfpu::LREG13,
            sfpu::Converter::hi16(exp_mul_pack_detail::kExp21fC2),
            sfpu::Converter::lo16(exp_mul_pack_detail::kExp21fC2));
    });
}

template <bool Fp32DestAccEn>
ALWI void llk_pack_exp_mul_21f_tiles(uint32_t dst_exp_start, uint32_t dst_mul_start, uint32_t num_tiles) {
    if (num_tiles == 0U) {
        return;
    }

    constexpr uint32_t kMaxDestTiles = get_dest_max_tiles<DST_SYNC_MODE, Fp32DestAccEn, DstTileShape::Tile32x32>();
    LLK_ASSERT_FP32_DEST_ACC_EN_MATCHES(Fp32DestAccEn);
    LLK_ASSERT(
        dst_exp_start < kMaxDestTiles && num_tiles <= kMaxDestTiles - dst_exp_start,
        "dst_exp tile range exceeds active DEST");
    LLK_ASSERT(
        dst_mul_start < kMaxDestTiles && num_tiles <= kMaxDestTiles - dst_mul_start,
        "dst_mul tile range exceeds active DEST");
    LLK_ASSERT(
        (dst_exp_start + num_tiles <= dst_mul_start) || (dst_mul_start + num_tiles <= dst_exp_start),
        "dst_exp and dst_mul tile ranges must not overlap");

    const uint32_t base_tile = (dst_exp_start < dst_mul_start) ? dst_exp_start : dst_mul_start;
    const uint32_t exp_dest_offset = (dst_exp_start - base_tile) * exp_mul_pack_detail::kDestTileRows;
    const uint32_t mul_dest_offset = (dst_mul_start - base_tile) * exp_mul_pack_detail::kDestTileRows;

    // tile_regs_wait() stalls only TDMA/SYNC on MATH_PACK. Gate SFPU and CFG on
    // MATH_PACK > 0, drain prior SFPU before updating DEST base, and drain any
    // in-flight PACR in this section before SFPSTORE can overwrite DEST.
    TTI_SEMWAIT(
        p_stall::STALL_SFPU | p_stall::STALL_CFG, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO);
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU);
    TTI_STALLWAIT(p_stall::STALL_SFPU, p_stall::PACK);
    ckernel::math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(base_tile);
    ckernel::math::clear_dst_reg_addr();

    // Load exp_21f constants after MATH_PACK wait so LREG5..7 cannot race with
    // earlier math-thread SFPU work.
    TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_FLOATB, sfpu::Converter::hi16(exp_mul_pack_detail::kExpBias));
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_LOWER, sfpu::Converter::lo16(exp_mul_pack_detail::kExp21fC1));
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_UPPER, sfpu::Converter::hi16(exp_mul_pack_detail::kExp21fC1));
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_LOWER, sfpu::Converter::lo16(exp_mul_pack_detail::kExp21fC0));
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_UPPER, sfpu::Converter::hi16(exp_mul_pack_detail::kExp21fC0));

    constexpr auto kDestFormat = Fp32DestAccEn ? InstrModLoadStore::DEFAULT : InstrModLoadStore::FP16B;
    // Pack startup sets ADDR_MOD_7 to hold DEST and ADDR_MOD_6 to advance one vector.
    auto store = [exp_dest_offset, mul_dest_offset] {
        TT_SFPSTORE(p_sfpu::LREG0, kDestFormat, ADDR_MOD_7, exp_dest_offset);
        TT_SFPSTORE(p_sfpu::LREG4, kDestFormat, ADDR_MOD_6, mul_dest_offset);
    };

    // The last two replay slots hold the FP32 stores or the BF16 rounds.
    // For BF16, issue both stores inline after each execution, including vector 0.
    auto replay_body = [=] {
        constexpr unsigned kSfpCastSm32ToFp32Rne = 0U;
        constexpr unsigned kSfpGtSetVd = 8U;
        constexpr unsigned kSfpAndUseVb = 1U;
        constexpr unsigned kSfpSetExpArgExponent = 2U;

        TT_SFPLOAD(p_sfpu::LREG0, kDestFormat, ADDR_MOD_7, exp_dest_offset);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG12, p_sfpu::LREG5, p_sfpu::LREG3, 0 /*instr_mod1*/);
        TT_SFPLOAD(p_sfpu::LREG4, kDestFormat, ADDR_MOD_7, mul_dest_offset);
        TTI_SFPEXEXP(0 /*imm12_math*/, p_sfpu::LREG3, p_sfpu::LREG1, 0 /*instr_mod1*/);
        TTI_SFPEXMAN(0 /*imm12_math*/, p_sfpu::LREG3, p_sfpu::LREG0, 0 /*instr_mod1*/);
        TTI_SFPSHFT(0 /*imm12_math*/, p_sfpu::LREG1, p_sfpu::LREG0, 0 /*instr_mod1*/);
        TTI_SFPEXMAN(0 /*imm12_math*/, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPEXMAN_MOD1_PAD9);
        TTI_SFPCAST(p_sfpu::LREG1, p_sfpu::LREG1, kSfpCastSm32ToFp32Rne);
        TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG13, p_sfpu::LREG6, p_sfpu::LREG2, 0 /*instr_mod1*/);
        TTI_SFPGT(0 /*imm12_math*/, p_sfpu::LCONST_0, p_sfpu::LREG3, kSfpGtSetVd);
        TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG1, p_sfpu::LREG7, p_sfpu::LREG1, 0 /*instr_mod1*/);
        TTI_SFPAND(p_sfpu::LREG0, p_sfpu::LREG3, p_sfpu::LREG0, kSfpAndUseVb);
        TTI_SFPSETEXP(0 /*imm12_math*/, p_sfpu::LREG1, p_sfpu::LREG0, kSfpSetExpArgExponent);
        TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG4, p_sfpu::LCONST_0, p_sfpu::LREG4, 0 /*instr_mod1*/);
        if constexpr (Fp32DestAccEn) {
            store();
        } else {
            // SFPSTORE truncates to BF16. Round P only after SFPMUL consumes it,
            // covering the multiply latency before rounding the product.
            constexpr auto kNearest = sfpi::SFPSTOCHRND_RND_NEAREST;
            constexpr auto kToBf16 = sfpi::SFPSTOCHRND_MOD1_FP32_TO_FP16B;
            TTI_SFP_STOCH_RND(kNearest, 0 /*imm8_math*/, p_sfpu::LCONST_0, p_sfpu::LREG0, p_sfpu::LREG0, kToBf16);
            TTI_SFP_STOCH_RND(kNearest, 0 /*imm8_math*/, p_sfpu::LCONST_0, p_sfpu::LREG4, p_sfpu::LREG4, kToBf16);
        }
    };
    load_replay_buf<Exec>(exp_mul_pack_detail::kReplayStart, exp_mul_pack_detail::kReplayLen, replay_body);
    if constexpr (!Fp32DestAccEn) {
        store();
    }

    const uint32_t remaining_vectors = num_tiles * exp_mul_pack_detail::kVectorsPerTile - 1U;
#pragma GCC unroll 8
    for (uint32_t v = 0U; v < remaining_vectors; ++v) {
        TTI_REPLAY(
            exp_mul_pack_detail::kReplayStart,
            exp_mul_pack_detail::kReplayLen,
            0 /*execute_while_loading*/,
            0 /*load_mode*/);
        if constexpr (!Fp32DestAccEn) {
            store();
        }
    }

    // Hold subsequent PACR (pack_tile), ZEROACC, and SEMGET (tile_regs_release)
    // until all SFPU stores to DEST complete.
    TTI_STALLWAIT(p_stall::STALL_PACK | p_stall::STALL_MATH | p_stall::STALL_SYNC, p_stall::WAIT_SFPU);
}

}  // namespace ckernel
