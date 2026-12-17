// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/compute/common_globals.h"

#if defined(TRISC_PACK) && defined(ARCH_BLACKHOLE)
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
#endif

namespace ckernel {

#if defined(ARCH_BLACKHOLE)

// Pack-thread (TRISC_PACK) fused Blackhole FP32-DEST exp_21f + multiply:
//   DEST[dst_exp + t] = P = exp_21f(scale * DEST[dst_exp + t])
//   DEST[dst_mul + t] = P * DEST[dst_mul + t]
// for t in [0, num_tiles).
//
// Uses the exp_21f quadratic approximation (max relative error ~1.73e-3 across
// normal FP32 outputs, matching ckernel_sfpu_exp.h) fused with the multiply in
// SFPU LREGs so P is consumed without a DEST round-trip. Running on TRISC_PACK
// overlaps this SFPU work with TRISC_MATH FPU operations (e.g. matmul) on the
// opposite half of double-buffered DEST.
//
// Domain:
//   - Valid for all finite inputs with scale * x <= 88.7f
//     (scale * x / ln(2) + 127 < 255) and negative underflow down to -inf.
//     Omitting the +255.0f upper clamp keeps the zero-NOP fused body at
//     16 instructions so it fits inside TRISC_PACK replay slots [0, 16)
//     (ckernel::packer::replay_buf_offset); inputs with scale * x >= 88.72f
//     produce NaN or wrap and are unsupported.
//   - Underflow (scale * x < -87.34f, including -inf) masks the exponent to 0:
//     DEST[dst_exp] holds a non-negative FP32 subnormal (< 1.18e-38f) and
//     DEST[dst_mul] flushes to +0.0f in SFPMUL (DAZ with VC = LCONST_0).
//
// Preconditions:
//   - FP32 DEST accumulation enabled (DST_ACCUM_MODE or runtime
//     enable_fp32_dest_acc() with Fp32DestAccEn = true).
//   - Standard 32x32 tile geometry (4 faces of 16x16, 64 DEST rows per tile).
//   - Call exp_mul_21f_pack_init<ScaleBits>() at a quiescent point (e.g. kernel
//     startup) with no TRISC_MATH SFPU work in flight. Note that
//     tile_regs_wait() stalls only TDMA|SYNC (not SFPU|CFG) on MATH_PACK, so it
//     alone does not synchronize mid-kernel re-init against TRISC_MATH SFPU.
//   - Call exp_mul_21f_pack_tile / exp_mul_21f_pack_tiles between
//     tile_regs_wait() and pack_tile() / tile_regs_release().
//   - [dst_exp, dst_exp + num_tiles) and [dst_mul, dst_mul + num_tiles) must be
//     disjoint and within active FP32 DEST capacity (4 tiles in SyncHalf, 8 in
//     SyncFull).
//   - Overwrites TRISC_PACK replay buffer slots [0, 16) on every call; do not
//     interleave with pack modes or pack-thread SFPU ops whose MOP/replay lives
//     in [0, 16) (e.g. PackMode::Tilize, pack_block_contiguous,
//     pack_fast_tilize, sfpu_binary_bcast_pack) without re-initializing them.
//   - TRISC_MATH must not execute SFPU instructions concurrently (LREG0..15 are
//     shared); concurrent TRISC_MATH FPU operations on the other DEST half are
//     safe.

namespace exp_mul_pack_detail {
#ifdef TRISC_PACK
constexpr uint32_t kDestTileRows = 64U;
constexpr uint32_t kVectorsPerTile = 32U;
constexpr uint32_t kReplayStart = 0U;
constexpr uint32_t kReplayLen = 16U;

constexpr float kInvLn2 = 1.4426950408889634F;
constexpr float kExpBias = 127.0F;
// exp_21f quadratic minimax coefficients for 2^f on [0, 2^23).
constexpr float kExp21fC0 = 1.0017248F;
constexpr float kExp21fC1 = 7.839635491371155e-08F;
constexpr float kExp21fC2 = 4.791750143340323e-15F;

template <uint32_t ScaleBits>
ALWI void init_impl() {
    static_assert((ScaleBits & 0x7F800000U) != 0x7F800000U, "ScaleBits must be a finite IEEE-754 float32");
    static_assert(kReplayLen <= ckernel::packer::replay_buf_offset, "replay body exceeds packer replay_buf_offset");
    constexpr float kScale = __builtin_bit_cast(float, ScaleBits);
    constexpr float kScaledInvLn2 = kScale * kInvLn2;
    static_assert(
        (sfpu::Converter::as_uint(kScaledInvLn2) & 0x7F800000U) != 0x7F800000U, "scale / ln(2) must be finite");

    TTI_STALLWAIT(p_stall::STALL_CFG | p_stall::STALL_SFPU, p_stall::WAIT_SFPU);
    // llk_math_eltwise_unary_sfpu_init<SfpuType::exponential> already programs
    // ADDR_MOD_7 = {0, 0, 0}; only ADDR_MOD_6 needs a non-zero DEST stride.
    ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>([=] {
        addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);

        sfpu::_sfpu_load_config32_(
            p_sfpu::LREG12, sfpu::Converter::hi16(kScaledInvLn2), sfpu::Converter::lo16(kScaledInvLn2));
        sfpu::_sfpu_load_config32_(p_sfpu::LREG13, sfpu::Converter::hi16(kExp21fC2), sfpu::Converter::lo16(kExp21fC2));
    });
}

ALWI void run_tiles_impl(uint32_t dst_exp_start, uint32_t dst_mul_start, uint32_t num_tiles) {
    static_assert(kReplayLen <= ckernel::packer::replay_buf_offset, "replay body exceeds packer replay_buf_offset");
    if (num_tiles == 0U) {
        return;
    }

    constexpr uint32_t kMaxDestTiles = get_dest_max_tiles<DST_SYNC_MODE, true, DstTileShape::Tile32x32>();
    LLK_ASSERT(llk_assert_fp32_dest_acc_en, "exp_mul_21f_pack requires runtime FP32 DEST accumulation");
    LLK_ASSERT(
        dst_exp_start < kMaxDestTiles && num_tiles <= kMaxDestTiles - dst_exp_start,
        "dst_exp tile range exceeds active FP32 DEST");
    LLK_ASSERT(
        dst_mul_start < kMaxDestTiles && num_tiles <= kMaxDestTiles - dst_mul_start,
        "dst_mul tile range exceeds active FP32 DEST");
    LLK_ASSERT(
        (dst_exp_start + num_tiles <= dst_mul_start) || (dst_mul_start + num_tiles <= dst_exp_start),
        "dst_exp and dst_mul tile ranges must not overlap");

    const uint32_t base_tile = (dst_exp_start < dst_mul_start) ? dst_exp_start : dst_mul_start;
    const uint32_t exp_dest_offset = (dst_exp_start - base_tile) * kDestTileRows;
    const uint32_t mul_dest_offset = (dst_mul_start - base_tile) * kDestTileRows;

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
    TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_FLOATB, sfpu::Converter::hi16(kExpBias));
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_LOWER, sfpu::Converter::lo16(kExp21fC1));
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_UPPER, sfpu::Converter::hi16(kExp21fC1));
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_LOWER, sfpu::Converter::lo16(kExp21fC0));
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_UPPER, sfpu::Converter::hi16(kExp21fC0));

    // Record the 16-instruction zero-NOP body while executing vector 0, then
    // replay it for the remaining vectors. Every 2-cycle SFPMAD/SFPMUL latency
    // is covered by an independent 1-cycle op.
    load_replay_buf<Exec>(kReplayStart, kReplayLen, [exp_dest_offset, mul_dest_offset] {
        constexpr unsigned kSfpCastSm32ToFp32Rne = 0U;
        constexpr unsigned kSfpGtSetVd = 8U;
        constexpr unsigned kSfpAndUseVb = 1U;
        constexpr unsigned kSfpSetExpArgExponent = 2U;

        TT_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, exp_dest_offset);
        TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG12, p_sfpu::LREG5, p_sfpu::LREG3, 0);
        TT_SFPLOAD(p_sfpu::LREG4, InstrModLoadStore::DEFAULT, ADDR_MOD_7, mul_dest_offset);
        TTI_SFPEXEXP(0, p_sfpu::LREG3, p_sfpu::LREG1, 0);
        TTI_SFPEXMAN(0, p_sfpu::LREG3, p_sfpu::LREG0, 0);
        TTI_SFPSHFT(0, p_sfpu::LREG1, p_sfpu::LREG0, 0);
        TTI_SFPEXMAN(0, p_sfpu::LREG0, p_sfpu::LREG1, sfpi::SFPEXMAN_MOD1_PAD9);
        TTI_SFPCAST(p_sfpu::LREG1, p_sfpu::LREG1, kSfpCastSm32ToFp32Rne);
        TTI_SFPMAD(p_sfpu::LREG1, p_sfpu::LREG13, p_sfpu::LREG6, p_sfpu::LREG2, 0);
        TTI_SFPGT(0, p_sfpu::LCONST_0, p_sfpu::LREG3, kSfpGtSetVd);
        TTI_SFPMAD(p_sfpu::LREG2, p_sfpu::LREG1, p_sfpu::LREG7, p_sfpu::LREG1, 0);
        TTI_SFPAND(p_sfpu::LREG0, p_sfpu::LREG3, p_sfpu::LREG0, kSfpAndUseVb);
        TTI_SFPSETEXP(0, p_sfpu::LREG1, p_sfpu::LREG0, kSfpSetExpArgExponent);
        TTI_SFPMUL(p_sfpu::LREG0, p_sfpu::LREG4, p_sfpu::LCONST_0, p_sfpu::LREG4, 0);
        TT_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, exp_dest_offset);
        TT_SFPSTORE(p_sfpu::LREG4, InstrModLoadStore::DEFAULT, ADDR_MOD_6, mul_dest_offset);
    });

    const uint32_t remaining_vectors = num_tiles * kVectorsPerTile - 1U;
#pragma GCC unroll 8
    for (uint32_t v = 0U; v < remaining_vectors; ++v) {
        TTI_REPLAY(kReplayStart, kReplayLen, 0, 0);
    }

    ckernel::math::clear_dst_reg_addr();
    // Hold subsequent PACR (pack_tile), ZEROACC, and SEMGET (tile_regs_release)
    // until all SFPU stores to DEST complete.
    TTI_STALLWAIT(p_stall::STALL_PACK | p_stall::STALL_MATH | p_stall::STALL_SYNC, p_stall::WAIT_SFPU);
}
#endif
}  // namespace exp_mul_pack_detail

/**
 * @brief Initialize TRISC_PACK SFPU state and programmable constants for exp_mul_21f_pack.
 *
 * Programs LREG12 = scale / ln(2), LREG13 = c2, and ADDR_MOD_6/7 on TRISC_PACK.
 * Must be called at a quiescent point with no TRISC_MATH SFPU work in flight.
 *
 * @tparam ScaleBits     IEEE-754 float32 bit pattern of the input scale (defaults to 1.0f).
 * @tparam Fp32DestAccEn Compile-time FP32 DEST check (defaults to DST_ACCUM_MODE; set true if
 *                       FP32 DEST is enabled dynamically via enable_fp32_dest_acc()).
 */
template <uint32_t ScaleBits = 0x3F800000U, bool Fp32DestAccEn = DST_ACCUM_MODE>
ALWI void exp_mul_21f_pack_init() {
    static_assert(Fp32DestAccEn, "exp_mul_21f_pack requires FP32 DEST accumulation (DST_ACCUM_MODE)");
    PACK((exp_mul_pack_detail::init_impl<ScaleBits>()));
}

/**
 * @brief Run fused exp_21f + multiply on TRISC_PACK across contiguous DEST tile pairs.
 *
 * For each t in [0, num_tiles):
 *   DEST[dst_exp_start + t] = P = exp_21f(scale * DEST[dst_exp_start + t])
 *   DEST[dst_mul_start + t] *= P
 *
 * Must be called between tile_regs_wait() and pack_tile() / tile_regs_release().
 *
 * @tparam Fp32DestAccEn Compile-time FP32 DEST check (defaults to DST_ACCUM_MODE).
 * @param  dst_exp_start First DEST tile index for exponentiation.
 * @param  dst_mul_start First DEST tile index to multiply in place by P.
 * @param  num_tiles     Number of contiguous tile pairs (0 is a no-op).
 */
template <bool Fp32DestAccEn = DST_ACCUM_MODE>
ALWI void exp_mul_21f_pack_tiles(uint32_t dst_exp_start, uint32_t dst_mul_start, uint32_t num_tiles) {
    static_assert(Fp32DestAccEn, "exp_mul_21f_pack requires FP32 DEST accumulation (DST_ACCUM_MODE)");
    PACK((exp_mul_pack_detail::run_tiles_impl(dst_exp_start, dst_mul_start, num_tiles)));
}

/**
 * @brief Run fused exp_21f + multiply on TRISC_PACK for one DEST tile pair.
 *
 * Computes DEST[dst_exp] = P = exp_21f(scale * DEST[dst_exp]) and DEST[dst_mul] *= P.
 * Must be called between tile_regs_wait() and pack_tile() / tile_regs_release().
 * Prefer exp_mul_21f_pack_tiles() for contiguous ranges to amortize the SFPU drain,
 * LREG5..7 constant loads, and replay-buffer recording across tiles.
 *
 * @tparam Fp32DestAccEn Compile-time FP32 DEST check (defaults to DST_ACCUM_MODE).
 * @param  dst_exp       DEST tile index for exponentiation.
 * @param  dst_mul       DEST tile index to multiply in place by P.
 */
template <bool Fp32DestAccEn = DST_ACCUM_MODE>
ALWI void exp_mul_21f_pack_tile(uint32_t dst_exp, uint32_t dst_mul) {
    exp_mul_21f_pack_tiles<Fp32DestAccEn>(dst_exp, dst_mul, 1U);
}

#endif  // ARCH_BLACKHOLE

}  // namespace ckernel
