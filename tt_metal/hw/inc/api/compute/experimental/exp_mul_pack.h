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
#include "llk_math_eltwise_unary_sfpu_init.h"
#include "sfpi.h"
#endif

namespace ckernel {

#if defined(ARCH_BLACKHOLE)

// Pack-thread (TRISC_PACK) fused Blackhole FP32-DEST exp_21f + multiply:
//   DEST[dst + t]                 = P = exp_21f(scale * DEST[dst + t])
//   DEST[dst + t + MulTileOffset] *= P
// for t in [0, num_tiles).
//
// Designed for softmax inputs where scale * x <= 0 (omits the +255.0f upper
// clamp; negative underflow and -inf are masked via SFPGT + SFPAND). The
// 16-instruction zero-NOP vector body is recorded once into TRISC_PACK's SFPU
// replay buffer slots [0, 16) in init, and LREG5..7 constants are loaded once
// per block via exp_mul_21f_pack_load_consts().
//
// Preconditions:
//   - FP32 DEST accumulation enabled (DST_ACCUM_MODE == true).
//   - MulTileOffset >= 1, and [dst, dst + num_tiles + MulTileOffset) fits in
//     the active DEST half.
//   - LREG12..13 hold scale * (1/ln2) and c2 (from exp_mul_21f_pack_init).
//   - LREG5..7 hold 127.0f, c1, c0 (from exp_mul_21f_pack_load_consts).
//   - TRISC_PACK replay buffer slots [0, 16) are preserved across calls
//     (standard PackMode::Default pack_tile does not use TRISC_PACK's replay
//     buffer).

namespace exp_mul_pack_detail {
#ifdef TRISC_PACK
constexpr uint32_t kDestTileRows = 64U;
constexpr uint32_t kVectorsPerTile = 32U;
constexpr uint32_t kReplayStart = 0U;
constexpr uint32_t kReplayLen = 16U;

template <uint32_t MulTileOffset, uint32_t ScaleBits>
ALWI void init_impl() {
    static_assert(MulTileOffset >= 1U, "MulTileOffset must be at least 1");
    constexpr uint32_t kMulDestOffset = MulTileOffset * kDestTileRows;
    static_assert(kMulDestOffset < (1U << 13), "MulTileOffset exceeds 13-bit SFPLOAD/SFPSTORE offset");
    static_assert(kReplayLen <= ckernel::packer::replay_buf_offset, "replay body exceeds SFPU replay window");

    ckernel::llk_math_eltwise_unary_sfpu_init<SfpuType::exponential>([] {
        addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 0}}.set(ADDR_MOD_7);
        addr_mod_t{.srca = {.incr = 0}, .srcb = {.incr = 0}, .dest = {.incr = 2}}.set(ADDR_MOD_6);

        constexpr float kScale = __builtin_bit_cast(float, ScaleBits);
        constexpr float kScaledInvLn2 = kScale * 1.4426950408889634F;
        constexpr uint32_t kScaledBits = __builtin_bit_cast(uint32_t, kScaledInvLn2);
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, static_cast<uint16_t>(kScaledBits >> 16));
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, static_cast<uint16_t>(kScaledBits & 0xFFFFU));
        TTI_SFPCONFIG(0, p_sfpu::LREG12, 0);

        // LREG13 = c2 = 4.791750143340323e-15f (0x27aca418)
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_UPPER, 0x27ac);
        TTI_SFPLOADI(p_sfpu::LREG0, sfpi::SFPLOADI_MOD0_LOWER, 0xa418);
        TTI_SFPCONFIG(0, p_sfpu::LREG13, 0);

        // 16-instruction zero-NOP fused exp_21f + mul body, recorded once:
        // every 2-cycle SFPMAD/SFPMUL latency is covered by an independent op.
        load_replay_buf<NoExec>(kReplayStart, kReplayLen, [] {
            constexpr unsigned kSfpCastSm32ToFp32Rne = 0U;
            constexpr unsigned kSfpGtSetVd = 8U;
            constexpr unsigned kSfpAndUseVb = 1U;
            constexpr unsigned kSfpSetExpArgExponent = 2U;

            TTI_SFPLOAD(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
            TTI_SFPMAD(p_sfpu::LREG0, p_sfpu::LREG12, p_sfpu::LREG5, p_sfpu::LREG3, 0);
            TTI_SFPLOAD(p_sfpu::LREG4, InstrModLoadStore::DEFAULT, ADDR_MOD_7, kMulDestOffset);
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
            TTI_SFPSTORE(p_sfpu::LREG0, InstrModLoadStore::DEFAULT, ADDR_MOD_7, 0);
            TTI_SFPSTORE(p_sfpu::LREG4, InstrModLoadStore::DEFAULT, ADDR_MOD_6, kMulDestOffset);
        });
    });
}

ALWI void load_consts_impl() {
    // LREG5 = 127.0f, LREG6 = c1 (7.839635491371155e-08f), LREG7 = c0 (1.0017248f)
    TTI_SFPLOADI(p_sfpu::LREG5, sfpi::SFPLOADI_MOD0_FLOATB, 0x42fe);
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_UPPER, 0x33a8);
    TTI_SFPLOADI(p_sfpu::LREG6, sfpi::SFPLOADI_MOD0_LOWER, 0x5ada);
    TTI_SFPLOADI(p_sfpu::LREG7, sfpi::SFPLOADI_MOD0_FLOATA, 0x3c02);
}

ALWI void run_tiles_impl(uint32_t dst_start, uint32_t num_tiles) {
    // tile_regs_wait() holds only the packer (TDMA/SYNC) until math commits.
    // Gate SFPU and CFG on MATH_PACK > 0, and drain any prior SFPU work before
    // updating DEST_TARGET_REG_CFG_MATH_Offset.
    TTI_SEMWAIT(p_stall::STALL_SFPU | p_stall::STALL_CFG, semaphore::t6_sem(semaphore::MATH_PACK), p_stall::STALL_ON_ZERO);
    TTI_STALLWAIT(p_stall::STALL_CFG, p_stall::WAIT_SFPU);
    ckernel::math::set_dst_write_addr<DstTileShape::Tile32x32, UnpackDestination::SrcRegs>(dst_start);
    for (uint32_t t = 0U; t < num_tiles; ++t) {
#pragma GCC unroll 8
        for (uint32_t v = 0U; v < kVectorsPerTile; ++v) {
            TTI_REPLAY(kReplayStart, kReplayLen, 0, 0);
        }
    }
    ckernel::math::clear_dst_reg_addr();
    TTI_STALLWAIT(p_stall::STALL_PACK, p_stall::WAIT_SFPU);
}
#endif
}  // namespace exp_mul_pack_detail

template <uint32_t MulTileOffset, uint32_t ScaleBits>
ALWI void exp_mul_21f_pack_init() {
    PACK((exp_mul_pack_detail::init_impl<MulTileOffset, ScaleBits>()));
}

ALWI void exp_mul_21f_pack_load_consts() {
    PACK((exp_mul_pack_detail::load_consts_impl()));
}

ALWI void exp_mul_21f_pack_tiles(uint32_t dst_start, uint32_t num_tiles) {
    PACK((exp_mul_pack_detail::run_tiles_impl(dst_start, num_tiles)));
}

ALWI void exp_mul_21f_pack_tile(uint32_t dst) {
    PACK((exp_mul_pack_detail::run_tiles_impl(dst, 1U)));
}

#endif  // ARCH_BLACKHOLE

}  // namespace ckernel
