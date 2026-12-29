// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/compute/common_globals.h"

#if defined(TRISC_PACK) && defined(ARCH_BLACKHOLE)
#include "experimental/llk_sfpu/ckernel_sfpu_exp_mul_pack.h"
#endif

namespace ckernel {

// Pack-thread (TRISC_PACK) fused Blackhole exp_21f + multiply:
//   DEST[dst_exp + t] = P = exp_21f(scale * DEST[dst_exp + t])
//   DEST[dst_mul + t] = P * DEST[dst_mul + t]
// for t in [0, num_tiles).
//
// Uses the exp_21f quadratic approximation (max relative error ~1.73e-3 across
// normal FP32 outputs, matching ckernel_sfpu_exp.h) fused with the multiply in
// SFPU LREGs so the multiply always uses the unrounded FP32 P. With BF16 DEST,
// both results are rounded independently to nearest before storing. Running on
// TRISC_PACK overlaps this SFPU work with TRISC_MATH FPU operations (e.g. matmul)
// on the opposite half of double-buffered DEST.
//
// Domain:
//   - Valid for all finite inputs with scale * x <= 88.7f
//     (scale * x / ln(2) + 127 < 255) and negative underflow down to -inf.
//     The 16-instruction replay omits the upper clamp; inputs with
//     scale * x >= 88.72f produce NaN or wrap and are unsupported.
//   - Nonzero scale / ln(2) must be a normal float32 (SFPMAD flushes subnormal
//     operands to zero); ScaleBits == 0 (+0.0f / -0.0f) is allowed.
//   - Underflow (scale * x < -87.34f, including -inf) masks the exponent of P
//     to zero. SFPSTORE flushes P to +0.0f, and SFPMUL treats P as zero.
//
// Usage notes:
//   - Blackhole only; FP32 or BF16 DEST (not FP16). Fp32DestAccEn must match
//     the active DEST mode, not the packed output format. Override the default
//     on init and tile calls when changing DEST mode at runtime.
//   - Standard 32x32 tile geometry (4 faces of 16x16, 64 DEST rows per tile).
//   - Call exp_mul_21f_pack_init<ScaleBits>() at a quiescent point (e.g. kernel
//     startup) with no TRISC_MATH SFPU work in flight. Note that
//     tile_regs_wait() stalls only TDMA|SYNC (not SFPU|CFG) on MATH_PACK, so it
//     alone does not synchronize mid-kernel re-init against TRISC_MATH SFPU.
//   - exp_mul_21f_pack_init() programs shared SFPU constants LREG12/LREG13
//     (vConstFloatPrgm0/1); no other SFPU init may run on either TRISC_MATH or
//     TRISC_PACK between exp_mul_21f_pack_init() and a subsequent
//     exp_mul_21f_pack_tile(s)() without re-calling exp_mul_21f_pack_init()
//     (and conversely, exp_mul_21f_pack_init() overwrites prior LREG12/LREG13
//     state).
//   - Call exp_mul_21f_pack_tile / exp_mul_21f_pack_tiles between
//     tile_regs_wait() and pack_tile() / tile_regs_release().
//   - [dst_exp, dst_exp + num_tiles) and [dst_mul, dst_mul + num_tiles) must be
//     disjoint and within active DEST capacity (SyncHalf/SyncFull: 4/8 tiles
//     for FP32, 8/16 for BF16).
//   - Overwrites TRISC_PACK replay buffer slots [0, 16) on every call; do not
//     interleave with pack modes or pack-thread SFPU ops whose MOP/replay lives
//     in [0, 16) (e.g. PackMode::Tilize, pack_block_contiguous,
//     pack_fast_tilize, sfpu_binary_bcast_pack) without re-initializing them.
//   - TRISC_MATH must not execute SFPU instructions concurrently (LREG0..15 are
//     shared); concurrent TRISC_MATH FPU operations on the other DEST half are
//     safe.

#if !defined(ARCH_BLACKHOLE)
namespace exp_mul_pack_detail {
template <bool>
inline constexpr bool kUnsupportedArch = false;
}  // namespace exp_mul_pack_detail
#endif

/**
 * @brief Initialize TRISC_PACK SFPU state and programmable constants for exp_mul_21f_pack.
 *
 * Programs LREG12 = scale / ln(2) and LREG13 = c2 on TRISC_PACK.
 * Relies on compute_kernel_hw_startup() to configure ADDR_MOD_6/7.
 *
 * @tparam ScaleBits     IEEE-754 float32 bit pattern of the input scale (defaults to 1.0f).
 * @tparam Fp32DestAccEn True for FP32 DEST, false for BF16 (defaults to DST_ACCUM_MODE).
 * @note Call at a quiescent point with no TRISC_MATH SFPU work in flight.
 */
template <uint32_t ScaleBits = 0x3F800000U, bool Fp32DestAccEn = DST_ACCUM_MODE>
ALWI void exp_mul_21f_pack_init() {
#if defined(ARCH_BLACKHOLE)
    PACK((llk_pack_exp_mul_21f_init<ScaleBits, Fp32DestAccEn>()));
#else
    static_assert(
        exp_mul_pack_detail::kUnsupportedArch<Fp32DestAccEn>, "exp_mul_21f_pack is supported on Blackhole only");
#endif
}

/**
 * @brief Run fused exp_21f + multiply on TRISC_PACK across contiguous DEST tile pairs.
 *
 * For each t in [0, num_tiles):
 *   DEST[dst_exp_start + t] = P = exp_21f(scale * DEST[dst_exp_start + t])
 *   DEST[dst_mul_start + t] *= P
 *
 * @tparam Fp32DestAccEn True for FP32 DEST, false for BF16 (defaults to DST_ACCUM_MODE).
 * @param  dst_exp_start First DEST tile index for exponentiation.
 * @param  dst_mul_start First DEST tile index to multiply in place by P.
 * @param  num_tiles     Number of contiguous tile pairs (0 is a no-op).
 * @note Call between tile_regs_wait() and pack_tile() / tile_regs_release().
 */
template <bool Fp32DestAccEn = DST_ACCUM_MODE>
ALWI void exp_mul_21f_pack_tiles(
    [[maybe_unused]] uint32_t dst_exp_start,
    [[maybe_unused]] uint32_t dst_mul_start,
    [[maybe_unused]] uint32_t num_tiles) {
#if defined(ARCH_BLACKHOLE)
    PACK((llk_pack_exp_mul_21f_tiles<Fp32DestAccEn>(dst_exp_start, dst_mul_start, num_tiles)));
#else
    static_assert(
        exp_mul_pack_detail::kUnsupportedArch<Fp32DestAccEn>, "exp_mul_21f_pack is supported on Blackhole only");
#endif
}

/**
 * @brief Run fused exp_21f + multiply on TRISC_PACK for one DEST tile pair.
 *
 * Computes DEST[dst_exp] = P = exp_21f(scale * DEST[dst_exp]) and DEST[dst_mul] *= P.
 *
 * @tparam Fp32DestAccEn True for FP32 DEST, false for BF16 (defaults to DST_ACCUM_MODE).
 * @param  dst_exp       DEST tile index for exponentiation.
 * @param  dst_mul       DEST tile index to multiply in place by P.
 * @note Call between tile_regs_wait() and pack_tile() / tile_regs_release().
 * @note Prefer exp_mul_21f_pack_tiles() for contiguous ranges to amortize the SFPU drain,
 *       LREG5..7 constant loads, and replay-buffer recording across tiles.
 */
template <bool Fp32DestAccEn = DST_ACCUM_MODE>
ALWI void exp_mul_21f_pack_tile(uint32_t dst_exp, uint32_t dst_mul) {
    exp_mul_21f_pack_tiles<Fp32DestAccEn>(dst_exp, dst_mul, 1U /*num_tiles*/);
}

}  // namespace ckernel
