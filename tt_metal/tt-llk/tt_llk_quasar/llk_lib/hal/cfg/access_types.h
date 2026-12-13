// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

namespace hal::cfg
{

/**
 * @brief How a Quasar configuration access reaches hardware.
 *
 * - MMIO: TRISC memory-mapped access to TENSIX_CFG_BASE. For shadowed words (0..79), MMIO
 *   writes bypass shadow and go straight to live unless TTSync would stall or an earlier
 *   shadow write in the same generation is already pending commit (committed to live by
 *   TTSync or COMMIT_SHADOW), and MMIO reads may return the shadow copy while pending.
 *   Partial-word MMIO writes that do not cover all defined fields of a shadowed word are
 *   rejected at compile time; write all defined fields of the word or use TensixCfgUnit /
 *   RvWrcfg. Words 80..375 are unshadowed live registers.
 *   @note With TTSync CFG tracking enabled, placing a barrier instruction (STALLWAIT, SEMWAIT,
 *         WAIT_TILES, WAIT_FREE) directly behind STALLWAIT(..., TRISC_CFG) can deadlock against
 *         a pending MMIO CFG write waiting to drain.
 * - TensixCfgUnit: Tensix Configuration Unit instructions (9-bit RMWCIB0..3, WRCFG,
 *   RDCFG, 9-bit CFGSHIFTMASK, COMMIT_SHADOW), which operate directly on live state.
 * - RvWrcfg: RISC-V register-to-CFG byte-masked 32/64-bit write instruction (RV_WRCFG),
 *   which executes in one cycle in the Config Unit directly on live state.
 */
enum class Access : std::uint8_t
{
    MMIO,
    TensixCfgUnit,
    RvWrcfg
};

/** @brief Width of a GPR-backed WRCFG transfer. */
enum class GprTransferSize : std::uint8_t
{
    Bits32,
    Bits128
};

/**
 * @brief Explicit ordering policy for two-cycle CFG instructions (WRCFG, CFGSHIFTMASK).
 *
 * A non-CFG instruction immediately following WRCFG or CFGSHIFTMASK must not consume the
 * updated configuration; one NOP of separation is enough. Deferred emits no NOP; request
 * Wait when the next non-CFG instruction consumes the written configuration.
 */
enum class Completion : std::uint8_t
{
    Deferred,
    Wait
};

/**
 * @brief Scratch register section consumed by CFGSHIFTMASK (2-bit scratch_sel field).
 *
 * S0/S1/S2 select Scratch[Unpack/Math/Pack] directly. Thread selects Scratch[CurrentThread]
 * (the only way Sfpu can select Scratch[Sfpu]).
 */
enum class ScratchSec : std::uint8_t
{
    S0     = 0,
    S1     = 1,
    S2     = 2,
    Thread = 3
};

/**
 * @brief Arithmetic/bitwise operation performed by CFGSHIFTMASK (3-bit operation field).
 *
 * Let `s = rotr(scratch & mask, right_shift)`. The *Not operations complement the entire
 * 32-bit `s` (`~s`), so bits outside the rotated mask window become 1 before the bitwise op.
 */
enum class ShiftMaskOp : std::uint8_t
{
    Or     = 0b000, ///< old_masked |  s
    And    = 0b001, ///< old_masked &  s
    Xor    = 0b010, ///< old_masked ^  s
    Add    = 0b011, ///< old_masked +  s
    OrNot  = 0b100, ///< old_masked | ~s  (sets bits outside the mask window to 1)
    AndNot = 0b101, ///< old_masked & ~s
    XorNot = 0b110, ///< old_masked ^ ~s  (flips bits outside the mask window)
    Sub    = 0b111  ///< old_masked -  s
};

/** @brief Whether CFGSHIFTMASK clears the masked bits in the destination word before applying the op. */
enum class OldValueMask : std::uint8_t
{
    ClearMasked = 0, ///< Mask old_val with ~shifted_mask before applying op.
    PreserveOld = 1  ///< Keep old_val unmasked (disable_mask_on_old_val = 1).
};

} // namespace hal::cfg
