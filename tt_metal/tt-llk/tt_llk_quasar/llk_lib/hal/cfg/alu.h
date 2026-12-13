// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
// offsets source: tt_metal/tt-llk/tt_llk_quasar/common/inc/cfg_defines.h
#pragma once

#include <cstdint>

#include "../utils/validate.h"
#include "detail/for_each.h"
#include "field.h"

namespace hal::cfg
{

// ============================================================
// ALU (words 0..11, shadowed: shadow slots 0..2)
// ============================================================

// 128-bit slot anchors for COMMIT_SHADOW / 128-bit WRCFG / MMIO arrays covering ALU slots 0..2.
inline constexpr Field AluReg0 {0, 0, 128}; ///< ALU shadow slot 0 (words 0..3).
inline constexpr Field AluReg1 {4, 0, 128}; ///< ALU shadow slot 1 (words 4..7).
inline constexpr Field AluReg2 {8, 0, 128}; ///< ALU shadow slot 2 (words 8..11).

class AluFormatSpecReg
{
public:
    // Field {word, shamt, width}
    static constexpr Field Raw {0, 0, 32};
    static constexpr Field SrcA_val {0, 0, 8};
    static constexpr Field SrcA_override {0, 8, 1};
    static constexpr Field SrcB_val {0, 9, 8};
    static constexpr Field SrcB_override {0, 17, 1};
    static constexpr Field Dstacc_val {0, 18, 8};
    static constexpr Field Dstacc_override {0, 26, 1};
};

class AluRoundingMode
{
public:
    static constexpr Field Fpu_srnd_en {1, 0, 1};
    static constexpr Field Padding {1, 3, 10};
    static constexpr Field GS_LF {1, 13, 1};
    static constexpr Field Bfp8_HF {1, 14, 1};
};

class AluFormatSpecReg0
{
public:
    static constexpr Field SrcA {1, 15, 8};
};

class AluFormatSpecReg1
{
public:
    static constexpr Field SrcB {1, 23, 8};
};

class AluFormatSpecReg2
{
public:
    static constexpr Field Dstacc {2, 0, 8};
};

class AluAccCtrl
{
public:
    static constexpr Field Fp32_enabled {2, 8, 1};
    static constexpr Field SFPU_Fp32_enabled {2, 9, 1};
    static constexpr Field INT8_math_enabled {2, 10, 1};
    static constexpr Field Zero_Flag_disabled_src {3, 0, 1};
    static constexpr Field Zero_Flag_disabled_dst {3, 1, 1};
};

/**
 * @brief One TRISC's RISC_DEST_ACCESS_CTRL fields.
 *
 * SEC0..SEC2 pack all three fields at 5-bit stride in word 3; SEC3's fmt field
 * wraps to word 7 bit 16 because bit 31 of word 3 cannot hold 3 bits.
 */
struct RiscDestAccessCtrlEntry
{
    Field NoSwizzle;
    Field UnsignedInt;
    Field Fmt;
};

namespace detail
{
constexpr RiscDestAccessCtrlEntry make_risc_dest_access_ctrl(const std::uint32_t thread)
{
    hal::detail::require(thread < TriscThreadCount, "RiscDestAccessCtrl thread index must be in [0, 3]");
    switch (thread)
    {
        case 0u:
            return {{3, 14, 1}, {3, 15, 1}, {3, 16, 3}};
        case 1u:
            return {{3, 19, 1}, {3, 20, 1}, {3, 21, 3}};
        case 2u:
            return {{3, 24, 1}, {3, 25, 1}, {3, 26, 3}};
        default:
            return {{3, 29, 1}, {3, 30, 1}, {7, 16, 3}};
    }
}
} // namespace detail

inline constexpr detail::ThreadEntryTable<RiscDestAccessCtrlEntry, detail::make_risc_dest_access_ctrl> RiscDestAccessCtrl {};

class StateResetEn
{
public:
    static constexpr Field Raw {4, 0, 32};
    static constexpr Field Enable {4, 0, 1};
};

class DestRegwBase
{
public:
    static constexpr Field Base {6, 0, 16};
};

class DestSpBase
{
public:
    static constexpr Field Base {7, 0, 16};
};

class DisableImpliedSrcsFormat
{
public:
    static constexpr Field Disable {7, 19, 1};
};

class SfpuSrcsBankFormat
{
public:
    static constexpr Field Bank0 {7, 20, 4};
    static constexpr Field Bank1 {7, 24, 4};
};

/** @brief One TRISC's DEST_TARGET_REG_CFG_MATH entry (words 8..11). */
struct DestTargetRegCfgMathEntry
{
    Field Raw;
    Field Offset;
};

namespace detail
{
constexpr DestTargetRegCfgMathEntry make_dest_target_reg_cfg_math(const std::uint32_t thread)
{
    const std::uint32_t w = 8u + thread;
    return {{w, 0, 32}, {w, 0, 12}};
}
} // namespace detail

inline constexpr detail::ThreadEntryTable<DestTargetRegCfgMathEntry, detail::make_dest_target_reg_cfg_math> DestTargetRegCfgMath {};

} // namespace hal::cfg
