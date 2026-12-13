// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
//
// offsets source: tt_metal/tt-llk/tt_llk_quasar/common/inc/cfg_defines.h
#pragma once

#include <array>
#include <cstdint>

#include "../utils/validate.h"
#include "detail/for_each.h"
#include "field.h"

namespace hal::cfg
{

// ============================================================
// PACK (THCON_PACKER0..1, words 48..79, shadowed: shadow slots 12..19)
// ============================================================

namespace detail
{
inline constexpr std::uint32_t PackerCount   = 2u;
inline constexpr std::uint32_t EdgeMaskCount = 4u;
inline constexpr std::uint32_t FaceCount     = 4u;
} // namespace detail

/** @brief THCON_PACKER0_REG0 (words 48..51, Dest -> L1). */
struct Packer0Reg0Fields
{
    static constexpr Field Raw {48, 0, 128};
    static constexpr Field InDataFormat {48, 0, 8};
    static constexpr Field ReadMode {48, 8, 2};
    static constexpr Field DestRegWrapMode {48, 10, 2};
    static constexpr Field L1Acc {48, 12, 1};
    static constexpr Field ZeroWrite {48, 13, 1};
    static constexpr Field ExpThresholdEn {48, 14, 1};
    static constexpr Field ExpThreshold {48, 15, 8};
    static constexpr Field IntDescaleEnable {48, 23, 1};
    static constexpr Field IntDescaleMode {48, 25, 3};
    static constexpr Field StochRndEn {48, 28, 1};
    static constexpr Field SelfCheckEn {48, 29, 1};
    static constexpr Field SrcAddrOffset {49, 0, 20};
    static constexpr Field UntilizeDstAddrOffset {50, 0, 20};
    static constexpr Field WrapTileDim {51, 0, 18};
};

/** @brief THCON_PACKER1_REG0 (words 64..67, SrcS -> L1). */
struct Packer1Reg0Fields
{
    static constexpr Field Raw {64, 0, 128};
    static constexpr Field InDataFormat {64, 0, 8};
    static constexpr Field L1Acc {64, 12, 1};
    static constexpr Field ZeroWrite {64, 13, 1};
    static constexpr Field ExpThresholdEn {64, 14, 1};
    static constexpr Field ExpThreshold {64, 15, 8};
    static constexpr Field IntDescaleEnable {64, 23, 1};
    static constexpr Field IntDescaleMode {64, 25, 3};
    static constexpr Field StochRndEn {64, 28, 1};
    static constexpr Field SrcAddrOffset {65, 0, 20};
    static constexpr Field InstrnLoopCount {65, 20, 8};
    static constexpr Field InstrnCount {65, 28, 2};
    static constexpr Field DisableSrcsOffset {65, 30, 1};
    static constexpr Field WrapTileDim {66, 0, 18};
};

/** @brief THCON_PACKER0_REG1 (words 52..55). */
struct Packer0Reg1Fields
{
    static constexpr Field Raw {52, 0, 128};
    static constexpr std::array<Field, detail::EdgeMaskCount> EdgeMask {{
        {52, 0, 16},
        {52, 16, 16},
        {53, 0, 16},
        {53, 16, 16},
    }};
    static constexpr Field EdgeMaskMode {54, 0, 2};
    static constexpr Field PackUntilizeSrcZStride {54, 2, 8};
    static constexpr Field PackUntilizeDstZStride {54, 10, 16};
    static constexpr Field PackStrideOffset0 {55, 0, 16};
    static constexpr Field PackStrideOffset1 {55, 16, 16};
};

/** @brief THCON_PACKER1_REG1 (words 68..71). */
struct Packer1Reg1Fields
{
    static constexpr Field Raw {68, 0, 128};
    static constexpr std::array<Field, detail::EdgeMaskCount> EdgeMask {{
        {68, 0, 16},
        {68, 16, 16},
        {69, 0, 16},
        {69, 16, 16},
    }};
    static constexpr Field EdgeMaskMode {70, 0, 2};
    static constexpr Field PackStrideOffset0 {71, 0, 16};
    static constexpr Field PackStrideOffset1 {71, 16, 16};
};

/** @brief THCON_PACKER<P>_REG2 (4 words: face 0..3 edge mask selectors). */
struct PackerReg2Fields
{
    Field Raw;
    std::array<Field, detail::FaceCount> EdgeMaskSelectFace;
};

namespace detail
{
constexpr PackerReg2Fields make_packer_reg2(const std::uint32_t base_word)
{
    return {
        {base_word, 0, 128},
        {{
            {base_word + 0u, 0, 32},
            {base_word + 1u, 0, 32},
            {base_word + 2u, 0, 32},
            {base_word + 3u, 0, 32},
        }},
    };
}
} // namespace detail

/** @brief THCON_PACKER<P>_REG3 (4 words: ReLU and strided pack controls). */
struct PackerReg3Fields
{
    Field Raw;
    Field ReluMode;
    Field PackStrideValSource;
    Field PackStrideNoWrite;
    Field PackStrideRowMask;
    Field PackStrideColMask;
    Field ReluThreshold;
    Field PackStrideMaskVal;
    Field PackStrideOffset2;
    Field PackStrideOffset3;
};

namespace detail
{
constexpr PackerReg3Fields make_packer_reg3(const std::uint32_t base_word)
{
    return {
        {base_word, 0, 128},
        {base_word + 0u, 0, 2},
        {base_word + 0u, 2, 1},
        {base_word + 0u, 3, 1},
        {base_word + 0u, 4, 4},
        {base_word + 0u, 8, 16},
        {base_word + 1u, 0, 32},
        {base_word + 2u, 0, 32},
        {base_word + 3u, 0, 16},
        {base_word + 3u, 16, 16},
    };
}
} // namespace detail

template <std::uint32_t Index>
struct PackerEntry;

template <>
struct PackerEntry<0>
{
    static constexpr Packer0Reg0Fields Reg0 {};
    static constexpr Packer0Reg1Fields Reg1 {};
    static constexpr PackerReg2Fields Reg2 = detail::make_packer_reg2(56);
    static constexpr PackerReg3Fields Reg3 = detail::make_packer_reg3(60);
};

template <>
struct PackerEntry<1>
{
    static constexpr Packer1Reg0Fields Reg0 {};
    static constexpr Packer1Reg1Fields Reg1 {};
    static constexpr PackerReg2Fields Reg2 = detail::make_packer_reg2(72);
    static constexpr PackerReg3Fields Reg3 = detail::make_packer_reg3(76);
};

inline constexpr PackerEntry<0> Packer0 {};
inline constexpr PackerEntry<1> Packer1 {};

/** @brief Uniform view of fields shared across Packer0 and Packer1. */
struct PackerCommonReg0
{
    Field Raw;
    Field InDataFormat;
    Field L1Acc;
    Field ZeroWrite;
    Field ExpThresholdEn;
    Field ExpThreshold;
    Field IntDescaleEnable;
    Field IntDescaleMode;
    Field StochRndEn;
    Field SrcAddrOffset;
    Field WrapTileDim;
};

struct PackerCommonReg1
{
    Field Raw;
    std::array<Field, detail::EdgeMaskCount> EdgeMask;
    Field EdgeMaskMode;
    Field PackStrideOffset0;
    Field PackStrideOffset1;
};

struct PackerCommonEntry
{
    PackerCommonReg0 Reg0;
    PackerCommonReg1 Reg1;
    PackerReg2Fields Reg2;
    PackerReg3Fields Reg3;
};

class PackerTable
{
public:
    /** @brief Index with a compile-time index (e.g. from forEach) to obtain the engine-specific entry. */
    template <std::uint32_t P>
    constexpr const PackerEntry<P>& operator[](detail::CompileTimeIndex<P>) const
    {
        static_assert(P < detail::PackerCount, "Quasar Packer index must be 0 or 1");
        if constexpr (P == 0)
        {
            return Packer0;
        }
        else
        {
            return Packer1;
        }
    }

    /** @brief Index with an integer for fields common to both packers. */
    constexpr PackerCommonEntry operator[](const std::uint32_t packer) const
    {
        hal::detail::require(packer < detail::PackerCount, "Quasar Packer index must be 0 or 1");
        if (packer == 0u)
        {
            return {
                {Packer0.Reg0.Raw,
                 Packer0.Reg0.InDataFormat,
                 Packer0.Reg0.L1Acc,
                 Packer0.Reg0.ZeroWrite,
                 Packer0.Reg0.ExpThresholdEn,
                 Packer0.Reg0.ExpThreshold,
                 Packer0.Reg0.IntDescaleEnable,
                 Packer0.Reg0.IntDescaleMode,
                 Packer0.Reg0.StochRndEn,
                 Packer0.Reg0.SrcAddrOffset,
                 Packer0.Reg0.WrapTileDim},
                {Packer0.Reg1.Raw, Packer0.Reg1.EdgeMask, Packer0.Reg1.EdgeMaskMode, Packer0.Reg1.PackStrideOffset0, Packer0.Reg1.PackStrideOffset1},
                Packer0.Reg2,
                Packer0.Reg3,
            };
        }
        return {
            {Packer1.Reg0.Raw,
             Packer1.Reg0.InDataFormat,
             Packer1.Reg0.L1Acc,
             Packer1.Reg0.ZeroWrite,
             Packer1.Reg0.ExpThresholdEn,
             Packer1.Reg0.ExpThreshold,
             Packer1.Reg0.IntDescaleEnable,
             Packer1.Reg0.IntDescaleMode,
             Packer1.Reg0.StochRndEn,
             Packer1.Reg0.SrcAddrOffset,
             Packer1.Reg0.WrapTileDim},
            {Packer1.Reg1.Raw, Packer1.Reg1.EdgeMask, Packer1.Reg1.EdgeMaskMode, Packer1.Reg1.PackStrideOffset0, Packer1.Reg1.PackStrideOffset1},
            Packer1.Reg2,
            Packer1.Reg3,
        };
    }

    template <typename Function>
    constexpr void forEach(Function&& function) const
    {
        detail::for_each_index<detail::PackerCount>(static_cast<Function&&>(function));
    }
};

inline constexpr PackerTable Packer {};

} // namespace hal::cfg
