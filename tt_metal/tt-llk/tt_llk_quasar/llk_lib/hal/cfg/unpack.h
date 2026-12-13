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
// UNPACK (THCON_UNPACKER0..2, words 12..47, shadowed: shadow slots 3..11)
// ============================================================

namespace detail
{
inline constexpr std::uint32_t UnpackerCount        = 3u;
inline constexpr std::uint32_t UnpackStrideRowMasks = 8u;
inline constexpr std::uint32_t UnpackStrideOffsets  = 8u;
} // namespace detail

/** @brief THCON_UNPACKER<U>_REG2 stride offsets (8 x 16-bit entries across 4 words). */
struct UnpackerReg2Fields
{
    Field Raw;
    std::array<Field, detail::UnpackStrideOffsets> UnpackStrideOffset;
};

namespace detail
{
constexpr UnpackerReg2Fields make_unpacker_reg2(const std::uint32_t base_word)
{
    return {
        {base_word, 0, 128},
        {{
            {base_word + 0u, 0, 16},
            {base_word + 0u, 16, 16},
            {base_word + 1u, 0, 16},
            {base_word + 1u, 16, 16},
            {base_word + 2u, 0, 16},
            {base_word + 2u, 16, 16},
            {base_word + 3u, 0, 16},
            {base_word + 3u, 16, 16},
        }},
    };
}
} // namespace detail

/** @brief THCON_UNPACKER0_REG0 (words 12..15, SrcA / Dest / metadata). */
struct Unpacker0Reg0Fields
{
    static constexpr Field Raw {12, 0, 128};
    static constexpr Field OutDataFormat {12, 0, 8};
    static constexpr Field Transpose {12, 8, 1};
    static constexpr Field TilizeSrcAddrOffset {12, 9, 20};
    static constexpr Field EnableArgFifo {12, 29, 1};
    static constexpr Field ArgFifoMode {12, 30, 1};
    static constexpr Field SelfCheckEn {12, 31, 1};
    static constexpr Field WrapTileDim {13, 0, 18};
    static constexpr Field UnpacrStrideSetStride {13, 18, 1};
    static constexpr Field SetStrideMode {13, 19, 1};
    static constexpr Field UnpackStrideColMask {14, 0, 16};
};

/** @brief THCON_UNPACKER1_REG0 (words 24..27, SrcB). */
struct Unpacker1Reg0Fields
{
    static constexpr Field Raw {24, 0, 128};
    static constexpr Field OutDataFormat {24, 0, 8};
    static constexpr Field Transpose {24, 8, 1};
    static constexpr Field TilizeSrcAddrOffset {24, 9, 20};
    static constexpr Field EnableArgFifo {24, 29, 1};
    static constexpr Field ArgFifoMode {24, 30, 1};
    static constexpr Field WrapTileDim {25, 0, 18};
    static constexpr Field UnpacrStrideSetStride {25, 18, 1};
    static constexpr Field SetStrideMode {25, 19, 1};
    static constexpr Field UnpackStrideColMask {26, 0, 16};
};

/** @brief THCON_UNPACKER2_REG0 (words 36..39, SrcS). */
struct Unpacker2Reg0Fields
{
    static constexpr Field Raw {36, 0, 128};
    static constexpr Field OutDataFormat {36, 0, 8};
    static constexpr Field EnableArgFifo {36, 9, 1};
    static constexpr Field ArgFifoMode {36, 10, 1};
    static constexpr Field WrapTileDim {37, 0, 18};
    static constexpr Field InstrnLoopCount {37, 18, 8};
    static constexpr Field InstrnCount {37, 26, 2};
    static constexpr Field UnpackStrideColMask {38, 0, 16};
};

/** @brief THCON_UNPACKER0/1_REG1 (words 16..19 / 28..31). */
template <std::uint32_t BaseWord>
struct Unpacker01Reg1Fields
{
    static constexpr Field Raw {BaseWord, 0, 128};
    static constexpr std::array<Field, detail::UnpackStrideRowMasks> UnpackStrideRowMask {{
        {BaseWord + 0u, 0, 8},
        {BaseWord + 0u, 8, 8},
        {BaseWord + 0u, 16, 8},
        {BaseWord + 0u, 24, 8},
        {BaseWord + 1u, 0, 8},
        {BaseWord + 1u, 8, 8},
        {BaseWord + 1u, 16, 8},
        {BaseWord + 1u, 24, 8},
    }};
    static constexpr Field UnpackTilizeSrcZStride {BaseWord + 2u, 0, 16};
    static constexpr Field UnpackTilizeDstZStride {BaseWord + 2u, 16, 8};
    static constexpr Field UnpackStrideValSource {BaseWord + 2u, 24, 1};
    static constexpr Field UnpackStrideNoWrite {BaseWord + 2u, 25, 1};
    static constexpr Field UnpackStrideMaskVal {BaseWord + 3u, 0, 32};
};

/** @brief THCON_UNPACKER2_REG1 (words 40..43, SrcS). */
struct Unpacker2Reg1Fields
{
    static constexpr Field Raw {40, 0, 128};
    static constexpr std::array<Field, detail::UnpackStrideRowMasks> UnpackStrideRowMask {{
        {40, 0, 8},
        {40, 8, 8},
        {40, 16, 8},
        {40, 24, 8},
        {41, 0, 8},
        {41, 8, 8},
        {41, 16, 8},
        {41, 24, 8},
    }};
    static constexpr Field UnpackStrideValSource {42, 0, 1};
    static constexpr Field UnpackStrideNoWrite {42, 1, 1};
    static constexpr Field UnpackStrideMaskVal {43, 0, 32};
};

template <std::uint32_t Index>
struct UnpackerEntry;

template <>
struct UnpackerEntry<0>
{
    static constexpr Unpacker0Reg0Fields Reg0 {};
    static constexpr Unpacker01Reg1Fields<16> Reg1 {};
    static constexpr UnpackerReg2Fields Reg2 = detail::make_unpacker_reg2(20);
};

template <>
struct UnpackerEntry<1>
{
    static constexpr Unpacker1Reg0Fields Reg0 {};
    static constexpr Unpacker01Reg1Fields<28> Reg1 {};
    static constexpr UnpackerReg2Fields Reg2 = detail::make_unpacker_reg2(32);
};

template <>
struct UnpackerEntry<2>
{
    static constexpr Unpacker2Reg0Fields Reg0 {};
    static constexpr Unpacker2Reg1Fields Reg1 {};
    static constexpr UnpackerReg2Fields Reg2 = detail::make_unpacker_reg2(44);
};

inline constexpr UnpackerEntry<0> Unpacker0 {};
inline constexpr UnpackerEntry<1> Unpacker1 {};
inline constexpr UnpackerEntry<2> Unpacker2 {};

/** @brief Uniform view of the fields shared across all three Quasar unpackers. */
struct UnpackerCommonReg0
{
    Field Raw;
    Field OutDataFormat;
    Field EnableArgFifo;
    Field ArgFifoMode;
    Field WrapTileDim;
    Field UnpackStrideColMask;
};

struct UnpackerCommonReg1
{
    Field Raw;
    std::array<Field, detail::UnpackStrideRowMasks> UnpackStrideRowMask;
    Field UnpackStrideValSource;
    Field UnpackStrideNoWrite;
    Field UnpackStrideMaskVal;
};

struct UnpackerCommonEntry
{
    UnpackerCommonReg0 Reg0;
    UnpackerCommonReg1 Reg1;
    UnpackerReg2Fields Reg2;
};

class UnpackerTable
{
public:
    /** @brief Index with a compile-time index (e.g. from forEach) to obtain the engine-specific entry. */
    template <std::uint32_t U>
    constexpr const UnpackerEntry<U>& operator[](detail::CompileTimeIndex<U>) const
    {
        static_assert(U < detail::UnpackerCount, "Quasar Unpacker index must be in [0, 2]");
        if constexpr (U == 0)
        {
            return Unpacker0;
        }
        else if constexpr (U == 1)
        {
            return Unpacker1;
        }
        else
        {
            return Unpacker2;
        }
    }

    /** @brief Index with an integer for fields common to all three unpackers. */
    constexpr UnpackerCommonEntry operator[](const std::uint32_t unpacker) const
    {
        hal::detail::require(unpacker < detail::UnpackerCount, "Quasar Unpacker index must be in [0, 2]");
        switch (unpacker)
        {
            case 0u:
                return {
                    {Unpacker0.Reg0.Raw,
                     Unpacker0.Reg0.OutDataFormat,
                     Unpacker0.Reg0.EnableArgFifo,
                     Unpacker0.Reg0.ArgFifoMode,
                     Unpacker0.Reg0.WrapTileDim,
                     Unpacker0.Reg0.UnpackStrideColMask},
                    {Unpacker0.Reg1.Raw,
                     Unpacker0.Reg1.UnpackStrideRowMask,
                     Unpacker0.Reg1.UnpackStrideValSource,
                     Unpacker0.Reg1.UnpackStrideNoWrite,
                     Unpacker0.Reg1.UnpackStrideMaskVal},
                    Unpacker0.Reg2,
                };
            case 1u:
                return {
                    {Unpacker1.Reg0.Raw,
                     Unpacker1.Reg0.OutDataFormat,
                     Unpacker1.Reg0.EnableArgFifo,
                     Unpacker1.Reg0.ArgFifoMode,
                     Unpacker1.Reg0.WrapTileDim,
                     Unpacker1.Reg0.UnpackStrideColMask},
                    {Unpacker1.Reg1.Raw,
                     Unpacker1.Reg1.UnpackStrideRowMask,
                     Unpacker1.Reg1.UnpackStrideValSource,
                     Unpacker1.Reg1.UnpackStrideNoWrite,
                     Unpacker1.Reg1.UnpackStrideMaskVal},
                    Unpacker1.Reg2,
                };
            default:
                return {
                    {Unpacker2.Reg0.Raw,
                     Unpacker2.Reg0.OutDataFormat,
                     Unpacker2.Reg0.EnableArgFifo,
                     Unpacker2.Reg0.ArgFifoMode,
                     Unpacker2.Reg0.WrapTileDim,
                     Unpacker2.Reg0.UnpackStrideColMask},
                    {Unpacker2.Reg1.Raw,
                     Unpacker2.Reg1.UnpackStrideRowMask,
                     Unpacker2.Reg1.UnpackStrideValSource,
                     Unpacker2.Reg1.UnpackStrideNoWrite,
                     Unpacker2.Reg1.UnpackStrideMaskVal},
                    Unpacker2.Reg2,
                };
        }
    }

    template <typename Function>
    constexpr void forEach(Function&& function) const
    {
        detail::for_each_index<detail::UnpackerCount>(static_cast<Function&&>(function));
    }
};

inline constexpr UnpackerTable Unpacker {};

} // namespace hal::cfg
