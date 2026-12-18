// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "../utils/helpers.h"
#include "../utils/operation.h"
#include "ckernel_ops.h"
#include "types.h"

namespace hal::sfpu
{

/**
 * @brief Select the conversion of @ref Cast (`SFPCAST.InstrMod`).
 *
 * `SMAG32` is a 32-bit sign-magnitude integer, the form integer register-file formats take in an LReg.
 * The stochastic variants round by the per-lane PRNG instead of to nearest even.
 */
enum class CastMode : std::uint8_t
{
    Smag32ToFp32Nearest    = 0u,
    Smag32ToFp32Stochastic = 1u,
    Smag32ToInt32          = 2u, ///< Sign-magnitude to two's complement.
    Int32ToSmag32          = 3u, ///< Two's complement to sign-magnitude.
    Fp32ToSmag32Nearest    = 4u,
    Fp32ToSmag32Stochastic = 5u,
};

/**
 * @brief Describe one format conversion between LReg representations (`SFPCAST`).
 *
 * Provide `.mode`, `.dest` and `.source` explicitly.
 *
 * @note Quasar A0 erratum: `Fp32ToSmag32*` converts a NaN to the maximum magnitude instead of 0.
 */
struct Cast
{
    CastMode mode = static_cast<CastMode>(0xffu);
    LReg dest     = detail::UNSET_LREG;
    Source source = {};
};

/**
 * @brief Select the input and reduced output precision of @ref Round (`SFP_STOCH_RND.InstrMod[2:0]`).
 *
 * The result keeps its LReg container (FP32 for a floating-point target, SMAG32 for an integer one)
 * but only carries the precision of the target, saturated to its range.
 */
enum class RoundTarget : std::uint8_t
{
    Fp32ToTf32    = 0u, ///< FP32 to an 8-bit exponent and 10-bit mantissa.
    Fp32ToFp16b   = 1u,
    Fp32ToUint8   = 2u,
    Fp32ToSmag8   = 3u,
    Smag32ToUint8 = 4u,
    Smag32ToSmag8 = 5u,
    Fp32ToUint16  = 6u,
    Fp32ToSmag16  = 7u,
};

/** @brief Select the rounding of @ref Round (`SFP_STOCH_RND.Imm8[6:5]`). */
enum class Rounding : std::uint8_t
{
    NearestEven = 0u,
    Stochastic  = 1u, ///< Round up with probability equal to the discarded fraction, by the per-lane PRNG.
    TowardZero  = 2u,
};

/**
 * @brief Describe one precision reduction to a register-file format (`SFP_STOCH_RND`).
 *
 * Provide `.target`, `.rounding`, `.dest` and `.source` explicitly. The `Smag32To*` targets first
 * shift the magnitude right by a descale amount: the constant `.descale` in `[0, 31]`, or bits `[4:0]`
 * of `.descale_source` when that is set. Floating-point inputs take no descale; leave both unset.
 *
 * @note Runs in the Round unit, so it can share a LOADMACRO sequence with a Simple-unit and a MAD-unit instruction.
 * @note Quasar A0 erratum: an `Fp32ToTf32` or `Fp32ToFp16b` result that rounds up to
 *       infinity is correct but does not raise the infinity flag.
 */
struct Round
{
    RoundTarget target    = static_cast<RoundTarget>(0xffu);
    Rounding rounding     = static_cast<Rounding>(0xffu);
    LReg dest             = detail::UNSET_LREG;
    Source source         = {};
    std::uint32_t descale = 0u;
    Source descale_source = {};
};

namespace detail
{

inline constexpr std::uint32_t ROUND_DESCALE_MAX       = 31u;
inline constexpr std::uint32_t ROUND_DESCALE_IMMEDIATE = 1u << 3;

constexpr bool is_valid(const CastMode mode)
{
    return hal::to_underlying(mode) <= hal::to_underlying(CastMode::Fp32ToSmag32Stochastic);
}

constexpr bool is_valid(const RoundTarget target)
{
    return hal::to_underlying(target) <= hal::to_underlying(RoundTarget::Fp32ToSmag16);
}

constexpr bool is_valid(const Rounding rounding)
{
    return hal::to_underlying(rounding) <= hal::to_underlying(Rounding::TowardZero);
}

/** @brief Whether @p target reads an SMAG32 input, the only inputs that are descaled. */
constexpr bool takes_descale(const RoundTarget target)
{
    return target == RoundTarget::Smag32ToUint8 || target == RoundTarget::Smag32ToSmag8;
}

constexpr std::uint32_t encode(const Cast desc)
{
    return TT_OP_SFPCAST(desc.source.index, hal::to_underlying(desc.dest), hal::to_underlying(desc.mode));
}

constexpr std::uint32_t encode(const Round desc)
{
    const std::uint32_t target = hal::to_underlying(desc.target);
    if (takes_descale(desc.target) && !is_set(desc.descale_source))
    {
        return TT_OP_SFP_STOCH_RND(
            hal::to_underlying(desc.rounding), desc.descale, 0u, desc.source.index, hal::to_underlying(desc.dest), target | ROUND_DESCALE_IMMEDIATE);
    }
    // VB is only read for a register descale; an unused VB names the zero constant, as the ISA examples do.
    const std::uint32_t vb = is_set(desc.descale_source) ? desc.descale_source.index : hal::to_underlying(Constant::Zero);
    return TT_OP_SFP_STOCH_RND(hal::to_underlying(desc.rounding), 0u, vb, desc.source.index, hal::to_underlying(desc.dest), target);
}

} // namespace detail

namespace operation
{

/** @brief Encode a format conversion between LReg representations (`SFPCAST`). */
template <Cast Descriptor>
[[nodiscard]] constexpr hal::Operation cast()
{
    static_assert(detail::is_valid(Descriptor.mode), "SFPU Cast mode must be a CastMode enumerator; set it explicitly");
    detail::check_dest<Descriptor.dest>();
    detail::check_source<Descriptor.source>();
    return hal::detail::make_operation(detail::encode(Descriptor));
}

/** @brief Encode a precision reduction to a register-file format (`SFP_STOCH_RND`). */
template <Round Descriptor>
[[nodiscard]] constexpr hal::Operation round()
{
    static_assert(detail::is_valid(Descriptor.target), "SFPU Round target must be a RoundTarget enumerator; set it explicitly");
    static_assert(detail::is_valid(Descriptor.rounding), "SFPU Round rounding must be NearestEven, Stochastic, or TowardZero; set it explicitly");
    detail::check_dest<Descriptor.dest>();
    detail::check_source<Descriptor.source>();
    if constexpr (!detail::is_valid(Descriptor.target))
    {
        // Reported above.
    }
    else if constexpr (!detail::takes_descale(Descriptor.target))
    {
        static_assert(
            Descriptor.descale == 0u && !detail::is_set(Descriptor.descale_source),
            "SFPU Round descale applies only to Smag32 inputs; leave descale 0 and descale_source unset");
    }
    else if constexpr (detail::is_set(Descriptor.descale_source))
    {
        static_assert(detail::is_valid(Descriptor.descale_source), "SFPU Round descale_source must be an LReg or Constant");
        static_assert(Descriptor.descale == 0u, "SFPU Round takes either descale or descale_source, not both");
    }
    else
    {
        static_assert(Descriptor.descale <= detail::ROUND_DESCALE_MAX, "SFPU Round descale must be in [0, 31]");
    }
    return hal::detail::make_operation(detail::encode(Descriptor));
}

} // namespace operation

/** @brief Issue one format conversion immediately (`SFPCAST`). */
template <Cast Descriptor>
inline __attribute__((always_inline)) void cast()
{
    hal::detail::run_immediate<operation::cast<Descriptor>()>();
}

/** @brief Issue one precision reduction immediately (`SFP_STOCH_RND`). */
template <Round Descriptor>
inline __attribute__((always_inline)) void round()
{
    hal::detail::run_immediate<operation::round<Descriptor>()>();
}

} // namespace hal::sfpu
