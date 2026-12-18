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

/** @brief Select the logic function of @ref Bitwise (`SFPAND`, `SFPOR`, `SFPXOR`, or `SFPNOT`). */
enum class BitwiseOperation : std::uint8_t
{
    And = 0u, ///< `dest = dest & source`.
    Or  = 1u, ///< `dest = dest | source`.
    Xor = 2u, ///< `dest = dest ^ source`.
    Not = 3u, ///< `dest = ~source`.
};

/** @brief Describe one bitwise logic instruction; provide `.operation`, `.dest` and `.source` explicitly. */
struct Bitwise
{
    BitwiseOperation operation = static_cast<BitwiseOperation>(0xffu);
    LReg dest                  = detail::UNSET_LREG;
    Source source              = {};
};

/** @brief Select the CC Result update of @ref CountLeadingZeros from its source (`SFPLZ.InstrMod[3]` and `[1]`). */
enum class ZeroTestCc : std::uint8_t
{
    None         = 0x0u,
    SetIfNonZero = 0x2u,
    SetIfZero    = 0xau,
};

/**
 * @brief Describe one leading-zero count (`SFPLZ`): `dest = clz(source)`, 32 for a zero source.
 *
 * Provide `.dest` and `.source` explicitly. `mask_sign` clears bit 31 before counting, so a
 * sign-magnitude or FP32 value is counted by magnitude.
 */
struct CountLeadingZeros
{
    LReg dest      = detail::UNSET_LREG;
    Source source  = {};
    bool mask_sign = false;
    ZeroTestCc cc  = ZeroTestCc::None;
};

/** @brief Select the exponent value returned by @ref ExtractExponent (`SFPEXEXP.InstrMod[0]`). */
enum class ExponentForm : std::uint8_t
{
    Unbiased = 0u, ///< `exponent - 127`, sign-extended.
    Biased   = 1u, ///< The raw 8-bit field.
};

/** @brief Select the CC Result update of @ref ExtractExponent from the sign of its result (`SFPEXEXP.InstrMod[3]` and `[1]`). */
enum class ExponentCc : std::uint8_t
{
    None             = 0x0u,
    SetIfNegative    = 0x2u,
    SetIfNonNegative = 0xau,
};

/** @brief Describe one FP32 exponent extraction (`SFPEXEXP`); provide `.dest` and `.source` explicitly. */
struct ExtractExponent
{
    LReg dest         = detail::UNSET_LREG;
    Source source     = {};
    ExponentForm form = ExponentForm::Unbiased;
    ExponentCc cc     = ExponentCc::None;
};

/**
 * @brief Describe one FP32 mantissa extraction (`SFPEXMAN`); provide `.dest` and `.source` explicitly.
 *
 * `hidden_bit` returns the 24-bit significand with the implicit leading 1; otherwise the 23-bit field.
 */
struct ExtractMantissa
{
    LReg dest       = detail::UNSET_LREG;
    Source source   = {};
    bool hidden_bit = true;
};

/** @brief Select where @ref SetExponent takes the new exponent from (`SFPSETEXP.InstrMod[1:0]`). */
enum class ExponentSource : std::uint8_t
{
    DestLow8     = 0u, ///< Bits `[7:0]` of `dest`, as produced by @ref ExtractExponent with `Biased`.
    Immediate    = 1u, ///< `SetExponent::immediate`, the biased exponent in `[0, 255]`.
    DestExponent = 2u, ///< The exponent field of `dest`.
};

/**
 * @brief Describe one FP32 exponent replacement (`SFPSETEXP`): sign and mantissa of `source`, new exponent.
 *
 * Provide `.from`, `.dest` and `.source` explicitly.
 */
struct SetExponent
{
    ExponentSource from     = static_cast<ExponentSource>(0xffu);
    LReg dest               = detail::UNSET_LREG;
    Source source           = {};
    std::uint32_t immediate = 0u;
};

/** @brief Select where @ref SetMantissa takes the new mantissa from (`SFPSETMAN.InstrMod[0]`). */
enum class MantissaSource : std::uint8_t
{
    DestMantissa = 0u, ///< The mantissa field of `dest`.
    Immediate    = 1u, ///< `SetMantissa::immediate` as the top 12 mantissa bits; the low 11 are zero.
};

/**
 * @brief Describe one FP32 mantissa replacement (`SFPSETMAN`): sign and exponent of `source`, new mantissa.
 *
 * Provide `.from`, `.dest` and `.source` explicitly.
 */
struct SetMantissa
{
    MantissaSource from     = static_cast<MantissaSource>(0xffu);
    LReg dest               = detail::UNSET_LREG;
    Source source           = {};
    std::uint32_t immediate = 0u;
};

/** @brief Select where @ref SetSign takes the new sign from (`SFPSETSGN.InstrMod[0]`). */
enum class SignSource : std::uint8_t
{
    DestSign  = 0u, ///< The sign bit of `dest`.
    Immediate = 1u, ///< `SetSign::negative`.
};

/**
 * @brief Describe one sign replacement (`SFPSETSGN`): exponent and mantissa (or magnitude) of `source`, new sign.
 *
 * Provide `.from`, `.dest` and `.source` explicitly.
 */
struct SetSign
{
    SignSource from = static_cast<SignSource>(0xffu);
    LReg dest       = detail::UNSET_LREG;
    Source source   = {};
    bool negative   = false;
};

/** @brief Select how @ref ScaleExponent uses its immediate (`SFPDIVP2.InstrMod[0]`). */
enum class ExponentScale : std::uint8_t
{
    Set = 0u, ///< Replace the exponent with a biased value in `[0, 255]`.
    Add = 1u, ///< Add a signed power of two in `[-256, 255]`, saturating to zero or infinity.
};

/**
 * @brief Describe one FP32 exponent adjustment (`SFPDIVP2`): `dest = source * 2^immediate` for `Add`.
 *
 * Provide `.mode`, `.dest` and `.source` explicitly. Infinity and NaN pass through unchanged; a result
 * whose exponent becomes 0 or 255 has its mantissa cleared.
 *
 * @note Quasar A0 erratum: a flushed subnormal result does not raise the denormal flag.
 */
struct ScaleExponent
{
    ExponentScale mode     = static_cast<ExponentScale>(0xffu);
    LReg dest              = detail::UNSET_LREG;
    Source source          = {};
    std::int32_t immediate = 0;
};

namespace detail
{

inline constexpr std::uint32_t LZ_MASK_SIGN       = 1u << 2;
inline constexpr std::uint32_t EXPONENT_MAX       = 0xffu;
inline constexpr std::int32_t EXPONENT_ADD_MIN    = -256;
inline constexpr std::int32_t EXPONENT_ADD_MAX    = 255;
inline constexpr std::uint32_t MANTISSA_IMM12_MAX = IMM12_MASK;

constexpr bool is_valid(const BitwiseOperation operation)
{
    return hal::to_underlying(operation) <= hal::to_underlying(BitwiseOperation::Not);
}

constexpr bool is_valid(const ZeroTestCc cc)
{
    return cc == ZeroTestCc::None || cc == ZeroTestCc::SetIfNonZero || cc == ZeroTestCc::SetIfZero;
}

constexpr bool is_valid(const ExponentForm form)
{
    return form == ExponentForm::Unbiased || form == ExponentForm::Biased;
}

constexpr bool is_valid(const ExponentCc cc)
{
    return cc == ExponentCc::None || cc == ExponentCc::SetIfNegative || cc == ExponentCc::SetIfNonNegative;
}

constexpr bool is_valid(const ExponentSource from)
{
    return hal::to_underlying(from) <= hal::to_underlying(ExponentSource::DestExponent);
}

constexpr bool is_valid(const MantissaSource from)
{
    return from == MantissaSource::DestMantissa || from == MantissaSource::Immediate;
}

constexpr bool is_valid(const SignSource from)
{
    return from == SignSource::DestSign || from == SignSource::Immediate;
}

constexpr bool is_valid(const ExponentScale mode)
{
    return mode == ExponentScale::Set || mode == ExponentScale::Add;
}

constexpr std::uint32_t encode(const Bitwise desc)
{
    const std::uint32_t dest = hal::to_underlying(desc.dest);
    switch (desc.operation)
    {
        case BitwiseOperation::And:
            return TT_OP_SFPAND(desc.source.index, dest);
        case BitwiseOperation::Or:
            return TT_OP_SFPOR(desc.source.index, dest);
        case BitwiseOperation::Xor:
            return TT_OP_SFPXOR(desc.source.index, dest);
        default:
            return TT_OP_SFPNOT(desc.source.index, dest);
    }
}

constexpr std::uint32_t encode(const CountLeadingZeros desc)
{
    const std::uint32_t mod = static_cast<std::uint32_t>(hal::to_underlying(desc.cc)) | (desc.mask_sign ? LZ_MASK_SIGN : 0u);
    return TT_OP_SFPLZ(desc.source.index, hal::to_underlying(desc.dest), mod);
}

constexpr std::uint32_t encode(const ExtractExponent desc)
{
    const std::uint32_t mod = static_cast<std::uint32_t>(hal::to_underlying(desc.cc)) | hal::to_underlying(desc.form);
    return TT_OP_SFPEXEXP(desc.source.index, hal::to_underlying(desc.dest), mod);
}

constexpr std::uint32_t encode(const ExtractMantissa desc)
{
    return TT_OP_SFPEXMAN(desc.source.index, hal::to_underlying(desc.dest), desc.hidden_bit ? 0u : 1u);
}

constexpr std::uint32_t encode(const SetExponent desc)
{
    return TT_OP_SFPSETEXP(desc.immediate, desc.source.index, hal::to_underlying(desc.dest), hal::to_underlying(desc.from));
}

constexpr std::uint32_t encode(const SetMantissa desc)
{
    return TT_OP_SFPSETMAN(desc.immediate, desc.source.index, hal::to_underlying(desc.dest), hal::to_underlying(desc.from));
}

constexpr std::uint32_t encode(const SetSign desc)
{
    return TT_OP_SFPSETSGN(static_cast<std::uint32_t>(desc.negative), desc.source.index, hal::to_underlying(desc.dest), hal::to_underlying(desc.from));
}

constexpr std::uint32_t encode(const ScaleExponent desc)
{
    return TT_OP_SFPDIVP2(signed_imm12(desc.immediate), desc.source.index, hal::to_underlying(desc.dest), hal::to_underlying(desc.mode));
}

template <auto Descriptor>
constexpr void check_unary_operands()
{
    check_dest<Descriptor.dest>();
    check_source<Descriptor.source>();
}

} // namespace detail

namespace operation
{

/** @brief Encode a bitwise logic instruction (`SFPAND`, `SFPOR`, `SFPXOR`, or `SFPNOT`). */
template <Bitwise Descriptor>
[[nodiscard]] constexpr hal::Operation bitwise()
{
    static_assert(detail::is_valid(Descriptor.operation), "SFPU Bitwise operation must be And, Or, Xor, or Not; set it explicitly");
    detail::check_unary_operands<Descriptor>();
    return hal::detail::make_operation(detail::encode(Descriptor));
}

/** @brief Encode a leading-zero count (`SFPLZ`). */
template <CountLeadingZeros Descriptor>
[[nodiscard]] constexpr hal::Operation count_leading_zeros()
{
    static_assert(detail::is_valid(Descriptor.cc), "SFPU CountLeadingZeros cc must be None, SetIfNonZero, or SetIfZero");
    detail::check_unary_operands<Descriptor>();
    return hal::detail::make_operation(detail::encode(Descriptor));
}

/** @brief Encode an FP32 exponent extraction (`SFPEXEXP`). */
template <ExtractExponent Descriptor>
[[nodiscard]] constexpr hal::Operation extract_exponent()
{
    static_assert(detail::is_valid(Descriptor.form), "SFPU ExtractExponent form must be Unbiased or Biased");
    static_assert(detail::is_valid(Descriptor.cc), "SFPU ExtractExponent cc must be None, SetIfNegative, or SetIfNonNegative");
    detail::check_unary_operands<Descriptor>();
    return hal::detail::make_operation(detail::encode(Descriptor));
}

/** @brief Encode an FP32 mantissa extraction (`SFPEXMAN`). */
template <ExtractMantissa Descriptor>
[[nodiscard]] constexpr hal::Operation extract_mantissa()
{
    detail::check_unary_operands<Descriptor>();
    return hal::detail::make_operation(detail::encode(Descriptor));
}

/** @brief Encode an FP32 exponent replacement (`SFPSETEXP`). */
template <SetExponent Descriptor>
[[nodiscard]] constexpr hal::Operation set_exponent()
{
    static_assert(detail::is_valid(Descriptor.from), "SFPU SetExponent from must be DestLow8, Immediate, or DestExponent; set it explicitly");
    detail::check_unary_operands<Descriptor>();
    if constexpr (Descriptor.from == ExponentSource::Immediate)
    {
        static_assert(Descriptor.immediate <= detail::EXPONENT_MAX, "SFPU SetExponent immediate must be in [0, 255]");
    }
    else
    {
        static_assert(Descriptor.immediate == 0u, "SFPU SetExponent immediate is only used by ExponentSource::Immediate; leave it 0");
    }
    return hal::detail::make_operation(detail::encode(Descriptor));
}

/** @brief Encode an FP32 mantissa replacement (`SFPSETMAN`). */
template <SetMantissa Descriptor>
[[nodiscard]] constexpr hal::Operation set_mantissa()
{
    static_assert(detail::is_valid(Descriptor.from), "SFPU SetMantissa from must be DestMantissa or Immediate; set it explicitly");
    detail::check_unary_operands<Descriptor>();
    if constexpr (Descriptor.from == MantissaSource::Immediate)
    {
        static_assert(Descriptor.immediate <= detail::MANTISSA_IMM12_MAX, "SFPU SetMantissa immediate must fit in 12 bits");
    }
    else
    {
        static_assert(Descriptor.immediate == 0u, "SFPU SetMantissa immediate is only used by MantissaSource::Immediate; leave it 0");
    }
    return hal::detail::make_operation(detail::encode(Descriptor));
}

/** @brief Encode a sign replacement (`SFPSETSGN`). */
template <SetSign Descriptor>
[[nodiscard]] constexpr hal::Operation set_sign()
{
    static_assert(detail::is_valid(Descriptor.from), "SFPU SetSign from must be DestSign or Immediate; set it explicitly");
    detail::check_unary_operands<Descriptor>();
    static_assert(!Descriptor.negative || Descriptor.from == SignSource::Immediate, "SFPU SetSign negative is only used by SignSource::Immediate");
    return hal::detail::make_operation(detail::encode(Descriptor));
}

/** @brief Encode an FP32 exponent adjustment (`SFPDIVP2`). */
template <ScaleExponent Descriptor>
[[nodiscard]] constexpr hal::Operation scale_exponent()
{
    static_assert(detail::is_valid(Descriptor.mode), "SFPU ScaleExponent mode must be Set or Add; set it explicitly");
    detail::check_unary_operands<Descriptor>();
    if constexpr (Descriptor.mode == ExponentScale::Set)
    {
        static_assert(
            Descriptor.immediate >= 0 && Descriptor.immediate <= static_cast<std::int32_t>(detail::EXPONENT_MAX),
            "SFPU ScaleExponent Set immediate must be in [0, 255]");
    }
    else if constexpr (Descriptor.mode == ExponentScale::Add)
    {
        static_assert(
            Descriptor.immediate >= detail::EXPONENT_ADD_MIN && Descriptor.immediate <= detail::EXPONENT_ADD_MAX,
            "SFPU ScaleExponent Add immediate must be in [-256, 255]");
    }
    return hal::detail::make_operation(detail::encode(Descriptor));
}

} // namespace operation

/** @brief Issue one bitwise logic instruction immediately (`SFPAND`, `SFPOR`, `SFPXOR`, or `SFPNOT`). */
template <Bitwise Descriptor>
inline __attribute__((always_inline)) void bitwise()
{
    hal::detail::run_immediate<operation::bitwise<Descriptor>()>();
}

/** @brief Issue one leading-zero count immediately (`SFPLZ`). */
template <CountLeadingZeros Descriptor>
inline __attribute__((always_inline)) void count_leading_zeros()
{
    hal::detail::run_immediate<operation::count_leading_zeros<Descriptor>()>();
}

/** @brief Issue one FP32 exponent extraction immediately (`SFPEXEXP`). */
template <ExtractExponent Descriptor>
inline __attribute__((always_inline)) void extract_exponent()
{
    hal::detail::run_immediate<operation::extract_exponent<Descriptor>()>();
}

/** @brief Issue one FP32 mantissa extraction immediately (`SFPEXMAN`). */
template <ExtractMantissa Descriptor>
inline __attribute__((always_inline)) void extract_mantissa()
{
    hal::detail::run_immediate<operation::extract_mantissa<Descriptor>()>();
}

/** @brief Issue one FP32 exponent replacement immediately (`SFPSETEXP`). */
template <SetExponent Descriptor>
inline __attribute__((always_inline)) void set_exponent()
{
    hal::detail::run_immediate<operation::set_exponent<Descriptor>()>();
}

/** @brief Issue one FP32 mantissa replacement immediately (`SFPSETMAN`). */
template <SetMantissa Descriptor>
inline __attribute__((always_inline)) void set_mantissa()
{
    hal::detail::run_immediate<operation::set_mantissa<Descriptor>()>();
}

/** @brief Issue one sign replacement immediately (`SFPSETSGN`). */
template <SetSign Descriptor>
inline __attribute__((always_inline)) void set_sign()
{
    hal::detail::run_immediate<operation::set_sign<Descriptor>()>();
}

/** @brief Issue one FP32 exponent adjustment immediately (`SFPDIVP2`). */
template <ScaleExponent Descriptor>
inline __attribute__((always_inline)) void scale_exponent()
{
    hal::detail::run_immediate<operation::scale_exponent<Descriptor>()>();
}

} // namespace hal::sfpu
