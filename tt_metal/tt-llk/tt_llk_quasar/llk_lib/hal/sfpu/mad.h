// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "../utils/helpers.h"
#include "../utils/operation.h"
#include "ckernel_ops.h"
#include "types.h"

// MAD-unit instructions. All take 2 cycles, flush subnormal operands and results to signed zero, and
// round to nearest even. Each can take its destination, and most their first operand, indirectly:
// the lane's own `LREG7[3:0]` then names the register, so it may differ per lane.

namespace hal::sfpu
{

/**
 * @brief Describe one FP32 multiply-add (`SFPMAD`): `dest = (a * b) + c`.
 *
 * Provide `.dest`, `.a`, `.b` and `.c` explicitly. `negate_product` computes `-(a * b) + c` and
 * `negate_addend` computes `(a * b) - c`. `indirect_a` reads `a` from the register named by `LREG7`
 * (leave `.a` unset); `indirect_dest` writes that register (leave `.dest` unset).
 *
 * @note Quasar A0 erratum: a subnormal product `a * b` is flushed to zero before `c` is added.
 */
struct MulAdd
{
    LReg dest           = detail::UNSET_LREG;
    Source a            = {};
    Source b            = {};
    Source c            = {};
    bool negate_product = false;
    bool negate_addend  = false;
    bool indirect_a     = false;
    bool indirect_dest  = false;
};

/**
 * @brief Describe one FP32 add (`SFPADD`): `dest = lhs + rhs`, computed as `(1.0 * lhs) + rhs`.
 *
 * Provide `.dest`, `.lhs` and `.rhs` explicitly. `negate_lhs` computes `rhs - lhs` and `negate_rhs`
 * computes `lhs - rhs`. `indirect_dest` writes the register named by `LREG7` (leave `.dest` unset).
 */
struct Add
{
    LReg dest          = detail::UNSET_LREG;
    Source lhs         = {};
    Source rhs         = {};
    bool negate_lhs    = false;
    bool negate_rhs    = false;
    bool indirect_dest = false;
};

/**
 * @brief Describe one FP32 multiply (`SFPMUL`): `dest = lhs * rhs`, computed as `(lhs * rhs) + 0.0`.
 *
 * Provide `.dest`, `.lhs` and `.rhs` explicitly. `negate` computes `-(lhs * rhs)`. `indirect_lhs`
 * reads `lhs` from the register named by `LREG7` (leave `.lhs` unset); `indirect_dest` writes that
 * register (leave `.dest` unset).
 *
 * @note The added `+0.0` turns a negative-zero product into positive zero.
 */
struct Mul
{
    LReg dest          = detail::UNSET_LREG;
    Source lhs         = {};
    Source rhs         = {};
    bool negate        = false;
    bool indirect_lhs  = false;
    bool indirect_dest = false;
};

/**
 * @brief Describe one FP32 add of a bfloat16 immediate (`SFPADDI`): `dest = dest + value`.
 *
 * `value` is the raw FP16_B pattern. `indirect_source` reads, and `indirect_dest` writes, the register
 * named by `LREG7` instead of `dest`; leave `.dest` unset only when both are set.
 */
struct AddImmediate
{
    LReg dest            = detail::UNSET_LREG;
    std::uint32_t value  = 0u;
    bool indirect_source = false;
    bool indirect_dest   = false;
};

/**
 * @brief Describe one FP32 multiply by a bfloat16 immediate (`SFPMULI`): `dest = dest * value`.
 *
 * `value` is the raw FP16_B pattern. `indirect_source` reads, and `indirect_dest` writes, the register
 * named by `LREG7` instead of `dest`; leave `.dest` unset only when both are set.
 *
 * @note The embedded `+0.0` turns a negative-zero product into positive zero.
 */
struct MulImmediate
{
    LReg dest            = detail::UNSET_LREG;
    std::uint32_t value  = 0u;
    bool indirect_source = false;
    bool indirect_dest   = false;
};

/** @brief Select which half of the 46-bit product @ref Mul24 returns (`SFPMUL24.InstrMod[0]`). */
enum class ProductHalf : std::uint8_t
{
    Low  = 0u,
    High = 1u,
};

/**
 * @brief Describe one unsigned integer multiply of the low 23 bits of two registers (`SFPMUL24`).
 *
 * Provide `.dest`, `.a` and `.b` explicitly. `indirect_a` reads `a` from the register named by `LREG7`
 * (leave `.a` unset); `indirect_dest` writes that register (leave `.dest` unset).
 */
struct Mul24
{
    LReg dest          = detail::UNSET_LREG;
    Source a           = {};
    Source b           = {};
    ProductHalf half   = ProductHalf::Low;
    bool indirect_a    = false;
    bool indirect_dest = false;
};

/**
 * @brief Describe one 3-entry piecewise-linear evaluation of `LREG3` (`SFPLUT`).
 *
 * Computes `dest = A * |LREG3| + C` with the coefficient pair selected by the magnitude of `LREG3`
 * from programmable constants 0..2 (`ConfigRegister::ProgrammableConstant0`, `ProgrammableConstant1`,
 * `ProgrammableConstant2`). `keep_input_sign` gives the result the sign of `LREG3`. `indirect_dest`
 * writes the register named by `LREG7` (leave `.dest` unset).
 *
 * @note Quasar A0 erratum: a subnormal product `A * |LREG3|` is flushed to zero before `C` is added.
 */
struct Lut
{
    LReg dest            = detail::UNSET_LREG;
    bool keep_input_sign = false;
    bool indirect_dest   = false;
};

/**
 * @brief Select the coefficient table layout of @ref LutFp32 (`SFPLUTFP32.InstrMod` without the sign bit).
 *
 * - `Fp32`: three segments with FP32 coefficients in programmable constants 0..5.
 * - `Fp16SixEntryMode1` / `Fp16SixEntryMode2`: six segments with FP16 coefficient pairs, at the two
 *   segment-boundary sets.
 * - `Fp16ThreeEntry`: three segments with FP16 coefficient pairs; the destination is always the
 *   register named by `LREG7`.
 */
enum class LutTable : std::uint8_t
{
    Fp32              = 0x0u,
    Fp16SixEntryMode1 = 0x2u,
    Fp16SixEntryMode2 = 0x3u,
    Fp16ThreeEntry    = 0xau,
};

/**
 * @brief Describe one higher-precision piecewise-linear evaluation of `LREG3` (`SFPLUTFP32`).
 *
 * Computes `dest = A * |LREG3| + C`. Provide `.table` explicitly, and `.dest` for every table except
 * `Fp16ThreeEntry`. `keep_input_sign` gives the result the sign of `LREG3`.
 *
 * @note Quasar A0 erratum: a subnormal product `A * |LREG3|` is flushed to zero before `C` is added.
 */
struct LutFp32
{
    LutTable table       = static_cast<LutTable>(0xffu);
    LReg dest            = detail::UNSET_LREG;
    bool keep_input_sign = false;
};

namespace detail
{

inline constexpr std::uint32_t MAD_NEGATE_PRODUCT  = 1u << 0;
inline constexpr std::uint32_t MAD_NEGATE_ADDEND   = 1u << 1;
inline constexpr std::uint32_t MAD_INDIRECT_SOURCE = 1u << 2;
inline constexpr std::uint32_t MAD_INDIRECT_DEST   = 1u << 3;
inline constexpr std::uint32_t LUT_KEEP_INPUT_SIGN = 1u << 2;

constexpr bool is_valid(const ProductHalf half)
{
    return half == ProductHalf::Low || half == ProductHalf::High;
}

constexpr bool is_valid(const LutTable table)
{
    return table == LutTable::Fp32 || table == LutTable::Fp16SixEntryMode1 || table == LutTable::Fp16SixEntryMode2 || table == LutTable::Fp16ThreeEntry;
}

/** @brief Field value of a destination that an indirect mode leaves unset. */
constexpr std::uint32_t dest_or_zero(const LReg dest)
{
    return dest == UNSET_LREG ? 0u : hal::to_underlying(dest);
}

constexpr std::uint32_t mad_mod(const bool negate_product, const bool negate_addend, const bool indirect_source, const bool indirect_dest)
{
    return (negate_product ? MAD_NEGATE_PRODUCT : 0u) | (negate_addend ? MAD_NEGATE_ADDEND : 0u) | (indirect_source ? MAD_INDIRECT_SOURCE : 0u) |
           (indirect_dest ? MAD_INDIRECT_DEST : 0u);
}

constexpr std::uint32_t encode(const MulAdd desc)
{
    return TT_OP_SFPMAD(
        index_or_zero(desc.a),
        desc.b.index,
        desc.c.index,
        dest_or_zero(desc.dest),
        mad_mod(desc.negate_product, desc.negate_addend, desc.indirect_a, desc.indirect_dest));
}

constexpr std::uint32_t encode(const Add desc)
{
    return TT_OP_SFPADD(
        hal::to_underlying(Constant::One),
        desc.lhs.index,
        desc.rhs.index,
        dest_or_zero(desc.dest),
        mad_mod(desc.negate_lhs, desc.negate_rhs, false /*indirect_source*/, desc.indirect_dest));
}

constexpr std::uint32_t encode(const Mul desc)
{
    return TT_OP_SFPMUL(
        index_or_zero(desc.lhs),
        desc.rhs.index,
        hal::to_underlying(Constant::Zero),
        dest_or_zero(desc.dest),
        mad_mod(desc.negate, false /*negate_addend*/, desc.indirect_lhs, desc.indirect_dest));
}

constexpr std::uint32_t encode(const AddImmediate desc)
{
    return TT_OP_SFPADDI(
        desc.value, dest_or_zero(desc.dest), mad_mod(false /*negate_product*/, false /*negate_addend*/, desc.indirect_source, desc.indirect_dest));
}

constexpr std::uint32_t encode(const MulImmediate desc)
{
    return TT_OP_SFPMULI(
        desc.value, dest_or_zero(desc.dest), mad_mod(false /*negate_product*/, false /*negate_addend*/, desc.indirect_source, desc.indirect_dest));
}

constexpr std::uint32_t encode(const Mul24 desc)
{
    return TT_OP_SFPMUL24(
        index_or_zero(desc.a),
        desc.b.index,
        dest_or_zero(desc.dest),
        mad_mod(desc.half == ProductHalf::High, false /*negate_addend*/, desc.indirect_a, desc.indirect_dest));
}

constexpr std::uint32_t encode(const Lut desc)
{
    return TT_OP_SFPLUT(dest_or_zero(desc.dest), (desc.keep_input_sign ? LUT_KEEP_INPUT_SIGN : 0u) | (desc.indirect_dest ? MAD_INDIRECT_DEST : 0u));
}

constexpr std::uint32_t encode(const LutFp32 desc)
{
    return TT_OP_SFPLUTFP32(
        dest_or_zero(desc.dest), static_cast<std::uint32_t>(hal::to_underlying(desc.table)) | (desc.keep_input_sign ? LUT_KEEP_INPUT_SIGN : 0u));
}

/** @brief Require an explicit destination, or none when the instruction writes the register named by `LREG7`. */
template <LReg Dest, bool Indirect>
constexpr void check_indirect_dest()
{
    if constexpr (Indirect)
    {
        static_assert(Dest == UNSET_LREG, "SFPU dest is not used when the destination is indirect through LREG7; leave it unset");
    }
    else
    {
        check_dest<Dest>();
    }
}

/** @brief Require an explicit source, or none when the instruction reads the register named by `LREG7`. */
template <Source Src, bool Indirect>
constexpr void check_indirect_source()
{
    if constexpr (Indirect)
    {
        static_assert(!is_set(Src), "SFPU operand is not used when it is indirect through LREG7; leave it unset");
    }
    else
    {
        check_source<Src>();
    }
}

template <auto Descriptor>
constexpr void check_immediate_operands()
{
    check_indirect_dest<Descriptor.dest, Descriptor.indirect_source && Descriptor.indirect_dest>();
    static_assert(Descriptor.value <= IMM16_MAX, "SFPU FP16_B immediate value must fit in 16 bits");
}

} // namespace detail

namespace operation
{

/** @brief Encode an FP32 multiply-add (`SFPMAD`). */
template <MulAdd Descriptor>
[[nodiscard]] constexpr hal::Operation mul_add()
{
    detail::check_indirect_dest<Descriptor.dest, Descriptor.indirect_dest>();
    detail::check_indirect_source<Descriptor.a, Descriptor.indirect_a>();
    detail::check_source<Descriptor.b>();
    detail::check_source<Descriptor.c>();
    return hal::detail::make_operation(detail::encode(Descriptor));
}

/** @brief Encode an FP32 add (`SFPADD`). */
template <Add Descriptor>
[[nodiscard]] constexpr hal::Operation add()
{
    detail::check_indirect_dest<Descriptor.dest, Descriptor.indirect_dest>();
    detail::check_source<Descriptor.lhs>();
    detail::check_source<Descriptor.rhs>();
    return hal::detail::make_operation(detail::encode(Descriptor));
}

/** @brief Encode an FP32 multiply (`SFPMUL`). */
template <Mul Descriptor>
[[nodiscard]] constexpr hal::Operation mul()
{
    detail::check_indirect_dest<Descriptor.dest, Descriptor.indirect_dest>();
    detail::check_indirect_source<Descriptor.lhs, Descriptor.indirect_lhs>();
    detail::check_source<Descriptor.rhs>();
    return hal::detail::make_operation(detail::encode(Descriptor));
}

/** @brief Encode an FP32 add of a bfloat16 immediate (`SFPADDI`). */
template <AddImmediate Descriptor>
[[nodiscard]] constexpr hal::Operation add_immediate()
{
    detail::check_immediate_operands<Descriptor>();
    return hal::detail::make_operation(detail::encode(Descriptor));
}

/** @brief Encode an FP32 multiply by a bfloat16 immediate (`SFPMULI`). */
template <MulImmediate Descriptor>
[[nodiscard]] constexpr hal::Operation mul_immediate()
{
    detail::check_immediate_operands<Descriptor>();
    return hal::detail::make_operation(detail::encode(Descriptor));
}

/** @brief Encode a 23-bit unsigned integer multiply (`SFPMUL24`). */
template <Mul24 Descriptor>
[[nodiscard]] constexpr hal::Operation mul24()
{
    static_assert(detail::is_valid(Descriptor.half), "SFPU Mul24 half must be Low or High");
    detail::check_indirect_dest<Descriptor.dest, Descriptor.indirect_dest>();
    detail::check_indirect_source<Descriptor.a, Descriptor.indirect_a>();
    detail::check_source<Descriptor.b>();
    return hal::detail::make_operation(detail::encode(Descriptor));
}

/** @brief Encode a 3-entry piecewise-linear evaluation (`SFPLUT`). */
template <Lut Descriptor>
[[nodiscard]] constexpr hal::Operation lut()
{
    detail::check_indirect_dest<Descriptor.dest, Descriptor.indirect_dest>();
    return hal::detail::make_operation(detail::encode(Descriptor));
}

/** @brief Encode a higher-precision piecewise-linear evaluation (`SFPLUTFP32`). */
template <LutFp32 Descriptor>
[[nodiscard]] constexpr hal::Operation lut_fp32()
{
    static_assert(
        detail::is_valid(Descriptor.table), "SFPU LutFp32 table must be Fp32, Fp16SixEntryMode1, Fp16SixEntryMode2, or Fp16ThreeEntry; set it explicitly");
    detail::check_indirect_dest<Descriptor.dest, Descriptor.table == LutTable::Fp16ThreeEntry>();
    return hal::detail::make_operation(detail::encode(Descriptor));
}

} // namespace operation

/** @brief Issue one FP32 multiply-add immediately (`SFPMAD`). */
template <MulAdd Descriptor>
inline __attribute__((always_inline)) void mul_add()
{
    hal::detail::run_immediate<operation::mul_add<Descriptor>()>();
}

/** @brief Issue one FP32 add immediately (`SFPADD`). */
template <Add Descriptor>
inline __attribute__((always_inline)) void add()
{
    hal::detail::run_immediate<operation::add<Descriptor>()>();
}

/** @brief Issue one FP32 multiply immediately (`SFPMUL`). */
template <Mul Descriptor>
inline __attribute__((always_inline)) void mul()
{
    hal::detail::run_immediate<operation::mul<Descriptor>()>();
}

/** @brief Issue one FP32 add of a bfloat16 immediate immediately (`SFPADDI`). */
template <AddImmediate Descriptor>
inline __attribute__((always_inline)) void add_immediate()
{
    hal::detail::run_immediate<operation::add_immediate<Descriptor>()>();
}

/** @brief Issue one FP32 multiply by a bfloat16 immediate immediately (`SFPMULI`). */
template <MulImmediate Descriptor>
inline __attribute__((always_inline)) void mul_immediate()
{
    hal::detail::run_immediate<operation::mul_immediate<Descriptor>()>();
}

/** @brief Issue one 23-bit unsigned integer multiply immediately (`SFPMUL24`). */
template <Mul24 Descriptor>
inline __attribute__((always_inline)) void mul24()
{
    hal::detail::run_immediate<operation::mul24<Descriptor>()>();
}

/** @brief Issue one 3-entry piecewise-linear evaluation immediately (`SFPLUT`). */
template <Lut Descriptor>
inline __attribute__((always_inline)) void lut()
{
    hal::detail::run_immediate<operation::lut<Descriptor>()>();
}

/** @brief Issue one higher-precision piecewise-linear evaluation immediately (`SFPLUTFP32`). */
template <LutFp32 Descriptor>
inline __attribute__((always_inline)) void lut_fp32()
{
    hal::detail::run_immediate<operation::lut_fp32<Descriptor>()>();
}

} // namespace hal::sfpu
