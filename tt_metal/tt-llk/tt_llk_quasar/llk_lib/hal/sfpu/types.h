// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "../rwc/types.h"
#include "../utils/helpers.h"
#include "../utils/register_geometry.h"

namespace hal::sfpu
{

/** @brief Compute rows per SFPU slice; every load, store and row offset covers this many register-file rows. */
inline constexpr std::uint32_t SFPU_ROWS = 4u;

/** @brief Logical row granularity of SFPU load/store row offsets (`SFPU_ROWS`). */
inline constexpr std::uint32_t ROW_GRANULARITY = SFPU_ROWS;

/** @brief Maximum `Dest` row offset for 16-bit load/store formats (`0..1020`, step 4). */
inline constexpr std::uint32_t DEST_ROW_MAX = hal::register_geometry::DEST_ROWS_16B - SFPU_ROWS;

/** @brief Maximum `Dest` row offset for 32-bit load/store formats (`0..508`, step 4). */
inline constexpr std::uint32_t DEST_ROW_MAX_32B = hal::register_geometry::DEST_ROWS_32B - SFPU_ROWS;

/** @brief Rows per `SrcS` bank in 16-bit formats (three 8-row slices; `SRCS_NUM_ROWS_16B` counts both banks). */
inline constexpr std::uint32_t SRCS_BANK_ROWS_16B = 24u;

/** @brief Maximum `SrcS` row offset for 16-bit load/store formats (`0..20`, step 4). */
inline constexpr std::uint32_t SRCS_ROW_MAX = SRCS_BANK_ROWS_16B - SFPU_ROWS;

/** @brief Maximum `SrcS` row offset for 32-bit load/store formats (`0..8`, step 4; each access spans 8 rows). */
inline constexpr std::uint32_t SRCS_ROW_MAX_32B = SRCS_BANK_ROWS_16B / 2u - SFPU_ROWS;

/**
 * @brief Identify one of the eight writable per-lane local registers (`LREG0..LREG7`).
 *
 * Only these may be an instruction destination: view indices `8..11` are read-only constants, and a
 * destination of `12..15` is not executed at all but captured into a LOADMACRO instruction register
 * (see `loadmacro.h`).
 */
enum class LReg : std::uint8_t
{
    L0 = 0u,
    L1 = 1u,
    L2 = 2u,
    L3 = 3u,
    L4 = 4u,
    L5 = 5u,
    L6 = 6u,
    L7 = 7u,
};

/**
 * @brief Identify a read-only register of the GPR view (`RG[8..15]`).
 *
 * - `Fixed0`: `0.8373` (`0x3F56594B`), a legacy `e^x` coefficient on ISA v4.0.
 * - `Zero` / `One`: `0.0` and `1.0`.
 * - `Programmable2..5`: programmable constants, reset to `-1.0`, `1/512`, `-0.6748776`, `-0.34484842`;
 *   written through @ref Config.
 * - `LaneId`: `{column[3:0], row[1:0]}` of the lane.
 */
enum class Constant : std::uint8_t
{
    Fixed0        = 8u,
    Zero          = 9u,
    One           = 10u,
    Programmable2 = 11u,
    Programmable3 = 12u,
    Programmable4 = 13u,
    Programmable5 = 14u,
    LaneId        = 15u,
};

/**
 * @brief A readable GPR-view operand: an @ref LReg or a @ref Constant.
 *
 * Converts implicitly from either, so descriptors take `.source = sfpu::LReg::L1` or
 * `.source = sfpu::Constant::One`. A default-constructed Source is unset and rejected where a source is required.
 */
struct Source
{
    std::uint8_t index = 0xffu;

    constexpr Source() = default;

    constexpr Source(const LReg reg) : index(hal::to_underlying(reg))
    {
    }

    constexpr Source(const Constant constant) : index(hal::to_underlying(constant))
    {
    }
};

/** @brief Select how a 32-bit lane value is interpreted by format-sensitive instructions. */
enum class NumberFormat : std::uint8_t
{
    Int32 = 0u, ///< Two's complement integer.
    Fp32  = 1u, ///< IEEE 754 binary32; also the ordering used for sign-magnitude integers.
};

/** @brief Select the register file addressed by @ref Load, @ref Store and @ref LoadMacro (`Addr[10]`). */
enum class RegisterFile : std::uint8_t
{
    Dest = 0u,
    SrcS = 1u,
};

/**
 * @brief Select the register-file columns an access covers (`Addr[1]`).
 *
 * Quasar's SFPU is half-sized (8 lanes per row over 16 register-file columns), so one access moves either
 * the even or the odd columns of four rows. `LOAD_COL_EXCHANGE` / `STORE_COL_EXCHANGE` in
 * @ref ControlRegister invert the selection.
 */
enum class Columns : std::uint8_t
{
    Even = 0u,
    Odd  = 1u,
};

/**
 * @brief Select the register-file format and addressing mode of @ref Load, @ref Store and @ref LoadMacro (`InstrMod`).
 *
 * - `Implied`: use the format recorded by the last writer of the bank (or its CFG override).
 * - `Fp16a`, `Fp16b`, `Smag8`, `Uint16`, `Smag16`, `Uint8`: 16-bit containers, converted to/from FP32,
 *   SMAG32 or UINT32 in the LReg.
 * - `Fp32`, `Smag32`: 32-bit containers (row pairs); `Dest` row offsets are limited to `[0, 508]`.
 * - `Hi16` / `Lo16`: load a 16-bit container into the upper / lower LReg half and zero the other half.
 *   A store writes all 32 bits and is addressed and bounded as a 32-bit format: `Hi16` stores the LReg
 *   as it is, `Lo16` stores it with its two halves swapped.
 * - `Hi16Only` / `Lo16Only`: move only the upper / lower LReg half through a 16-bit container; a load
 *   preserves the other half.
 * - `Stack`: SMAG32 addressed by the per-thread SFPU stack pointer instead of the `Dest` RWC (a load
 *   pops, a store pushes, by `hal::cfg::SfpuStack[thread].Incr`).
 */
enum class MemoryFormat : std::uint8_t
{
    Implied  = 0x0u,
    Fp16a    = 0x1u,
    Fp16b    = 0x2u,
    Fp32     = 0x3u,
    Smag32   = 0x4u,
    Smag8    = 0x5u,
    Uint16   = 0x6u,
    Hi16     = 0x7u,
    Smag16   = 0x8u,
    Lo16     = 0x9u,
    Stack    = 0xau,
    Uint8    = 0xbu,
    Lo16Only = 0xeu,
    Hi16Only = 0xfu,
};

namespace detail
{

inline constexpr LReg UNSET_LREG                    = static_cast<LReg>(0xffu);
inline constexpr NumberFormat UNSET_NUMBER_FORMAT   = static_cast<NumberFormat>(0xffu);
inline constexpr hal::rwc::AddrModId UNSET_ADDR_MOD = static_cast<hal::rwc::AddrModId>(0xffu);

inline constexpr std::uint32_t ROW_ALIGN_MASK = ROW_GRANULARITY - 1u;
inline constexpr std::uint32_t LREG_COUNT     = 8u;
inline constexpr std::uint32_t VIEW_COUNT     = 16u;

/** @brief First destination index that the SFPU captures into a LOADMACRO instruction register instead of executing. */
inline constexpr std::uint32_t BACKDOOR_CAPTURE_FIRST = 12u;

inline constexpr std::int32_t IMM12_SIGNED_MIN  = -2048;
inline constexpr std::int32_t IMM12_SIGNED_MAX  = 2047;
inline constexpr std::uint32_t IMM12_MASK       = 0xfffu;
inline constexpr std::uint32_t IMM16_MAX        = 0xffffu;
inline constexpr std::uint32_t OPCODE_SHIFT     = 24u;
inline constexpr std::uint32_t DEST_FIELD_SHIFT = 4u;
inline constexpr std::uint32_t DEST_FIELD_MASK  = 0xfu << DEST_FIELD_SHIFT;

constexpr bool is_valid(const LReg reg)
{
    return hal::to_underlying(reg) < LREG_COUNT;
}

constexpr bool is_set(const Source source)
{
    return source.index != Source {}.index;
}

constexpr bool is_valid(const Source source)
{
    return source.index < VIEW_COUNT;
}

constexpr bool is_lreg(const Source source)
{
    return source.index < LREG_COUNT;
}

constexpr bool is_valid(const NumberFormat format)
{
    return format == NumberFormat::Int32 || format == NumberFormat::Fp32;
}

constexpr bool is_valid(const RegisterFile file)
{
    return file == RegisterFile::Dest || file == RegisterFile::SrcS;
}

constexpr bool is_valid(const Columns columns)
{
    return columns == Columns::Even || columns == Columns::Odd;
}

constexpr bool is_valid(const MemoryFormat format)
{
    const std::uint32_t value = hal::to_underlying(format);
    return value <= hal::to_underlying(MemoryFormat::Hi16Only) && value != 0xcu && value != 0xdu;
}

constexpr bool is_32bit(const MemoryFormat format)
{
    return format == MemoryFormat::Fp32 || format == MemoryFormat::Smag32 || format == MemoryFormat::Stack;
}

/** @brief A store of `Hi16` or `Lo16` writes all 32 bits, so it is addressed as a 32-bit format; a load is not. */
constexpr bool is_32bit_store(const MemoryFormat format)
{
    return is_32bit(format) || format == MemoryFormat::Hi16 || format == MemoryFormat::Lo16;
}

constexpr bool is_row_aligned(const std::uint32_t row_offset)
{
    return (row_offset & ROW_ALIGN_MASK) == 0u;
}

/** @brief Largest row offset reachable in @p file with @p format (`Implied` is bounded as a 16-bit format). */
constexpr std::uint32_t row_max(const RegisterFile file, const MemoryFormat format, const bool is_store = false)
{
    const bool wide = is_store ? is_32bit_store(format) : is_32bit(format);
    if (file == RegisterFile::SrcS)
    {
        return wide ? SRCS_ROW_MAX_32B : SRCS_ROW_MAX;
    }
    return wide ? DEST_ROW_MAX_32B : DEST_ROW_MAX;
}

constexpr bool fits_signed_imm12(const std::int32_t value)
{
    return value >= IMM12_SIGNED_MIN && value <= IMM12_SIGNED_MAX;
}

constexpr std::uint32_t signed_imm12(const std::int32_t value)
{
    return static_cast<std::uint32_t>(value) & IMM12_MASK;
}

/** @brief Field value of an optional source: an unset source encodes as index 0. */
constexpr std::uint32_t index_or_zero(const Source source)
{
    return is_set(source) ? source.index : 0u;
}

template <LReg Reg>
constexpr void check_dest()
{
    static_assert(is_valid(Reg), "SFPU destination must be an LReg in [L0, L7]; set it explicitly");
}

template <Source Src>
constexpr void check_source()
{
    static_assert(is_valid(Src), "SFPU source must be an LReg or Constant; set it explicitly");
}

/** @brief Require a source that the instruction also writes, so it must be an @ref LReg. */
template <Source Src>
constexpr void check_writable_source()
{
    static_assert(is_lreg(Src), "SFPU operand written by this instruction must be an LReg in [L0, L7]; set it explicitly");
}

template <Source Src>
constexpr void check_unused_source()
{
    static_assert(!is_set(Src), "SFPU source is not used by this mode; leave it unset");
}

template <NumberFormat Format>
constexpr void check_number_format()
{
    static_assert(is_valid(Format), "SFPU format must be Int32 or Fp32; set it explicitly");
}

template <hal::rwc::AddrModId Mod>
constexpr void check_addr_mod()
{
    static_assert(hal::rwc::detail::is_valid(Mod), "SFPU address_modifier must be a valid hal::rwc::AddrModId in [0, 7]");
}

template <std::int32_t Value>
constexpr void check_signed_imm12()
{
    static_assert(fits_signed_imm12(Value), "SFPU signed immediate must be in [-2048, 2047]");
}

template <std::int32_t Value>
constexpr void check_unused_immediate()
{
    static_assert(Value == 0, "SFPU immediate is not used by this mode; leave it 0");
}

} // namespace detail

} // namespace hal::sfpu
