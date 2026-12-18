// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "../sequence.h"
#include "../utils/helpers.h"
#include "../utils/operation.h"
#include "../utils/validate.h"
#include "ckernel_ops.h"
#include "types.h"

namespace hal::sfpu
{

/**
 * @brief Describe one register-file load into an LREG (`SFPLOAD`).
 *
 * Reads the even or odd columns of four rows starting at
 * `row_offset + RWC_Dest + Dest_Base` (the `Dest` RWC addresses `SrcS` too) and converts them per
 * `format`. Provide `.dest` and `.address_modifier` explicitly.
 *
 * @note `done` on a `SrcS` load clears the read dvalid of the current bank and flips the read bank;
 *       on a `Dest` load it updates the `Dest` dvalid per `hal::cfg::SfpuDestDvalidCtrl`.
 * @note A `SrcS` load stalls until the read dvalid of the current bank is set.
 * @note `Dest` offsets cover the whole register file. When `Dest` is split into two banks, each
 *       holds `512` rows (16-bit) or `256` rows (32-bit): keep the effective address within the
 *       owned bank. The same holds for @ref Store and @ref LoadMacro.
 * @note Only the `dest` increment, carriage-return and clear fields of the address modifier apply.
 *       With `MemoryFormat::Stack` use a stationary modifier: the RWC still updates.
 */
struct Load
{
    LReg dest                            = detail::UNSET_LREG;
    MemoryFormat format                  = MemoryFormat::Implied;
    RegisterFile file                    = RegisterFile::Dest;
    std::uint32_t row_offset             = 0u;
    Columns columns                      = Columns::Even;
    hal::rwc::AddrModId address_modifier = detail::UNSET_ADDR_MOD;
    bool done                            = false;
};

/**
 * @brief Describe one LREG store into a register file (`SFPSTORE`).
 *
 * Writes the even or odd columns of four rows starting at `row_offset + RWC_Dest + Dest_Base`,
 * converting from the LREG per `format`. Provide `.source` and `.address_modifier` explicitly.
 *
 * @note `done` on a `SrcS` store sets the write dvalid of the current bank and flips the write bank;
 *       on a `Dest` store it updates the `Dest` dvalid per `hal::cfg::SfpuDestDvalidCtrl`.
 * @note A `SrcS` store stalls while the write dvalid of the current bank is still set.
 * @note `MemoryFormat::Implied` stores FP32 LREG contents in the bank's implied format.
 * @note `MemoryFormat::Hi16` and `Lo16` stores write all 32 bits, so their `row_offset` is bounded as a
 *       32-bit format (`Dest` `[0, 508]`, `SrcS` `[0, 8]`).
 * @note `source` may be a constant up to `Constant::Programmable2`; `Programmable3..5` and `LaneId`
 *       (view indices `12..15`) would be captured as a LOADMACRO instruction instead of stored.
 */
struct Store
{
    Source source                        = {};
    MemoryFormat format                  = MemoryFormat::Implied;
    RegisterFile file                    = RegisterFile::Dest;
    std::uint32_t row_offset             = 0u;
    Columns columns                      = Columns::Even;
    hal::rwc::AddrModId address_modifier = detail::UNSET_ADDR_MOD;
    bool done                            = false;
};

/**
 * @brief Select how @ref LoadImmediate converts its 16-bit immediate (`SFPLOADI.InstrMod`).
 *
 * - `Fp16b` / `Fp16a`: convert a bfloat16 / IEEE binary16 pattern to FP32.
 * - `Uint16`: zero-extend to UINT32.
 * - `Int16`: sign-extend to INT32.
 * - `Hi16Only` / `Lo16Only`: write only the upper / lower LREG half and preserve the other, so a
 *   pair of them loads an arbitrary 32-bit pattern (see @ref load_constant32).
 */
enum class ImmediateFormat : std::uint8_t
{
    Fp16b    = 0x0u,
    Fp16a    = 0x1u,
    Uint16   = 0x2u,
    Int16    = 0x4u,
    Hi16Only = 0x8u,
    Lo16Only = 0xau,
};

/**
 * @brief Describe one immediate load into every lane of an LREG (`SFPLOADI`).
 *
 * Provide `.dest` and `.format` explicitly. `value` is the raw 16-bit pattern in `[0, 0xffff]`.
 *
 * @note Quasar A0 erratum: an `Fp16a` infinity or NaN (exponent `0x1f`) converts to a
 *       wrong FP32 exponent and is rejected; load it as `Fp16b` instead.
 */
struct LoadImmediate
{
    LReg dest              = detail::UNSET_LREG;
    ImmediateFormat format = static_cast<ImmediateFormat>(0xffu);
    std::uint32_t value    = 0u;
};

/**
 * @brief Describe one SFPU issue bubble that also completes register-file banks (`SFPNOP` with done flags).
 *
 * - `srcs_write_done`: set the write dvalid of the current `SrcS` bank and flip the write bank.
 * - `srcs_read_done`: clear the read dvalid of the current `SrcS` bank and flip the read bank.
 * - `dest_done`: update the `Dest` dvalid per `hal::cfg::SfpuDestDvalidCtrl`.
 *
 * Set at least one flag; a pure bubble is `hal::nop::vector()`.
 */
struct Nop
{
    bool srcs_write_done = false;
    bool srcs_read_done  = false;
    bool dest_done       = false;
};

namespace detail
{

inline constexpr std::uint32_t ADDR_FILE_SHIFT    = 10u;
inline constexpr std::uint32_t ADDR_COLUMNS_SHIFT = 1u;

inline constexpr std::uint32_t FP16A_EXPONENT_MASK = 0x7c00u;

constexpr bool is_valid(const ImmediateFormat format)
{
    return format == ImmediateFormat::Fp16b || format == ImmediateFormat::Fp16a || format == ImmediateFormat::Uint16 || format == ImmediateFormat::Int16 ||
           format == ImmediateFormat::Hi16Only || format == ImmediateFormat::Lo16Only;
}

/** @brief Whether @p value is an FP16_A infinity or NaN, which `SFPLOADI` converts incorrectly on Quasar A0. */
constexpr bool is_fp16a_special(const ImmediateFormat format, const std::uint32_t value)
{
    return format == ImmediateFormat::Fp16a && (value & FP16A_EXPONENT_MASK) == FP16A_EXPONENT_MASK;
}

/** @brief Assemble the 11-bit `Addr` field: `{file, row_offset[9:2], columns, 0}`. */
constexpr std::uint32_t address(const RegisterFile file, const std::uint32_t row_offset, const Columns columns)
{
    return (static_cast<std::uint32_t>(hal::to_underlying(file)) << ADDR_FILE_SHIFT) | row_offset |
           (static_cast<std::uint32_t>(hal::to_underlying(columns)) << ADDR_COLUMNS_SHIFT);
}

constexpr std::uint32_t encode(const Load desc, const std::uint32_t row_offset)
{
    return TT_OP_SFPLOAD(
        hal::to_underlying(desc.dest),
        hal::to_underlying(desc.format),
        hal::to_underlying(desc.address_modifier),
        static_cast<std::uint32_t>(desc.done),
        address(desc.file, row_offset, desc.columns));
}

constexpr std::uint32_t encode(const Store desc, const std::uint32_t row_offset)
{
    return TT_OP_SFPSTORE(
        desc.source.index,
        hal::to_underlying(desc.format),
        hal::to_underlying(desc.address_modifier),
        static_cast<std::uint32_t>(desc.done),
        address(desc.file, row_offset, desc.columns));
}

constexpr std::uint32_t encode(const LoadImmediate desc, const std::uint32_t value)
{
    return TT_OP_SFPLOADI(hal::to_underlying(desc.dest), hal::to_underlying(desc.format), value);
}

constexpr std::uint32_t encode(const Nop desc)
{
    return TT_OP_SFPNOP(
        static_cast<std::uint32_t>(desc.srcs_write_done), static_cast<std::uint32_t>(desc.srcs_read_done), static_cast<std::uint32_t>(desc.dest_done));
}

/** @brief Validate every access field of a load, store or load-macro descriptor except its row offset. */
template <auto Descriptor>
constexpr void check_access()
{
    static_assert(is_valid(Descriptor.format), "SFPU memory format must be a MemoryFormat enumerator (0xC and 0xD are reserved)");
    static_assert(is_valid(Descriptor.file), "SFPU register file must be Dest or SrcS");
    static_assert(is_valid(Descriptor.columns), "SFPU columns must be Even or Odd");
    check_addr_mod<Descriptor.address_modifier>();
}

template <auto Descriptor, bool IsStore = false>
constexpr void check_row_offset()
{
    if constexpr (!is_row_aligned(Descriptor.row_offset))
    {
        static_assert(is_row_aligned(Descriptor.row_offset), "SFPU row_offset must be a multiple of 4 rows");
    }
    else if constexpr (is_valid(Descriptor.file) && is_valid(Descriptor.format))
    {
        static_assert(
            Descriptor.row_offset <= row_max(Descriptor.file, Descriptor.format, IsStore),
            "SFPU row_offset exceeds the register file: Dest [0, 1020] (16-bit) or [0, 508] (32-bit), SrcS [0, 20] (16-bit) or [0, 8] (32-bit); a "
            "Hi16 or Lo16 store is 32-bit");
    }
}

/** @brief Require a store source below view index 12: an index of 12..15 is captured as a LOADMACRO instruction instead of stored. */
template <Source Src>
constexpr void check_store_source()
{
    static_assert(
        is_valid(Src) && Src.index < BACKDOOR_CAPTURE_FIRST,
        "SFPU Store source must be an LReg or a Constant below Programmable3: indices 12..15 are captured as a LOADMACRO instruction; set it explicitly");
}

template <LoadImmediate Descriptor>
constexpr void check_load_immediate_target()
{
    check_dest<Descriptor.dest>();
    static_assert(is_valid(Descriptor.format), "SFPU LoadImmediate format must be Fp16b, Fp16a, Uint16, Int16, Hi16Only, or Lo16Only; set it explicitly");
}

} // namespace detail

namespace operation
{

/** @brief Encode a register-file load (`SFPLOAD`). */
template <Load Descriptor>
[[nodiscard]] constexpr hal::Operation load()
{
    detail::check_dest<Descriptor.dest>();
    detail::check_access<Descriptor>();
    detail::check_row_offset<Descriptor>();
    return hal::detail::make_operation(detail::encode(Descriptor, Descriptor.row_offset));
}

/** @brief Encode a register-file store (`SFPSTORE`). */
template <Store Descriptor>
[[nodiscard]] constexpr hal::Operation store()
{
    detail::check_store_source<Descriptor.source>();
    detail::check_access<Descriptor>();
    detail::check_row_offset<Descriptor, true /*IsStore*/>();
    return hal::detail::make_operation(detail::encode(Descriptor, Descriptor.row_offset));
}

/** @brief Encode an immediate load (`SFPLOADI`). */
template <LoadImmediate Descriptor>
[[nodiscard]] constexpr hal::Operation load_immediate()
{
    detail::check_load_immediate_target<Descriptor>();
    static_assert(Descriptor.value <= detail::IMM16_MAX, "SFPU LoadImmediate value must fit in 16 bits");
    static_assert(
        !detail::is_fp16a_special(Descriptor.format, Descriptor.value), "SFPU LoadImmediate cannot load an Fp16a infinity or NaN on Quasar A0; use Fp16b");
    return hal::detail::make_operation(detail::encode(Descriptor, Descriptor.value));
}

/**
 * @brief Encode an immediate load (`SFPLOADI`) whose value is chosen at run time.
 *
 * @param value: Raw 16-bit pattern in `[0, 0xffff]`. Leave `Descriptor.value` 0.
 */
template <LoadImmediate Descriptor>
[[nodiscard]] inline constexpr __attribute__((always_inline)) hal::Operation load_immediate(const std::uint32_t value)
{
    detail::check_load_immediate_target<Descriptor>();
    static_assert(Descriptor.value == 0u, "SFPU LoadImmediate value is given as the function argument; leave the descriptor's value 0");
    hal::detail::require(value <= detail::IMM16_MAX, "SFPU LoadImmediate value must fit in 16 bits");
    hal::detail::require(
        !detail::is_fp16a_special(Descriptor.format, value), "SFPU LoadImmediate cannot load an Fp16a infinity or NaN on Quasar A0; use Fp16b");
    return hal::detail::make_operation(detail::encode(Descriptor, value));
}

/** @brief Encode an SFPU bubble that completes register-file banks (`SFPNOP` with done flags). */
template <Nop Descriptor>
[[nodiscard]] constexpr hal::Operation nop()
{
    static_assert(
        Descriptor.srcs_write_done || Descriptor.srcs_read_done || Descriptor.dest_done,
        "SFPU Nop must set at least one done flag; use hal::nop::vector() for a pure bubble");
    return hal::detail::make_operation(detail::encode(Descriptor));
}

} // namespace operation

namespace operation
{

/**
 * @brief Encode the two-instruction sequence loading a 32-bit pattern into every lane of an LREG.
 *
 * @tparam Dest: LREG to load.
 * @tparam Value: 32-bit pattern, loaded as its lower then upper half (`Lo16Only`, `Hi16Only`).
 */
template <LReg Dest, std::uint32_t Value>
[[nodiscard]] constexpr auto load_constant32()
{
    return hal::Sequence<
        operation::load_immediate<LoadImmediate {.dest = Dest, .format = ImmediateFormat::Lo16Only, .value = Value & detail::IMM16_MAX}>(),
        operation::load_immediate<LoadImmediate {.dest = Dest, .format = ImmediateFormat::Hi16Only, .value = Value >> 16u}>()> {};
}

} // namespace operation

/** @brief Issue the two instructions of @ref operation::load_constant32 immediately. */
template <LReg Dest, std::uint32_t Value>
inline __attribute__((always_inline)) void load_constant32()
{
    hal::run(operation::load_constant32<Dest, Value>());
}

/** @brief Issue one register-file load immediately (`SFPLOAD`). */
template <Load Descriptor>
inline __attribute__((always_inline)) void load()
{
    hal::detail::run_immediate<operation::load<Descriptor>()>();
}

/** @brief Issue one register-file store immediately (`SFPSTORE`). */
template <Store Descriptor>
inline __attribute__((always_inline)) void store()
{
    hal::detail::run_immediate<operation::store<Descriptor>()>();
}

/** @brief Issue one immediate load immediately (`SFPLOADI`). */
template <LoadImmediate Descriptor>
inline __attribute__((always_inline)) void load_immediate()
{
    hal::detail::run_immediate<operation::load_immediate<Descriptor>()>();
}

/** @brief Issue one immediate load (`SFPLOADI`) of a value chosen at run time. */
template <LoadImmediate Descriptor>
inline __attribute__((always_inline)) void load_immediate(const std::uint32_t value)
{
    hal::run(operation::load_immediate<Descriptor>(value));
}

/** @brief Issue one SFPU bubble that completes register-file banks immediately (`SFPNOP` with done flags). */
template <Nop Descriptor>
inline __attribute__((always_inline)) void nop()
{
    hal::detail::run_immediate<operation::nop<Descriptor>()>();
}

} // namespace hal::sfpu
