// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "../sequence.h"
#include "../utils/helpers.h"
#include "../utils/operation.h"
#include "ckernel_ops.h"
#include "memory.h"
#include "types.h"

// SFPU configuration registers. Each SFPU slice (column) holds its own copy, shared by its four rows,
// and `SFPCONFIG` writes a slice's copy only when the slice's row-0 lane is enabled, so the CC state
// must enable row 0 wherever the write is meant to land.

namespace hal::sfpu
{

/** @brief Identify a register of the SFPU configuration view (`RC[0..15]`), the target of @ref Config. */
enum class ConfigRegister : std::uint8_t
{
    MacroInstruction4     = 0u,
    MacroInstruction5     = 1u,
    MacroInstruction6     = 2u,
    MacroInstruction7     = 3u,
    MacroSequence0        = 4u,
    MacroSequence1        = 5u,
    MacroSequence2        = 6u,
    MacroSequence3        = 7u,
    MacroControl          = 8u,  ///< See @ref MacroControlRegister.
    ProgrammableConstant0 = 9u,  ///< Read only by the LUT instructions.
    ProgrammableConstant1 = 10u, ///< Read only by the LUT instructions.
    ProgrammableConstant2 = 11u, ///< `Constant::Programmable2`.
    ProgrammableConstant3 = 12u, ///< `Constant::Programmable3`.
    ProgrammableConstant4 = 13u, ///< `Constant::Programmable4`.
    ProgrammableConstant5 = 14u, ///< `Constant::Programmable5`.
    Control               = 15u, ///< See @ref ControlRegister.
};

/**
 * @brief Select the value @ref Config writes.
 *
 * - `LReg0`: `LREG0` of the slice's row 0, for any register (`SFPCONFIG.InstrMod[0] = 0`).
 * - `Immediate`: `Config::value`, for `MacroControl` and the low 16 bits of `Control` only.
 * - `Default`: the register's reset value, for `ProgrammableConstant2..5` only.
 *
 * `Immediate` and `Default` encode the same `InstrMod[0] = 1`; the target selects which applies.
 */
enum class ConfigSource : std::uint8_t
{
    LReg0     = 0u,
    Immediate = 1u,
    Default   = 2u,
};

/** @brief Select how @ref Config combines the source with the current register value (`SFPCONFIG.InstrMod[2:1]`). */
enum class ConfigOperation : std::uint8_t
{
    Assign = 0u,
    Or     = 1u,
    And    = 2u,
    Xor    = 3u,
};

/** @brief `Config::column_mask` value that updates every SFPU slice. */
inline constexpr std::uint32_t ALL_COLUMNS = 0xffffu;

/**
 * @brief Describe one configuration-register write (`SFPCONFIG`).
 *
 * Provide `.target` and `.source` explicitly. `Or`, `And` and `Xor` apply to `MacroControl` and
 * `Control` only. `column_mask` restricts the write to the slices whose register-file column bit is
 * set (slice `n` is bit `2 * n` on Quasar's half-sized SFPU); it shares the immediate field, so it
 * cannot be combined with `ConfigSource::Immediate`.
 *
 * @note Issue it only while no LOADMACRO sequence is in flight; control-register updates are not
 *       hazard-protected against one.
 * @note Quasar A0 erratum: when an `SFPCONFIG` with `ConfigSource::LReg0` directly follows a
 *       2-cycle instruction (such as any MAD-unit instruction) that writes `LREG0`, issue another
 *       instruction, such as `hal::nop::vector()`, in between.
 */
struct Config
{
    ConfigRegister target     = static_cast<ConfigRegister>(0xffu);
    ConfigSource source       = static_cast<ConfigSource>(0xffu);
    ConfigOperation operation = ConfigOperation::Assign;
    std::uint32_t value       = 0u;
    std::uint32_t column_mask = ALL_COLUMNS;
};

/**
 * @brief Describe the fields of the SFPU Control Register; convert with @ref control_value.
 *
 * - `backdoor_loading_disable`: execute instructions whose destination index is `12..15` instead of
 *   capturing them into a LOADMACRO instruction register.
 * - `index_tracking`: `LREG4..7` mirror every movement of `LREG0..3`.
 * - `index_loading`: a load into `LREG0..3` also writes the `Dest` position into `LREG4..7`; requires `index_tracking`.
 * - `store_disable` / `load_disable`: drop register-file stores / loads of the slice.
 * - `load_column_exchange` / `store_column_exchange`: invert @ref Columns for loads / stores.
 * - `swap_invert`: exchange the roles of the two @ref Swap operands in the conditional modes.
 * - `mova2d_even_columns_disable` / `mova2d_odd_columns_disable`: block FPU `MOVA2D` writes to those `Dest` columns.
 * - `row_disable`: bit `n` disables row `n` of the slice without changing its CC state.
 */
struct ControlRegister
{
    bool backdoor_loading_disable    = false;
    bool index_tracking              = false;
    bool index_loading               = false;
    bool store_disable               = false;
    bool load_disable                = false;
    bool load_column_exchange        = false;
    bool store_column_exchange       = false;
    bool swap_invert                 = false;
    bool mova2d_even_columns_disable = false;
    bool mova2d_odd_columns_disable  = false;
    std::uint32_t row_disable        = 0u;
};

/**
 * @brief Describe the fields of the LOADMACRO Control Register; convert with @ref macro_control_value.
 *
 * - `default_store_format`: format of a sequence's store when the sequence does not inherit one.
 * - `store_inherits_format`: bit `n` makes the store of sequence `n` use the format of its @ref LoadMacro.
 * - `*_dependent`: freeze every sequencer while that unit has an instruction queued behind delay slot 0
 *   and no new instruction is issued, so a sequence can wait for a later load.
 */
struct MacroControlRegister
{
    MemoryFormat default_store_format   = MemoryFormat::Implied;
    std::uint32_t store_inherits_format = 0u;
    bool simple_dependent               = false;
    bool mad_dependent                  = false;
    bool round_dependent                = false;
    bool store_dependent                = false;
};

namespace detail
{

inline constexpr std::uint32_t CONFIG_FROM_IMMEDIATE  = 1u << 0;
inline constexpr std::uint32_t CONFIG_OPERATION_SHIFT = 1u;
inline constexpr std::uint32_t CONFIG_COLUMN_MASK     = 1u << 3;

inline constexpr std::uint32_t CONTROL_BACKDOOR_LOADING_DISABLE_SHIFT = 1u;
inline constexpr std::uint32_t CONTROL_INDEX_TRACKING_SHIFT           = 2u;
inline constexpr std::uint32_t CONTROL_INDEX_LOADING_SHIFT            = 3u;
inline constexpr std::uint32_t CONTROL_STORE_DISABLE_SHIFT            = 4u;
inline constexpr std::uint32_t CONTROL_LOAD_DISABLE_SHIFT             = 5u;
inline constexpr std::uint32_t CONTROL_LOAD_COLUMN_EXCHANGE_SHIFT     = 6u;
inline constexpr std::uint32_t CONTROL_STORE_COLUMN_EXCHANGE_SHIFT    = 7u;
inline constexpr std::uint32_t CONTROL_SWAP_INVERT_SHIFT              = 8u;
inline constexpr std::uint32_t CONTROL_MOVA2D_EVEN_DISABLE_SHIFT      = 9u;
inline constexpr std::uint32_t CONTROL_MOVA2D_ODD_DISABLE_SHIFT       = 10u;
inline constexpr std::uint32_t CONTROL_ROW_DISABLE_SHIFT              = 12u;
inline constexpr std::uint32_t ROW_MASK_MAX                           = (1u << SFPU_ROWS) - 1u;

inline constexpr std::uint32_t MACRO_CONTROL_INHERIT_SHIFT          = 4u;
inline constexpr std::uint32_t MACRO_CONTROL_SIMPLE_DEPENDENT_SHIFT = 8u;
inline constexpr std::uint32_t MACRO_CONTROL_MAD_DEPENDENT_SHIFT    = 9u;
inline constexpr std::uint32_t MACRO_CONTROL_ROUND_DEPENDENT_SHIFT  = 10u;
inline constexpr std::uint32_t MACRO_CONTROL_STORE_DEPENDENT_SHIFT  = 11u;
inline constexpr std::uint32_t MACRO_SEQUENCE_COUNT                 = 4u;
inline constexpr std::uint32_t MACRO_SEQUENCE_MASK_MAX              = (1u << MACRO_SEQUENCE_COUNT) - 1u;

constexpr bool is_valid(const ConfigRegister reg)
{
    return hal::to_underlying(reg) <= hal::to_underlying(ConfigRegister::Control);
}

constexpr bool is_valid(const ConfigSource source)
{
    return hal::to_underlying(source) <= hal::to_underlying(ConfigSource::Default);
}

constexpr bool is_valid(const ConfigOperation operation)
{
    return hal::to_underlying(operation) <= hal::to_underlying(ConfigOperation::Xor);
}

constexpr bool is_control(const ConfigRegister reg)
{
    return reg == ConfigRegister::MacroControl || reg == ConfigRegister::Control;
}

constexpr bool has_default(const ConfigRegister reg)
{
    return hal::to_underlying(reg) >= hal::to_underlying(ConfigRegister::ProgrammableConstant2) &&
           hal::to_underlying(reg) <= hal::to_underlying(ConfigRegister::ProgrammableConstant5);
}

constexpr std::uint32_t encode(const Config desc)
{
    const bool masked       = desc.column_mask != ALL_COLUMNS;
    const std::uint32_t mod = (desc.source == ConfigSource::LReg0 ? 0u : CONFIG_FROM_IMMEDIATE) |
                              (static_cast<std::uint32_t>(hal::to_underlying(desc.operation)) << CONFIG_OPERATION_SHIFT) | (masked ? CONFIG_COLUMN_MASK : 0u);
    return TT_OP_SFPCONFIG(masked ? desc.column_mask : desc.value, hal::to_underlying(desc.target), mod);
}

constexpr std::uint32_t encode(const ControlRegister fields)
{
    return (static_cast<std::uint32_t>(fields.backdoor_loading_disable) << CONTROL_BACKDOOR_LOADING_DISABLE_SHIFT) |
           (static_cast<std::uint32_t>(fields.index_tracking) << CONTROL_INDEX_TRACKING_SHIFT) |
           (static_cast<std::uint32_t>(fields.index_loading) << CONTROL_INDEX_LOADING_SHIFT) |
           (static_cast<std::uint32_t>(fields.store_disable) << CONTROL_STORE_DISABLE_SHIFT) |
           (static_cast<std::uint32_t>(fields.load_disable) << CONTROL_LOAD_DISABLE_SHIFT) |
           (static_cast<std::uint32_t>(fields.load_column_exchange) << CONTROL_LOAD_COLUMN_EXCHANGE_SHIFT) |
           (static_cast<std::uint32_t>(fields.store_column_exchange) << CONTROL_STORE_COLUMN_EXCHANGE_SHIFT) |
           (static_cast<std::uint32_t>(fields.swap_invert) << CONTROL_SWAP_INVERT_SHIFT) |
           (static_cast<std::uint32_t>(fields.mova2d_even_columns_disable) << CONTROL_MOVA2D_EVEN_DISABLE_SHIFT) |
           (static_cast<std::uint32_t>(fields.mova2d_odd_columns_disable) << CONTROL_MOVA2D_ODD_DISABLE_SHIFT) |
           (fields.row_disable << CONTROL_ROW_DISABLE_SHIFT);
}

constexpr std::uint32_t encode(const MacroControlRegister fields)
{
    return static_cast<std::uint32_t>(hal::to_underlying(fields.default_store_format)) | (fields.store_inherits_format << MACRO_CONTROL_INHERIT_SHIFT) |
           (static_cast<std::uint32_t>(fields.simple_dependent) << MACRO_CONTROL_SIMPLE_DEPENDENT_SHIFT) |
           (static_cast<std::uint32_t>(fields.mad_dependent) << MACRO_CONTROL_MAD_DEPENDENT_SHIFT) |
           (static_cast<std::uint32_t>(fields.round_dependent) << MACRO_CONTROL_ROUND_DEPENDENT_SHIFT) |
           (static_cast<std::uint32_t>(fields.store_dependent) << MACRO_CONTROL_STORE_DEPENDENT_SHIFT);
}

template <ControlRegister Fields>
constexpr std::uint32_t checked_control_value()
{
    static_assert(Fields.row_disable <= ROW_MASK_MAX, "SFPU ControlRegister row_disable must be a 4-bit row mask");
    static_assert(!Fields.index_loading || Fields.index_tracking, "SFPU ControlRegister index_loading requires index_tracking");
    return encode(Fields);
}

template <MacroControlRegister Fields>
constexpr std::uint32_t checked_macro_control_value()
{
    static_assert(is_valid(Fields.default_store_format), "SFPU MacroControlRegister default_store_format must be a MemoryFormat enumerator");
    static_assert(Fields.store_inherits_format <= MACRO_SEQUENCE_MASK_MAX, "SFPU MacroControlRegister store_inherits_format must be a 4-bit sequence mask");
    return encode(Fields);
}

} // namespace detail

/** @brief Value of the SFPU Control Register for @p Fields, for `Config::value` or @ref program_register. */
template <ControlRegister Fields>
inline constexpr std::uint32_t control_value = detail::checked_control_value<Fields>();

/** @brief Value of the LOADMACRO Control Register for @p Fields, for `Config::value` or @ref program_register. */
template <MacroControlRegister Fields>
inline constexpr std::uint32_t macro_control_value = detail::checked_macro_control_value<Fields>();

namespace operation
{

/** @brief Encode a configuration-register write (`SFPCONFIG`). */
template <Config Descriptor>
[[nodiscard]] constexpr hal::Operation config()
{
    static_assert(detail::is_valid(Descriptor.target), "SFPU Config target must be a ConfigRegister enumerator; set it explicitly");
    static_assert(detail::is_valid(Descriptor.source), "SFPU Config source must be LReg0, Immediate, or Default; set it explicitly");
    static_assert(detail::is_valid(Descriptor.operation), "SFPU Config operation must be Assign, Or, And, or Xor");
    static_assert(Descriptor.column_mask != 0u && Descriptor.column_mask <= ALL_COLUMNS, "SFPU Config column_mask must be a non-zero 16-bit column mask");
    static_assert(
        Descriptor.operation == ConfigOperation::Assign || detail::is_control(Descriptor.target),
        "SFPU Config Or, And and Xor apply only to MacroControl and Control; use Assign");
    if constexpr (Descriptor.source == ConfigSource::Immediate)
    {
        static_assert(
            detail::is_control(Descriptor.target),
            "SFPU Config Immediate source applies only to MacroControl and Control; load LREG0 and use ConfigSource::LReg0");
        static_assert(Descriptor.value <= detail::IMM16_MAX, "SFPU Config immediate value must fit in 16 bits");
        static_assert(
            Descriptor.column_mask == ALL_COLUMNS, "SFPU Config column_mask shares the immediate field; it cannot be combined with an Immediate source");
    }
    else
    {
        static_assert(Descriptor.value == 0u, "SFPU Config value is only used by ConfigSource::Immediate; leave it 0");
        static_assert(
            Descriptor.source != ConfigSource::Default || detail::has_default(Descriptor.target),
            "SFPU Config Default source applies only to ProgrammableConstant2..5");
    }
    return hal::detail::make_operation(detail::encode(Descriptor));
}

} // namespace operation

namespace operation
{

/**
 * @brief Encode the three-instruction sequence writing a 32-bit value to a configuration register.
 *
 * Loads the value into `LREG0` (lower then upper half) and copies it with @ref Config.
 *
 * @tparam Value: 32-bit value; build control values with @ref control_value or @ref macro_control_value.
 * @note Overwrites `LREG0` in every enabled lane.
 */
template <ConfigRegister Register, std::uint32_t Value>
[[nodiscard]] constexpr auto program_register()
{
    return hal::Sequence<
        operation::load_immediate<LoadImmediate {.dest = LReg::L0, .format = ImmediateFormat::Lo16Only, .value = Value & detail::IMM16_MAX}>(),
        operation::load_immediate<LoadImmediate {.dest = LReg::L0, .format = ImmediateFormat::Hi16Only, .value = Value >> 16u}>(),
        operation::config<Config {.target = Register, .source = ConfigSource::LReg0}>()> {};
}

} // namespace operation

/** @brief Issue the three instructions of @ref operation::program_register immediately; overwrites `LREG0`. */
template <ConfigRegister Register, std::uint32_t Value>
inline __attribute__((always_inline)) void program_register()
{
    hal::run(operation::program_register<Register, Value>());
}

/** @brief Issue one configuration-register write immediately (`SFPCONFIG`). */
template <Config Descriptor>
inline __attribute__((always_inline)) void config()
{
    hal::detail::run_immediate<operation::config<Descriptor>()>();
}

} // namespace hal::sfpu
