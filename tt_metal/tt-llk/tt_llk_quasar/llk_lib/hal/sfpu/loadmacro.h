// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "../utils/helpers.h"
#include "../utils/operation.h"
#include "ckernel_ops.h"
#include "config.h"
#include "memory.h"
#include "types.h"

// LOADMACRO: one `SFPLOADMACRO` performs a load and replays up to four more instructions, one per
// execution unit (Simple, MAD, Round, Store), each at its own delay, while the SFPU keeps accepting
// newly issued instructions for the units the sequence leaves free.
//
// Program three things before issuing a @ref LoadMacro:
// 1. The instruction registers a sequence replays (@ref capture or @ref program_instruction).
// 2. The sequence register (@ref program_sequence).
// 3. The LOADMACRO Control Register (@ref Config with @ref macro_control_value).
//
// A replayed instruction has its destination replaced by the LREG the LoadMacro loaded (or the staging
// register), and one source (`VC`, or `VB` with `load_as_source_b`) replaced by that LREG. Replayed
// instructions bypass the issue-time hazard checks: the delays must space them correctly, and an
// instruction register must not be reprogrammed on the cycle before a LoadMacro that uses it.

namespace hal::sfpu
{

/** @brief Select the instruction a LOADMACRO sequence replays in one unit (`*_INSTRN_SEL`). */
enum class MacroInstruction : std::uint8_t
{
    None         = 0u, ///< The unit runs whatever instruction is issued to it that cycle.
    Nop          = 2u, ///< Fixed `SFPNOP`.
    DefaultStore = 3u, ///< Fixed `SFPSTORE` in `MacroControlRegister::default_store_format`; Store unit only.
    Register4    = 4u, ///< Programmable instruction register 4.
    Register5    = 5u,
    Register6    = 6u,
    Register7    = 7u,
};

/** @brief Identify the execution unit an SFPU instruction runs in, and so the sequence slot it may occupy. */
enum class MacroUnit : std::uint8_t
{
    Simple = 0u,
    Mad    = 1u,
    Round  = 2u,
    Store  = 3u,
};

/**
 * @brief Describe the Simple, MAD or Round slot of a @ref MacroSequence.
 *
 * - `delay`: cycles after the LoadMacro at which the instruction runs, in `[0, 7]`; 0 is the next cycle.
 * - `to_staging`: write the result to the staging register instead of the loaded LREG.
 * - `load_as_source_b`: substitute the loaded LREG for `VB` instead of `VC`.
 */
struct MacroSlot
{
    MacroInstruction instruction = MacroInstruction::None;
    std::uint32_t delay          = 0u;
    bool to_staging              = false;
    bool load_as_source_b        = false;
};

/**
 * @brief Describe the Store slot of a @ref MacroSequence.
 *
 * - `delay`: cycles after the LoadMacro at which the store runs, in `[0, 7]`.
 * - `from_staging`: store the staging register instead of the loaded LREG.
 * - `add_address`: add the address of the store instruction to the LoadMacro address instead of
 *   storing to the LoadMacro address.
 */
struct MacroStoreSlot
{
    MacroInstruction instruction = MacroInstruction::None;
    std::uint32_t delay          = 0u;
    bool from_staging            = false;
    bool add_address             = false;
};

/**
 * @brief Describe one LOADMACRO sequence register; convert with @ref macro_sequence_value.
 *
 * Leave unused unit slots default. Provide `.store` explicitly: Quasar A0 requires
 * every sequence to store.
 */
struct MacroSequence
{
    MacroSlot simple     = {};
    MacroSlot mad        = {};
    MacroSlot round      = {};
    MacroStoreSlot store = {};
};

/**
 * @brief Describe one register-file load that starts a LOADMACRO sequence (`SFPLOADMACRO`).
 *
 * Provide `.sequence`, `.dest` and `.address_modifier` explicitly; the access fields are those of @ref Load.
 * The sequence's store reuses this address (plus its own when `add_address` is set) and `done` flag.
 *
 * @note Quasar A0 errata: the deferred `Dest` dvalid completion of a sequence ignores the access
 *       schedule, and a `Hi16`/`Lo16` LoadMacro can read `Dest` at the wrong address when
 *       the address changes at instruction issue.
 */
struct LoadMacro
{
    std::uint32_t sequence               = 0xffu;
    LReg dest                            = detail::UNSET_LREG;
    MemoryFormat format                  = MemoryFormat::Implied;
    RegisterFile file                    = RegisterFile::Dest;
    std::uint32_t row_offset             = 0u;
    Columns columns                      = Columns::Even;
    hal::rwc::AddrModId address_modifier = detail::UNSET_ADDR_MOD;
    bool done                            = false;
};

namespace detail
{

inline constexpr std::uint32_t MACRO_DELAY_MAX           = 7u;
inline constexpr std::uint32_t MACRO_SLOT_DELAY_SHIFT    = 3u;
inline constexpr std::uint32_t MACRO_SLOT_STAGING_SHIFT  = 6u;
inline constexpr std::uint32_t MACRO_SLOT_MODIFIER_SHIFT = 7u;
inline constexpr std::uint32_t MACRO_SLOT_BITS           = 8u;
inline constexpr std::uint32_t LOADMACRO_LREG_LOW_MASK   = 0x3u;
inline constexpr std::uint32_t LOADMACRO_LREG_HIGH_SHIFT = 2u;
inline constexpr std::uint32_t LOADMACRO_ADDR_SHIFT      = 1u;

inline constexpr std::uint32_t OPCODE_SFPSTORE = 0x72u;
inline constexpr std::uint32_t OPCODE_SFPLUT   = 0x73u;
inline constexpr std::uint32_t OPCODE_SFPSWAP  = 0x92u;
inline constexpr std::uint32_t MACRO_UNIT_NONE = 0xffu;

constexpr bool is_valid(const MacroInstruction instruction)
{
    return instruction == MacroInstruction::None || (hal::to_underlying(instruction) >= hal::to_underlying(MacroInstruction::Nop) &&
                                                     hal::to_underlying(instruction) <= hal::to_underlying(MacroInstruction::Register7));
}

constexpr bool is_programmable(const MacroInstruction instruction)
{
    return hal::to_underlying(instruction) >= hal::to_underlying(MacroInstruction::Register4) &&
           hal::to_underlying(instruction) <= hal::to_underlying(MacroInstruction::Register7);
}

constexpr std::uint32_t opcode(const hal::Operation operation)
{
    return operation.word >> OPCODE_SHIFT;
}

/** @brief Execution unit of the SFPU opcode @p op, or `MACRO_UNIT_NONE` for one a sequence cannot replay. */
constexpr std::uint32_t macro_unit(const std::uint32_t op)
{
    switch (op)
    {
        case 0x76u: // SFPDIVP2
        case 0x77u: // SFPEXEXP
        case 0x78u: // SFPEXMAN
        case 0x79u: // SFPIADD
        case 0x7au: // SFPSHFT
        case 0x7bu: // SFPSETCC
        case 0x7cu: // SFPMOV
        case 0x7du: // SFPABS
        case 0x7eu: // SFPAND
        case 0x7fu: // SFPOR
        case 0x80u: // SFPNOT
        case 0x81u: // SFPLZ
        case 0x82u: // SFPSETEXP
        case 0x83u: // SFPSETMAN
        case 0x87u: // SFPPUSHC
        case 0x88u: // SFPPOPC
        case 0x89u: // SFPSETSGN
        case 0x8au: // SFPENCC
        case 0x8bu: // SFPCOMPC
        case 0x8cu: // SFPTRANSP
        case 0x8du: // SFPXOR
        case 0x90u: // SFPCAST
        case 0x92u: // SFPSWAP
        case 0x96u: // SFPLE
        case 0x97u: // SFPGT
        case 0x99u: // SFPNONLINEAR
            return hal::to_underlying(MacroUnit::Simple);
        case 0x73u: // SFPLUT
        case 0x74u: // SFPMULI
        case 0x75u: // SFPADDI
        case 0x84u: // SFPMAD
        case 0x85u: // SFPADD
        case 0x86u: // SFPMUL
        case 0x95u: // SFPLUTFP32
        case 0x98u: // SFPMUL24
            return hal::to_underlying(MacroUnit::Mad);
        case 0x8eu: // SFP_STOCH_RND
        case 0x94u: // SFPSHFT2
            return hal::to_underlying(MacroUnit::Round);
        case 0x72u: // SFPSTORE
            return hal::to_underlying(MacroUnit::Store);
        default:
            return MACRO_UNIT_NONE;
    }
}

constexpr ConfigRegister instruction_register(const MacroInstruction instruction)
{
    return static_cast<ConfigRegister>(hal::to_underlying(instruction) - hal::to_underlying(MacroInstruction::Register4));
}

constexpr ConfigRegister sequence_register(const std::uint32_t sequence)
{
    return static_cast<ConfigRegister>(hal::to_underlying(ConfigRegister::MacroSequence0) + sequence);
}

constexpr std::uint32_t encode_slot(const MacroInstruction instruction, const std::uint32_t delay, const bool staging, const bool modifier)
{
    return static_cast<std::uint32_t>(hal::to_underlying(instruction)) | (delay << MACRO_SLOT_DELAY_SHIFT) |
           (static_cast<std::uint32_t>(staging) << MACRO_SLOT_STAGING_SHIFT) | (static_cast<std::uint32_t>(modifier) << MACRO_SLOT_MODIFIER_SHIFT);
}

constexpr std::uint32_t encode(const MacroSlot slot)
{
    return encode_slot(slot.instruction, slot.delay, slot.to_staging, slot.load_as_source_b);
}

constexpr std::uint32_t encode(const MacroSequence desc)
{
    return encode(desc.simple) | (encode(desc.mad) << MACRO_SLOT_BITS) | (encode(desc.round) << (2u * MACRO_SLOT_BITS)) |
           (encode_slot(desc.store.instruction, desc.store.delay, desc.store.from_staging, desc.store.add_address) << (3u * MACRO_SLOT_BITS));
}

constexpr std::uint32_t encode(const LoadMacro desc)
{
    const std::uint32_t dest = hal::to_underlying(desc.dest);
    return TT_OP_SFPLOADMACRO(
        desc.sequence,
        dest & LOADMACRO_LREG_LOW_MASK,
        hal::to_underlying(desc.format),
        hal::to_underlying(desc.address_modifier),
        static_cast<std::uint32_t>(desc.done),
        address(desc.file, desc.row_offset, desc.columns) >> LOADMACRO_ADDR_SHIFT,
        dest >> LOADMACRO_LREG_HIGH_SHIFT);
}

template <MacroSlot Slot>
constexpr void check_macro_slot()
{
    static_assert(
        is_valid(Slot.instruction) && Slot.instruction != MacroInstruction::DefaultStore,
        "SFPU MacroSequence simple, mad and round instruction must be None, Nop, or Register4..7");
    static_assert(Slot.delay <= MACRO_DELAY_MAX, "SFPU MacroSequence delay must be in [0, 7]");
    static_assert(
        Slot.instruction != MacroInstruction::None || (Slot.delay == 0u && !Slot.to_staging && !Slot.load_as_source_b),
        "SFPU MacroSequence slot without an instruction must be left default");
}

template <MacroSequence Sequence>
constexpr void check_macro_sequence()
{
    check_macro_slot<Sequence.simple>();
    check_macro_slot<Sequence.mad>();
    check_macro_slot<Sequence.round>();
    static_assert(
        Sequence.store.instruction == MacroInstruction::DefaultStore || is_programmable(Sequence.store.instruction),
        "SFPU MacroSequence must store on Quasar A0; set store.instruction to DefaultStore or Register4..7");
    static_assert(Sequence.store.delay <= MACRO_DELAY_MAX, "SFPU MacroSequence delay must be in [0, 7]");
    static_assert(
        Sequence.store.instruction != MacroInstruction::DefaultStore || !Sequence.store.add_address,
        "SFPU MacroSequence add_address needs a programmed store instruction; DefaultStore has no address");
}

/** @brief Validate @p Op as the instruction of register @p Register, when a sequence slot of unit @p Unit selects it. */
template <MacroInstruction Selected, MacroUnit Unit, MacroInstruction Register, hal::Operation Op>
constexpr void check_slot_instruction()
{
    if constexpr (Selected == Register)
    {
        static_assert(
            macro_unit(opcode(Op)) == hal::to_underlying(Unit),
            "SFPU MacroSequence slot selects an instruction of another unit: Simple, Mad, Round and Store slots each replay only their own instruction class");
    }
}

template <MacroSequence Sequence, MacroInstruction Register, hal::Operation Op>
constexpr void check_register_instruction()
{
    check_slot_instruction<Sequence.simple.instruction, MacroUnit::Simple, Register, Op>();
    check_slot_instruction<Sequence.mad.instruction, MacroUnit::Mad, Register, Op>();
    check_slot_instruction<Sequence.round.instruction, MacroUnit::Round, Register, Op>();
    check_slot_instruction<Sequence.store.instruction, MacroUnit::Store, Register, Op>();
    if constexpr (Sequence.simple.instruction == Register && Sequence.simple.to_staging)
    {
        static_assert(opcode(Op) != OPCODE_SFPSWAP, "SFPU Swap ignores to_staging in a LOADMACRO sequence on Quasar A0");
    }
}

template <MacroSequence Sequence>
constexpr std::uint32_t checked_macro_sequence_value()
{
    check_macro_sequence<Sequence>();
    return encode(Sequence);
}

template <MacroSequence Sequence, hal::Operation Op4, hal::Operation Op5, hal::Operation Op6, hal::Operation Op7>
constexpr std::uint32_t checked_macro_sequence_value()
{
    check_macro_sequence<Sequence>();
    check_register_instruction<Sequence, MacroInstruction::Register4, Op4>();
    check_register_instruction<Sequence, MacroInstruction::Register5, Op5>();
    check_register_instruction<Sequence, MacroInstruction::Register6, Op6>();
    check_register_instruction<Sequence, MacroInstruction::Register7, Op7>();
    return encode(Sequence);
}

template <MacroInstruction Register>
constexpr void check_instruction_register()
{
    static_assert(is_programmable(Register), "SFPU macro instruction register must be Register4, Register5, Register6, or Register7");
}

template <std::uint32_t Sequence>
constexpr void check_sequence_index()
{
    static_assert(Sequence < MACRO_SEQUENCE_COUNT, "SFPU macro sequence must be in [0, 3]; set it explicitly");
}

template <MacroInstruction Register, hal::Operation Op>
constexpr auto checked_program_instruction()
{
    check_instruction_register<Register>();
    static_assert(macro_unit(opcode(Op)) != MACRO_UNIT_NONE, "SFPU program_instruction takes a Simple-, MAD-, Round- or Store-unit SFPU instruction");
    return operation::program_register<instruction_register(Register), Op.word>();
}

template <std::uint32_t Sequence, std::uint32_t Value>
constexpr auto checked_program_sequence()
{
    check_sequence_index<Sequence>();
    return operation::program_register<sequence_register(Sequence), Value>();
}

} // namespace detail

/**
 * @brief Value of a LOADMACRO sequence register for @p Sequence.
 *
 * @tparam Sequence: Slots of the four units.
 */
template <MacroSequence Sequence>
inline constexpr std::uint32_t macro_sequence_value = detail::checked_macro_sequence_value<Sequence>();

/**
 * @brief Value of a LOADMACRO sequence register for @p Sequence, checked against the programmed instructions.
 *
 * Rejects a slot that selects an instruction of another unit, and a staged @ref Swap.
 *
 * @tparam Sequence: Slots of the four units.
 * @tparam Op4: Instruction programmed into register 4; likewise `Op5`, `Op6`, `Op7`. A register the
 *         sequence does not select is not checked.
 */
template <MacroSequence Sequence, hal::Operation Op4, hal::Operation Op5, hal::Operation Op6, hal::Operation Op7>
inline constexpr std::uint32_t checked_macro_sequence_value = detail::checked_macro_sequence_value<Sequence, Op4, Op5, Op6, Op7>();

namespace operation
{

/**
 * @brief Encode @p Op for backdoor capture into a programmable instruction register.
 *
 * Issuing the result does not execute @p Op: the SFPU stores the word in @p Register, in one cycle.
 * The destination field of @p Op is consumed to mark the capture; a sequence replaces it anyway.
 *
 * @tparam Register: `Register4..7`.
 * @tparam Op: Simple-, MAD- or Round-unit instruction other than `SFPLUT` and `SFPCONFIG`. A store
 *         hangs instruction issue when captured; use @ref program_instruction for those.
 * @note Requires `ControlRegister::backdoor_loading_disable` clear, its reset state.
 * @note Instructions without a destination (`SFPSETCC`, `SFPENCC`, `SFPCOMPC`, `SFPPUSHC`, `SFPPOPC`,
 *       `SFPTRANSP`) are captured the same way.
 */
template <MacroInstruction Register, hal::Operation Op>
[[nodiscard]] constexpr hal::Operation capture()
{
    detail::check_instruction_register<Register>();
    static_assert(detail::opcode(Op) != detail::OPCODE_SFPSTORE, "SFPU capture of a Store hangs instruction issue on Quasar A0; use program_instruction");
    static_assert(detail::macro_unit(detail::opcode(Op)) != detail::MACRO_UNIT_NONE, "SFPU capture takes a Simple-, MAD- or Round-unit SFPU instruction");
    static_assert(detail::opcode(Op) != detail::OPCODE_SFPLUT, "SFPU capture cannot mark a Lut, which has no destination field; use program_instruction");
    return hal::detail::make_operation(
        (Op.word & ~detail::DEST_FIELD_MASK) |
        ((detail::BACKDOOR_CAPTURE_FIRST + hal::to_underlying(detail::instruction_register(Register))) << detail::DEST_FIELD_SHIFT));
}

/** @brief Encode a register-file load that starts a LOADMACRO sequence (`SFPLOADMACRO`). */
template <LoadMacro Descriptor>
[[nodiscard]] constexpr hal::Operation load_macro()
{
    detail::check_sequence_index<Descriptor.sequence>();
    detail::check_dest<Descriptor.dest>();
    detail::check_access<Descriptor>();
    detail::check_row_offset<Descriptor>();
    return hal::detail::make_operation(detail::encode(Descriptor));
}

} // namespace operation

namespace operation
{

/**
 * @brief Encode the three-instruction sequence writing @p Op to a programmable instruction register through `LREG0`.
 *
 * The slower alternative to @ref capture, required for a @ref Store or @ref Lut.
 *
 * @tparam Register: `Register4..7`.
 * @tparam Op: Instruction to replay; any Simple-, MAD-, Round- or Store-unit SFPU instruction except `SFPCONFIG`.
 * @note Overwrites `LREG0` in every enabled lane.
 */
template <MacroInstruction Register, hal::Operation Op>
[[nodiscard]] constexpr auto program_instruction()
{
    return detail::checked_program_instruction<Register, Op>();
}

} // namespace operation

/** @brief Issue the three instructions of @ref operation::program_instruction immediately; overwrites `LREG0`. */
template <MacroInstruction Register, hal::Operation Op>
inline __attribute__((always_inline)) void program_instruction()
{
    hal::run(operation::program_instruction<Register, Op>());
}

namespace operation
{

/**
 * @brief Encode the three-instruction sequence writing a LOADMACRO sequence register through `LREG0`.
 *
 * @tparam Sequence: Sequence register index in `[0, 3]`.
 * @tparam Value: From @ref macro_sequence_value or @ref checked_macro_sequence_value.
 * @note Overwrites `LREG0` in every enabled lane.
 */
template <std::uint32_t Sequence, std::uint32_t Value>
[[nodiscard]] constexpr auto program_sequence()
{
    return detail::checked_program_sequence<Sequence, Value>();
}

} // namespace operation

/** @brief Issue the three instructions of @ref operation::program_sequence immediately; overwrites `LREG0`. */
template <std::uint32_t Sequence, std::uint32_t Value>
inline __attribute__((always_inline)) void program_sequence()
{
    hal::run(operation::program_sequence<Sequence, Value>());
}

/** @brief Issue one backdoor capture of @p Op into a programmable instruction register immediately. */
template <MacroInstruction Register, hal::Operation Op>
inline __attribute__((always_inline)) void capture()
{
    hal::detail::run_immediate<operation::capture<Register, Op>()>();
}

/** @brief Issue one register-file load that starts a LOADMACRO sequence immediately (`SFPLOADMACRO`). */
template <LoadMacro Descriptor>
inline __attribute__((always_inline)) void load_macro()
{
    hal::detail::run_immediate<operation::load_macro<Descriptor>()>();
}

} // namespace hal::sfpu
