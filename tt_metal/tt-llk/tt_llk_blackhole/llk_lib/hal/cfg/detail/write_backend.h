// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

#include "../../utils/helpers.h"
#include "../access_types.h"
// TODO: #58443 Move instruction-buffer ownership to HAL and remove this dependency.
#include "ckernel.h" // TT_* emission uses ckernel::instrn_buffer.
#include "llk_assert.h"
#include "state_bank.h"
#include "write_operands.h"
#include "write_plan.h"

namespace hal::cfg::detail
{

// Hardware emission for grouped writes. Each emitter writes its instructions directly rather than through nested
// helpers: every template instantiation costs compile time, so a group instantiates one function. The single-field
// overloads in access.h emit inline for the same reason.

/**
 * @brief The value of a compile-time expression, as a constant the front end folds.
 *
 * A plan entry read in an ordinary expression stays a load until the optimizers fold it. Reading it through this
 * variable keeps the emitted expressions the same as when the entry is a template argument.
 *
 * @tparam Value: Compile-time value.
 */
template <auto Value>
inline constexpr auto constant_v = Value;

/** @brief Byte lsb..lsb+7 of value << shamt, taken from the unshifted value. */
inline __attribute__((always_inline)) constexpr std::uint32_t value_byte(const std::uint32_t value, const std::uint32_t lsb, const std::uint32_t shamt)
{
    return (lsb >= shamt ? value >> (lsb - shamt) : value << (shamt - lsb)) & 0xffu;
}

/**
 * @brief Write a compile-time, already positioned value to one CFG word.
 *
 * Access::TensixCfgUnit emits TTI_SETC16 for thread CFG, replacing the complete word, and one TTI_RMWCIB per byte
 * touched by Mask for state CFG, from low to high. Access::MMIO writes state CFG, with a non-atomic
 * read/modify/write when Mask is narrower than the word.
 *
 * @tparam A: Access::MMIO or Access::TensixCfgUnit.
 * @tparam Scope: Destination register space; Access::MMIO requires state CFG.
 * @tparam Addr: Destination word address within Scope.
 * @tparam Mask: Bits to update for state CFG. Thread CFG replaces the complete word.
 * @tparam Data: Already positioned data. Thread CFG uses its low 16 bits.
 * @param cfg: State-CFG bank base for MMIO. Unused for Tensix instructions.
 */
template <Access A, RegisterScope Scope, std::uint32_t Addr, std::uint32_t Mask, std::uint32_t Data>
inline __attribute__((always_inline)) void write_constant_word([[maybe_unused]] volatile std::uint32_t* tt_reg_ptr cfg)
{
    if constexpr (A == Access::MMIO)
    {
        static_assert(Scope == RegisterScope::State, "Access::MMIO targets the state CFG; use Access::TensixCfgUnit for thread CFG (SETC16)");
        const std::uint32_t data = (Data << 0) & Mask;
        if constexpr (Mask == 0xffffffffu)
        {
            cfg[Addr] = data;
        }
        else
        {
            const std::uint32_t old_value = cfg[Addr];
            cfg[Addr]                     = (old_value & ~Mask) | data;
        }
    }
    else if constexpr (Scope == RegisterScope::Thread)
    {
        TTI_SETC16(Addr, Data & ThreadCfgWordMask);
    }
    else
    {
        static_assert(Addr != STATE_RESET_EN_ADDR32, "RMWCIB writes to the state-reset register are ignored by hardware; use Access::MMIO or from_gpr");
        if constexpr ((Mask & 0x000000ffu) != 0u)
        {
            TTI_RMWCIB0((Mask >> 0) & 0xffu, (Data >> 0) & 0xffu, Addr);
        }
        if constexpr ((Mask & 0x0000ff00u) != 0u)
        {
            TTI_RMWCIB1((Mask >> 8) & 0xffu, (Data >> 8) & 0xffu, Addr);
        }
        if constexpr ((Mask & 0x00ff0000u) != 0u)
        {
            TTI_RMWCIB2((Mask >> 16) & 0xffu, (Data >> 16) & 0xffu, Addr);
        }
        if constexpr ((Mask & 0xff000000u) != 0u)
        {
            TTI_RMWCIB3((Mask >> 24) & 0xffu, (Data >> 24) & 0xffu, Addr);
        }
    }
}

/**
 * @brief Write the packed word of a group of several fields, at least one of them runtime.
 *
 * Access::TensixCfgUnit writes state CFG with one RMWCIB per touched byte: TT_RMWCIB for bytes with runtime bits,
 * TTI_RMWCIB with Data for the others. Thread CFG takes SETC16 of the complete word; MMIO writes state CFG.
 *
 * @tparam A: Access::MMIO or Access::TensixCfgUnit.
 * @tparam Scope: Destination register space.
 * @tparam Addr: Destination word address within Scope.
 * @tparam Mask: Union of destination bits written by the group.
 * @tparam RuntimeMask: Bits written by runtime fields.
 * @tparam Data: OR of the group's positioned constant field values.
 * @param value: Data | the group's runtime word.
 * @param cfg: State-CFG bank base for MMIO. Unused for Tensix instructions.
 */
template <Access A, RegisterScope Scope, std::uint32_t Addr, std::uint32_t Mask, std::uint32_t RuntimeMask, std::uint32_t Data>
inline __attribute__((always_inline)) void write_packed_word(const std::uint32_t value, [[maybe_unused]] volatile std::uint32_t* tt_reg_ptr cfg)
{
    if constexpr (A == Access::MMIO)
    {
        static_assert(Scope == RegisterScope::State, "Access::MMIO targets the state CFG; use Access::TensixCfgUnit for thread CFG (SETC16)");
        const std::uint32_t data = (value << 0) & Mask;
        if constexpr (Mask == 0xffffffffu)
        {
            cfg[Addr] = data;
        }
        else
        {
            // Not atomic against the other RISCs sharing the word.
            const std::uint32_t old_value = cfg[Addr];
            cfg[Addr]                     = (old_value & ~Mask) | data;
        }
    }
    else if constexpr (Scope == RegisterScope::Thread)
    {
        static_assert((Mask & ~ThreadCfgWordMask) == 0u, "thread CFG fields must lie in the low 16 bits of their word");
        TT_SETC16(Addr, value << 0);
    }
    else
    {
        static_assert(Addr != STATE_RESET_EN_ADDR32, "RMWCIB writes to the state-reset register are ignored by hardware; use Access::MMIO or from_gpr");
        if constexpr ((Mask & 0x000000ffu) != 0u)
        {
            if constexpr ((RuntimeMask & 0x000000ffu) != 0u)
            {
                TT_RMWCIB0((Mask >> 0) & 0xffu, value_byte(value, 0, 0), Addr);
            }
            else
            {
                TTI_RMWCIB0((Mask >> 0) & 0xffu, (Data >> 0) & 0xffu, Addr);
            }
        }
        if constexpr ((Mask & 0x0000ff00u) != 0u)
        {
            if constexpr ((RuntimeMask & 0x0000ff00u) != 0u)
            {
                TT_RMWCIB1((Mask >> 8) & 0xffu, value_byte(value, 8, 0), Addr);
            }
            else
            {
                TTI_RMWCIB1((Mask >> 8) & 0xffu, (Data >> 8) & 0xffu, Addr);
            }
        }
        if constexpr ((Mask & 0x00ff0000u) != 0u)
        {
            if constexpr ((RuntimeMask & 0x00ff0000u) != 0u)
            {
                TT_RMWCIB2((Mask >> 16) & 0xffu, value_byte(value, 16, 0), Addr);
            }
            else
            {
                TTI_RMWCIB2((Mask >> 16) & 0xffu, (Data >> 16) & 0xffu, Addr);
            }
        }
        if constexpr ((Mask & 0xff000000u) != 0u)
        {
            if constexpr ((RuntimeMask & 0xff000000u) != 0u)
            {
                TT_RMWCIB3((Mask >> 24) & 0xffu, value_byte(value, 24, 0), Addr);
            }
            else
            {
                TTI_RMWCIB3((Mask >> 24) & 0xffu, (Data >> 24) & 0xffu, Addr);
            }
        }
    }
}

/**
 * @brief Copy complete words from an array to consecutive state-CFG locations through MMIO, as straight-line stores.
 *
 * The destination is a pointer rather than a template argument, so copies of the same length share one instantiation.
 *
 * @tparam ArrayCount: Source array length, deduced from values.
 * @tparam I: Source entries to copy; entry i goes to words[i].
 * @param words: First destination word.
 */
template <std::size_t ArrayCount, std::size_t... I>
inline __attribute__((always_inline)) void write_words_mmio(
    volatile std::uint32_t* tt_reg_ptr words, const std::array<std::uint32_t, ArrayCount>& values, std::index_sequence<I...>)
{
    ((words[I] = values[I]), ...);
}

/**
 * @brief How one planned group is emitted.
 */
enum class WriteGroupKind
{
    Constant, ///< Every operand is a compile-time constant.
    Gpr,      ///< Standalone GPR transfer.
    Single,   ///< One runtime field, shifted at emission.
    RmwState, ///< Several fields in a state-CFG word written with RMWCIB.
    Packed,   ///< Several fields packed into one word write.
};

/**
 * @brief Select the emission path for a planned group.
 *
 * @param a: Access::MMIO or Access::TensixCfgUnit, validated for the batch.
 * @param group: Planned group.
 * @return The emission path used by @ref write_group.
 */
inline constexpr WriteGroupKind write_group_kind(const Access a, const WriteGroup& group)
{
    if (group.all_constant)
    {
        return WriteGroupKind::Constant;
    }
    if (group.is_gpr)
    {
        return WriteGroupKind::Gpr;
    }
    if (group.count == 1)
    {
        return WriteGroupKind::Single;
    }
    if (a == Access::TensixCfgUnit && group.scope == RegisterScope::State)
    {
        return WriteGroupKind::RmwState;
    }
    return WriteGroupKind::Packed;
}

/**
 * @brief Operand type at position I of a batch.
 *
 * @tparam I: Operand position.
 * @tparam Operations: Operand types in call order.
 */
template <std::size_t I, typename... Operations>
using operand_t = __type_pack_element<I, Operations...>;

/**
 * @brief Check a runtime field value against the field width.
 *
 * @param value: Unshifted field value.
 * @param max: Largest value the field holds.
 */
inline __attribute__((always_inline)) void check_field_value([[maybe_unused]] const std::uint32_t value, [[maybe_unused]] const std::uint32_t max)
{
    LLK_ASSERT(value <= max, "value exceeds field width");
}

/**
 * @brief Emit one planned group.
 *
 * Combine precomputed constants with the group's runtime word. For state CFG,
 * mixed groups can use immediate RMWCIB instructions for constant-only bytes.
 * Every template argument is a plain value except GprOperation, so groups with
 * the same layout share one instantiation across batches.
 *
 * @tparam A: Access::MMIO or Access::TensixCfgUnit, validated for the batch.
 * @tparam Kind: Emission path from @ref write_group_kind.
 * @tparam Scope: Destination register space.
 * @tparam Addr: Destination word address within Scope.
 * @tparam Shift: Field shift for WriteGroupKind::Single. Zero otherwise.
 * @tparam Mask: Union of destination bits written by the group.
 * @tparam RuntimeMask: Bits written by runtime fields.
 * @tparam Data: OR of the group's positioned constant field values.
 * @tparam GprOperation: GprWrite type for WriteGroupKind::Gpr. void otherwise.
 * @param cfg: State-CFG bank base for MMIO. Unused for Tensix instructions.
 * @param runtime: Group runtime word from @ref store_runtime_value.
 */
template <
    Access A,
    WriteGroupKind Kind,
    RegisterScope Scope,
    std::uint32_t Addr,
    std::uint32_t Shift,
    std::uint32_t Mask,
    std::uint32_t RuntimeMask,
    std::uint32_t Data,
    typename GprOperation>
inline __attribute__((always_inline)) void write_group([[maybe_unused]] volatile std::uint32_t* tt_reg_ptr cfg, [[maybe_unused]] const std::uint32_t runtime)
{
    if constexpr (Kind == WriteGroupKind::Constant)
    {
        write_constant_word<A, Scope, Addr, Mask, Data>(cfg);
    }
    else if constexpr (Kind == WriteGroupKind::Gpr)
    {
        using Transfer                 = GprWriteTraits<GprOperation>;
        constexpr std::uint32_t wr128b = Transfer::wide ? ckernel::p_cfg::WRCFG_128b : ckernel::p_cfg::WRCFG_32b;
        if constexpr (Transfer::index == hal::detail::DynamicGprIndex)
        {
            LLK_ASSERT(runtime < hal::detail::GprCount, "WRCFG GPR index must be in [0, 63]");
            if constexpr (Transfer::wide)
            {
                LLK_ASSERT((runtime & 0x3u) == 0u, "128-bit WRCFG source GPR must be four-word aligned");
            }
            TT_WRCFG(runtime, wr128b, Addr);
        }
        else
        {
            TTI_WRCFG(Transfer::index, wr128b, Addr);
        }
        if constexpr (Transfer::wait)
        {
            TTI_NOP;
        }
    }
    else if constexpr (Kind == WriteGroupKind::Single)
    {
        // One runtime field, shifted only at emission.
        if constexpr (A == Access::MMIO)
        {
            static_assert(Scope == RegisterScope::State, "Access::MMIO targets the state CFG; use Access::TensixCfgUnit for thread CFG (SETC16)");
            const std::uint32_t data = (runtime << Shift) & Mask;
            if constexpr (Mask == 0xffffffffu)
            {
                cfg[Addr] = data;
            }
            else
            {
                // Not atomic against the other RISCs sharing the word.
                const std::uint32_t old_value = cfg[Addr];
                cfg[Addr]                     = (old_value & ~Mask) | data;
            }
        }
        else if constexpr (Scope == RegisterScope::Thread)
        {
            // SETC16 replaces the complete thread word; field values are checked against their widths.
            static_assert((Mask & ~ThreadCfgWordMask) == 0u, "thread CFG fields must lie in the low 16 bits of their word");
            TT_SETC16(Addr, runtime << Shift);
        }
        else
        {
            static_assert(Addr != STATE_RESET_EN_ADDR32, "RMWCIB writes to the state-reset register are ignored by hardware; use Access::MMIO or from_gpr");
            if constexpr ((Mask & 0x000000ffu) != 0u)
            {
                TT_RMWCIB0((Mask >> 0) & 0xffu, value_byte(runtime, 0, Shift), Addr);
            }
            if constexpr ((Mask & 0x0000ff00u) != 0u)
            {
                TT_RMWCIB1((Mask >> 8) & 0xffu, value_byte(runtime, 8, Shift), Addr);
            }
            if constexpr ((Mask & 0x00ff0000u) != 0u)
            {
                TT_RMWCIB2((Mask >> 16) & 0xffu, value_byte(runtime, 16, Shift), Addr);
            }
            if constexpr ((Mask & 0xff000000u) != 0u)
            {
                TT_RMWCIB3((Mask >> 24) & 0xffu, value_byte(runtime, 24, Shift), Addr);
            }
        }
    }
    else
    {
        // The packed word goes through a call, so its byte arithmetic is optimized without seeing Data | runtime.
        write_packed_word<A, Scope, Addr, Mask, RuntimeMask, Data>(Data | runtime, cfg);
    }
}

/**
 * @brief Emit one immediate Tensix instruction.
 *
 * @param encoding: Instruction encoding; must be a compile-time constant at the call.
 */
inline __attribute__((always_inline)) void write_immediate(const std::uint32_t encoding)
{
    TTI_INSN(encoding);
}

/**
 * @brief Emit the groups of an all-constant plan in first-occurrence order.
 *
 * The same writes as @ref write_planned_operations makes for constant groups, without its per-operand and per-group
 * instantiations: Access::TensixCfgUnit emits the plan's precomputed immediates.
 *
 * @tparam A: Access::MMIO or Access::TensixCfgUnit, validated for the batch.
 * @tparam Plan: Compile-time write plan without runtime operands.
 * @tparam Groups: Consecutive group positions starting at zero.
 * @tparam Immediates: Consecutive positions in Plan.immediates starting at zero.
 * @param cfg: State-CFG bank base for MMIO. Unused for Tensix instructions.
 */
template <Access A, const auto& Plan, std::size_t... Groups, std::size_t... Immediates>
inline __attribute__((always_inline)) void write_constant_groups(
    [[maybe_unused]] volatile std::uint32_t* tt_reg_ptr cfg, std::index_sequence<Groups...>, std::index_sequence<Immediates...>)
{
    static_assert(Plan.runtime_count == 0, "write_constant_groups emits plans without runtime operands");
    if constexpr (A == Access::TensixCfgUnit)
    {
        (write_immediate(constant_v<Plan.immediates[Immediates]>), ...);
    }
    else
    {
        (write_constant_word<A, Plan.groups[Groups].scope, Plan.groups[Groups].addr, Plan.groups[Groups].mask, Plan.groups[Groups].data>(cfg), ...);
    }
}

/**
 * @brief Store runtime values, then emit groups in first-occurrence order.
 *
 * Runtime field values are checked against their widths, in call order, before the first write. A single-field
 * group keeps the unshifted value, which is shifted at emission; a group with several fields ORs the positioned
 * value, masked when the group has bits above the field. A runtime-indexed GPR transfer keeps the GPR index.
 * Constant operands take no runtime word: the plan holds their data. The accumulation is written as fold
 * expressions, so it instantiates nothing per operand.
 *
 * @tparam A: Access::MMIO or Access::TensixCfgUnit, validated for the batch.
 * @tparam Plan: Compile-time write plan matching Operations.
 * @tparam Fields: Consecutive positions in Plan.field_operands starting at zero.
 * @tparam Gprs: Consecutive positions in Plan.gpr_operands starting at zero.
 * @tparam Groups: Consecutive group positions starting at zero.
 * @tparam Operations: Field-assignment and GPR-transfer types in call order.
 * @param cfg: State-CFG bank base for MMIO. Unused for Tensix instructions.
 * @param operations: Input operands in the order used to construct Plan.
 */
template <Access A, const auto& Plan, std::size_t... Fields, std::size_t... Gprs, std::size_t... Groups, typename... Operations>
inline __attribute__((always_inline)) void write_planned_operations(
    volatile std::uint32_t* tt_reg_ptr cfg,
    std::index_sequence<Fields...>,
    std::index_sequence<Gprs...>,
    std::index_sequence<Groups...>,
    const Operations&... operations)
{
    [[maybe_unused]] const void* const operands[] = {&operations...};
    std::uint32_t runtime[Plan.group_count]       = {};
    ((check_field_value(
          static_cast<const operand_t<Plan.field_operands[Fields], Operations...>*>(operands[Plan.field_operands[Fields]])->value,
          constant_v<(operand_t<Plan.field_operands[Fields], Operations...>::mask >> operand_t<Plan.field_operands[Fields], Operations...>::shift)>),
      constant_v<(Plan.groups[Plan.group_of[Plan.field_operands[Fields]]].count > 1)>
          ? void(
                runtime[constant_v<Plan.group_of[Plan.field_operands[Fields]]>] |=
                constant_v<(
                        (Plan.groups[Plan.group_of[Plan.field_operands[Fields]]].mask &
                         ~(operand_t<Plan.field_operands[Fields], Operations...>::mask | (operand_t<Plan.field_operands[Fields], Operations...>::mask - 1u))) !=
                        0u)>
                    ? ((static_cast<const operand_t<Plan.field_operands[Fields], Operations...>*>(operands[Plan.field_operands[Fields]])->value
                        << operand_t<Plan.field_operands[Fields], Operations...>::shift) &
                       operand_t<Plan.field_operands[Fields], Operations...>::mask)
                    : (static_cast<const operand_t<Plan.field_operands[Fields], Operations...>*>(operands[Plan.field_operands[Fields]])->value
                       << operand_t<Plan.field_operands[Fields], Operations...>::shift))
          : void(
                runtime[constant_v<Plan.group_of[Plan.field_operands[Fields]]>] =
                    static_cast<const operand_t<Plan.field_operands[Fields], Operations...>*>(operands[Plan.field_operands[Fields]])->value)),
     ...);
    ((runtime[constant_v<Plan.group_of[Plan.gpr_operands[Gprs]]>] =
          static_cast<const operand_t<Plan.gpr_operands[Gprs], Operations...>*>(operands[Plan.gpr_operands[Gprs]])->source.index),
     ...);
    (write_group<
         A,
         write_group_kind(A, Plan.groups[Groups]),
         Plan.groups[Groups].scope,
         Plan.groups[Groups].addr,
         Plan.groups[Groups].shift,
         Plan.groups[Groups].mask,
         Plan.groups[Groups].runtime_mask,
         Plan.groups[Groups].data,
         std::conditional_t<Plan.groups[Groups].is_gpr, operand_t<Plan.groups[Groups].first, Operations...>, void>>(cfg, runtime[Groups]),
     ...);
}

} // namespace hal::cfg::detail
