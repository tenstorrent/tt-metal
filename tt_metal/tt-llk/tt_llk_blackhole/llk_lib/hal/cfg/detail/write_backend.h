// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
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

// Emission of grouped writes. Every template instantiation costs compile time, so each emitter writes its
// instructions directly instead of calling nested helpers; the single-field overloads in access.h do the same.

/** @brief Byte lsb..lsb+7 of value << shamt, taken from the unshifted value. */
inline __attribute__((always_inline)) constexpr std::uint32_t value_byte(const std::uint32_t value, const std::uint32_t lsb, const std::uint32_t shamt)
{
    return (lsb >= shamt ? value >> (lsb - shamt) : value << (shamt - lsb)) & 0xffu;
}

/**
 * @brief Write the compile-time data of a group of constant fields to its CFG word.
 *
 * Access::TensixCfgUnit emits TTI_SETC16 for thread CFG, replacing the complete word, and one TTI_RMWCIB per byte the
 * group touches for state CFG, low to high. Access::MMIO writes state CFG.
 *
 * @tparam A: Access::MMIO or Access::TensixCfgUnit.
 * @tparam Group: GroupLayout of the group.
 * @param cfg: State-CFG bank base for MMIO. Unused for Tensix instructions.
 */
template <Access A, typename Group>
inline __attribute__((always_inline)) void write_constant_word([[maybe_unused]] volatile std::uint32_t* tt_reg_ptr cfg)
{
    constexpr std::uint32_t addr = Group::addr;
    constexpr std::uint32_t mask = Group::mask;
    constexpr std::uint32_t data = Group::data;
    if constexpr (A == Access::MMIO)
    {
        static_assert(Group::scope == RegisterScope::State, "Access::MMIO targets the state CFG; use Access::TensixCfgUnit for thread CFG (SETC16)");
        if constexpr (mask == 0xffffffffu)
        {
            cfg[addr] = data;
        }
        else
        {
            // Not atomic against the other RISCs sharing the word.
            const std::uint32_t old_value = cfg[addr];
            cfg[addr]                     = (old_value & ~mask) | data;
        }
    }
    else if constexpr (Group::scope == RegisterScope::Thread)
    {
        TTI_SETC16(addr, data & ThreadCfgWordMask);
    }
    else
    {
        static_assert(addr != STATE_RESET_EN_ADDR32, "RMWCIB writes to the state-reset register are ignored by hardware; use Access::MMIO or from_gpr");
        if constexpr ((mask & 0x000000ffu) != 0u)
        {
            TTI_RMWCIB0((mask >> 0) & 0xffu, (data >> 0) & 0xffu, addr);
        }
        if constexpr ((mask & 0x0000ff00u) != 0u)
        {
            TTI_RMWCIB1((mask >> 8) & 0xffu, (data >> 8) & 0xffu, addr);
        }
        if constexpr ((mask & 0x00ff0000u) != 0u)
        {
            TTI_RMWCIB2((mask >> 16) & 0xffu, (data >> 16) & 0xffu, addr);
        }
        if constexpr ((mask & 0xff000000u) != 0u)
        {
            TTI_RMWCIB3((mask >> 24) & 0xffu, (data >> 24) & 0xffu, addr);
        }
    }
}

/**
 * @brief Write the word of a group with runtime fields: one field shifted here, or several already packed.
 *
 * Access::TensixCfgUnit writes state CFG with one RMWCIB per touched byte: TT_RMWCIB for bytes with runtime bits,
 * TTI_RMWCIB with the constant data for the others. Thread CFG takes SETC16 of the complete word; Access::MMIO writes
 * state CFG.
 *
 * The value arrives as a parameter, so its byte arithmetic is optimized without seeing how the caller built it.
 *
 * @tparam A: Access::MMIO or Access::TensixCfgUnit.
 * @tparam Group: GroupLayout of the group.
 * @param value: The group's data before Group::shift: the field value, or constant data | runtime word.
 * @param cfg: State-CFG bank base for MMIO. Unused for Tensix instructions.
 */
template <Access A, typename Group>
inline __attribute__((always_inline)) void write_runtime_word(const std::uint32_t value, [[maybe_unused]] volatile std::uint32_t* tt_reg_ptr cfg)
{
    constexpr std::uint32_t addr         = Group::addr;
    constexpr std::uint32_t shift        = Group::shift;
    constexpr std::uint32_t mask         = Group::mask;
    constexpr std::uint32_t runtime_mask = Group::runtime_mask;
    constexpr std::uint32_t data         = Group::data;
    if constexpr (A == Access::MMIO)
    {
        static_assert(Group::scope == RegisterScope::State, "Access::MMIO targets the state CFG; use Access::TensixCfgUnit for thread CFG (SETC16)");
        const std::uint32_t bits = (value << shift) & mask;
        if constexpr (mask == 0xffffffffu)
        {
            cfg[addr] = bits;
        }
        else
        {
            // Not atomic against the other RISCs sharing the word.
            const std::uint32_t old_value = cfg[addr];
            cfg[addr]                     = (old_value & ~mask) | bits;
        }
    }
    else if constexpr (Group::scope == RegisterScope::Thread)
    {
        // SETC16 replaces the complete thread word; field values are checked against their widths.
        static_assert((mask & ~ThreadCfgWordMask) == 0u, "thread CFG fields must lie in the low 16 bits of their word");
        TT_SETC16(addr, value << shift);
    }
    else
    {
        static_assert(addr != STATE_RESET_EN_ADDR32, "RMWCIB writes to the state-reset register are ignored by hardware; use Access::MMIO or from_gpr");
        if constexpr ((mask & 0x000000ffu) != 0u)
        {
            if constexpr ((runtime_mask & 0x000000ffu) != 0u)
            {
                TT_RMWCIB0((mask >> 0) & 0xffu, value_byte(value, 0, shift), addr);
            }
            else
            {
                TTI_RMWCIB0((mask >> 0) & 0xffu, (data >> 0) & 0xffu, addr);
            }
        }
        if constexpr ((mask & 0x0000ff00u) != 0u)
        {
            if constexpr ((runtime_mask & 0x0000ff00u) != 0u)
            {
                TT_RMWCIB1((mask >> 8) & 0xffu, value_byte(value, 8, shift), addr);
            }
            else
            {
                TTI_RMWCIB1((mask >> 8) & 0xffu, (data >> 8) & 0xffu, addr);
            }
        }
        if constexpr ((mask & 0x00ff0000u) != 0u)
        {
            if constexpr ((runtime_mask & 0x00ff0000u) != 0u)
            {
                TT_RMWCIB2((mask >> 16) & 0xffu, value_byte(value, 16, shift), addr);
            }
            else
            {
                TTI_RMWCIB2((mask >> 16) & 0xffu, (data >> 16) & 0xffu, addr);
            }
        }
        if constexpr ((mask & 0xff000000u) != 0u)
        {
            if constexpr ((runtime_mask & 0xff000000u) != 0u)
            {
                TT_RMWCIB3((mask >> 24) & 0xffu, value_byte(value, 24, shift), addr);
            }
            else
            {
                TTI_RMWCIB3((mask >> 24) & 0xffu, (data >> 24) & 0xffu, addr);
            }
        }
    }
}

/**
 * @brief Transfer one or four GPR words to state CFG with WRCFG.
 *
 * A compile-time GPR index emits an immediate WRCFG; a runtime index goes through the instruction buffer and is
 * checked with LLK_ASSERT. GprWrite checks compile-time indices and alignment.
 *
 * @tparam Transfer: GprWrite type of the transfer.
 * @param index: GPR index; used only when the transfer's index is runtime.
 */
template <typename Transfer>
inline __attribute__((always_inline)) void write_gpr_word([[maybe_unused]] const std::uint32_t index)
{
    using Traits                   = GprWriteTraits<Transfer>;
    constexpr std::uint32_t wr128b = Traits::wide ? ckernel::p_cfg::WRCFG_128b : ckernel::p_cfg::WRCFG_32b;
    if constexpr (Traits::index == hal::detail::DynamicGprIndex)
    {
        LLK_ASSERT(index < hal::detail::GprCount, "WRCFG GPR index must be in [0, 63]");
        if constexpr (Traits::wide)
        {
            LLK_ASSERT((index & 0x3u) == 0u, "128-bit WRCFG source GPR must be four-word aligned");
        }
        TT_WRCFG(index, wr128b, Transfer::addr);
    }
    else
    {
        TTI_WRCFG(Traits::index, wr128b, Transfer::addr);
    }
    if constexpr (Traits::wait)
    {
        TTI_NOP;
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
 * @brief Emit one planned group.
 *
 * @tparam A: Access::MMIO or Access::TensixCfgUnit, validated for the batch.
 * @tparam Group: GroupLayout of the group, from @ref group_t.
 * @param cfg: State-CFG bank base for MMIO. Unused for Tensix instructions.
 * @param runtime: The group's runtime word: a field value, the OR of positioned fields, or a GPR index.
 */
template <Access A, typename Group>
inline __attribute__((always_inline)) void write_group([[maybe_unused]] volatile std::uint32_t* tt_reg_ptr cfg, [[maybe_unused]] const std::uint32_t runtime)
{
    if constexpr (Group::kind == WriteGroupKind::Constant)
    {
        write_constant_word<A, Group>(cfg);
    }
    else if constexpr (Group::kind == WriteGroupKind::Gpr)
    {
        write_gpr_word<typename Group::gpr>(runtime);
    }
    else
    {
        write_runtime_word<A, Group>(Group::data | runtime, cfg);
    }
}

/**
 * @brief Check a runtime field value against its width, then store it in its group's runtime word.
 *
 * A field alone in its word keeps the value unshifted; emission shifts it. A field that shares its word ORs in the
 * positioned value. Every argument but word and value is a plan constant.
 *
 * @param word: The group's runtime word.
 * @param value: Unshifted field value.
 * @param max: Largest value the field holds.
 * @param shares_word: Whether other fields share the word.
 * @param shift: Shift that positions the value.
 * @param mask: Bits kept of the positioned value.
 */
inline __attribute__((always_inline)) void store_field(
    std::uint32_t& word, const std::uint32_t value, const std::uint32_t max, const bool shares_word, const std::uint32_t shift, const std::uint32_t mask)
{
    LLK_ASSERT(value <= max, "value exceeds field width");
    if (shares_word)
    {
        word |= (value << shift) & mask;
    }
    else
    {
        word = value;
    }
}

/**
 * @brief Emit one immediate Tensix instruction.
 *
 * @param encoding: Instruction encoding; a compile-time constant at every call.
 */
inline __attribute__((always_inline)) void write_immediate(const std::uint32_t encoding)
{
    TTI_INSN(encoding);
}

/**
 * @brief Emit the groups of an all-constant plan in first-occurrence order.
 *
 * Access::TensixCfgUnit emits the plan's precomputed instructions.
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
        (write_immediate(immediate_v<Plan, Immediates>), ...);
    }
    else
    {
        (write_constant_word<A, group_t<Plan, Groups>>(cfg), ...);
    }
}

/**
 * @brief Store runtime values, then emit groups in first-occurrence order.
 *
 * Runtime field values are checked against their widths, in call order, before the first write. Each step is a fold
 * expression over plan positions, so nothing is instantiated per operand.
 *
 * @tparam A: Access::MMIO or Access::TensixCfgUnit, validated for the batch.
 * @tparam Plan: Compile-time write plan matching Operations.
 * @tparam Fields: Consecutive positions in Plan.fields starting at zero.
 * @tparam Gprs: Consecutive positions in Plan.gprs starting at zero.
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

    // Runtime fields, in call order.
    (store_field(
         runtime[field_group_v<Plan, Fields>],
         static_cast<const field_operand_t<Plan, Fields, Operations...>*>(operands[field_operand_v<Plan, Fields>])->value,
         field_max_v<Plan, Fields>,
         field_shares_word_v<Plan, Fields>,
         field_shift_v<Plan, Fields>,
         field_mask_v<Plan, Fields>),
     ...);

    // Runtime GPR indices.
    ((runtime[gpr_group_v<Plan, Gprs>] = static_cast<const gpr_operand_t<Plan, Gprs, Operations...>*>(operands[gpr_operand_v<Plan, Gprs>])->source.index), ...);

    // Groups, in first-occurrence order.
    (write_group<A, group_t<Plan, Groups, Operations...>>(cfg, runtime[Groups]), ...);
}

} // namespace hal::cfg::detail
