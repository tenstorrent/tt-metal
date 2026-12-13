// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include "register_layout.h"
#include "write_operands.h"

namespace hal::cfg::detail
{

/** @brief Describe one write operand using only information available from its type. */
struct WriteOperandMeta
{
    std::uint32_t addr;  ///< First destination CFG word address.
    std::uint32_t mask;  ///< Written bits in each destination word; GPR transfers claim all bits.
    std::uint32_t words; ///< Destination span in words; field assignments occupy one word.
    bool is_gpr;         ///< Whether this operand transfers GPR contents instead of a field value.
};

/** @brief Extract destination metadata from a write operand type. */
template <typename Operation>
inline constexpr WriteOperandMeta write_operand_meta()
{
    static_assert(is_write_operation_v<Operation>, "CFG write planning requires set() or from_gpr() operands");

    if constexpr (is_gpr_write_v<Operation>)
    {
        return {Operation::addr, 0xffffffffu, Operation::words, true};
    }
    else
    {
        static_assert(Operation::addr < CfgWordCount, "CFG write destination lies outside Quasar CFG space");
        return {Operation::addr, Operation::mask, 1u, false};
    }
}

/** @brief Plan one group of field assignments to a word, or one standalone GPR transfer. */
struct WriteGroup
{
    std::uint32_t addr = 0; ///< Destination CFG word address, or first word of a GPR transfer.
    std::uint32_t mask = 0; ///< Union of destination bits written by the group's operands.
    std::size_t first  = 0; ///< Input operand index at which this group emits.
    std::size_t count  = 0; ///< Number of input operands assigned to this group.
};

/** @brief Map an ordered batch of operands to destination groups and record whether they overlap. */
template <std::size_t Count>
struct WritePlan
{
    std::array<WriteGroup, Count> groups {};    ///< Field groups and standalone GPR transfers in first-occurrence order.
    std::array<std::size_t, Count> group_of {}; ///< Group index for each input operand.
    std::size_t group_count = 0;                ///< Number of populated entries in groups.
    bool disjoint           = true;             ///< False if any operands write overlapping bits.
};

/** @brief Track field grouping and occupied bits for one CFG word while constructing a plan. */
struct WriteWordSlot
{
    std::size_t group  = 0; ///< Field group index plus one; zero means no field group assigned yet.
    std::uint32_t mask = 0; ///< Bits occupied by field assignments or GPR transfers.
};

/**
 * @brief Group field destinations across a batch and detect all overlapping writes.
 *
 * Preserves first-occurrence order and gives each GPR transfer its own entry.
 * Evaluated at compile time via @ref write_plan_v so no lookup tables remain in emitted code.
 */
template <std::size_t Count>
inline constexpr WritePlan<Count> build_write_plan(const std::array<WriteOperandMeta, Count>& operands)
{
    WritePlan<Count> plan {};
    std::array<WriteWordSlot, CfgWordCount> slots {};

    for (std::size_t i = 0; i < Count; ++i)
    {
        const auto& operand = operands[i];
        if (operand.addr >= CfgWordCount || operand.words == 0u || operand.words > CfgWordCount - operand.addr)
        {
            __builtin_trap();
        }

        for (std::uint32_t k = 0; k < operand.words; ++k)
        {
            auto& slot = slots[operand.addr + k];
            if ((slot.mask & operand.mask) != 0u)
            {
                plan.disjoint = false;
            }
            slot.mask |= operand.mask;
        }

        auto& slot        = slots[operand.addr];
        std::size_t group = 0;
        if (operand.is_gpr || slot.group == 0)
        {
            group                    = plan.group_count++;
            plan.groups[group].first = i;
            if (!operand.is_gpr)
            {
                slot.group = group + 1u;
            }
        }
        else
        {
            group = slot.group - 1u;
        }
        plan.group_of[i] = group;

        auto& destination = plan.groups[group];
        destination.addr  = operand.addr;
        destination.mask |= operand.mask;
        ++destination.count;
    }
    return plan;
}

/** @brief Compile-time write plan shared by batches with the same ordered operand types. */
template <typename... Operations>
inline constexpr auto write_plan_v = build_write_plan(std::array<WriteOperandMeta, sizeof...(Operations)> {{write_operand_meta<Operations>()...}});

} // namespace hal::cfg::detail
