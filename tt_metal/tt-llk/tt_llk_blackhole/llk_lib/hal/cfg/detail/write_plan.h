// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

#include "ckernel_ops.h"
#include "register_layout.h"
#include "write_operands.h"

namespace hal::cfg::detail
{

/**
 * @brief Describe one write operand using only information available from its type.
 *
 * Runtime field values and GPR identities remain in the original operands.
 * Constant field values are positioned here for use by @ref build_write_plan.
 */
struct WriteOperandMeta
{
    RegisterScope scope; ///< State or thread register space containing the destination.
    std::uint32_t addr;  ///< First destination word address within scope.
    std::uint32_t mask;  ///< Written bits in each destination word. GPR transfers use all bits.
    std::uint32_t words; ///< Destination span in words. Field assignments occupy one word.
    bool is_gpr;         ///< Whether this operand transfers GPR contents instead of a field value.
    bool is_constant;    ///< Whether data contains a compile-time field value.
    std::uint32_t data;  ///< Positioned constant field value, or zero for other operands.
    std::uint32_t shift; ///< Left shift that positions a field value. Zero for GPR transfers.
    bool gpr_dynamic;    ///< Whether a GPR transfer takes its GPR index at runtime.
};

/**
 * @brief Destination metadata and any constant field data of a write operand type.
 *
 * A class template rather than a function, so planning a batch instantiates no
 * function per operand type. The specializations below define `value`.
 *
 * @tparam Operation: FieldAssignment, ConstantFieldAssignment, or GprWrite specialization.
 */
template <typename Operation>
struct WriteOperandMetaOf
{
    static_assert(is_write_operation_v<Operation>, "CFG write planning requires set() or from_gpr() operands");
};

/**
 * @brief Check that a field assignment's destination word lies inside its register scope.
 *
 * @tparam Operation: FieldAssignment or ConstantFieldAssignment specialization.
 */
template <typename Operation>
struct FieldDestinationCheck
{
    static_assert(Operation::addr < cfg_word_count(Operation::scope), "CFG write destination lies outside its register scope");
};

template <const Field& F, Sec S>
struct WriteOperandMetaOf<FieldAssignment<F, S>> : FieldDestinationCheck<FieldAssignment<F, S>>
{
    using Operation = FieldAssignment<F, S>;
    static constexpr WriteOperandMeta value {Operation::scope, Operation::addr, Operation::mask, 1u, false, false, 0u, Operation::shift, false};
};

template <const Field& F, Sec S, std::uint32_t Value>
struct WriteOperandMetaOf<ConstantFieldAssignment<F, S, Value>> : FieldDestinationCheck<ConstantFieldAssignment<F, S, Value>>
{
    using Operation = ConstantFieldAssignment<F, S, Value>;
    // The value fits the field, so the shifted value is already confined to the field's mask.
    static constexpr WriteOperandMeta value {
        Operation::scope, Operation::addr, Operation::mask, 1u, false, true, Operation::value << Operation::shift, Operation::shift, false};
};

template <const Field& F, Sec S, std::uint32_t GprIndex, GprTransferSize Size, WrcfgCompletion Completion>
struct WriteOperandMetaOf<GprWrite<F, S, GprIndex, Size, Completion>>
{
    using Operation = GprWrite<F, S, GprIndex, Size, Completion>;
    static constexpr WriteOperandMeta value {
        Operation::scope, Operation::addr, 0xffffffffu, Operation::words, true, false, 0u, 0u, GprIndex == hal::detail::DynamicGprIndex};
};

/**
 * @brief Plan one group of field assignments to a word, or one standalone GPR transfer.
 *
 * Field groups combine constant data here and accumulate runtime data at emission.
 * GPR entries always have one operand and do not use the field-data accumulator.
 */
struct WriteGroup
{
    RegisterScope scope {};             ///< Destination register space.
    std::uint32_t addr         = 0;     ///< Destination word address, or first word of a GPR transfer.
    std::uint32_t mask         = 0;     ///< Union of destination bits written by the group's operands.
    std::uint32_t data         = 0;     ///< OR of already positioned constant field values.
    std::uint32_t runtime_mask = 0;     ///< Runtime field bits. GPR entries use the full word mask.
    std::uint32_t shift        = 0;     ///< Field shift of the first operand. Used only by single-field groups.
    bool all_constant          = true;  ///< True only when every operand is a constant field assignment.
    bool is_gpr                = false; ///< Whether this entry is a standalone GPR transfer.
    std::size_t first          = 0;     ///< Input operand index at which this group emits.
    std::size_t count          = 0;     ///< Number of input operands assigned to this group.
};

/**
 * @brief Map an ordered batch of operands to destination groups and record whether they overlap.
 *
 * Plain arrays rather than std::array, so indexing a plan instantiates no std::array members.
 *
 * @tparam Count: Number of input operands and maximum number of output groups.
 */
template <std::size_t Count>
struct WritePlan
{
    WriteGroup groups[Count] {};          ///< Field groups and standalone GPR transfers in first-occurrence order.
    std::size_t group_of[Count] {};       ///< Group index for each input operand.
    std::size_t group_count   = 0;        ///< Number of populated entries in groups.
    std::size_t runtime_count = 0;        ///< Number of operands that carry runtime data: runtime fields and GPR transfers.
    std::size_t field_operands[Count] {}; ///< Positions of runtime field assignments, in call order.
    std::size_t field_count = 0;          ///< Number of populated entries in field_operands.
    std::size_t gpr_operands[Count] {};   ///< Positions of GPR transfers with a runtime GPR index, in call order.
    std::size_t gpr_count = 0;            ///< Number of populated entries in gpr_operands.
    bool disjoint         = true;         ///< False if any operands write overlapping bits in the same register space.
    /// Access::TensixCfgUnit encodings of an all-constant plan, in emission order: TTI_SETC16 per thread-CFG group,
    /// TTI_RMWCIB per touched byte of a state-CFG group, low to high.
    std::uint32_t immediates[4 * Count] {};
    std::size_t immediate_count = 0;     ///< Number of populated entries in immediates.
    bool rmw_state_reset        = false; ///< Whether a state-CFG field group targets STATE_RESET_EN_ADDR32, which RMWCIB cannot write.
};

/**
 * @brief Group field destinations across a batch and detect all overlapping writes.
 *
 * Preserve first-occurrence order and give each GPR transfer its own entry.
 * Field grouping spans the entire batch, including operands separated by GPR
 * transfers. Invalid destination spans prevent constant evaluation. Overlapping
 * destinations set WritePlan::disjoint to false for the caller to reject.
 *
 * Each operand is compared with the operands before it: O(Count^2) work, with no
 * per-word occupancy tables. When evaluated through @ref write_plan_v, no lookup
 * tables or searches remain in the emitted code.
 *
 * @tparam Count: Number of write operands.
 * @param operands: Metadata in the original call order.
 * @return Destination groups, operand-to-group mapping, and the overlap result.
 */
template <std::size_t Count>
inline constexpr WritePlan<Count> build_write_plan(const WriteOperandMeta (&operands)[Count])
{
    WritePlan<Count> plan {};
    for (std::size_t i = 0; i < Count; ++i)
    {
        const WriteOperandMeta& operand = operands[i];
        const std::uint32_t word_count  = cfg_word_count(operand.scope);
        if (operand.addr >= word_count || operand.words == 0u || operand.words > word_count - operand.addr)
        {
            __builtin_trap();
        }

        // Fields join the group of the first earlier field on the same word, across GPR transfers.
        // A GPR transfer claims every bit of each destination word and always starts its own entry.
        std::size_t group = plan.group_count;
        for (std::size_t j = 0; j < i; ++j)
        {
            const WriteOperandMeta& other = operands[j];
            if (other.scope != operand.scope)
            {
                continue;
            }
            if (other.addr < operand.addr + operand.words && operand.addr < other.addr + other.words && (other.mask & operand.mask) != 0u)
            {
                plan.disjoint = false;
            }
            if (group == plan.group_count && !operand.is_gpr && !other.is_gpr && other.addr == operand.addr)
            {
                group = plan.group_of[j];
            }
        }
        if (group == plan.group_count)
        {
            ++plan.group_count;
            plan.groups[group].first  = i;
            plan.groups[group].shift  = operand.shift;
            plan.groups[group].is_gpr = operand.is_gpr;
        }
        plan.group_of[i] = group;

        WriteGroup& destination = plan.groups[group];
        destination.scope       = operand.scope;
        destination.addr        = operand.addr;
        destination.mask |= operand.mask;
        destination.data |= operand.data;
        if (!operand.is_constant)
        {
            destination.runtime_mask |= operand.mask;
            ++plan.runtime_count;
            if (!operand.is_gpr)
            {
                plan.field_operands[plan.field_count++] = i;
            }
            else if (operand.gpr_dynamic)
            {
                plan.gpr_operands[plan.gpr_count++] = i;
            }
        }
        destination.all_constant &= operand.is_constant;
        ++destination.count;
    }
    for (std::size_t g = 0; g < plan.group_count; ++g)
    {
        const WriteGroup& group = plan.groups[g];
        if (group.is_gpr || !group.all_constant)
        {
            plan.rmw_state_reset |= !group.is_gpr && group.scope == RegisterScope::State && group.addr == STATE_RESET_EN_ADDR32;
            continue;
        }
        if (group.scope == RegisterScope::Thread)
        {
            plan.immediates[plan.immediate_count++] = TT_OP_SETC16(group.addr, group.data & ThreadCfgWordMask);
            continue;
        }
        plan.rmw_state_reset |= group.addr == STATE_RESET_EN_ADDR32;
        if ((group.mask & 0x000000ffu) != 0u)
        {
            plan.immediates[plan.immediate_count++] = TT_OP_RMWCIB0((group.mask >> 0) & 0xffu, (group.data >> 0) & 0xffu, group.addr);
        }
        if ((group.mask & 0x0000ff00u) != 0u)
        {
            plan.immediates[plan.immediate_count++] = TT_OP_RMWCIB1((group.mask >> 8) & 0xffu, (group.data >> 8) & 0xffu, group.addr);
        }
        if ((group.mask & 0x00ff0000u) != 0u)
        {
            plan.immediates[plan.immediate_count++] = TT_OP_RMWCIB2((group.mask >> 16) & 0xffu, (group.data >> 16) & 0xffu, group.addr);
        }
        if ((group.mask & 0xff000000u) != 0u)
        {
            plan.immediates[plan.immediate_count++] = TT_OP_RMWCIB3((group.mask >> 24) & 0xffu, (group.data >> 24) & 0xffu, group.addr);
        }
    }
    return plan;
}

/**
 * @brief Compile-time write plan shared by batches with the same ordered operand types.
 *
 * @tparam Operations: Field-assignment and GPR-transfer types in call order.
 */
template <typename... Operations>
inline constexpr auto write_plan_v = build_write_plan<sizeof...(Operations)>({WriteOperandMetaOf<Operations>::value...});

} // namespace hal::cfg::detail
