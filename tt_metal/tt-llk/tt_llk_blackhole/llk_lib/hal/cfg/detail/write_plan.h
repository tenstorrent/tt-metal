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
 * @brief How one planned group is emitted.
 */
enum class WriteGroupKind : std::uint8_t
{
    Constant, ///< Every operand is a compile-time constant.
    Gpr,      ///< Standalone GPR transfer.
    Single,   ///< One runtime field, shifted at emission.
    Multi,    ///< Several fields in one word, at least one of them runtime.
};

/**
 * @brief Plan one group of field assignments to a word, or one standalone GPR transfer.
 *
 * Field groups combine constant data here and accumulate runtime data at emission.
 * GPR entries always have one operand and do not use the field-data accumulator.
 */
struct WriteGroup
{
    WriteGroupKind kind = WriteGroupKind::Constant; ///< Emission path, set once the plan is complete.
    RegisterScope scope {};                         ///< Destination register space.
    std::uint32_t addr         = 0;                 ///< Destination word address, or first word of a GPR transfer.
    std::uint32_t mask         = 0;                 ///< Union of destination bits written by the group's operands.
    std::uint32_t data         = 0;                 ///< OR of already positioned constant field values.
    std::uint32_t runtime_mask = 0;                 ///< Runtime field bits. GPR entries use the full word mask.
    std::uint32_t shift        = 0;                 ///< Field shift of a Single group; zero for the other kinds.
    bool all_constant          = true;              ///< True only when every operand is a constant field assignment.
    bool is_gpr                = false;             ///< Whether this entry is a standalone GPR transfer.
    std::size_t first          = 0;                 ///< Input operand index at which this group emits.
    std::size_t count          = 0;                 ///< Number of input operands assigned to this group.
};

/**
 * @brief A runtime field assignment: where its value comes from and how it enters its group's runtime word.
 */
struct RuntimeField
{
    std::size_t operand = 0;     ///< Position in the call.
    std::size_t group   = 0;     ///< Group the field belongs to.
    std::uint32_t max   = 0;     ///< Largest value the field holds.
    bool shares_word    = false; ///< Whether other fields share the group: the value is positioned and ORed in, not kept unshifted.
    std::uint32_t shift = 0;     ///< Left shift that positions the value.
    std::uint32_t mask  = 0;     ///< Bits kept of the positioned value: the field's own when the group has bits above it, all otherwise.
};

/**
 * @brief A GPR transfer whose GPR index is known only at runtime.
 */
struct RuntimeGpr
{
    std::size_t operand = 0; ///< Position in the call.
    std::size_t group   = 0; ///< Group of the transfer.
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
    WriteGroup groups[Count] {};            ///< Field groups and standalone GPR transfers in first-occurrence order.
    std::size_t group_of[Count] {};         ///< Group index for each input operand.
    std::size_t group_count   = 0;          ///< Number of populated entries in groups.
    std::size_t runtime_count = 0;          ///< Number of operands with runtime data: runtime fields and GPR transfers.
    RuntimeField fields[Count] {};          ///< Runtime field assignments, in call order.
    std::size_t field_count = 0;            ///< Number of populated entries in fields.
    RuntimeGpr gprs[Count] {};              ///< GPR transfers with a runtime GPR index, in call order.
    std::size_t gpr_count = 0;              ///< Number of populated entries in gprs.
    std::uint32_t immediates[4 * Count] {}; ///< Access::TensixCfgUnit instructions of an all-constant plan, in emission order.
    std::size_t immediate_count = 0;        ///< Number of populated entries in immediates.
    bool disjoint               = true;     ///< False if any operands write overlapping bits in the same register space.
    bool rmw_state_reset        = false;    ///< Whether a state-CFG field group targets STATE_RESET_EN_ADDR32, which RMWCIB cannot write.
};

/**
 * @brief Emission path of a complete group.
 */
inline constexpr WriteGroupKind group_kind(const WriteGroup& group)
{
    if (group.all_constant)
    {
        return WriteGroupKind::Constant;
    }
    if (group.is_gpr)
    {
        return WriteGroupKind::Gpr;
    }
    return group.count == 1 ? WriteGroupKind::Single : WriteGroupKind::Multi;
}

/**
 * @brief Describe how a runtime field's value enters its complete group's runtime word.
 */
inline constexpr RuntimeField runtime_field(const WriteOperandMeta& operand, const std::size_t position, const std::size_t group_index, const WriteGroup& group)
{
    // Masking matters only when the group has bits above the field, which an oversized value could reach.
    const std::uint32_t through_field = operand.mask | (operand.mask - 1u);
    const bool bits_above             = (group.mask & ~through_field) != 0u;
    return {position, group_index, operand.mask >> operand.shift, group.count > 1, operand.shift, bits_above ? operand.mask : 0xffffffffu};
}

/**
 * @brief Append the immediate instructions of an all-constant group: TTI_SETC16 for thread CFG, otherwise
 *        one TTI_RMWCIB per touched byte, low to high.
 *
 * @return Number of instructions appended.
 */
inline constexpr std::size_t append_immediates(const WriteGroup& group, std::uint32_t* out)
{
    if (group.scope == RegisterScope::Thread)
    {
        out[0] = TT_OP_SETC16(group.addr, group.data & ThreadCfgWordMask);
        return 1;
    }
    std::size_t n = 0;
    if ((group.mask & 0x000000ffu) != 0u)
    {
        out[n++] = TT_OP_RMWCIB0((group.mask >> 0) & 0xffu, (group.data >> 0) & 0xffu, group.addr);
    }
    if ((group.mask & 0x0000ff00u) != 0u)
    {
        out[n++] = TT_OP_RMWCIB1((group.mask >> 8) & 0xffu, (group.data >> 8) & 0xffu, group.addr);
    }
    if ((group.mask & 0x00ff0000u) != 0u)
    {
        out[n++] = TT_OP_RMWCIB2((group.mask >> 16) & 0xffu, (group.data >> 16) & 0xffu, group.addr);
    }
    if ((group.mask & 0xff000000u) != 0u)
    {
        out[n++] = TT_OP_RMWCIB3((group.mask >> 24) & 0xffu, (group.data >> 24) & 0xffu, group.addr);
    }
    return n;
}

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
 * @return Destination groups, runtime operands, immediates, and the overlap result.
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
        }
        destination.all_constant &= operand.is_constant;
        ++destination.count;
    }

    for (std::size_t g = 0; g < plan.group_count; ++g)
    {
        WriteGroup& group = plan.groups[g];
        group.kind        = group_kind(group);
        if (group.kind != WriteGroupKind::Single)
        {
            group.shift = 0;
        }
        if (!group.is_gpr && group.scope == RegisterScope::State && group.addr == STATE_RESET_EN_ADDR32)
        {
            plan.rmw_state_reset = true;
        }
        if (group.kind == WriteGroupKind::Constant)
        {
            plan.immediate_count += append_immediates(group, plan.immediates + plan.immediate_count);
        }
    }

    for (std::size_t i = 0; i < Count; ++i)
    {
        const WriteOperandMeta& operand = operands[i];
        const std::size_t group         = plan.group_of[i];
        if (!operand.is_constant && !operand.is_gpr)
        {
            plan.fields[plan.field_count++] = runtime_field(operand, i, group, plan.groups[group]);
        }
        else if (operand.is_gpr && operand.gpr_dynamic)
        {
            plan.gprs[plan.gpr_count++] = {i, group};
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

// Names for plan entries. Variables rather than member reads, so the front end folds each to a constant.

/// Position in the call of runtime field F.
template <const auto& Plan, std::size_t F>
inline constexpr std::size_t field_operand_v = Plan.fields[F].operand;

/// Group of runtime field F.
template <const auto& Plan, std::size_t F>
inline constexpr std::size_t field_group_v = Plan.fields[F].group;

/// Largest value runtime field F holds.
template <const auto& Plan, std::size_t F>
inline constexpr std::uint32_t field_max_v = Plan.fields[F].max;

/// Whether runtime field F shares its word with other fields.
template <const auto& Plan, std::size_t F>
inline constexpr bool field_shares_word_v = Plan.fields[F].shares_word;

/// Shift that positions runtime field F.
template <const auto& Plan, std::size_t F>
inline constexpr std::uint32_t field_shift_v = Plan.fields[F].shift;

/// Bits kept of runtime field F's positioned value.
template <const auto& Plan, std::size_t F>
inline constexpr std::uint32_t field_mask_v = Plan.fields[F].mask;

/// Position in the call of runtime-indexed GPR transfer R.
template <const auto& Plan, std::size_t R>
inline constexpr std::size_t gpr_operand_v = Plan.gprs[R].operand;

/// Group of runtime-indexed GPR transfer R.
template <const auto& Plan, std::size_t R>
inline constexpr std::size_t gpr_group_v = Plan.gprs[R].group;

/// Immediate instruction I of an all-constant plan.
template <const auto& Plan, std::size_t I>
inline constexpr std::uint32_t immediate_v = Plan.immediates[I];

/**
 * @brief Emission layout of one group, as a type: groups laid out alike share one emitter instantiation.
 *
 * @tparam Gpr: GprWrite type of a GPR group, void otherwise.
 */
template <
    WriteGroupKind Kind,
    RegisterScope Scope,
    std::uint32_t Addr,
    std::uint32_t Shift,
    std::uint32_t Mask,
    std::uint32_t RuntimeMask,
    std::uint32_t Data,
    typename Gpr>
struct GroupLayout
{
    static constexpr WriteGroupKind kind        = Kind;
    static constexpr RegisterScope scope        = Scope;
    static constexpr std::uint32_t addr         = Addr;
    static constexpr std::uint32_t shift        = Shift;
    static constexpr std::uint32_t mask         = Mask;
    static constexpr std::uint32_t runtime_mask = RuntimeMask;
    static constexpr std::uint32_t data         = Data;
    using gpr                                   = Gpr;
};

/// Operand type at position I of a batch.
template <std::size_t I, typename... Operations>
using operand_t = __type_pack_element<I, Operations...>;

/// Operand type of runtime field F.
template <const auto& Plan, std::size_t F, typename... Operations>
using field_operand_t = operand_t<field_operand_v<Plan, F>, Operations...>;

/// Operand type of runtime-indexed GPR transfer R.
template <const auto& Plan, std::size_t R, typename... Operations>
using gpr_operand_t = operand_t<gpr_operand_v<Plan, R>, Operations...>;

/// GprWrite type of group G, or void; a class so that field groups never index Operations.
template <const auto& Plan, std::size_t G, bool IsGpr = Plan.groups[G].is_gpr>
struct GroupGpr
{
    template <typename... Operations>
    using type = void;
};

template <const auto& Plan, std::size_t G>
struct GroupGpr<Plan, G, true>
{
    template <typename... Operations>
    using type = operand_t<Plan.groups[G].first, Operations...>;
};

/// Emission layout of group G of Plan.
template <const auto& Plan, std::size_t G, typename... Operations>
using group_t = GroupLayout<
    Plan.groups[G].kind,
    Plan.groups[G].scope,
    Plan.groups[G].addr,
    Plan.groups[G].shift,
    Plan.groups[G].mask,
    Plan.groups[G].runtime_mask,
    Plan.groups[G].data,
    typename GroupGpr<Plan, G>::template type<Operations...>>;

} // namespace hal::cfg::detail
