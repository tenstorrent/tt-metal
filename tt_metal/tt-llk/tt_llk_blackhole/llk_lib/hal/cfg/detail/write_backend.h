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

// Hardware emission: runtime values, MMIO arrays, and constant Tensix instructions.

/**
 * @brief Replace a complete thread-CFG word with an immediate SETC16 instruction.
 *
 * @tparam F: Thread-CFG field identifying the destination word; must start at bit zero.
 * @param section: Section index within F.count.
 * @param value: Complete 16-bit word, already packed into its bit positions.
 * @note Pass section and value that become compile-time constants through inlining.
 */
template <const Field& F>
inline __attribute__((always_inline)) void write_thread_word(const std::uint32_t section, const std::uint32_t value)
{
    LLK_ASSERT(section < F.count, "section index out of range for this register");
    LLK_ASSERT(value <= ThreadCfgWordMask, "prepacked thread CFG value exceeds 16 bits");
    TTI_SETC16(F.addr32(static_cast<Sec>(section)), value);
}

/** @brief Byte lsb..lsb+7 of value << shamt, taken from the unshifted value. */
inline __attribute__((always_inline)) constexpr std::uint32_t value_byte(const std::uint32_t value, const std::uint32_t lsb, const std::uint32_t shamt)
{
    return (lsb >= shamt ? value >> (lsb - shamt) : value << (shamt - lsb)) & 0xffu;
}

/**
 * @brief Update selected state-CFG bits with RMWCIB instructions, one per affected byte.
 *
 * Bytes containing runtime fields use TT_RMWCIB. Constant-only bytes use
 * TTI_RMWCIB. Both paths preserve bits outside Mask and emit bytes from low to high.
 *
 * @tparam Addr: Destination word address, relative to the selected state-CFG bank.
 * @tparam Shamt: Left shift applied to value. Use zero for an already packed group.
 * @tparam Mask: Destination bits to update.
 * @tparam RuntimeMask: Destination bits supplied at runtime. Defaults to Mask.
 * @tparam ConstantData: Already positioned data for constant-only bytes. Defaults to zero.
 * @param value: Data before Shamt, including constant fields in bytes that also contain runtime fields.
 */
template <std::uint32_t Addr, std::uint32_t Shamt, std::uint32_t Mask, std::uint32_t RuntimeMask = Mask, std::uint32_t ConstantData = 0>
inline __attribute__((always_inline)) void rmw_write_word(const std::uint32_t value)
{
    static_assert(Addr != STATE_RESET_EN_ADDR32, "RMWCIB writes to the state-reset register are ignored by hardware; use Access::MMIO or from_gpr");

    // Take each byte from the unshifted value, so a field above bit 8 masks instead of shifting up and back down.

    if constexpr ((Mask & 0x000000ffu) != 0u)
    {
        if constexpr ((RuntimeMask & 0x000000ffu) != 0u)
        {
            TT_RMWCIB0((Mask >> 0) & 0xffu, value_byte(value, 0, Shamt), Addr);
        }
        else
        {
            TTI_RMWCIB0((Mask >> 0) & 0xffu, (ConstantData >> 0) & 0xffu, Addr);
        }
    }
    if constexpr ((Mask & 0x0000ff00u) != 0u)
    {
        if constexpr ((RuntimeMask & 0x0000ff00u) != 0u)
        {
            TT_RMWCIB1((Mask >> 8) & 0xffu, value_byte(value, 8, Shamt), Addr);
        }
        else
        {
            TTI_RMWCIB1((Mask >> 8) & 0xffu, (ConstantData >> 8) & 0xffu, Addr);
        }
    }
    if constexpr ((Mask & 0x00ff0000u) != 0u)
    {
        if constexpr ((RuntimeMask & 0x00ff0000u) != 0u)
        {
            TT_RMWCIB2((Mask >> 16) & 0xffu, value_byte(value, 16, Shamt), Addr);
        }
        else
        {
            TTI_RMWCIB2((Mask >> 16) & 0xffu, (ConstantData >> 16) & 0xffu, Addr);
        }
    }
    if constexpr ((Mask & 0xff000000u) != 0u)
    {
        if constexpr ((RuntimeMask & 0xff000000u) != 0u)
        {
            TT_RMWCIB3((Mask >> 24) & 0xffu, value_byte(value, 24, Shamt), Addr);
        }
        else
        {
            TTI_RMWCIB3((Mask >> 24) & 0xffu, (ConstantData >> 24) & 0xffu, Addr);
        }
    }
}

/**
 * @brief Update selected state-CFG bits with immediate RMWCIB instructions.
 *
 * Emit one instruction per byte touched by Mask, from low to high.
 * Bits outside Mask are preserved.
 *
 * @tparam Addr: Destination word address, relative to the selected state-CFG bank.
 * @tparam Mask: Destination bits to update.
 * @tparam Data: Compile-time data already shifted into its destination bit positions.
 */
template <std::uint32_t Addr, std::uint32_t Mask, std::uint32_t Data>
inline __attribute__((always_inline)) void rmw_write_word()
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

/**
 * @brief Write one CFG word through MMIO, SETC16, or RMWCIB according to access and scope.
 *
 * State-CFG writes preserve bits outside Mask. Thread-CFG writes replace the
 * complete word, clearing bits outside Mask. Single fields remain unshifted until
 * emission to avoid keeping encoded temporaries live across writes.
 *
 * @tparam A: Access::MMIO or Access::TensixCfgUnit. MMIO requires state scope.
 * @tparam Scope: RegisterScope::State or RegisterScope::Thread.
 * @tparam Addr: Destination word address within Scope.
 * @tparam Shamt: Left shift applied to value. Use zero for an already packed group.
 * @tparam Mask: Destination bits supplied by value after shifting.
 * @param value: Data before Shamt.
 * @param cfg: State-CFG bank base for MMIO. Unused for Tensix instructions.
 * @note Serialize competing MMIO updates at the caller. Partial-word MMIO writes use a non-atomic read/modify/write.
 */
template <Access A, RegisterScope Scope, std::uint32_t Addr, std::uint32_t Shamt, std::uint32_t Mask>
inline __attribute__((always_inline)) void write_word(const std::uint32_t value, volatile std::uint32_t* tt_reg_ptr cfg)
{
    static_assert(A == Access::MMIO || A == Access::TensixCfgUnit, "composed CFG writes require Access::MMIO or Access::TensixCfgUnit");
    if constexpr (A == Access::MMIO)
    {
        static_assert(Scope == RegisterScope::State, "Access::MMIO targets the state CFG; use Access::TensixCfgUnit for thread CFG (SETC16)");
        const std::uint32_t data = (value << Shamt) & Mask;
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
        // SETC16 replaces the complete thread word. Bits absent from Mask are
        // written as zero, matching the existing single-field API. Field values
        // are checked against their widths, so the data reaches SETC16 unmasked.
        static_assert((Mask & ~ThreadCfgWordMask) == 0u, "thread CFG fields must lie in the low 16 bits of their word");
        TT_SETC16(Addr, value << Shamt);
    }
    else
    {
        // One logical word update. Only byte lanes touched by the combined
        // mask produce RMWCIB instructions.
        rmw_write_word<Addr, Shamt, Mask>(value);
    }
}

/**
 * @brief Emit a compile-time CFG write through SETC16 or RMWCIB.
 *
 * @tparam Scope: RegisterScope::Thread selects SETC16. RegisterScope::State selects RMWCIB.
 * @tparam Addr: Destination word address within Scope.
 * @tparam Mask: Bits to update for state CFG. Unused for thread CFG, which replaces the complete word.
 * @tparam Data: Already positioned data. Thread CFG uses its low 16 bits.
 */
template <RegisterScope Scope, std::uint32_t Addr, std::uint32_t Mask, std::uint32_t Data>
inline __attribute__((always_inline)) void write_word()
{
    if constexpr (Scope == RegisterScope::Thread)
    {
        TTI_SETC16(Addr, Data & ThreadCfgWordMask);
    }
    else
    {
        rmw_write_word<Addr, Mask, Data>();
    }
}

template <std::uint32_t Addr, std::size_t ArrayCount, std::size_t... I>
inline __attribute__((always_inline)) void write_words_mmio(
    volatile std::uint32_t* tt_reg_ptr cfg, const std::array<std::uint32_t, ArrayCount>& values, std::index_sequence<I...>)
{
    ((cfg[Addr + I] = values[I]), ...);
}

/**
 * @brief Copy complete words from an array to consecutive state-CFG locations through MMIO.
 *
 * F selects the starting word. Its mask and bit position do not modify the data.
 * The transfer must fit the bank. If F is wider than one CFG word, the transfer
 * must also stay within the words F occupies.
 *
 * @tparam F: State-CFG field whose addr32(S) selects the first destination word.
 * @tparam S: Section within F.count.
 * @tparam Count: Number of words to copy, no greater than ArrayCount.
 * @tparam ArrayCount: Number of available source words, deduced from values.
 * @param cfg: Destination state-CFG bank base.
 * @param values: Source words. Only the first Count entries are written.
 */
template <const Field& F, Sec S, std::uint32_t Count, std::size_t ArrayCount>
inline __attribute__((always_inline)) void write_array_mmio(volatile std::uint32_t* tt_reg_ptr cfg, const std::array<std::uint32_t, ArrayCount>& values)
{
    static_assert(F.scope == RegisterScope::State, "RISC writes target state CFG");
    static_assert(hal::to_underlying(S) < F.count, "section index out of range for this register");
    static_assert(Count <= ArrayCount, "CFG word count exceeds source array");

    constexpr std::uint32_t addr = F.addr32(S);
    static_assert(addr < StateCfgWordCount, "CFG array write starts outside the state bank");
    static_assert(Count <= StateCfgWordCount - addr, "CFG array write crosses the end of the state bank");
    static_assert(Count <= anchor_word_limit(F, S), "CFG array write extends past its anchor field");

    // Up to this many words GCC fully unrolls the copy anyway; doing it here keeps it from being unrolled only after
    // inlining, where the leftover loop skews the caller's register allocation. Larger copies stay a loop.
    constexpr std::uint32_t StraightLineWordLimit = 16;
    if constexpr (Count <= StraightLineWordLimit)
    {
        write_words_mmio<addr>(cfg, values, std::make_index_sequence<Count> {});
    }
    else
    {
        for (std::uint32_t i = 0; i < Count; ++i)
        {
            cfg[addr + i] = values[i];
        }
    }
}

/**
 * @brief Transfer one or four consecutive GPR words to state CFG using WRCFG.
 *
 * A compile-time GPR index selects immediate emission. A runtime index selects
 * instruction-buffer emission. Both source and destination must be four-word
 * aligned for a 128-bit transfer.
 *
 * @tparam A: Access::TensixCfgUnit. Blackhole REG2FLOP access is rejected.
 * @tparam F: State-CFG field identifying the first destination word; must start at bit zero.
 * @tparam S: Section within F.count.
 * @tparam GprIndex: Source GPR index, or hal::detail::DynamicGprIndex for a runtime index.
 * @tparam Size: GprTransferSize::Bits32 or GprTransferSize::Bits128.
 * @tparam Completion: WrcfgCompletion::Deferred emits no extra instruction. WrcfgCompletion::Wait appends a NOP.
 * @param transfer: Validated destination operand carrying the source GPR identity.
 * @note Establish the required ordering with GPR producers at the caller before issuing the transfer.
 */
template <Access A, const Field& F, Sec S, std::uint32_t GprIndex, GprTransferSize Size, WrcfgCompletion Completion>
inline __attribute__((always_inline)) void write_gpr(const GprWrite<F, S, GprIndex, Size, Completion>& transfer)
{
    if constexpr (A == Access::TensixScalarUnit)
    {
        static_assert(A != Access::TensixScalarUnit, "Blackhole does not handle REG2FLOP properly. Use Access::TensixCfgUnit (WRCFG)");
    }
    else
    {
        static_assert(A == Access::TensixCfgUnit, "GPR-backed cfg::write requires Access::TensixCfgUnit");
        constexpr std::uint32_t wr128b = Size == GprTransferSize::Bits128 ? ckernel::p_cfg::WRCFG_128b : ckernel::p_cfg::WRCFG_32b;

        if constexpr (Size == GprTransferSize::Bits128)
        {
            static_assert((F.addr32(S) & 0x3u) == 0u, "128-bit GPR cfg::write destination must be four-word aligned");
        }
        if constexpr (GprIndex == hal::detail::DynamicGprIndex)
        {
            LLK_ASSERT(transfer.source.index < hal::detail::GprCount, "WRCFG GPR index must be in [0, 63]");
            if constexpr (Size == GprTransferSize::Bits128)
            {
                LLK_ASSERT((transfer.source.index & 0x3u) == 0u, "128-bit WRCFG source GPR must be four-word aligned");
            }
            TT_WRCFG(transfer.source.index, wr128b, F.addr32(S));
        }
        else
        {
            static_assert(GprIndex < hal::detail::GprCount, "WRCFG GPR index must be in [0, 63]");
            if constexpr (Size == GprTransferSize::Bits128)
            {
                static_assert((GprIndex & 0x3u) == 0u, "128-bit WRCFG source GPR must be four-word aligned");
            }
            TTI_WRCFG(GprIndex, wr128b, F.addr32(S));
        }
        if constexpr (Completion == WrcfgCompletion::Wait)
        {
            TTI_NOP;
        }
    }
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
 * @tparam A: Access::MMIO or Access::TensixCfgUnit, validated for the batch.
 * @param group: Planned group.
 * @return The emission path used by @ref write_group.
 */
template <Access A>
inline constexpr WriteGroupKind write_group_kind(const WriteGroup& group)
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
    if (A == Access::TensixCfgUnit && group.scope == RegisterScope::State)
    {
        return WriteGroupKind::RmwState;
    }
    return WriteGroupKind::Packed;
}

/**
 * @brief Check an operand's runtime value and store it in its group's runtime word.
 *
 * LLK_ASSERT checks a runtime field value against the field width. A group with
 * several fields ORs the encoded value. A single-field group keeps the unshifted
 * value, which is shifted at emission. A runtime-indexed GPR transfer keeps the
 * GPR index. Constant fields never reach this function: the plan already holds their data.
 *
 * The template arguments are the group's position and layout, not the whole plan,
 * so batches that place the same field the same way share one instantiation.
 *
 * @tparam Group: Index of the operand's group in the plan.
 * @tparam Count: Number of operands in that group.
 * @tparam GroupMask: Union of destination bits written by that group.
 * @tparam Operation: Field-assignment or GPR-transfer type, deduced from operation.
 * @tparam GroupCount: Number of groups in the plan, deduced from runtime.
 * @param runtime: Zero-initialized per-group runtime words.
 * @param operation: Input operand.
 */
template <std::size_t Group, std::size_t Count, std::uint32_t GroupMask, typename Operation, std::size_t GroupCount>
inline __attribute__((always_inline)) void store_runtime_value(
    [[maybe_unused]] std::array<std::uint32_t, GroupCount>& runtime, [[maybe_unused]] const Operation& operation)
{
    if constexpr (is_gpr_write_v<Operation>)
    {
        if constexpr (std::is_same_v<std::remove_cv_t<decltype(operation.source)>, hal::Gpr<hal::detail::DynamicGprIndex>>)
        {
            runtime[Group] = operation.source.index;
        }
    }
    else
    {
        static_assert(!is_constant_field_assignment_v<Operation>, "constant fields are combined in the plan and carry no runtime value");
        LLK_ASSERT(operation.value <= (Operation::mask >> Operation::shift), "value exceeds field width");
        if constexpr (Count > 1)
        {
            runtime[Group] |= encode<GroupMask>(operation);
        }
        else
        {
            runtime[Group] = operation.value;
        }
    }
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
        if constexpr (A == Access::TensixCfgUnit)
        {
            write_word<Scope, Addr, Mask, Data>();
        }
        else
        {
            write_word<A, Scope, Addr, 0 /*Shamt*/, Mask>(Data, cfg);
        }
    }
    else if constexpr (Kind == WriteGroupKind::Gpr)
    {
        GprOperation transfer {};
        if constexpr (std::is_same_v<decltype(transfer.source), hal::Gpr<hal::detail::DynamicGprIndex>>)
        {
            transfer.source.index = runtime;
        }
        write_gpr<A>(transfer);
    }
    else if constexpr (Kind == WriteGroupKind::Single)
    {
        // Preserve the single-field path: shift the value only at emission.
        write_word<A, Scope, Addr, Shift, Mask>(runtime, cfg);
    }
    else if constexpr (Kind == WriteGroupKind::RmwState)
    {
        rmw_write_word<Addr, 0 /*Shamt*/, Mask, RuntimeMask, Data>(Data | runtime);
    }
    else
    {
        write_word<A, Scope, Addr, 0 /*Shamt*/, Mask>(Data | runtime, cfg);
    }
}

/**
 * @brief Emit the groups of an all-constant plan in first-occurrence order.
 *
 * The same writes as @ref write_planned_operations makes for constant groups, without its per-operand and per-group
 * instantiations.
 *
 * @tparam A: Access::MMIO or Access::TensixCfgUnit, validated for the batch.
 * @tparam Plan: Compile-time write plan without runtime operands.
 * @tparam Groups: Consecutive group positions starting at zero.
 * @param cfg: State-CFG bank base for MMIO. Unused for Tensix instructions.
 */
template <Access A, const auto& Plan, std::size_t... Groups>
inline __attribute__((always_inline)) void write_constant_groups([[maybe_unused]] volatile std::uint32_t* tt_reg_ptr cfg, std::index_sequence<Groups...>)
{
    static_assert(Plan.runtime_count == 0, "write_constant_groups emits plans without runtime operands");
    if constexpr (A == Access::TensixCfgUnit)
    {
        (write_word<Plan.groups[Groups].scope, Plan.groups[Groups].addr, Plan.groups[Groups].mask, Plan.groups[Groups].data>(), ...);
    }
    else
    {
        (write_word<A, Plan.groups[Groups].scope, Plan.groups[Groups].addr, 0 /*Shamt*/, Plan.groups[Groups].mask>(Plan.groups[Groups].data, cfg), ...);
    }
}

/**
 * @brief Store runtime values, then emit groups in first-occurrence order.
 *
 * The first unnamed index sequence enumerates Plan.runtime_operands, so constant
 * operands instantiate nothing here. The second enumerates Plan's groups. All
 * runtime field checks precede the first emitted write.
 *
 * @tparam A: Access::MMIO or Access::TensixCfgUnit, validated for the batch.
 * @tparam Plan: Compile-time write plan matching Operations.
 * @tparam Runtime: Consecutive positions in Plan.runtime_operands starting at zero.
 * @tparam Groups: Consecutive group positions starting at zero.
 * @tparam Operations: Field-assignment and GPR-transfer types in call order.
 * @param cfg: State-CFG bank base for MMIO. Unused for Tensix instructions.
 * @param operations: Input operands in the order used to construct Plan.
 */
template <Access A, const auto& Plan, std::size_t... Runtime, std::size_t... Groups, typename... Operations>
inline __attribute__((always_inline)) void write_planned_operations(
    volatile std::uint32_t* tt_reg_ptr cfg, std::index_sequence<Runtime...>, std::index_sequence<Groups...>, const Operations&... operations)
{
    [[maybe_unused]] const void* const operands[] = {&operations...};
    std::array<std::uint32_t, Plan.group_count> runtime {};
    (store_runtime_value<
         Plan.group_of[Plan.runtime_operands[Runtime]],
         Plan.groups[Plan.group_of[Plan.runtime_operands[Runtime]]].count,
         Plan.groups[Plan.group_of[Plan.runtime_operands[Runtime]]].mask>(
         runtime, *static_cast<const __type_pack_element<Plan.runtime_operands[Runtime], Operations...>*>(operands[Plan.runtime_operands[Runtime]])),
     ...);
    (write_group<
         A,
         write_group_kind<A>(Plan.groups[Groups]),
         Plan.groups[Groups].scope,
         Plan.groups[Groups].addr,
         Plan.groups[Groups].shift,
         Plan.groups[Groups].mask,
         Plan.groups[Groups].runtime_mask,
         Plan.groups[Groups].data,
         std::conditional_t<Plan.groups[Groups].is_gpr, __type_pack_element<Plan.groups[Groups].first, Operations...>, void>>(cfg, runtime[Groups]),
     ...);
}

} // namespace hal::cfg::detail
