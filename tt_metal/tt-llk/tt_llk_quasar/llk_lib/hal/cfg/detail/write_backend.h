// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "../../utils/helpers.h"
#include "../../utils/operation.h"
#include "../access_types.h"
#include "ckernel_instr_params.h"
#include "ckernel_ops.h"
#include "llk_assert.h"
#include "register_layout.h"
#include "word_meta.h"
#include "write_operands.h"
#include "write_plan.h"

namespace hal::cfg::detail
{

/** @brief Return whether every byte lane touched by @p mask covers all defined bits in that byte of word @p addr. */
inline constexpr bool is_whole_defined_byte_mask(const std::uint32_t addr, const std::uint32_t mask)
{
    if (mask == 0u)
    {
        return false;
    }
    const std::uint32_t defined = word_defined_mask(addr);
    for (std::uint32_t b = 0; b < 4u; ++b)
    {
        const std::uint32_t lane_mask    = (mask >> (b * 8u)) & 0xffu;
        const std::uint32_t lane_defined = (defined >> (b * 8u)) & 0xffu;
        if (lane_mask != 0u && (lane_mask & lane_defined) != lane_defined)
        {
            return false;
        }
    }
    return true;
}

/** @brief Convert a whole-byte 32-bit bitmask to a 4-bit RV_WRCFG byte_mask. */
inline constexpr std::uint32_t to_byte_mask4(const std::uint32_t mask)
{
    return (((mask & 0x000000ffu) != 0u) ? 0x1u : 0u) | (((mask & 0x0000ff00u) != 0u) ? 0x2u : 0u) | (((mask & 0x00ff0000u) != 0u) ? 0x4u : 0u) |
           (((mask & 0xff000000u) != 0u) ? 0x8u : 0u);
}

/**
 * @brief Emit one 9-bit RMWCIB instruction, selecting the bit-8 opcode alias when Addr >= 256.
 *
 * Opcodes are 0xb2/0xb4/0xb6/0xb8 for lanes 0..3 (Addr < 256) and +1 for bit-8-aliased Addr >= 256.
 * When data_byte folds to a compile-time constant, hal::run emits an immediate instruction directly.
 */
template <std::uint32_t ByteLane, std::uint32_t Addr, std::uint32_t ByteMask>
inline __attribute__((always_inline)) void emit_rmwcib(const std::uint32_t data_byte)
{
    constexpr std::uint32_t opcode   = 0xb2u + 2u * ByteLane + (Addr >= RmwcibLowWordLimit ? 1u : 0u);
    constexpr std::uint32_t low_addr = Addr & 0xffu;
    hal::run(hal::detail::make_operation(TT_OP(opcode, (low_addr << 16u) + (ByteMask << 8u) + data_byte)));
}

/** @brief Update selected CFG bits with 9-bit RMWCIB instructions, one per affected byte. */
template <std::uint32_t Addr, std::uint32_t Shamt, std::uint32_t Mask>
inline __attribute__((always_inline)) void rmw_write_word(const std::uint32_t value)
{
    static_assert(Addr < CfgWordCount, "CFG write destination lies outside Quasar CFG space");

    const auto byte = [value](const std::uint32_t lsb) -> std::uint32_t { return (lsb >= Shamt ? value >> (lsb - Shamt) : value << (Shamt - lsb)) & 0xffu; };

    if constexpr ((Mask & 0x000000ffu) != 0u)
    {
        emit_rmwcib<0u /*ByteLane*/, Addr, (Mask >> 0) & 0xffu>(byte(0u /*Lsb*/));
    }
    if constexpr ((Mask & 0x0000ff00u) != 0u)
    {
        emit_rmwcib<1u /*ByteLane*/, Addr, (Mask >> 8) & 0xffu>(byte(8u /*Lsb*/));
    }
    if constexpr ((Mask & 0x00ff0000u) != 0u)
    {
        emit_rmwcib<2u /*ByteLane*/, Addr, (Mask >> 16) & 0xffu>(byte(16u /*Lsb*/));
    }
    if constexpr ((Mask & 0xff000000u) != 0u)
    {
        emit_rmwcib<3u /*ByteLane*/, Addr, (Mask >> 24) & 0xffu>(byte(24u /*Lsb*/));
    }
}

/**
 * @brief Emit a 32-bit byte-masked RV_WRCFG instruction from RISC-V registers.
 *
 * Operand order matches Quasar's assembler encoding:
 * ttrv_wrcfg wrdata_lsbs, wrdata_msbs, cfg_index, byte_mask, write_64b.
 */
template <std::uint64_t Addr, std::uint32_t ByteMask>
inline __attribute__((always_inline)) void emit_rv_wrcfg32(const std::uint32_t word)
{
    static_assert(ByteMask != 0u && ByteMask <= 0xfu, "32-bit RV_WRCFG byte_mask must be in [0x1, 0xf]");
    static_assert(Addr < CfgWordCount, "RV_WRCFG destination lies outside Quasar CFG space");

    asm volatile("ttrv_wrcfg %0, %1, %2, %3, 0" : : "r"(word), "r"(word), "r"(static_cast<std::uint32_t>(Addr)), "i"(ByteMask));
}

/** @brief Emit a 64-bit (2-word, even-aligned) byte-masked RV_WRCFG instruction from RISC-V registers. */
template <std::uint64_t Addr, std::uint32_t ByteMask>
inline __attribute__((always_inline)) void emit_rv_wrcfg64(const std::uint32_t lo, const std::uint32_t hi)
{
    static_assert(ByteMask != 0u && ByteMask <= 0xffu, "64-bit RV_WRCFG byte_mask must be in [0x1, 0xff]");
    static_assert((Addr & 1u) == 0u, "64-bit RV_WRCFG destination word must be even-aligned");
    static_assert(Addr < CfgWordCount - 1u, "64-bit RV_WRCFG destination crosses end of Quasar CFG space");

    asm volatile("ttrv_wrcfg %0, %1, %2, %3, 1" : : "r"(lo), "r"(hi), "r"(static_cast<std::uint32_t>(Addr)), "i"(ByteMask));
}

/** @brief Write one CFG word through MMIO, RMWCIB, or whole-byte RV_WRCFG. */
template <Access A, std::uint32_t Addr, std::uint32_t Shamt, std::uint32_t Mask, bool AllowFullWordStore = true>
inline __attribute__((always_inline)) void write_word(const std::uint32_t value, volatile std::uint32_t tt_reg_ptr* cfg)
{
    static_assert(Addr < CfgWordCount, "CFG write destination lies outside Quasar CFG space");
    if constexpr (A == Access::MMIO)
    {
        const std::uint32_t data = (value << Shamt) & Mask;
        if constexpr (AllowFullWordStore && covers_defined_word(Addr, Mask))
        {
            cfg[Addr] = data;
        }
        else
        {
            static_assert(
                !is_shadowed(Addr),
                "partial-word MMIO write to a shadowed CFG word (0..79) can clobber live sibling fields; write all defined fields of the word or use "
                "Access::TensixCfgUnit / Access::RvWrcfg");
            // Not atomic against other TRISCs sharing the word.
            const std::uint32_t old_value = cfg[Addr];
            cfg[Addr]                     = (old_value & ~Mask) | data;
        }
    }
    else if constexpr (A == Access::RvWrcfg)
    {
        static_assert(is_whole_defined_byte_mask(Addr, Mask), "Access::RvWrcfg field writes require whole-byte masks; use Access::TensixCfgUnit or rv_write32");
        emit_rv_wrcfg32<Addr, to_byte_mask4(Mask)>(value << Shamt);
    }
    else
    {
        static_assert(A == Access::TensixCfgUnit, "CFG write requires Access::MMIO, Access::TensixCfgUnit, or Access::RvWrcfg");
        rmw_write_word<Addr, Shamt, Mask>(value);
    }
}

/** @brief Copy complete words from a std::array to consecutive CFG locations through MMIO. */
template <Field F, std::uint32_t Count, std::size_t ArrayCount>
inline __attribute__((always_inline)) void write_array_mmio(volatile std::uint32_t tt_reg_ptr* cfg, const std::array<std::uint32_t, ArrayCount>& values)
{
    static_assert(is_whole_word_anchor(F), "MMIO array write requires a whole-word anchor starting at bit 0");
    static_assert(Count <= ArrayCount, "CFG word count exceeds source array");
    static_assert(Count == 1u || F.width > CfgWordBits, "multi-word MMIO array write requires a multi-word anchor (e.g. a Raw group)");

    constexpr std::uint32_t addr = F.addr32();
    static_assert(addr < CfgWordCount, "CFG array write starts outside Quasar CFG space");
    static_assert(Count <= CfgWordCount - addr, "CFG array write crosses the end of Quasar CFG space");
    static_assert(Count <= anchor_word_limit(F), "CFG array write extends past its anchor field");

    for (std::uint32_t i = 0; i < Count; ++i)
    {
        cfg[addr + i] = values[i];
    }
}

/** @brief Transfer one or four consecutive GPR words to CFG using WRCFG. */
template <Access A, Field F, std::uint32_t GprIndex, GprTransferSize Size, Completion Comp, std::uint32_t WordOffset>
inline __attribute__((always_inline)) void write_gpr(const GprWrite<F, GprIndex, Size, Comp, WordOffset>&)
{
    static_assert(A == Access::TensixCfgUnit, "GPR-backed cfg::write requires Access::TensixCfgUnit");
    constexpr std::uint32_t addr   = GprWrite<F, GprIndex, Size, Comp, WordOffset>::addr;
    constexpr std::uint32_t wr128b = Size == GprTransferSize::Bits128 ? ckernel::p_cfg::WRCFG_128b : ckernel::p_cfg::WRCFG_32b;

    if constexpr (Size == GprTransferSize::Bits128)
    {
        static_assert((addr & 0x3u) == 0u, "128-bit GPR cfg::write destination must be four-word aligned");
        static_assert((GprIndex & 0x3u) == 0u, "128-bit WRCFG source GPR must be four-word aligned");
    }

    hal::run(hal::detail::make_operation(TT_OP_WRCFG(GprIndex, wr128b, addr)));
    if constexpr (Comp == Completion::Wait)
    {
        hal::run(hal::detail::make_operation(TT_OP_NOP));
    }
}

template <const auto& Plan, std::size_t Index, bool AlwaysAccumulate, typename Operation>
inline __attribute__((always_inline)) void accumulate_write_data(std::array<std::uint32_t, Plan.group_count>& data, const Operation& operation)
{
    if constexpr (is_field_assignment_v<Operation>)
    {
        if constexpr (!Operation::is_fixed)
        {
            LLK_ASSERT(operation.value <= (Operation::mask >> Operation::shift), "value exceeds field width");
        }
        if constexpr (AlwaysAccumulate || Plan.groups[Plan.group_of[Index]].count > 1)
        {
            data[Plan.group_of[Index]] |= encode<Plan.groups[Plan.group_of[Index]].mask>(operation);
        }
    }
}

template <const auto& Plan>
inline constexpr std::size_t find_rv_pair_partner(const std::size_t group_index)
{
    const std::uint32_t partner_addr = Plan.groups[group_index].addr ^ 1u;
    for (std::size_t j = 0; j < Plan.group_count; ++j)
    {
        if (Plan.groups[j].addr == partner_addr)
        {
            return j;
        }
    }
    return Plan.group_count;
}

template <const auto& Plan, std::size_t GroupIndex>
inline __attribute__((always_inline)) void emit_rv_planned_group(const std::array<std::uint32_t, Plan.group_count>& data)
{
    constexpr std::size_t partner = find_rv_pair_partner<Plan>(GroupIndex);
    if constexpr (partner < Plan.group_count)
    {
        // Emit an even/odd word pair once at its first occurrence as a single 64-bit RV_WRCFG.
        if constexpr (GroupIndex < partner)
        {
            constexpr bool self_is_even  = (Plan.groups[GroupIndex].addr & 1u) == 0u;
            constexpr std::size_t lo_idx = self_is_even ? GroupIndex : partner;
            constexpr std::size_t hi_idx = self_is_even ? partner : GroupIndex;
            constexpr auto& lo_group     = Plan.groups[lo_idx];
            constexpr auto& hi_group     = Plan.groups[hi_idx];

            static_assert(
                is_whole_defined_byte_mask(lo_group.addr, lo_group.mask) && is_whole_defined_byte_mask(hi_group.addr, hi_group.mask),
                "Access::RvWrcfg field writes require whole-byte masks; use Access::TensixCfgUnit or rv_write32");

            constexpr std::uint32_t byte_mask8 = to_byte_mask4(lo_group.mask) | (to_byte_mask4(hi_group.mask) << 4u);
            emit_rv_wrcfg64<lo_group.addr, byte_mask8>(data[lo_idx], data[hi_idx]);
        }
    }
    else
    {
        constexpr auto& group = Plan.groups[GroupIndex];
        static_assert(
            is_whole_defined_byte_mask(group.addr, group.mask),
            "Access::RvWrcfg field writes require whole-byte masks; use Access::TensixCfgUnit or rv_write32");
        emit_rv_wrcfg32<group.addr, to_byte_mask4(group.mask)>(data[GroupIndex]);
    }
}

template <const auto& Plan, std::size_t... GroupIndices>
inline __attribute__((always_inline)) void emit_rv_planned_groups(const std::array<std::uint32_t, Plan.group_count>& data, std::index_sequence<GroupIndices...>)
{
    (emit_rv_planned_group<Plan, GroupIndices>(data), ...);
}

template <Access A, const auto& Plan, std::size_t Index, typename Operation>
inline __attribute__((always_inline)) void write_planned_operation(
    volatile std::uint32_t tt_reg_ptr* cfg, const std::array<std::uint32_t, Plan.group_count>& data, const Operation& operation)
{
    constexpr std::size_t group_index = Plan.group_of[Index];
    constexpr auto& group             = Plan.groups[group_index];
    if constexpr (group.first == Index)
    {
        if constexpr (is_gpr_write_v<Operation>)
        {
            write_gpr<A>(operation);
        }
        else if constexpr (group.count == 1)
        {
            write_word<A, group.addr, Operation::shift, group.mask>(operation.value, cfg);
        }
        else
        {
            write_word<A, group.addr, 0 /*Shamt*/, group.mask>(data[group_index], cfg);
        }
    }
}

template <Access A, const auto& Plan, std::size_t... Indices, typename... Operations>
inline __attribute__((always_inline)) void write_planned_operations(
    volatile std::uint32_t tt_reg_ptr* cfg, std::index_sequence<Indices...>, const Operations&... operations)
{
    std::array<std::uint32_t, Plan.group_count> data {};
    constexpr bool always_accumulate = (A == Access::RvWrcfg);
    (accumulate_write_data<Plan, Indices, always_accumulate>(data, operations), ...);

    if constexpr (A == Access::RvWrcfg)
    {
        emit_rv_planned_groups<Plan>(data, std::make_index_sequence<Plan.group_count> {});
    }
    else
    {
        (write_planned_operation<A, Plan, Indices>(cfg, data, operations), ...);
    }
}

template <Access A, typename... Operations>
inline __attribute__((always_inline)) void write_operations(const Operations&... operations)
{
    constexpr auto& plan = write_plan_v<Operations...>;
    if constexpr ((is_field_assignment_v<Operations> && ...))
    {
        static_assert(
            A == Access::MMIO || A == Access::TensixCfgUnit || A == Access::RvWrcfg,
            "field-assignment CFG writes require Access::MMIO, Access::TensixCfgUnit, or Access::RvWrcfg");
        static_assert(plan.disjoint, "overlapping CFG field assignments in one physical word");
    }
    else
    {
        static_assert(A == Access::TensixCfgUnit, "heterogeneous cfg::write with from_gpr supports Access::TensixCfgUnit only");
        static_assert(plan.disjoint, "overlapping field assignments or GPR destination spans in cfg::write");
    }

    volatile std::uint32_t tt_reg_ptr* cfg = nullptr;
    if constexpr (A == Access::MMIO)
    {
        cfg = cfg_base();
    }
    write_planned_operations<A, plan>(cfg, std::index_sequence_for<Operations...> {}, operations...);
}

/** @brief Encode CFGSHIFTMASK, selecting the bit-8 opcode alias internally for Addr >= 256. */
template <std::uint32_t Addr, OldValueMask OldMask, ShiftMaskOp Op, std::uint32_t MaskWidth, std::uint32_t RightShift, ScratchSec Scratch>
inline constexpr hal::Operation encode_shift_mask()
{
    static_assert(Addr < CfgWordCount, "CFGSHIFTMASK destination lies outside Quasar CFG space");
    static_assert(MaskWidth >= 1u && MaskWidth <= 32u, "CFGSHIFTMASK mask width must be in [1, 32]");
    static_assert(RightShift < 32u, "CFGSHIFTMASK circular right shift must be in [0, 31]");
    static_assert(hal::to_underlying(Op) <= 0x7u, "CFGSHIFTMASK operation must be 3 bits");
    static_assert(hal::to_underlying(OldMask) <= 0x1u, "CFGSHIFTMASK old-value mask mode must be ClearMasked or PreserveOld");
    static_assert(hal::to_underlying(Scratch) <= 0x3u, "CFGSHIFTMASK scratch selector must be S0, S1, S2, or Thread");

    constexpr std::uint32_t low_addr = Addr & 0xffu;
    if constexpr (Addr < RmwcibLowWordLimit)
    {
        return hal::detail::make_operation(static_cast<std::uint32_t>(
            TT_OP_CFGSHIFTMASK(low_addr, hal::to_underlying(OldMask), hal::to_underlying(Op), MaskWidth - 1u, RightShift, hal::to_underlying(Scratch))));
    }
    else
    {
        return hal::detail::make_operation(static_cast<std::uint32_t>(TT_OP_CFGSHIFTMASK_BUT_ALIAS_BIT_8_OF_CFG_REG_ADDR_WITH_LSB_OF_OPCODE(
            low_addr, hal::to_underlying(OldMask), hal::to_underlying(Op), MaskWidth - 1u, RightShift, hal::to_underlying(Scratch))));
    }
}

} // namespace hal::cfg::detail
