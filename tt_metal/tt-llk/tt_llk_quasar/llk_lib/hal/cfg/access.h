// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "../utils/gpr.h"
#include "../utils/helpers.h"
#include "../utils/operation.h"
#include "access_types.h"
#include "ckernel_ops.h"
#include "detail/register_layout.h"
#include "detail/word_anchor.h"
#include "detail/word_meta.h"
#include "detail/write_backend.h"
#include "detail/write_operands.h"
#include "registers.h"

namespace hal::cfg
{

// Public operand factories and Quasar CFG hardware-access entry points.
// F describes a single CFG field or multi-word Raw anchor (replicated registers are indexed via operator[]).

/*************************************************************************************************
 * Operand factories
 ************************************************************************************************/

/** @brief Construct an assignment of a runtime value to field F. */
template <Field F>
inline constexpr FieldAssignment<F> set(const std::uint32_t value)
{
    return {value};
}

/** @brief Construct an assignment of a compile-time value to field F, validated against F.width. */
template <Field F, std::uint32_t Value>
inline constexpr FieldAssignment<F> set()
{
    static_assert(Value <= ((std::uint64_t {1} << F.width) - 1u), "value exceeds field width");
    return {Value};
}

/** @brief Prepare a WRCFG transfer from a Tensix GPR to the CFG word(s) identified by Anchor + WordOffset. */
template <
    auto Anchor,
    GprTransferSize Size     = GprTransferSize::Bits32,
    Completion Comp          = Completion::Deferred,
    std::uint32_t WordOffset = 0u,
    std::uint32_t GprIndex   = 0u>
inline constexpr auto from_gpr(const hal::Gpr<GprIndex> source)
{
    constexpr Field F = detail::word_anchor<Anchor>;
    return GprWrite<F, GprIndex, Size, Comp, WordOffset> {source};
}

/*************************************************************************************************
 * Read interface
 ************************************************************************************************/

/**
 * @brief Read a complete 32-bit CFG register word through RISC MMIO.
 *
 * @note For shadowed words (0..79), MMIO reads may return the TRISC shadow copy rather than
 *       the live register while shadow state is pending; use @ref read with Access::TensixCfgUnit
 *       (RDCFG) to read live state directly.
 */
template <Access A, auto Anchor, std::uint32_t WordOffset = 0>
inline __attribute__((always_inline)) std::uint32_t read_word()
{
    constexpr Field F = detail::word_anchor<Anchor>;
    static_assert(A == Access::MMIO, "value-returning CFG reads require Access::MMIO");
    static_assert(WordOffset < detail::anchor_word_limit(F), "CFG word offset extends past its anchor field");

    constexpr std::uint64_t addr = std::uint64_t {F.addr32()} + WordOffset;
    static_assert(addr < detail::CfgWordCount, "CFG word offset lies outside Quasar CFG space");

    return detail::cfg_base()[addr];
}

/**
 * @brief Read field F through RISC MMIO, shifted down to bit zero.
 *
 * @note For shadowed words (0..79), MMIO reads may return the shadow copy while pending.
 */
template <Access A, Field F>
inline __attribute__((always_inline)) std::uint32_t read()
{
    return extract<F>(read_word<A, F, 0 /*WordOffset*/>());
}

/**
 * @brief Transfer a complete 32-bit live CFG word into a Tensix GPR (RDCFG).
 *
 * @note RDCFG takes at least two cycles and can stall longer under GPR write-port contention.
 *       Do not consume the destination GPR in immediately following instructions; wait for the
 *       Configuration Unit to become idle (STALLWAIT on Config Unit / wait_cfg_idle()) before
 *       reading the GPR, as tensix_sync() can return before RDCFG's GPR write completes.
 */
template <Access A, auto Anchor, std::uint32_t WordOffset = 0u, std::uint32_t GprIndex = 0u>
inline __attribute__((always_inline)) void read(hal::Gpr<GprIndex>)
{
    constexpr Field F = detail::word_anchor<Anchor>;
    static_assert(A == Access::TensixCfgUnit, "RDCFG requires Access::TensixCfgUnit");
    static_assert(detail::is_whole_word_anchor(F), "RDCFG requires a whole-word anchor starting at bit 0");
    static_assert(WordOffset < detail::anchor_word_limit(F), "RDCFG word offset extends past its anchor field");
    constexpr std::uint64_t addr = std::uint64_t {F.addr32()} + WordOffset;
    static_assert(addr < detail::CfgWordCount, "CFG read source lies outside Quasar CFG space");

    hal::run(hal::detail::make_operation(TT_OP_RDCFG(GprIndex, static_cast<std::uint32_t>(addr))));
}

/*************************************************************************************************
 * Write interface
 ************************************************************************************************/

namespace detail
{
constexpr std::uint32_t max_field_value(const std::uint32_t width)
{
    return width >= CfgWordBits ? 0xffffffffu : ((std::uint32_t {1} << width) - 1u);
}

template <std::size_t N>
constexpr bool all_equal(const std::array<std::uint32_t, N>& values)
{
    for (std::size_t i = 1; i < N; ++i)
    {
        if (values[i] != values[0])
        {
            return false;
        }
    }
    return true;
}

template <std::size_t N>
constexpr bool is_evenly_spaced(const std::array<std::uint32_t, N>& words)
{
    if (N < 2 || words[1] <= words[0])
    {
        return false;
    }
    for (std::size_t i = 2; i < N; ++i)
    {
        if (words[i] <= words[i - 1] || words[i] - words[i - 1] != words[1] - words[0])
        {
            return false;
        }
    }
    return true;
}
} // namespace detail

/** @brief Write a runtime value to field F through MMIO, 9-bit RMWCIB, or whole-byte RV_WRCFG. */
template <Access A, Field F>
inline __attribute__((always_inline)) void write(const std::uint32_t value)
{
    static_assert(
        A == Access::MMIO || A == Access::TensixCfgUnit || A == Access::RvWrcfg,
        "value-backed cfg::write requires Access::MMIO, Access::TensixCfgUnit, or Access::RvWrcfg");
    static_assert(F.width <= CfgWordBits, "field wider than 32b cannot be written through a single value");
    static_assert(F.shamt + F.width <= CfgWordBits, "field crosses a CFG word boundary");

    LLK_ASSERT(value <= detail::max_field_value(F.width), "value exceeds field width");

    volatile std::uint32_t tt_reg_ptr* cfg = nullptr;
    if constexpr (A == Access::MMIO)
    {
        cfg = detail::cfg_base();
    }
    detail::write_word<A, F.addr32(), F.shamt, F.mask()>(value, cfg);
}

/** @brief Write a compile-time value to field F using immediate 9-bit RMWCIB instructions. */
template <Access A, Field F, std::uint32_t Value>
inline __attribute__((always_inline)) void write()
{
    static_assert(A == Access::TensixCfgUnit, "compile-time instruction emission requires Access::TensixCfgUnit");
    static_assert(F.width <= CfgWordBits, "field wider than 32b cannot be written through a single value");
    static_assert(F.shamt + F.width <= CfgWordBits, "field crosses a CFG word boundary");
    static_assert(Value <= ((std::uint64_t {1} << F.width) - 1u), "value exceeds field width");

    detail::rmw_write_word<F.addr32(), F.shamt, F.mask()>(Value);
}

/** @brief Group field assignments across one write batch and emit GPR transfers. */
template <
    Access A,
    typename First,
    typename... Rest,
    std::enable_if_t<detail::is_write_operation_v<First> && (detail::is_write_operation_v<Rest> && ...), int> = 0>
inline __attribute__((always_inline)) void write(const First& first, const Rest&... rest)
{
    detail::write_operations<A>(first, rest...);
}

/** @brief Transfer one or four GPR words to complete CFG register words (WRCFG). */
template <
    Access A,
    auto Anchor,
    GprTransferSize Size     = GprTransferSize::Bits32,
    Completion Comp          = Completion::Deferred,
    std::uint32_t WordOffset = 0u,
    std::uint32_t GprIndex   = 0u>
inline __attribute__((always_inline)) void write(const hal::Gpr<GprIndex> source)
{
    detail::write_gpr<A>(from_gpr<Anchor, Size, Comp, WordOffset>(source));
}

/** @brief Write Count consecutive CFG register words from a std::array through MMIO. */
template <Access A, auto Anchor, std::uint32_t Count, std::size_t ArrayCount>
inline __attribute__((always_inline)) void write(const std::array<std::uint32_t, ArrayCount>& values)
{
    constexpr Field F = detail::word_anchor<Anchor>;
    static_assert(A == Access::MMIO, "array writes require Access::MMIO");
    detail::write_array_mmio<F, Count>(detail::cfg_base(), values);
}

/**
 * @brief Branchless MMIO write to one of several evenly spaced CFG fields selected at run time.
 *
 * Keeps address computation outside tile loops without branching.
 */
template <Access A, Field... Fields>
inline __attribute__((always_inline)) void write_indexed(const std::uint32_t index, const std::uint32_t value)
{
    constexpr std::size_t count = sizeof...(Fields);
    static_assert(A == Access::MMIO, "write_indexed requires Access::MMIO");
    static_assert(count >= 2, "write_indexed selects between at least two fields; use write for one");
    static_assert(((Fields.width <= CfgWordBits) && ...), "field wider than 32b cannot be written through a single value");
    static_assert(((Fields.shamt + Fields.width <= CfgWordBits) && ...), "field crosses a CFG word boundary");
    static_assert(((Fields.addr32() < detail::CfgWordCount) && ...), "CFG write destination lies outside Quasar CFG space");

    constexpr std::array<std::uint32_t, count> words {Fields.addr32()...};
    constexpr std::array<std::uint32_t, count> shifts {Fields.shamt...};
    constexpr std::array<std::uint32_t, count> widths {Fields.width...};
    constexpr std::array<std::uint32_t, count> masks {Fields.mask()...};
    static_assert(detail::all_equal(shifts) && detail::all_equal(widths), "write_indexed fields must have the same width and bit position");
    static_assert(detail::is_evenly_spaced(words), "write_indexed fields must be evenly spaced, increasing words; branch between write calls otherwise");

    constexpr bool all_cover_word = (detail::covers_defined_word(Fields.addr32(), Fields.mask()) && ...);
    static_assert(all_cover_word || ((!detail::is_shadowed(Fields.addr32())) && ...), "partial-word write_indexed is disallowed on shadowed CFG words (0..79)");

    constexpr std::uint32_t stride = words[1] - words[0];
    LLK_ASSERT(index < count, "write_indexed index out of range");
    LLK_ASSERT(value <= detail::max_field_value(widths[0]), "value exceeds field width");

    volatile std::uint32_t tt_reg_ptr* selected =
        reinterpret_cast<volatile std::uint32_t tt_reg_ptr*>(reinterpret_cast<std::uintptr_t>(detail::cfg_base()) + index * stride * sizeof(std::uint32_t));
    detail::write_word<Access::MMIO, words[0], shifts[0], masks[0], all_cover_word>(value, selected);
}

/*************************************************************************************************
 * Masked RV_WRCFG interface (32-bit and 64-bit)
 ************************************************************************************************/

/** @brief Write 32 bits from a RISC-V register to a compile-time CFG anchor with an explicit 4-bit byte mask (RV_WRCFG). */
template <auto Anchor, std::uint32_t ByteMask = 0xfu, std::uint32_t WordOffset = 0u>
inline __attribute__((always_inline)) void rv_write32(const std::uint32_t word)
{
    constexpr Field F = detail::word_anchor<Anchor>;
    static_assert(detail::is_whole_word_anchor(F), "RV_WRCFG requires a whole-word anchor starting at bit 0");
    static_assert(WordOffset < detail::anchor_word_limit(F), "RV_WRCFG word offset extends past its anchor field");
    constexpr std::uint64_t addr = std::uint64_t {F.addr32()} + WordOffset;
    static_assert(addr < detail::CfgWordCount, "RV_WRCFG destination lies outside Quasar CFG space");

    detail::emit_rv_wrcfg32<ByteMask>(static_cast<std::uint32_t>(addr), word);
}

/** @brief Write 32 bits from a RISC-V register to a runtime CFG anchor (Field or Raw group) with an explicit 4-bit byte mask (RV_WRCFG). */
template <std::uint32_t ByteMask = 0xfu, std::uint32_t WordOffset = 0u, typename Anchor>
inline __attribute__((always_inline)) void rv_write32(const Anchor& anchor, const std::uint32_t word)
{
    const Field f = detail::resolve_runtime_word_anchor(anchor);
    LLK_ASSERT(detail::is_whole_word_anchor(f), "RV_WRCFG requires a whole-word anchor starting at bit 0");
    LLK_ASSERT(WordOffset < detail::anchor_word_limit(f), "RV_WRCFG word offset extends past its anchor field");
    detail::emit_rv_wrcfg32<ByteMask>(f.addr32() + WordOffset, word);
}

/** @brief Write 64 bits (2 consecutive words, even-aligned) from RISC-V registers to a compile-time CFG anchor with an 8-bit byte mask (RV_WRCFG). */
template <auto Anchor, std::uint32_t ByteMask = 0xffu, std::uint32_t WordOffset = 0u>
inline __attribute__((always_inline)) void rv_write64(const std::uint32_t lo, const std::uint32_t hi)
{
    constexpr Field F = detail::word_anchor<Anchor>;
    static_assert(detail::is_whole_word_anchor(F), "64-bit RV_WRCFG requires a whole-word anchor starting at bit 0");
    static_assert(WordOffset + 2u <= detail::anchor_word_limit(F), "64-bit RV_WRCFG extends past its anchor field");
    constexpr std::uint64_t addr = std::uint64_t {F.addr32()} + WordOffset;
    static_assert((addr & 1u) == 0u, "64-bit RV_WRCFG destination word must be even-aligned");
    static_assert(addr + 1u < detail::CfgWordCount, "64-bit RV_WRCFG destination crosses end of Quasar CFG space");

    detail::emit_rv_wrcfg64<ByteMask>(static_cast<std::uint32_t>(addr), lo, hi);
}

/** @brief Write 64 bits (2 consecutive words, even-aligned) from RISC-V registers to a runtime CFG anchor (Field or Raw group) with an 8-bit byte mask
 * (RV_WRCFG). */
template <std::uint32_t ByteMask = 0xffu, std::uint32_t WordOffset = 0u, typename Anchor>
inline __attribute__((always_inline)) void rv_write64(const Anchor& anchor, const std::uint32_t lo, const std::uint32_t hi)
{
    const Field f = detail::resolve_runtime_word_anchor(anchor);
    LLK_ASSERT(detail::is_whole_word_anchor(f), "64-bit RV_WRCFG requires a whole-word anchor starting at bit 0");
    LLK_ASSERT(WordOffset + 2u <= detail::anchor_word_limit(f), "64-bit RV_WRCFG extends past its anchor field");
    detail::emit_rv_wrcfg64<ByteMask>(f.addr32() + WordOffset, lo, hi);
}

/*************************************************************************************************
 * In-order CFGSHIFTMASK interface (9-bit internal opcode alias selection)
 ************************************************************************************************/

/** @brief Encode a general 9-bit CFGSHIFTMASK operation without issuing it. */
template <
    auto Anchor,
    ShiftMaskOp Op,
    ScratchSec Scratch,
    OldValueMask OldMask,
    std::uint32_t MaskWidth  = 32u,
    std::uint32_t RightShift = 0u,
    std::uint32_t WordOffset = 0u>
inline constexpr hal::Operation shift_mask_operation()
{
    constexpr Field F = detail::word_anchor<Anchor>;
    static_assert(detail::is_whole_word_anchor(F), "CFGSHIFTMASK requires a whole-word anchor starting at bit 0");
    static_assert(WordOffset < detail::anchor_word_limit(F), "CFGSHIFTMASK word offset extends past its anchor field");
    constexpr std::uint64_t addr = std::uint64_t {F.addr32()} + WordOffset;
    static_assert(addr < detail::CfgWordCount, "CFGSHIFTMASK destination lies outside Quasar CFG space");

    return detail::encode_shift_mask<static_cast<std::uint32_t>(addr), OldMask, Op, MaskWidth, RightShift, Scratch>();
}

/** @brief Issue a general 9-bit CFGSHIFTMASK operation with explicit scratch selection and ordering. */
template <
    auto Anchor,
    ShiftMaskOp Op,
    ScratchSec Scratch,
    OldValueMask OldMask,
    std::uint32_t MaskWidth  = 32u,
    std::uint32_t RightShift = 0u,
    Completion Comp          = Completion::Deferred,
    std::uint32_t WordOffset = 0u>
inline __attribute__((always_inline)) void shift_mask()
{
    hal::run(shift_mask_operation<Anchor, Op, Scratch, OldMask, MaskWidth, RightShift, WordOffset>());
    if constexpr (Comp == Completion::Wait)
    {
        hal::run(hal::detail::make_operation(TT_OP_NOP));
    }
}

/** @brief Add a Scratch register section to a whole 32-bit CFG word in order with Tensix instructions (CFGSHIFTMASK). */
template <auto Anchor, ScratchSec Scratch, Completion Comp = Completion::Deferred, std::uint32_t WordOffset = 0u>
inline __attribute__((always_inline)) void add_scratch()
{
    shift_mask<Anchor, ShiftMaskOp::Add, Scratch, OldValueMask::PreserveOld, 32u /*MaskWidth*/, 0u /*RightShift*/, Comp, WordOffset>();
}

/*************************************************************************************************
 * Shadow-register commit interface (COMMIT_SHADOW)
 ************************************************************************************************/

namespace detail
{
template <Field F>
inline constexpr std::uint32_t shadow_slot_mask()
{
    constexpr std::uint32_t addr = F.addr32();
    constexpr std::uint32_t span = anchor_word_limit(F);

    std::uint32_t mask = 0u;
    for (std::uint32_t k = 0; k < span; ++k)
    {
        if (!is_shadowed(addr + k))
        {
            return 0u;
        }
        mask |= (1u << shadow_slot(addr + k));
    }
    return mask;
}
} // namespace detail

/**
 * @brief Encode COMMIT_SHADOW(0) to commit only this thread's valid pending shadowed 32-bit words.
 *
 * @note Commits only words written to shadow by this thread without touching sibling words (when
 *       CHICKEN_BITS.DISABLE_AUTOMATIC_SHADOW_REG_COMMITTING == 0; if set, hardware skips per-word
 *       valid bits so use commit_shadow / commit_shadow_slots instead).
 */
inline constexpr hal::Operation commit_pending_shadow_operation()
{
    return hal::detail::make_operation(TT_OP_COMMIT_SHADOW(0u));
}

/** @brief Commit only this thread's valid pending shadowed 32-bit words (COMMIT_SHADOW(0)). */
inline __attribute__((always_inline)) void commit_pending_shadow()
{
    hal::detail::run_immediate<commit_pending_shadow_operation()>();
}

/**
 * @brief Encode COMMIT_SHADOW for an explicit 20-bit 128-bit-slot mask.
 *
 * @note Each set bit unconditionally copies all four 32-bit words of that 128-bit shadow slot
 *       into the live registers, including sibling words not written via MMIO.
 */
template <std::uint32_t SlotMask>
inline constexpr hal::Operation commit_shadow_slots_operation()
{
    static_assert(SlotMask != 0u && SlotMask <= ((1u << detail::ShadowSlotCount) - 1u), "COMMIT_SHADOW slot mask must be a non-zero 20-bit mask");
    return hal::detail::make_operation(TT_OP_COMMIT_SHADOW(SlotMask));
}

/** @brief Force-commit one or more 128-bit shadow CFG slots (COMMIT_SHADOW). */
template <std::uint32_t SlotMask>
inline __attribute__((always_inline)) void commit_shadow_slots()
{
    hal::detail::run_immediate<commit_shadow_slots_operation<SlotMask>()>();
}

/**
 * @brief Encode COMMIT_SHADOW for the 128-bit shadow slot(s) covered by a 4-word-aligned Raw anchor.
 *
 * @note Unconditionally copies all four 32-bit words of each selected 128-bit slot from shadow to live.
 */
template <auto Anchor>
inline constexpr hal::Operation commit_shadow_operation()
{
    constexpr Field F            = detail::word_anchor<Anchor>;
    constexpr std::uint32_t addr = F.addr32();
    constexpr bool aligned_128b  = F.shamt == 0u && (addr & 3u) == 0u && F.width >= 128u && (F.width % 128u) == 0u;
    static_assert(aligned_128b, "COMMIT_SHADOW commits full 128-bit (4-word) shadow slots; pass a 4-word-aligned 128-bit Raw anchor");
    if constexpr (!aligned_128b)
    {
        return hal::detail::make_operation(0u);
    }
    else
    {
        constexpr std::uint32_t mask = detail::shadow_slot_mask<F>();
        static_assert(mask != 0u, "COMMIT_SHADOW target lies in unshadowed GLOBAL CFG space (words 80..375)");
        if constexpr (mask == 0u)
        {
            return hal::detail::make_operation(0u);
        }
        else
        {
            return commit_shadow_slots_operation<mask>();
        }
    }
}

/** @brief Force-commit the 128-bit shadow slot(s) covered by a 4-word-aligned Raw anchor (COMMIT_SHADOW). */
template <auto Anchor>
inline __attribute__((always_inline)) void commit_shadow()
{
    hal::detail::run_immediate<commit_shadow_operation<Anchor>()>();
}

} // namespace hal::cfg
