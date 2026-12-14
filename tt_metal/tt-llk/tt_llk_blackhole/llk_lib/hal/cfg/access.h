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
#include "access_types.h"
#include "ckernel_ops.h"
#include "detail/mmio_read.h"
#include "detail/state_bank.h"
#include "detail/word_anchor.h"
#include "detail/write_backend.h"
#include "detail/write_operands.h"
#include "registers.h"

namespace hal::cfg
{

// Public operand factories and hardware-access entry points.
// F describes a field; S selects its register section. See Field for scope and bank terminology.
// Operand types and implementation helpers live under cfg/detail/.

/*************************************************************************************************
 * Operand factories
 ************************************************************************************************/

/**
 * @brief Construct an assignment to field F in section S: set<F, S>(value) for a runtime value,
 *        set<F, S, Value>() for a compile-time one.
 *
 * An alias of the operand type rather than a function, so an assignment instantiates no function: a constant
 * assignment is an empty object, and a runtime one is constructed from its value.
 *
 * @code
 * write<Access::TensixCfgUnit>(set<AluFormatSpecReg0::SrcA, Sec::S0>(src_a), set<AluAccCtrl::Fp32_enabled, Sec::S0, 1>());
 * @endcode
 *
 * @tparam F: Field descriptor selecting the bits to assign.
 * @tparam S: Register section; must be within F.count.
 * @tparam Value: Optional unshifted compile-time field value; must fit the field width.
 *         Without it, the runtime value passed in parentheses must fit the field width.
 */
template <const Field& F, Sec S, std::uint32_t... Value>
using set = typename detail::SetResult<F, S, Value...>::type;

/**
 * @brief Prepare a write from a Tensix GPR to the state-CFG register word identified by Anchor and S.
 *
 * The returned operation can be combined with @ref set assignments in one
 * @ref write call. Field grouping can span GPR transfers. The transfer occurs
 * when write() consumes the operation.
 *
 * @tparam Anchor: Field selecting the first destination word, or a field group whose Raw Field is used.
 *         The selected field must start at bit zero. If wider than one CFG word, it must cover the transfer.
 *         See @ref detail::word_anchor for selection rules and examples.
 * @tparam S: Register section; must be within the selected descriptor's count.
 * @tparam Size: Transfer width: GprTransferSize::Bits32 or GprTransferSize::Bits128; defaults to Bits32.
 * @tparam Completion: WRCFG completion policy; defaults to WrcfgCompletion::Deferred.
 * @tparam GprIndex: GPR index deduced from source.
 * @param source: Source GPR operand created with hal::gpr<Index>() or hal::gpr(index).
 */
template <
    const auto& Anchor,
    Sec S,
    GprTransferSize Size       = GprTransferSize::Bits32,
    WrcfgCompletion Completion = WrcfgCompletion::Deferred,
    std::uint32_t GprIndex>
inline constexpr auto from_gpr(const hal::Gpr<GprIndex> source)
{
    return GprWrite<detail::word_anchor<Anchor>, S, GprIndex, Size, Completion> {source};
}

/*************************************************************************************************
 * Read interface
 ************************************************************************************************/

/**
 * @brief Read a complete CFG register word through RISC MMIO.
 *
 * Anchor identifies the starting register word through a Field or a field group's
 * Raw descriptor. Return the complete word without applying the field's mask or shift.
 *
 * @tparam A: Access path; must be Access::MMIO.
 * @tparam Anchor: Field selecting the starting word, or a field group whose Raw Field is used.
 *         See @ref detail::word_anchor for selection rules and examples.
 * @tparam S: Register section; must be within the selected descriptor's count.
 * @tparam WordOffset: Offset from the starting word. Must stay within the bank and,
 *         for a descriptor wider than one CFG word, within the words that descriptor occupies.
 * @tparam Target: Thread-CFG bank: Current selects the issuing TRISC; BRISC requires
 *         an explicit T0, T1, or T2. Must be Current for state CFG.
 * @return The 32-bit state-CFG register word or zero-extended 16-bit thread-CFG register word.
 */
template <Access A, const auto& Anchor, Sec S, std::uint32_t WordOffset = 0, ThreadTarget Target = ThreadTarget::Current>
inline __attribute__((always_inline)) std::uint32_t read_word()
{
    constexpr const Field& F = detail::word_anchor<Anchor>;
    static_assert(A == Access::MMIO, "value-returning CFG reads require Access::MMIO");
    static_assert(hal::to_underlying(S) < F.count, "section index out of range for this register");
    static_assert(WordOffset < detail::anchor_word_limit(F, S), "CFG word offset extends past its anchor field");

    constexpr std::uint64_t addr       = std::uint64_t {F.addr32(S)} + WordOffset;
    constexpr std::uint32_t word_count = detail::cfg_word_count(F.scope);
    static_assert(addr < word_count, "CFG word offset crosses the selected bank");

    if constexpr (F.scope == RegisterScope::Thread)
    {
        return detail::read_thread_word_mmio<Target, addr>() & detail::ThreadCfgWordMask;
    }
    else
    {
        static_assert(Target == ThreadTarget::Current, "ThreadTarget applies only to thread CFG reads");
        return detail::read_state_word_mmio<addr>();
    }
}

/**
 * @brief Read field F in section S through RISC MMIO.
 *
 * @tparam A: Access path; must be Access::MMIO.
 * @tparam F: Field descriptor selecting the bits to read.
 * @tparam S: Register section; must be within F.count.
 * @tparam Target: Thread-CFG bank: Current selects the issuing TRISC; BRISC requires
 *         an explicit T0, T1, or T2. Must be Current for state CFG.
 *
 * @return The field value, shifted down to bit zero.
 */
template <Access A, const Field& F, Sec S, ThreadTarget Target = ThreadTarget::Current>
inline __attribute__((always_inline)) std::uint32_t read()
{
    return extract<F, S>(read_word<A, F, S, 0 /*WordOffset*/, Target>());
}

/**
 * @brief Transfer a complete 32-bit state-CFG register word into a Tensix GPR.
 *
 * RDCFG reads from the bank selected by the current thread's CFG_STATE_ID.
 * No field extraction is performed.
 * Use @ref extract to select a field from a register word held as a C++ value.
 *
 * @tparam A: Access path; must be Access::TensixCfgUnit.
 * @tparam F: Field descriptor identifying the source register word.
 * @tparam S: Register section; must be within F.count.
 * @tparam GprIndex: Compile-time GPR index deduced from hal::gpr<Index>().
 */
template <Access A, const Field& F, Sec S, std::uint32_t GprIndex>
inline __attribute__((always_inline)) void read(hal::Gpr<GprIndex>)
{
    static_assert(A == Access::TensixCfgUnit, "RDCFG requires Access::TensixCfgUnit");
    static_assert(GprIndex != hal::detail::DynamicGprIndex, "RDCFG requires a compile-time GPR index: use hal::gpr<Index>()");
    static_assert(GprIndex < hal::detail::GprCount, "RDCFG GPR index must be in [0, 63]");
    static_assert(F.scope == RegisterScope::State, "RDCFG cannot read thread CFG (SETC16) fields");
    static_assert(F.width <= 32, "field wider than 32b cannot be selected through a single CFG word");
    static_assert(hal::to_underlying(S) < F.count, "section index out of range for this register");
    static_assert(F.shamt(S) + F.width <= 32, "field crosses a CFG word boundary");
    static_assert(F.addr32(S) < detail::StateCfgWordCount, "CFG read source lies outside the state bank");

    TTI_RDCFG(GprIndex, F.addr32(S));
}

/*************************************************************************************************
 * Write interface
 ************************************************************************************************/

namespace detail
{
/** @brief Return the largest value a field of the given width holds; widths of 32 or more hold any 32-bit value. */
constexpr std::uint32_t max_field_value(const std::uint32_t width)
{
    return width >= 32 ? 0xffffffffu : ((std::uint32_t {1} << width) - 1u);
}
} // namespace detail

/**
 * @brief Write a runtime value to field F in the selected register section S.
 *
 * Access::TensixCfgUnit uses TT instructions for this overload.
 *
 * @tparam A: Access path: Access::MMIO or Access::TensixCfgUnit.
 * @tparam F: Field descriptor selecting the bits to write.
 * @tparam S: Register section; must be within F.count.
 * @param value: Field value, before shifting to its bit position; must fit the field width.
 *
 * @note MMIO writes support only state CFG. For thread scope, Access::TensixCfgUnit
 *       uses SETC16 to replace the complete 16-bit register word. Other fields are
 *       not preserved; use grouped assignments to write several fields together.
 */
template <Access A, const Field& F, Sec S>
inline __attribute__((always_inline)) void write(const std::uint32_t value)
{
    static_assert(A == Access::MMIO || A == Access::TensixCfgUnit, "value-backed cfg::write requires Access::MMIO or Access::TensixCfgUnit");
    static_assert(F.width <= 32, "field wider than 32b cannot be written through a single value");
    static_assert(hal::to_underlying(S) < F.count, "section index out of range for this register");

    constexpr std::uint32_t cfg_word_addr = F.addr32(S);
    constexpr std::uint32_t shamt         = F.shamt(S);
    constexpr std::uint32_t mask          = F.mask(S);
    LLK_ASSERT(value <= detail::max_field_value(F.width), "value exceeds field width");

    if constexpr (A == Access::MMIO)
    {
        static_assert(F.scope == RegisterScope::State, "RISC writes target state CFG; use Access::TensixCfgUnit for thread CFG");
        volatile std::uint32_t* tt_reg_ptr cfg = detail::state_cfg_bank();
        const std::uint32_t data               = (value << shamt) & mask;
        if constexpr (mask == 0xffffffffu)
        {
            cfg[cfg_word_addr] = data;
        }
        else
        {
            // Not atomic against the other RISCs sharing the word.
            const std::uint32_t old_value = cfg[cfg_word_addr];
            cfg[cfg_word_addr]            = (old_value & ~mask) | data;
        }
    }
    else // Access::TensixCfgUnit
    {
        if constexpr (F.scope == RegisterScope::Thread)
        {
            static_assert((mask & ~detail::ThreadCfgWordMask) == 0u, "thread CFG field must lie in the low 16 bits of its word");
            // The value is checked against the field width above, so it reaches SETC16 unmasked, as in production.
            TT_SETC16(cfg_word_addr, value << shamt);
        }
        else
        {
            static_assert(
                cfg_word_addr != STATE_RESET_EN_ADDR32, "RMWCIB writes to the state-reset register are ignored by hardware; use Access::MMIO or from_gpr");
            // One RMWCIB per byte the field touches, low to high, each byte taken from the unshifted value.
            if constexpr ((mask & 0x000000ffu) != 0u)
            {
                TT_RMWCIB0((mask >> 0) & 0xffu, detail::value_byte(value, 0, shamt), cfg_word_addr);
            }
            if constexpr ((mask & 0x0000ff00u) != 0u)
            {
                TT_RMWCIB1((mask >> 8) & 0xffu, detail::value_byte(value, 8, shamt), cfg_word_addr);
            }
            if constexpr ((mask & 0x00ff0000u) != 0u)
            {
                TT_RMWCIB2((mask >> 16) & 0xffu, detail::value_byte(value, 16, shamt), cfg_word_addr);
            }
            if constexpr ((mask & 0xff000000u) != 0u)
            {
                TT_RMWCIB3((mask >> 24) & 0xffu, detail::value_byte(value, 24, shamt), cfg_word_addr);
            }
        }
    }
}

/**
 * @brief Write a complete prepacked thread-CFG word using immediate SETC16.
 *
 * Both section and value must become compile-time constants through inlining.
 * The field identifies the destination word. Its width does not limit the prepacked value.
 *
 * @tparam A: Access path; must be Access::TensixCfgUnit.
 * @tparam F: Thread-CFG field identifying the destination word; must start at bit zero.
 * @param section: Section index; must be smaller than F.count.
 * @param value: Complete 16-bit register word, already packed into its bit positions.
 */
template <Access A, const Field& F>
inline __attribute__((always_inline)) void write(const std::uint32_t section, const std::uint32_t value)
{
    static_assert(A == Access::TensixCfgUnit, "constant-propagated thread CFG writes require Access::TensixCfgUnit");
    static_assert(F.scope == RegisterScope::Thread, "SETC16 targets thread CFG only");
    static_assert(F.shamt(Sec::S0) == 0, "prepacked thread CFG anchor must begin at bit zero");

    LLK_ASSERT(section < F.count, "section index out of range for this register");
    LLK_ASSERT(value <= detail::ThreadCfgWordMask, "prepacked thread CFG value exceeds 16 bits");
    TTI_SETC16(F.addr32(static_cast<Sec>(section)), value);
}

/**
 * @brief Write a compile-time value to field F in section S using immediate Tensix instructions.
 *
 * @tparam A: Access path; must be Access::TensixCfgUnit.
 * @tparam F: Field descriptor selecting the bits to write.
 * @tparam S: Register section; must be within F.count.
 * @tparam Value: Field value, before shifting to its bit position; must fit the field width.
 *
 * @note State CFG uses RMWCIB only for register word bytes covered by the field mask.
 *       Thread CFG uses SETC16 to replace the complete 16-bit register word;
 *       other fields are not preserved.
 */
template <Access A, const Field& F, Sec S, std::uint32_t Value>
inline __attribute__((always_inline)) void write()
{
    static_assert(A == Access::TensixCfgUnit, "compile-time instruction emission requires Access::TensixCfgUnit");
    static_assert(F.width <= 32, "field wider than 32b cannot be written through a single value");
    static_assert(hal::to_underlying(S) < F.count, "section index out of range for this register");
    static_assert(Value <= ((std::uint64_t {1} << F.width) - 1u), "value exceeds field width");

    constexpr std::uint32_t cfg_word_addr = F.addr32(S);
    constexpr std::uint32_t mask          = F.mask(S);
    constexpr std::uint32_t data          = Value << F.shamt(S);
    if constexpr (F.scope == RegisterScope::Thread)
    {
        TTI_SETC16(cfg_word_addr, data & detail::ThreadCfgWordMask);
    }
    else
    {
        static_assert(
            cfg_word_addr != STATE_RESET_EN_ADDR32, "RMWCIB writes to the state-reset register are ignored by hardware; use Access::MMIO or from_gpr");
        if constexpr ((mask & 0x000000ffu) != 0u)
        {
            TTI_RMWCIB0((mask >> 0) & 0xffu, (data >> 0) & 0xffu, cfg_word_addr);
        }
        if constexpr ((mask & 0x0000ff00u) != 0u)
        {
            TTI_RMWCIB1((mask >> 8) & 0xffu, (data >> 8) & 0xffu, cfg_word_addr);
        }
        if constexpr ((mask & 0x00ff0000u) != 0u)
        {
            TTI_RMWCIB2((mask >> 16) & 0xffu, (data >> 16) & 0xffu, cfg_word_addr);
        }
        if constexpr ((mask & 0xff000000u) != 0u)
        {
            TTI_RMWCIB3((mask >> 24) & 0xffu, (data >> 24) & 0xffu, cfg_word_addr);
        }
    }
}

/**
 * @brief Group field assignments across one write batch and emit GPR transfers.
 *
 * Assignments with the same CFG scope and register word address are combined
 * across the entire call, including assignments separated by @ref from_gpr.
 * Field groups and individual GPR transfers are emitted in first-occurrence order.
 * With Access::TensixCfgUnit, state-CFG groups use TTI instructions for bytes
 * containing only compile-time values and TT instructions for bytes containing runtime values.
 * Thread-CFG groups use TTI instructions only when all assignments are compile-time constants.
 * Overlapping destination bits or GPR spans fail compilation. Use separate calls
 * when hardware programming order matters.
 *
 * @note Combining assignments saves instructions only when they share a register
 *       word; assignments to different words gain nothing from sharing one call.
 *
 * @code
 * write<Access::TensixCfgUnit>(
 *     set<AluFormatSpecReg0::SrcA, Sec::S0>(src_a),
 *     set<AluFormatSpecReg1::SrcB, Sec::S0>(src_b),
 *     set<AluAccCtrl::Fp32_enabled, Sec::S0>(fp32));
 * @endcode
 *
 * @tparam A: Access path: Access::MMIO or Access::TensixCfgUnit; from_gpr requires Access::TensixCfgUnit.
 * @tparam First: First operation type returned by @ref set or @ref from_gpr.
 * @tparam Rest: Remaining operation types.
 * @param first: First write operation.
 * @param rest: Remaining write operations.
 */
template <
    Access A,
    typename First,
    typename... Rest,
    std::enable_if_t<detail::is_write_operation_v<First> && (detail::is_write_operation_v<Rest> && ...), int> = 0>
inline __attribute__((always_inline)) void write(const First& first, const Rest&... rest)
{
    // Validate and plan here rather than in a helper: each batch-level function is named after every operand type.
    constexpr auto& plan = detail::write_plan_v<First, Rest...>;
    if constexpr (detail::is_field_assignment_v<First> && (detail::is_field_assignment_v<Rest> && ...))
    {
        static_assert(A == Access::MMIO || A == Access::TensixCfgUnit, "field-assignment CFG writes require Access::MMIO or Access::TensixCfgUnit");
        static_assert(plan.disjoint, "overlapping CFG field assignments in one physical word");
    }
    else
    {
        static_assert(A == Access::TensixCfgUnit, "heterogeneous cfg::write supports Access::TensixCfgUnit only");
        static_assert(plan.disjoint, "overlapping field assignments or GPR destination spans in cfg::write");
    }

    volatile std::uint32_t* tt_reg_ptr cfg = nullptr;
    if constexpr (A == Access::MMIO)
    {
        static_assert(
            (First::scope == RegisterScope::State) && ((Rest::scope == RegisterScope::State) && ...), "Access::MMIO cannot write thread CFG assignments");
        cfg = detail::state_cfg_bank();
    }
    if constexpr (plan.runtime_count == 0)
    {
        static_assert(
            A != Access::TensixCfgUnit || !plan.rmw_state_reset,
            "RMWCIB writes to the state-reset register are ignored by hardware; use Access::MMIO or from_gpr");
        detail::write_constant_groups<A, plan>(cfg, std::make_index_sequence<plan.group_count> {}, std::make_index_sequence<plan.immediate_count> {});
    }
    else
    {
        detail::write_planned_operations<A, plan>(
            cfg,
            std::make_index_sequence<plan.field_count> {},
            std::make_index_sequence<plan.gpr_count> {},
            std::make_index_sequence<plan.group_count> {},
            first,
            rest...);
    }
}

/**
 * @brief Transfer one or four GPR words to complete state-CFG register words.
 *
 * @tparam A: Access path; must be Access::TensixCfgUnit.
 * @tparam Anchor: Field selecting the first destination word, or a field group whose Raw Field is used.
 *         The selected field must start at bit zero. If wider than one CFG word, it must cover the transfer.
 *         See @ref detail::word_anchor for selection rules and examples.
 * @tparam S: Register section; must be within the selected descriptor's count.
 * @tparam Size: Transfer width: GprTransferSize::Bits32 or GprTransferSize::Bits128; defaults to Bits32.
 * @tparam Completion: WRCFG completion policy; defaults to WrcfgCompletion::Deferred.
 * @tparam GprIndex: GPR index deduced from source.
 * @param source: Source GPR operand created with hal::gpr<Index>() or hal::gpr(index).
 * @note Emits WRCFG and its requested completion NOP. Access::TensixScalarUnit
 *       is unsupported because Blackhole does not handle REG2FLOP properly.
 */
template <
    Access A,
    const auto& Anchor,
    Sec S,
    GprTransferSize Size       = GprTransferSize::Bits32,
    WrcfgCompletion Completion = WrcfgCompletion::Deferred,
    std::uint32_t GprIndex>
inline __attribute__((always_inline)) void write(const hal::Gpr<GprIndex> source)
{
    static_assert(A != Access::TensixScalarUnit, "Blackhole does not handle REG2FLOP properly. Use Access::TensixCfgUnit (WRCFG)");
    static_assert(A == Access::TensixCfgUnit, "GPR-backed cfg::write requires Access::TensixCfgUnit");

    // GprWrite checks the destination, the index range and the 128-bit alignment.
    constexpr std::uint32_t cfg_word_addr = GprWrite<detail::word_anchor<Anchor>, S, GprIndex, Size, Completion>::addr;
    constexpr std::uint32_t wr128b        = Size == GprTransferSize::Bits128 ? ckernel::p_cfg::WRCFG_128b : ckernel::p_cfg::WRCFG_32b;
    if constexpr (GprIndex == hal::detail::DynamicGprIndex)
    {
        LLK_ASSERT(source.index < hal::detail::GprCount, "WRCFG GPR index must be in [0, 63]");
        if constexpr (Size == GprTransferSize::Bits128)
        {
            LLK_ASSERT((source.index & 0x3u) == 0u, "128-bit WRCFG source GPR must be four-word aligned");
        }
        TT_WRCFG(source.index, wr128b, cfg_word_addr);
    }
    else
    {
        TTI_WRCFG(GprIndex, wr128b, cfg_word_addr);
    }
    if constexpr (Completion == WrcfgCompletion::Wait)
    {
        TTI_NOP;
    }
}

/**
 * @brief Write Count consecutive state-CFG register words from a std::array through MMIO.
 *
 * @code
 * write<Access::MMIO, Thcon[Reg0].TileDescriptor, Sec::S0, TILE_DESC_SIZE>(descriptor_words);
 * @endcode
 *
 * @tparam A: Access path; must be Access::MMIO.
 * @tparam Anchor: Field selecting the first destination word, or a field group whose Raw Field is used.
 *         See @ref detail::word_anchor for selection rules and examples.
 * @tparam S: Register section; must be within the selected descriptor's count.
 * @tparam Count: Number of register words to write; must fit the source array and destination bank.
 *         If the selected descriptor is wider than one CFG word, it must also cover all Count words.
 * @tparam ArrayCount: Source array length, deduced from values.
 * @param values: Complete 32-bit register word values; the field's mask and bit position are ignored.
 */
template <Access A, const auto& Anchor, Sec S, std::uint32_t Count, std::size_t ArrayCount>
inline __attribute__((always_inline)) void write(const std::array<std::uint32_t, ArrayCount>& values)
{
    static_assert(A == Access::MMIO, "array writes require Access::MMIO");
    constexpr const Field& F = detail::word_anchor<Anchor>;
    static_assert(F.scope == RegisterScope::State, "RISC writes target state CFG");
    static_assert(hal::to_underlying(S) < F.count, "section index out of range for this register");
    static_assert(Count <= ArrayCount, "CFG word count exceeds source array");

    constexpr std::uint32_t addr = F.addr32(S);
    static_assert(addr < detail::StateCfgWordCount, "CFG array write starts outside the state bank");
    static_assert(Count <= detail::StateCfgWordCount - addr, "CFG array write crosses the end of the state bank");
    static_assert(Count <= detail::anchor_word_limit(F, S), "CFG array write extends past its anchor field");

    volatile std::uint32_t* tt_reg_ptr cfg = detail::state_cfg_bank();
    // Up to this many words GCC fully unrolls the copy anyway; doing it here keeps it from being unrolled only after
    // inlining, where the leftover loop skews the caller's register allocation. Larger copies stay a loop.
    constexpr std::uint32_t StraightLineWordLimit = 16;
    if constexpr (Count <= StraightLineWordLimit)
    {
        detail::write_words_mmio(cfg + addr, values, std::make_index_sequence<Count> {});
    }
    else
    {
        for (std::uint32_t i = 0; i < Count; ++i)
        {
            cfg[addr + i] = values[i];
        }
    }
}

/*************************************************************************************************
 * State-CFG bank
 ************************************************************************************************/

namespace detail
{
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

// Increasing, with the same distance between every pair of neighbours.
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

/**
 * @brief The state-CFG bank that RISC MMIO accesses target, looked up once.
 *
 * write<Access::MMIO> and read<Access::MMIO> look the bank up on every call. A function that makes several
 * MMIO accesses, or makes them after a wait, takes the bank once with @ref state_bank and accesses fields
 * through it, as production does with get_cfg_pointer().
 *
 * @code
 * const StateBank bank = state_bank();
 * wait_for_next_context(2);
 * if (context == 0)
 * {
 *     bank.write<Unpacker[0].Cntx[0].Base, Sec::S0>(address);
 * }
 * else
 * {
 *     bank.write<Unpacker[0].Cntx[1].Base, Sec::S0>(address);
 * }
 * @endcode
 *
 * @ref write_indexed is the same branch for a runtime context, written once for evenly spaced copies of one register.
 *
 * @note The bank follows ckernel::cfg_state_id when @ref state_bank is called; take it again after changing the state ID.
 */
class StateBank
{
public:
    /**
     * @brief Write a runtime value to state-CFG field F in section S through RISC MMIO.
     *
     * @tparam F: State-CFG field descriptor selecting the bits to write.
     * @tparam S: Register section; must be within F.count.
     * @param value: Field value, before shifting to its bit position; must fit the field width.
     * @note A field narrower than its word is a non-atomic read/modify/write of that word.
     */
    template <const Field& F, Sec S>
    inline __attribute__((always_inline)) void write(const std::uint32_t value) const
    {
        static_assert(F.scope == RegisterScope::State, "RISC writes target state CFG; use Access::TensixCfgUnit for thread CFG");
        static_assert(F.width <= 32, "field wider than 32b cannot be written through a single value");
        static_assert(hal::to_underlying(S) < F.count, "section index out of range for this register");

        LLK_ASSERT(value <= detail::max_field_value(F.width), "value exceeds field width");
        constexpr std::uint32_t cfg_word_addr = F.addr32(S);
        constexpr std::uint32_t mask          = F.mask(S);
        const std::uint32_t data              = (value << F.shamt(S)) & mask;
        if constexpr (mask == 0xffffffffu)
        {
            words_[cfg_word_addr] = data;
        }
        else
        {
            // Not atomic against the other RISCs sharing the word.
            const std::uint32_t old_value = words_[cfg_word_addr];
            words_[cfg_word_addr]         = (old_value & ~mask) | data;
        }
    }

    /**
     * @brief Write a runtime value to the field that a runtime index selects from a list of state-CFG fields.
     *
     * Use this when the same kind of register exists once per hardware context and the context is known only at
     * run time, for example the unpacker base address of the active unpack config context:
     *
     * @code
     * const StateBank bank = state_bank();
     * wait_for_next_context(2);
     * bank.write_indexed<Sec::S0, Unpacker[0].Cntx[0].Base, Unpacker[0].Cntx[1].Base>(unp_cfg_context, address);
     * @endcode
     *
     * It branches on index to a constant-address store per field, as production does
     * (`if (context == 0) cfg[reg0] = value; else cfg[reg1] = value;`). In a tile loop that alternates the context,
     * GCC then splits the loop into one straight-line copy per context; a branchless indexed store keeps the loop
     * whole and adds RISC instructions and taken branches on every tile (+6 cycles a tile in unpack tilize).
     *
     * When to use which form:
     * - The field is known at compile time: @ref write.
     * - One of a few fields is chosen at run time and they are evenly spaced copies of one register (per-context
     *   base addresses): write_indexed.
     * - The candidates are not evenly spaced or not the same shape: branch between @ref write calls.
     * - A compile-time index: @ref write with that field; write_indexed would only add the runtime check.
     *
     * @tparam S: Register section, the same for every field; must be within each field's count.
     * @tparam Fields: Candidate state-CFG fields, in index order. At least two; same width and bit position, and
     *         consecutive fields the same number of words apart.
     * @param index: Which field to write, in [0, number of Fields).
     * @param value: Field value, before shifting to its bit position; must fit the field width.
     * @note A field narrower than its word is a non-atomic read/modify/write of that word.
     */
    template <Sec S, const Field&... Fields>
    inline __attribute__((always_inline)) void write_indexed(const std::uint32_t index, const std::uint32_t value) const
    {
        constexpr std::size_t count = sizeof...(Fields);
        static_assert(count >= 2, "write_indexed selects between at least two fields; use write for one");
        static_assert(((Fields.scope == RegisterScope::State) && ...), "RISC writes target state CFG; use Access::TensixCfgUnit for thread CFG");
        static_assert(((hal::to_underlying(S) < Fields.count) && ...), "section index out of range for this register");
        static_assert(((Fields.width <= 32) && ...), "field wider than 32b cannot be written through a single value");

        constexpr std::array<std::uint32_t, count> words {Fields.addr32(S)...};
        constexpr std::array<std::uint32_t, count> shifts {Fields.shamt(S)...};
        constexpr std::array<std::uint32_t, count> widths {Fields.width...};
        static_assert(detail::all_equal(shifts) && detail::all_equal(widths), "write_indexed fields must have the same width and bit position");
        static_assert(detail::is_evenly_spaced(words), "write_indexed fields must be evenly spaced, increasing words; branch between write calls otherwise");

        LLK_ASSERT(index < count, "write_indexed index out of range");
        LLK_ASSERT(value <= detail::max_field_value(widths[0]), "value exceeds field width");

        write_selected<S, 0, Fields...>(index, value);
    }

    /**
     * @brief Read state-CFG field F in section S through RISC MMIO.
     *
     * @tparam F: State-CFG field descriptor selecting the bits to read.
     * @tparam S: Register section; must be within F.count.
     * @return The field value, shifted down to bit zero.
     */
    template <const Field& F, Sec S>
    inline __attribute__((always_inline)) std::uint32_t read() const
    {
        static_assert(F.scope == RegisterScope::State, "the state bank holds state CFG only; read thread CFG with read<Access::MMIO>");
        return extract<F, S>(words_[F.addr32(S)]);
    }

private:
    // The last field takes every index the earlier ones did not match: write_indexed checks index < count.
    template <Sec S, std::uint32_t Index, const Field& F, const Field&... Rest>
    inline __attribute__((always_inline)) void write_selected(const std::uint32_t index, const std::uint32_t value) const
    {
        if constexpr (sizeof...(Rest) == 0)
        {
            write<F, S>(value);
        }
        else if (index == Index)
        {
            write<F, S>(value);
        }
        else
        {
            write_selected<S, Index + 1, Rest...>(index, value);
        }
    }

    explicit StateBank(volatile std::uint32_t tt_reg_ptr* words) : words_(words)
    {
    }

    volatile std::uint32_t tt_reg_ptr* words_;

    friend StateBank state_bank();
};

/**
 * @brief Return the state-CFG bank that RISC MMIO accesses currently target.
 *
 * @return The bank selected by ckernel::cfg_state_id.
 */
inline __attribute__((always_inline)) StateBank state_bank()
{
    return StateBank {detail::state_cfg_bank()};
}

/*************************************************************************************************
 * In-order arithmetic
 ************************************************************************************************/

/**
 * @brief Add a Scratch::val section to a whole state-CFG word, in order with Tensix instructions (CFGSHIFTMASK).
 *
 * @tparam Anchor: Whole-word state-CFG field, or a field group whose Raw Field is used.
 * @tparam S: Register section.
 * @tparam Scratch: Scratch::val section to add.
 * @tparam Completion: Wait appends a NOP for a next instruction that reads the word; defaults to Deferred.
 */
template <const auto& Anchor, Sec S, ScratchSec Scratch, WrcfgCompletion Completion = WrcfgCompletion::Deferred>
inline __attribute__((always_inline)) void add_scratch()
{
    constexpr const Field& F = detail::word_anchor<Anchor>;
    static_assert(F.scope == RegisterScope::State, "add_scratch requires a state-CFG destination");
    static_assert(hal::to_underlying(S) < F.count, "section index out of range for this register");
    static_assert(F.shamt(S) == 0 && F.mask(S) == 0xffffffffu, "add_scratch requires a field covering a whole 32-bit CFG word");
    static_assert(F.addr32(S) < detail::StateCfgWordCount, "CFG write destination lies outside its register scope");

    TTI_CFGSHIFTMASK(
        1 /*disable_mask_on_old_val*/, 0b011 /*operation: add*/, 31 /*mask_width*/, 0 /*right_cshift_amt*/, hal::to_underlying(Scratch), F.addr32(S));
    if constexpr (Completion == WrcfgCompletion::Wait)
    {
        TTI_NOP;
    }
}

} // namespace hal::cfg
