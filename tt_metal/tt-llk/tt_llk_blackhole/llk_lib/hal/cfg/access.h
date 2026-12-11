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
#include "../utils/issue.h"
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
 * @brief Construct an assignment of a runtime value to field F in section S.
 *
 * @tparam F: Field descriptor selecting the bits to assign.
 * @tparam S: Register section; must be within F.count.
 * @param value: Unshifted field value; must fit the field width.
 */
template <const Field& F, Sec S>
inline constexpr FieldAssignment<F, S> set(const std::uint32_t value)
{
    return {value};
}

/**
 * @brief Construct an assignment of a compile-time value to field F in section S.
 *
 * @tparam F: Field descriptor selecting the bits to assign.
 * @tparam S: Register section; must be within F.count.
 * @tparam Value: Unshifted field value; must fit the field width.
 */
template <const Field& F, Sec S, std::uint32_t Value>
inline constexpr ConstantFieldAssignment<F, S, Value> set()
{
    return {};
}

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

    HAL_TTI_RDCFG(GprIndex, F.addr32(S));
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
    LLK_ASSERT(value <= detail::max_field_value(F.width), "value exceeds field width");

    if constexpr (A == Access::MMIO)
    {
        static_assert(F.scope == RegisterScope::State, "RISC writes target state CFG; use Access::TensixCfgUnit for thread CFG");
        detail::write_word<A, F.scope, cfg_word_addr, F.shamt(S), F.mask(S)>(value, detail::state_cfg_bank());
    }
    else // Access::TensixCfgUnit
    {
        if constexpr (F.scope == RegisterScope::Thread)
        {
            static_assert((F.mask(S) & ~detail::ThreadCfgWordMask) == 0u, "thread CFG field must lie in the low 16 bits of its word");
            // The value is checked against the field width above, so it reaches SETC16 unmasked, as in production.
            HAL_TT_SETC16(cfg_word_addr, value << F.shamt(S));
        }
        else
        {
            detail::rmw_write_word<cfg_word_addr, F.shamt(S), F.mask(S)>(value);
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

    detail::write_thread_word<F>(section, value);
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

    detail::write_word<F.scope, F.addr32(S), F.mask(S), Value << F.shamt(S)>();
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
    detail::write_planned_operations<A, plan>(
        cfg, std::make_index_sequence<plan.runtime_count> {}, std::make_index_sequence<plan.group_count> {}, first, rest...);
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
    detail::write_gpr<A>(from_gpr<Anchor, S, Size, Completion>(source));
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
    detail::write_array_mmio<detail::word_anchor<Anchor>, S, Count>(detail::state_cfg_bank(), values);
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
 * When the context is a runtime value and the per-context registers are evenly spaced copies of one register, use
 * @ref write_indexed instead of the branch: it stores without branching, which keeps the address computation out
 * of tile loops.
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
        detail::write_word<Access::MMIO, F.scope, F.addr32(S), F.shamt(S), F.mask(S)>(value, words_);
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
     * It issues one store, at the first field's word plus index times the spacing between the fields, with no branch.
     * Production writes these registers the same way (`cfg[context == 0 ? reg0 : reg1] = value`). Inside a tile
     * loop this keeps the bank lookup and the address computation out of the loop, which a branch between two
     * @ref write calls does not: the branch costs code size in every kernel that inlines the loop.
     *
     * When to use which form:
     * - The field is known at compile time: @ref write.
     * - One of a few fields is chosen at run time and they are evenly spaced copies of one register (per-context
     *   base addresses): write_indexed.
     * - The candidates are not evenly spaced or not the same shape: branch between @ref write calls. That case
     *   fails to compile here rather than silently writing the wrong word.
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
        constexpr std::array<std::uint32_t, count> masks {Fields.mask(S)...};
        static_assert(detail::all_equal(shifts) && detail::all_equal(widths), "write_indexed fields must have the same width and bit position");
        static_assert(detail::is_evenly_spaced(words), "write_indexed fields must be evenly spaced, increasing words; branch between write calls otherwise");

        constexpr std::uint32_t stride = words[1] - words[0];
        LLK_ASSERT(index < count, "write_indexed index out of range");
        LLK_ASSERT(value <= detail::max_field_value(widths[0]), "value exceeds field width");

        // Offset the bank as an integer, then store at the first field's constant word: GCC can then keep the bank and
        // offset computation out of a caller's loop, which an indexed pointer store (words_[words[0] + index * stride]) prevents.
        volatile std::uint32_t tt_reg_ptr* selected =
            reinterpret_cast<volatile std::uint32_t tt_reg_ptr*>(reinterpret_cast<std::uintptr_t>(words_) + index * stride * sizeof(std::uint32_t));
        detail::write_word<Access::MMIO, RegisterScope::State, words[0], shifts[0], masks[0]>(value, selected);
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
        HAL_TTI_NOP;
    }
}

} // namespace hal::cfg
