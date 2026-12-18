// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "ckernel_ops.h"
#include "nop.h"
#include "sequence.h"
#include "sync.h"
#include "t6_mop_config_map.h"
#include "tt_t6_trisc_map.h"
#include "utils/helpers.h"
#include "utils/operation.h"
#include "utils/validate.h"

namespace hal::mop
{

/**
 * @brief Select a MOP Expander template.
 */
enum class MopTemplate : std::uint8_t
{
    Template0,
    Template1
};

/**
 * @brief Select a MOP configuration bank in software-controlled bank mode (MOP_CONFIG.sw_control = 1).
 *
 * Encodes directly into bit 22 of MOP when software-controlled bank selection is active.
 */
enum class Bank : std::uint8_t
{
    Bank0 = 0,
    Bank1 = 1
};

/**
 * @brief Select bank handoff behavior in hardware automatic-handoff mode (MOP_CONFIG.sw_control = 0).
 *
 * Encodes directly into bit 22 of MOP when hardware automatic double-buffering is active:
 * Keep retains the active bank for subsequent MOPs; Release marks the last MOP on the active bank
 * so hardware swaps to the other bank and frees the current bank upon completion.
 */
enum class BankAction : std::uint8_t
{
    Keep    = 0,
    Release = 1
};

namespace detail
{
// Register loop-count width, derived from the MOP config register map (LOOP0_LEN / LOOP1_LEN).
inline constexpr std::uint32_t REGISTER_LOOP_COUNT_WIDTH = MOP_CONFIG_REGS__LOOP_LENGTH__LENGTH_bw;

// Hardware MOP config bank geometry and MOP_CONFIG control bits.
inline constexpr std::uint32_t BANK_STRIDE_BYTES     = offsetof(mop_config_regs_t, BANK1_LOOP0_LEN) - offsetof(mop_config_regs_t, BANK0_LOOP0_LEN);
inline constexpr std::uint32_t MOP_CONFIG_OFFSET     = offsetof(mop_config_regs_t, MOP_CONFIG);
inline constexpr std::uint32_t MOP_CONFIG_HW_COMMIT  = MOP_CONFIG_REGS__CONFIG__CFG_DONE_bm;
inline constexpr std::uint32_t MOP_CONFIG_SW_CONTROL = MOP_CONFIG_REGS__CONFIG__SW_CONTROL_bm;

constexpr std::uint32_t bank_word_index(const std::size_t bank0_field_offset)
{
    return static_cast<std::uint32_t>((bank0_field_offset - offsetof(mop_config_regs_t, BANK0_LOOP0_LEN)) / sizeof(std::uint32_t));
}

// MopCfg bank word indices, derived from mop_config_regs_t.
inline constexpr std::uint32_t OUTER_COUNT_WORD = bank_word_index(offsetof(mop_config_regs_t, BANK0_LOOP0_LEN));
inline constexpr std::uint32_t INNER_COUNT_WORD = bank_word_index(offsetof(mop_config_regs_t, BANK0_LOOP1_LEN));
inline constexpr std::uint32_t START_OP_WORD    = bank_word_index(offsetof(mop_config_regs_t, BANK0_LOOP_START_INSTR0));
inline constexpr std::uint32_t END_OP0_WORD     = bank_word_index(offsetof(mop_config_regs_t, BANK0_LOOP_END_INSTR0));
inline constexpr std::uint32_t END_OP1_WORD     = bank_word_index(offsetof(mop_config_regs_t, BANK0_LOOP_END_INSTR1));
inline constexpr std::uint32_t LOOP_OP0_WORD    = bank_word_index(offsetof(mop_config_regs_t, BANK0_LOOP_INSTR0));
inline constexpr std::uint32_t LOOP_OP1_WORD    = bank_word_index(offsetof(mop_config_regs_t, BANK0_LOOP_INSTR1));
inline constexpr std::uint32_t LOOP0_LAST_WORD  = bank_word_index(offsetof(mop_config_regs_t, BANK0_LOOP0_LAST_INSTR));
inline constexpr std::uint32_t LOOP1_LAST_WORD  = bank_word_index(offsetof(mop_config_regs_t, BANK0_LOOP1_LAST_INSTR));

constexpr bool fits_in_bits(const std::uint32_t value, const std::uint32_t width)
{
    return (value >> width) == 0u;
}

template <Bank Selected>
constexpr std::uint32_t bank_bit()
{
    static_assert(Selected == Bank::Bank0 || Selected == Bank::Bank1, "MOP bank must be Bank0 or Bank1");
    return hal::to_underlying(Selected);
}

template <BankAction Action>
constexpr std::uint32_t bank_bit()
{
    static_assert(Action == BankAction::Keep || Action == BankAction::Release, "MOP bank action must be Keep or Release");
    return hal::to_underlying(Action);
}

constexpr bool is_nop(const Operation instruction)
{
    return (instruction.word >> 24) == (TT_OP_NOP >> 24);
}

constexpr bool is_valid_register_count(const std::uint32_t count)
{
    return count != 0u && fits_in_bits(count, REGISTER_LOOP_COUNT_WIDTH);
}

template <Bank Selected>
inline __attribute__((always_inline)) volatile std::uint32_t *bank_words_ptr()
{
    constexpr auto base = MOP_CFG_BASE + bank_bit<Selected>() * BANK_STRIDE_BYTES;
    return reinterpret_cast<volatile std::uint32_t *>(base);
}

inline __attribute__((always_inline)) volatile std::uint32_t *mop_config_ptr()
{
    return reinterpret_cast<volatile std::uint32_t *>(MOP_CFG_BASE + MOP_CONFIG_OFFSET);
}

template <bool HasA123, bool HasB>
struct Template0Plan
{
    static constexpr MopTemplate tmpl = MopTemplate::Template0;
};

template <std::uint32_t Outer, std::uint32_t Inner, bool HasEndOp>
struct Template1Plan
{
    static constexpr MopTemplate tmpl = MopTemplate::Template1;
};
} // namespace detail

/**
 * @brief Hold a complete MOP Expander configuration built by @ref foreach_mask_bit or @ref outer.
 *
 * @tparam Plan: Compile-time shape that selects which MopCfg words @ref program writes.
 * @note Spell the type as `mop::cfg`; class template argument deduction recovers the plan.
 */
template <typename Plan>
struct cfg;

template <Bank Selected = Bank::Bank0, typename Plan>
inline __attribute__((always_inline)) auto program(const cfg<Plan> &config);

template <typename Plan>
inline __attribute__((always_inline)) auto program_queued(const cfg<Plan> &config);

// ---------------- Template 0 ----------------

/**
 * @brief Hold the ops issued for a clear mask bit.
 *
 * @tparam HasA123: Whether InsnA1-3 are issued after InsnA0.
 * @tparam HasB: Whether InsnB is issued last.
 */
template <bool HasA123, bool HasB>
struct IfClear
{
    Operation a0;
    Operation a1;
    Operation a2;
    Operation a3;
    Operation b = nop::operation::thread();
};

/**
 * @brief Hold the ops issued for a set mask bit.
 *
 * @tparam HasSkipB: Whether SkipB is issued after SkipA0.
 */
template <bool HasSkipB>
struct Otherwise
{
    Operation skip_a0;
    Operation skip_b;
};

/**
 * @brief Describe the ops issued, in order, for a clear mask bit.
 *
 * The instruction count selects the shape: 1 = {a0}, 2 = {a0, b}, 4 = {a0, a1, a2, a3},
 * 5 = {a0, a1, a2, a3, b}.
 *
 * @param a0: First op of every clear-bit iteration (InsnA0).
 * @param rest: Remaining encoded instructions, InsnA1-3 and/or InsnB.
 * @note The expander issues InsnA1-3 as a group, NOPs included.
 */
template <typename... Instructions>
constexpr auto if_clear(const Operation a0, const Instructions... rest)
{
    constexpr std::uint32_t count = 1 + sizeof...(Instructions);
    static_assert(count == 1 || count == 2 || count == 4 || count == 5, "Template 0 MOP if_clear takes {a0}, {a0, b}, {a0, a1, a2, a3} or {a0, a1, a2, a3, b}");
    static_assert((std::is_same_v<Instructions, Operation> && ...), "Template 0 MOP if_clear takes hal::Operation instructions");

    // Initialize the selected shape directly; an intermediate Operation array spills live ops to the stack.
    if constexpr (count <= 2)
    {
        constexpr auto idle = nop::operation::thread();
        return IfClear<false, count == 2> {a0, idle, idle, idle, rest...};
    }
    else
    {
        return IfClear<true, count == 5> {a0, rest...};
    }
}

/** @brief Issue skip_a0 on a set mask bit. */
constexpr Otherwise<false> otherwise(const Operation skip_a0)
{
    return {skip_a0, nop::operation::thread()};
}

/**
 * @brief Issue skip_a0, then skip_b, on a set mask bit.
 *
 * @note Pair with an @ref if_clear that has a b op; the expander issues both or neither.
 */
constexpr Otherwise<true> otherwise(const Operation skip_a0, const Operation skip_b)
{
    return {skip_a0, skip_b};
}

/**
 * @brief Describe the clear-bit ops from a planned sequence, such as `hal::rwc::operation::set<...>()`.
 *
 * The sequence must hold 1, 2, 4 or 5 instructions, filling the slots as the Operation form does.
 */
template <Operation... Ops>
constexpr auto if_clear(Sequence<Ops...>)
{
    static_assert(
        sizeof...(Ops) == 1 || sizeof...(Ops) == 2 || sizeof...(Ops) == 4 || sizeof...(Ops) == 5,
        "Template 0 MOP if_clear takes a sequence of 1, 2, 4 or 5 instructions");
    return if_clear(Ops...);
}

/** @brief Issue a planned sequence of one or two instructions (skip_a0, then skip_b) on a set mask bit. */
template <Operation... Ops>
constexpr auto otherwise(Sequence<Ops...>)
{
    static_assert(sizeof...(Ops) <= 2, "Template 0 MOP otherwise takes a sequence of 1 or 2 instructions");
    return otherwise(Ops...);
}

template <bool HasA123, bool HasB>
struct cfg<detail::Template0Plan<HasA123, HasB>>
{
private:
    template <bool A, bool B>
    friend constexpr cfg<detail::Template0Plan<A, B>> foreach_mask_bit(IfClear<A, B>);
    template <bool A, bool B, bool SkipB>
    friend constexpr cfg<detail::Template0Plan<A, B>> foreach_mask_bit(IfClear<A, B>, Otherwise<SkipB>);
    template <Bank Selected, typename Plan>
    friend auto program(const cfg<Plan> &);
    template <typename Plan>
    friend auto program_queued(const cfg<Plan> &);

    IfClear<HasA123, HasB> clear_;
    Otherwise<HasB> set_;

    constexpr cfg(IfClear<HasA123, HasB> clear, Otherwise<HasB> set) : clear_(clear), set_(set)
    {
    }

    template <bool Queued, Bank Selected>
    inline __attribute__((always_inline)) void commit() const
    {
        // Copy fields into scalars before any volatile access / sync so GCC keeps them in registers.
        const std::uint32_t a0      = clear_.a0.word;
        const std::uint32_t a1      = clear_.a1.word;
        const std::uint32_t a2      = clear_.a2.word;
        const std::uint32_t a3      = clear_.a3.word;
        const std::uint32_t b       = clear_.b.word;
        const std::uint32_t skip_a0 = set_.skip_a0.word;
        const std::uint32_t skip_b  = set_.skip_b.word;

        if constexpr (!Queued)
        {
            hal::sync::wait::mop_expander_idle();
            *detail::mop_config_ptr() = detail::MOP_CONFIG_SW_CONTROL;
        }

        volatile std::uint32_t *const bank_words = detail::bank_words_ptr<Selected>();
        constexpr std::uint32_t flags            = static_cast<std::uint32_t>(HasB) | (static_cast<std::uint32_t>(HasA123) << 1);

        bank_words[detail::INNER_COUNT_WORD] = flags;
        if constexpr (HasB)
        {
            bank_words[detail::START_OP_WORD] = b;
        }
        bank_words[detail::END_OP0_WORD] = a0;
        if constexpr (HasA123)
        {
            bank_words[detail::END_OP1_WORD]  = a1;
            bank_words[detail::LOOP_OP0_WORD] = a2;
            bank_words[detail::LOOP_OP1_WORD] = a3;
        }
        bank_words[detail::LOOP0_LAST_WORD] = skip_a0;
        if constexpr (HasB)
        {
            bank_words[detail::LOOP1_LAST_WORD] = skip_b;
        }

        if constexpr (Queued)
        {
            *detail::mop_config_ptr() = detail::MOP_CONFIG_HW_COMMIT;
        }
    }

public:
    constexpr cfg(const cfg &) = default;
};

/**
 * @brief Build a Template 0 configuration that issues only clear-bit ops.
 *
 * @param clear: Ops issued for each clear mask bit.
 * @note A set mask bit issues NOPs; run with a mask whose iterated bits are clear.
 */
template <bool HasA123, bool HasB>
constexpr cfg<detail::Template0Plan<HasA123, HasB>> foreach_mask_bit(const IfClear<HasA123, HasB> clear)
{
    return cfg<detail::Template0Plan<HasA123, HasB>>(clear, {nop::operation::thread(), nop::operation::thread()});
}

/**
 * @brief Build a Template 0 configuration that selects ops per mask bit.
 *
 * @param clear: Ops issued for each clear mask bit.
 * @param set: Ops issued for each set mask bit.
 */
template <bool HasA123, bool HasB, bool HasSkipB>
constexpr cfg<detail::Template0Plan<HasA123, HasB>> foreach_mask_bit(const IfClear<HasA123, HasB> clear, const Otherwise<HasSkipB> set)
{
    static_assert(HasB == HasSkipB, "Template 0 MOP issues InsnB and SkipB under one flag; give if_clear a b op exactly when otherwise has a skip_b op");

    return cfg<detail::Template0Plan<HasA123, HasB>>(clear, set);
}

// ---------------- Template 1 ----------------

/**
 * @brief Hold the inner loop of a Template 1 configuration.
 */
template <std::uint32_t Count>
struct InnerLoop
{
    static_assert(detail::is_valid_register_count(Count), "Template 1 MOP register loop count must be in [1, 1023]");

    Operation op;                                      // LoopOp
    Operation alternate_op = nop::operation::thread(); // LoopOp1; a NOP disables it
};

namespace detail
{
template <std::uint32_t Outer, bool HasEndOp, std::uint32_t Inner>
constexpr cfg<Template1Plan<Outer, Inner, HasEndOp>> make_loop(Operation start_op, InnerLoop<Inner> inner, Operation end_op, Operation second_end_op);

/** @brief The only instruction of a sequence that fills a one-instruction MOP slot. */
template <Operation... Ops>
constexpr Operation single(Sequence<Ops...>)
{
    static_assert(sizeof...(Ops) == 1, "This MOP slot takes a sequence of exactly 1 instruction");
    constexpr Operation ops[] = {Ops...};
    return ops[0];
}
} // namespace detail

template <std::uint32_t Outer, std::uint32_t Inner, bool HasEndOp>
struct cfg<detail::Template1Plan<Outer, Inner, HasEndOp>>
{
    static_assert(detail::is_valid_register_count(Outer), "Template 1 MOP register loop count must be in [1, 1023]");

private:
    template <std::uint32_t O, bool EndOp, std::uint32_t I>
    friend constexpr cfg<detail::Template1Plan<O, I, EndOp>> detail::make_loop(Operation, InnerLoop<I>, Operation, Operation);
    template <Bank Selected, typename Plan>
    friend auto program(const cfg<Plan> &);
    template <typename Plan>
    friend auto program_queued(const cfg<Plan> &);

    Operation start_op_;
    InnerLoop<Inner> inner_;
    Operation end_op_;
    Operation second_end_op_;
    Operation last_outer_op_;
    Operation last_inner_op_;

    constexpr cfg(Operation start_op, InnerLoop<Inner> inner, Operation end_op, Operation second_end_op, Operation last_outer_op, Operation last_inner_op) :
        start_op_(start_op), inner_(inner), end_op_(end_op), second_end_op_(second_end_op), last_outer_op_(last_outer_op), last_inner_op_(last_inner_op)
    {
    }

    template <bool Queued, Bank Selected>
    inline __attribute__((always_inline)) void commit() const
    {
        const std::uint32_t start_op      = start_op_.word;
        const std::uint32_t end_op        = end_op_.word;
        const std::uint32_t second_end_op = second_end_op_.word;
        const std::uint32_t op            = inner_.op.word;
        const std::uint32_t alternate_op  = inner_.alternate_op.word;
        const std::uint32_t last_outer_op = last_outer_op_.word;
        const std::uint32_t last_inner_op = last_inner_op_.word;

        if constexpr (!Queued)
        {
            hal::sync::wait::mop_expander_idle();
            *detail::mop_config_ptr() = detail::MOP_CONFIG_SW_CONTROL;
        }

        volatile std::uint32_t *const bank_words = detail::bank_words_ptr<Selected>();
        bank_words[detail::OUTER_COUNT_WORD]     = Outer;
        bank_words[detail::INNER_COUNT_WORD]     = Inner;
        bank_words[detail::START_OP_WORD]        = start_op;
        bank_words[detail::END_OP0_WORD]         = end_op;
        if constexpr (HasEndOp)
        {
            bank_words[detail::END_OP1_WORD] = second_end_op;
        }
        bank_words[detail::LOOP_OP0_WORD]   = op;
        bank_words[detail::LOOP_OP1_WORD]   = alternate_op;
        bank_words[detail::LOOP0_LAST_WORD] = last_outer_op;
        bank_words[detail::LOOP1_LAST_WORD] = last_inner_op;

        if constexpr (Queued)
        {
            *detail::mop_config_ptr() = detail::MOP_CONFIG_HW_COMMIT;
        }
    }

public:
    constexpr cfg(const cfg &) = default;

    /** @brief Return a copy replacing the final inner-body op of the last outer iteration. */
    [[nodiscard]] constexpr cfg last_outer(const Operation instruction) const
    {
        return cfg(start_op_, inner_, end_op_, second_end_op_, instruction, last_inner_op_);
    }

    /** @brief Return a copy replacing the final inner-body op of all outer iterations except the last. */
    [[nodiscard]] constexpr cfg last_inner(const Operation instruction) const
    {
        return cfg(start_op_, inner_, end_op_, second_end_op_, last_outer_op_, instruction);
    }

    /** @brief As @ref last_outer, from a planned sequence of one instruction. */
    template <Operation... Ops>
    [[nodiscard]] constexpr cfg last_outer(const Sequence<Ops...> instruction) const
    {
        return last_outer(detail::single(instruction));
    }

    /** @brief As @ref last_inner, from a planned sequence of one instruction. */
    template <Operation... Ops>
    [[nodiscard]] constexpr cfg last_inner(const Sequence<Ops...> instruction) const
    {
        return last_inner(detail::single(instruction));
    }
};

/**
 * @brief Build a Template 1 inner loop that issues op and optionally alternate_op Count times.
 *
 * @tparam Count: Programmed inner iteration count (register width = 10 bits, valid values = <1-1023>).
 * @param op: First op of every iteration (LoopOp).
 * @param alternate_op: Second op of every iteration (LoopOp1); a NOP disables it.
 */
template <std::uint32_t Count>
constexpr InnerLoop<Count> inner(const Operation op, const Operation alternate_op = nop::operation::thread())
{
    return {op, alternate_op};
}

/** @brief Build a Template 1 inner loop from a planned sequence of one or two instructions (op, then alternate_op). */
template <std::uint32_t Count, Operation... Ops>
constexpr InnerLoop<Count> inner(Sequence<Ops...>)
{
    static_assert(sizeof...(Ops) <= 2, "Template 1 MOP inner loop takes a sequence of 1 or 2 instructions");
    return inner<Count>(Ops...);
}

namespace detail
{
template <std::uint32_t Outer, bool HasEndOp, std::uint32_t Inner>
constexpr cfg<Template1Plan<Outer, Inner, HasEndOp>> make_loop(
    const Operation start_op, const InnerLoop<Inner> inner, const Operation end_op, const Operation second_end_op)
{
    hal::detail::require(!is_nop(end_op) || is_nop(second_end_op), "Template 1 MOP second end op is never issued without an end op");

    // The expander replaces the last op of the body, so repeating it keeps the issued sequence unchanged.
    const Operation last_op = is_nop(inner.alternate_op) ? inner.op : inner.alternate_op;

    return cfg<Template1Plan<Outer, Inner, HasEndOp>>(start_op, inner, end_op, second_end_op, last_op, last_op);
}
} // namespace detail

/**
 * @brief Build a Template 1 configuration around an inner loop.
 *
 * @tparam Outer: Programmed outer iteration count (register width = 10 bits, valid values = <1-1023>).
 * @param inner: Inner loop, built by @ref inner, as in `mop::outer<2>(mop::inner<4>(op))`.
 * @note Overloads add a start op before the inner loop and up to two end ops after it.
 *       Both loop counts must be non-zero to avoid zero-length MOP hangs and empty-inner-loop
 *       hardware anomalies; issue-time overrides on @ref Runner<MopTemplate::Template1> still
 *       override the programmed counts when non-zero.
 */
template <std::uint32_t Outer, std::uint32_t Inner>
constexpr auto outer(const InnerLoop<Inner> inner)
{
    return detail::make_loop<Outer, false>(nop::operation::thread(), inner, nop::operation::thread(), nop::operation::thread());
}

/** @brief Build a Template 1 configuration that issues start_op before each inner loop. */
template <std::uint32_t Outer, std::uint32_t Inner>
constexpr auto outer(const Operation start_op, const InnerLoop<Inner> inner)
{
    return detail::make_loop<Outer, false>(start_op, inner, nop::operation::thread(), nop::operation::thread());
}

/** @brief Issue one or two end ops after each inner loop. */
template <std::uint32_t Outer, std::uint32_t Inner>
constexpr auto outer(const InnerLoop<Inner> inner, const Operation end_op, const Operation second_end_op = nop::operation::thread())
{
    return detail::make_loop<Outer, true>(nop::operation::thread(), inner, end_op, second_end_op);
}

/** @brief Issue start_op before and one or two end ops after each inner loop. */
template <std::uint32_t Outer, std::uint32_t Inner>
constexpr auto outer(const Operation start_op, const InnerLoop<Inner> inner, const Operation end_op, const Operation second_end_op = nop::operation::thread())
{
    return detail::make_loop<Outer, true>(start_op, inner, end_op, second_end_op);
}

/** @brief As the start-op form, with the start op given as a planned sequence of one instruction. */
template <std::uint32_t Outer, std::uint32_t Inner, Operation... Start>
constexpr auto outer(const Sequence<Start...> start, const InnerLoop<Inner> inner)
{
    return outer<Outer>(detail::single(start), inner);
}

/** @brief As the end-op form, with the end ops given as a planned sequence of one or two instructions. */
template <std::uint32_t Outer, std::uint32_t Inner, Operation... End>
constexpr auto outer(const InnerLoop<Inner> inner, Sequence<End...>)
{
    static_assert(sizeof...(End) <= 2, "Template 1 MOP end ops take a sequence of 1 or 2 instructions");
    return outer<Outer>(inner, End...);
}

/** @brief As the start- and end-op form, with the end ops given as a planned sequence of one or two instructions. */
template <std::uint32_t Outer, std::uint32_t Inner, Operation... End>
constexpr auto outer(const Operation start_op, const InnerLoop<Inner> inner, Sequence<End...>)
{
    static_assert(sizeof...(End) <= 2, "Template 1 MOP end ops take a sequence of 1 or 2 instructions");
    return outer<Outer>(start_op, inner, End...);
}

/** @brief As the start- and end-op form, with the start op given as a planned sequence of one instruction. */
template <std::uint32_t Outer, std::uint32_t Inner, Operation... Start>
constexpr auto outer(
    const Sequence<Start...> start, const InnerLoop<Inner> inner, const Operation end_op, const Operation second_end_op = nop::operation::thread())
{
    return outer<Outer>(detail::single(start), inner, end_op, second_end_op);
}

/** @brief As the start- and end-op form, with both given as planned sequences (one start instruction, one or two end instructions). */
template <std::uint32_t Outer, std::uint32_t Inner, Operation... Start, Operation... End>
constexpr auto outer(const Sequence<Start...> start, const InnerLoop<Inner> inner, const Sequence<End...> end)
{
    return outer<Outer>(detail::single(start), inner, end);
}

// ---------------- Programming ----------------

namespace detail
{
template <MopTemplate Tmpl, Bank Selected>
struct Program;

template <MopTemplate Tmpl>
struct QueuedProgram;
} // namespace detail

/**
 * @brief Program one explicit MopCfg bank in SW bank-control mode.
 *
 * Waits for preceding MOP expansions, selects SW bank control (MOP_CONFIG = 2), and writes the
 * active words of @p config (skipping disabled Template 0 InsnA1-3 / InsnB+SkipB groups and
 * Template 1 EndOp1 when unused).
 *
 * @param config: Configuration built by @ref foreach_mask_bit or @ref outer.
 * @tparam Selected: Destination bank, defaults to Bank0.
 * @return A stateless handle to run or encode a MOP on this bank. Reprogramming the bank
 *         replaces its contents even for existing handles.
 * @note Use `handle.run<Count, High>(mask)` for Template 0 or `handle.run({.inner = n})`
 *       for a Template 1 override. `handle.operation` encodes the same MOP without issuing it.
 * @note For separate init and execution, use @ref Runner::run with the same bank. Wait for
 *       @ref hal::sync::wait::mop_expander_idle before issuing a MOP for the other SW bank while
 *       one bank is still expanding. Do not mix SW-controlled programming with @ref program_queued
 *       within the same kernel without reconciling bank state.
 */
template <Bank Selected, typename Plan>
inline __attribute__((always_inline)) auto program(const cfg<Plan> &config)
{
    config.template commit<false, Selected>();
    return detail::Program<Plan::tmpl, Selected> {};
}

/**
 * @brief Stage and publish a configuration in HW automatic-handoff mode.
 *
 * Writes the active words of @p config to the hardware-aliased Bank 0 register window (blocking
 * automatically if both banks are occupied, so no mop_expander_idle() is required) and publishes
 * the bank by writing MOP_CONFIG = 1 (cfg_done = 1, sw_control = 0).
 *
 * @param config: Configuration built by @ref foreach_mask_bit or @ref outer.
 * @return A stateless handle to run or encode a MOP on the active bank, not a reservation
 *         of this queue entry. The default action is @ref BankAction::Release.
 * @note Specify the action last: `handle.run<Count, High, Action>(mask)` for Template 0
 *       or `handle.run<Action>()` for Template 1.
 * @note Use @ref BankAction::Keep for repeated runs, ending with @ref BankAction::Release to hand off the
 *       bank. If the queued template invokes REPLAY, coordinate replay bank ownership separately.
 *       Do not mix with SW-controlled @ref program within the same kernel without reconciling bank
 *       state.
 */
template <typename Plan>
inline __attribute__((always_inline)) auto program_queued(const cfg<Plan> &config)
{
    config.template commit<true, Bank::Bank0>();
    return detail::QueuedProgram<Plan::tmpl> {};
}

// ---------------- Running ----------------

/**
 * @brief Select who writes the high 24 bits of a Template 0 mask, which runs of more than 8 iterations read.
 */
enum class MaskHigh : std::uint8_t
{
    Auto,   // run writes them with MOP_CFG when needed; operation rejects a run that reads them
    Preset, // the caller wrote them with configure_mask_high; nothing writes or checks them
};

/**
 * @brief Issue a MOP expansion for the selected template.
 *
 * @tparam tmpl: MOP template to run, values = <Template0/Template1>.
 */
template <MopTemplate tmpl>
struct Runner;

/**
 * @brief Issue a Template 0 MOP expansion, or describe one and encode it with @ref operation.
 *
 * Quasar splits Template 0's 32-bit z-mask into 8 inline low bits in MOP and 24 high bits in MOP_CFG.
 *
 * `Runner<MopTemplate::Template0>::operation<3>(faces)` encodes a SW Bank0 MOP.
 * `operation_queued<3>(faces)` encodes a HW automatic-handoff MOP with Release.
 * The count (1-128) and mask policy are fixed; the mask can depend on the current tile.
 */
template <>
struct Runner<MopTemplate::Template0>
{
private:
    // Inline MOP/MOP_CFG opcode field widths (independent of MopCfg register widths).
    static constexpr std::uint32_t INLINE_COUNT_WIDTH = 7;
    static constexpr std::uint32_t MASK_LO_WIDTH      = 8;
    static constexpr std::uint32_t MASK_LO            = (1u << MASK_LO_WIDTH) - 1u;

    template <std::uint32_t Count, MaskHigh High, auto Selection>
    static constexpr hal::Operation encode(const std::uint32_t mask)
    {
        static_assert(Count != 0u && Count <= (1u << INLINE_COUNT_WIDTH), "Template 0 MOP inline count must be in [1, 128]");
        static_assert(High == MaskHigh::Auto || High == MaskHigh::Preset, "Template 0 MOP MaskHigh must be Auto or Preset");
        static_assert(
            High != MaskHigh::Auto || Count <= MASK_LO_WIDTH,
            "Template 0 MOP operation cannot write the high 24 mask bits; use configure_mask_high and MaskHigh::Preset");
        constexpr auto done = detail::bank_bit<Selection>();
        return hal::detail::make_operation(TT_OP_MOP(0 /*mop_type*/, done, Count - 1u, mask & MASK_LO));
    }

    template <std::uint32_t Count, MaskHigh High, auto Selection>
    inline __attribute__((always_inline)) static void execute(const std::uint32_t mask)
    {
        if constexpr (High == MaskHigh::Auto && Count > MASK_LO_WIDTH)
        {
            configure_mask_high(mask);
            hal::run(encode<Count, MaskHigh::Preset, Selection>(mask));
        }
        else
        {
            hal::run(encode<Count, High, Selection>(mask));
        }
    }

public:
    /** @brief Encode one SW-bank MOP. Counts above 8 require @ref MaskHigh::Preset. */
    template <std::uint32_t Count, MaskHigh High = MaskHigh::Auto, Bank Selected = Bank::Bank0>
    static constexpr hal::Operation operation(const std::uint32_t mask = 0)
    {
        return encode<Count, High, Selected>(mask);
    }

    /** @brief Encode one HW automatic-handoff MOP. Counts above 8 require @ref MaskHigh::Preset. */
    template <std::uint32_t Count, MaskHigh High = MaskHigh::Auto, BankAction Action = BankAction::Release>
    static constexpr hal::Operation operation_queued(const std::uint32_t mask = 0)
    {
        return encode<Count, High, Action>(mask);
    }

    /**
     * @brief Write the high 24 bits of a mask with MOP_CFG for later runs with @ref MaskHigh::Preset.
     *
     * @param mask: Full 32-bit per-iteration selector mask; bits 8-31 are written.
     */
    inline __attribute__((always_inline)) static void configure_mask_high(const std::uint32_t mask)
    {
        hal::run(hal::detail::make_operation(TT_OP_MOP_CFG(mask >> MASK_LO_WIDTH)));
    }

    /**
     * @brief Run a SW-bank Template 0 configuration.
     *
     * @tparam Count: Number of expansion iterations, valid values = <1-128>.
     * @tparam High: Who writes the high 24 mask bits, values = <Auto/Preset>.
     * @tparam Selected: Bank previously programmed with @ref program.
     * @param mask: Per-iteration selector mask, consumed least-significant bit first.
     */
    template <std::uint32_t Count, MaskHigh High = MaskHigh::Auto, Bank Selected = Bank::Bank0>
    inline __attribute__((always_inline)) static void run(const std::uint32_t mask = 0)
    {
        execute<Count, High, Selected>(mask);
    }

    /**
     * @brief Run the active HW automatic-handoff Template 0 configuration.
     *
     * @tparam Count: Number of expansion iterations, valid values = <1-128>.
     * @tparam High: Who writes the high 24 mask bits, values = <Auto/Preset>.
     * @tparam Action: Handoff action, values = <Keep/Release>.
     * @param mask: Per-iteration selector mask, consumed least-significant bit first.
     * @note Stage and publish a Template 0 configuration via @ref program_queued first.
     */
    template <std::uint32_t Count, MaskHigh High = MaskHigh::Auto, BankAction Action = BankAction::Release>
    inline __attribute__((always_inline)) static void run_queued(const std::uint32_t mask = 0)
    {
        execute<Count, High, Action>(mask);
    }
};

/**
 * @brief Issue or encode a Template 1 MOP expansion with optional issue-time loop-count overrides.
 *
 * Inline overrides encode independently of the 10-bit MopCfg loop-length registers:
 * - outer_count override is 10 bits ([1, 1023]; 0 uses the programmed LOOP0_LEN).
 * - inner_count override is 9 bits ([1, 511]; 0 uses the programmed LOOP1_LEN, which supports up to 1023).
 */
template <>
struct Runner<MopTemplate::Template1>
{
private:
    // Inline Template 1 MOP opcode override widths (derived from TT_OP_MOP, independent of register widths).
    static constexpr std::uint32_t INLINE_OUTER_OVERRIDE_WIDTH = 10;
    static constexpr std::uint32_t INLINE_INNER_OVERRIDE_WIDTH = 9;

    template <auto Selection>
    static constexpr hal::Operation encode(const std::uint32_t outer_override, const std::uint32_t inner_override)
    {
        constexpr auto done = detail::bank_bit<Selection>();
        hal::detail::require(
            detail::fits_in_bits(outer_override, INLINE_OUTER_OVERRIDE_WIDTH), "Template 1 MOP inline outer count override must fit in 10 bits");
        hal::detail::require(
            detail::fits_in_bits(inner_override, INLINE_INNER_OVERRIDE_WIDTH), "Template 1 MOP inline inner count override must fit in 9 bits");

        // outer_override occupies bits [18:9] and inner_override bits [8:0], so a single
        // shift-and-or produces the exact same encoding as splitting across loop_count[3:0]
        // and zmask_lo8_or_loop_count[14:9] with fewer runtime instructions.
        return hal::detail::make_operation(TT_OP_MOP(1 /*mop_type*/, done, 0 /*loop_count*/, (outer_override << INLINE_INNER_OVERRIDE_WIDTH) | inner_override));
    }

public:
    /** @brief Encode a SW-bank MOP instruction with optional live overrides. */
    template <Bank Selected = Bank::Bank0>
    static constexpr hal::Operation operation(const std::uint32_t outer_override = 0, const std::uint32_t inner_override = 0)
    {
        return encode<Selected>(outer_override, inner_override);
    }

    /** @brief Encode a HW automatic-handoff MOP instruction with optional live overrides. */
    template <BankAction Action = BankAction::Release>
    static constexpr hal::Operation operation_queued(const std::uint32_t outer_override = 0, const std::uint32_t inner_override = 0)
    {
        return encode<Action>(outer_override, inner_override);
    }

    /**
     * @brief Run a SW-bank Template 1 configuration with optional inline loop-count overrides.
     *
     * @tparam Selected: Bank previously programmed with @ref program.
     * @param outer_override: Issue-time outer count override ([1, 1023]), or 0 to use programmed LOOP0_LEN.
     * @param inner_override: Issue-time inner count override ([1, 511]), or 0 to use programmed LOOP1_LEN.
     */
    template <Bank Selected = Bank::Bank0>
    inline __attribute__((always_inline)) static void run(const std::uint32_t outer_override = 0, const std::uint32_t inner_override = 0)
    {
        hal::run(operation<Selected>(outer_override, inner_override));
    }

    /**
     * @brief Run the active HW automatic-handoff Template 1 configuration with optional inline overrides.
     *
     * @tparam Action: Handoff action, values = <Keep/Release>.
     * @param outer_override: Issue-time outer count override ([1, 1023]), or 0 to use programmed LOOP0_LEN.
     * @param inner_override: Issue-time inner count override ([1, 511]), or 0 to use programmed LOOP1_LEN.
     * @note Stage and publish a Template 1 configuration via @ref program_queued first.
     */
    template <BankAction Action = BankAction::Release>
    inline __attribute__((always_inline)) static void run_queued(const std::uint32_t outer_override = 0, const std::uint32_t inner_override = 0)
    {
        hal::run(operation_queued<Action>(outer_override, inner_override));
    }
};

/** @brief Template 1 issue-time counts. Zero keeps the corresponding programmed count. */
struct Overrides
{
    std::uint32_t outer = 0; // 10 bits
    std::uint32_t inner = 0; // 9 bits
};

namespace detail
{
template <Bank Selected>
struct Program<MopTemplate::Template0, Selected>
{
    template <std::uint32_t Count, MaskHigh High = MaskHigh::Auto>
    constexpr Operation operation(const std::uint32_t mask = 0) const
    {
        return Runner<MopTemplate::Template0>::operation<Count, High, Selected>(mask);
    }

    template <std::uint32_t Count, MaskHigh High = MaskHigh::Auto>
    inline __attribute__((always_inline)) void run(const std::uint32_t mask = 0) const
    {
        Runner<MopTemplate::Template0>::run<Count, High, Selected>(mask);
    }
};

template <>
struct QueuedProgram<MopTemplate::Template0>
{
    template <std::uint32_t Count, MaskHigh High = MaskHigh::Auto, BankAction Action = BankAction::Release>
    constexpr Operation operation(const std::uint32_t mask = 0) const
    {
        return Runner<MopTemplate::Template0>::operation_queued<Count, High, Action>(mask);
    }

    template <std::uint32_t Count, MaskHigh High = MaskHigh::Auto, BankAction Action = BankAction::Release>
    inline __attribute__((always_inline)) void run(const std::uint32_t mask = 0) const
    {
        Runner<MopTemplate::Template0>::run_queued<Count, High, Action>(mask);
    }
};

template <Bank Selected>
struct Program<MopTemplate::Template1, Selected>
{
    constexpr Operation operation(const Overrides counts = {}) const
    {
        return Runner<MopTemplate::Template1>::operation<Selected>(counts.outer, counts.inner);
    }

    inline __attribute__((always_inline)) void run(const Overrides counts = {}) const
    {
        Runner<MopTemplate::Template1>::run<Selected>(counts.outer, counts.inner);
    }
};

template <>
struct QueuedProgram<MopTemplate::Template1>
{
    template <BankAction Action = BankAction::Release>
    constexpr Operation operation(const Overrides counts = {}) const
    {
        return Runner<MopTemplate::Template1>::operation_queued<Action>(counts.outer, counts.inner);
    }

    template <BankAction Action = BankAction::Release>
    inline __attribute__((always_inline)) void run(const Overrides counts = {}) const
    {
        Runner<MopTemplate::Template1>::run_queued<Action>(counts.outer, counts.inner);
    }
};
} // namespace detail

} // namespace hal::mop
