// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "ckernel_ops.h"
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

constexpr bool is_valid(const Bank bank)
{
    return bank == Bank::Bank0 || bank == Bank::Bank1;
}

constexpr bool is_valid(const BankAction action)
{
    return action == BankAction::Keep || action == BankAction::Release;
}

constexpr bool is_count_word(const std::uint32_t word)
{
    return word == OUTER_COUNT_WORD || word == INNER_COUNT_WORD;
}

constexpr bool is_updatable_word(const std::uint32_t word)
{
    return is_count_word(word) || word == LOOP0_LAST_WORD || word == LOOP1_LAST_WORD;
}

constexpr bool is_nop(const std::uint32_t instruction)
{
    return (instruction >> 24) == (TT_OP_NOP >> 24);
}

constexpr bool is_valid_register_count(const std::uint32_t count)
{
    return count != 0u && fits_in_bits(count, REGISTER_LOOP_COUNT_WIDTH);
}

inline __attribute__((always_inline)) volatile std::uint32_t *bank_words_ptr(const Bank bank)
{
    return reinterpret_cast<volatile std::uint32_t *>(MOP_CFG_BASE + static_cast<std::uint32_t>(hal::to_underlying(bank)) * BANK_STRIDE_BYTES);
}

inline __attribute__((always_inline)) volatile std::uint32_t *mop_config_ptr()
{
    return reinterpret_cast<volatile std::uint32_t *>(MOP_CFG_BASE + MOP_CONFIG_OFFSET);
}

template <bool HasA123, bool HasB>
struct Template0Plan
{
};

template <bool HasEndOp>
struct Template1Plan
{
};
} // namespace detail

/**
 * @brief Hold a complete MOP Expander configuration built by @ref foreach_mask_bit or @ref loop.
 *
 * @tparam Plan: Compile-time shape that selects which MopCfg words @ref program writes.
 * @note Spell the type as `mop::cfg`; class template argument deduction recovers the plan.
 */
template <typename Plan>
struct cfg;

template <typename Plan>
inline __attribute__((always_inline)) void program(const cfg<Plan> &config, Bank bank = Bank::Bank0);

template <typename Plan>
inline __attribute__((always_inline)) void program_queued(const cfg<Plan> &config);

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
    std::uint32_t a0;
    std::uint32_t a1;
    std::uint32_t a2;
    std::uint32_t a3;
    std::uint32_t b;
};

/**
 * @brief Hold the ops issued for a set mask bit.
 *
 * @tparam HasSkipB: Whether SkipB is issued after SkipA0.
 */
template <bool HasSkipB>
struct Otherwise
{
    std::uint32_t skip_a0;
    std::uint32_t skip_b;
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
constexpr auto if_clear(const std::uint32_t a0, const Instructions... rest)
{
    constexpr std::uint32_t count = 1 + sizeof...(Instructions);
    static_assert(count == 1 || count == 2 || count == 4 || count == 5, "Template 0 MOP if_clear takes {a0}, {a0, b}, {a0, a1, a2, a3} or {a0, a1, a2, a3, b}");
    static_assert((std::is_convertible_v<Instructions, std::uint32_t> && ...), "Template 0 MOP if_clear takes encoded instructions");

    constexpr bool has_a123            = count >= 4;
    constexpr bool has_b               = count == 2 || count == 5;
    const std::uint32_t instructions[] = {a0, static_cast<std::uint32_t>(rest)...};

    IfClear<has_a123, has_b> clear = {a0, TT_OP_NOP, TT_OP_NOP, TT_OP_NOP, TT_OP_NOP};
    if constexpr (has_a123)
    {
        clear.a1 = instructions[1];
        clear.a2 = instructions[2];
        clear.a3 = instructions[3];
    }
    if constexpr (has_b)
    {
        clear.b = instructions[count - 1];
    }
    return clear;
}

/** @brief Issue skip_a0 on a set mask bit. */
constexpr Otherwise<false> otherwise(const std::uint32_t skip_a0)
{
    return {skip_a0, TT_OP_NOP};
}

/**
 * @brief Issue skip_a0, then skip_b, on a set mask bit.
 *
 * @note Pair with an @ref if_clear that has a b op; the expander issues both or neither.
 */
constexpr Otherwise<true> otherwise(const std::uint32_t skip_a0, const std::uint32_t skip_b)
{
    return {skip_a0, skip_b};
}

template <bool HasA123, bool HasB>
struct cfg<detail::Template0Plan<HasA123, HasB>>
{
private:
    template <bool A, bool B>
    friend constexpr cfg<detail::Template0Plan<A, B>> foreach_mask_bit(IfClear<A, B>);
    template <bool A, bool B, bool SkipB>
    friend constexpr cfg<detail::Template0Plan<A, B>> foreach_mask_bit(IfClear<A, B>, Otherwise<SkipB>);
    template <typename Plan>
    friend void program(const cfg<Plan> &, Bank);
    template <typename Plan>
    friend void program_queued(const cfg<Plan> &);

    std::uint32_t a0_;
    std::uint32_t a1_;
    std::uint32_t a2_;
    std::uint32_t a3_;
    std::uint32_t b_;
    std::uint32_t skip_a0_;
    std::uint32_t skip_b_;

    constexpr cfg(
        const std::uint32_t a0,
        const std::uint32_t a1,
        const std::uint32_t a2,
        const std::uint32_t a3,
        const std::uint32_t b,
        const std::uint32_t skip_a0,
        const std::uint32_t skip_b) :
        a0_(a0), a1_(a1), a2_(a2), a3_(a3), b_(b), skip_a0_(skip_a0), skip_b_(skip_b)
    {
    }

    template <bool Queued>
    inline __attribute__((always_inline)) void commit(const Bank bank) const
    {
        // Copy fields into scalars before any volatile access / sync so GCC keeps them in registers.
        const std::uint32_t a0      = a0_;
        const std::uint32_t a1      = a1_;
        const std::uint32_t a2      = a2_;
        const std::uint32_t a3      = a3_;
        const std::uint32_t b       = b_;
        const std::uint32_t skip_a0 = skip_a0_;
        const std::uint32_t skip_b  = skip_b_;

        if constexpr (!Queued)
        {
            hal::sync::wait::mop_expander_idle();
            *detail::mop_config_ptr() = detail::MOP_CONFIG_SW_CONTROL;
        }

        volatile std::uint32_t *const bank_words = detail::bank_words_ptr(Queued ? Bank::Bank0 : bank);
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
    constexpr cfg(const cfg &)            = default;
    constexpr cfg &operator=(const cfg &) = default;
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
    return cfg<detail::Template0Plan<HasA123, HasB>>(clear.a0, clear.a1, clear.a2, clear.a3, clear.b, TT_OP_NOP, TT_OP_NOP);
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

    return cfg<detail::Template0Plan<HasA123, HasB>>(clear.a0, clear.a1, clear.a2, clear.a3, clear.b, set.skip_a0, set.skip_b);
}

// ---------------- Template 1 ----------------

/**
 * @brief Hold the inner loop of a Template 1 configuration.
 */
struct InnerLoop
{
    std::uint32_t count;
    std::uint32_t op;                       // LoopOp
    std::uint32_t alternate_op = TT_OP_NOP; // LoopOp1; a NOP disables it
};

/**
 * @brief Hold one Template 1 MopCfg word written by @ref update.
 *
 * @tparam Word: MopCfg word, values = <0 (outer count)/1 (inner count)/7 (last outer op)/8 (last inner op)>.
 */
template <std::uint32_t Word>
struct Update
{
    std::uint32_t value;
};

/**
 * @brief Name one Template 1 MopCfg word; call it with a value to build an @ref Update.
 *
 * @tparam Word: MopCfg word, values = <0 (outer count)/1 (inner count)/7 (last outer op)/8 (last inner op)>.
 */
template <std::uint32_t Word>
struct Field
{
    constexpr Update<Word> operator()(const std::uint32_t value) const
    {
        return {value};
    }
};

inline constexpr Field<detail::OUTER_COUNT_WORD> outer_count {};
inline constexpr Field<detail::INNER_COUNT_WORD> inner_count {};
inline constexpr Field<detail::LOOP0_LAST_WORD> last_outer {}; // Loop0Last: last inner iteration of the last outer iteration
inline constexpr Field<detail::LOOP1_LAST_WORD> last_inner {}; // Loop1Last: last inner iteration of every other outer iteration

namespace detail
{
template <bool HasEndOp>
constexpr cfg<Template1Plan<HasEndOp>> make_loop(
    std::uint32_t outer_count, std::uint32_t start_op, InnerLoop inner, std::uint32_t end_op, std::uint32_t second_end_op);
} // namespace detail

template <bool HasEndOp>
struct cfg<detail::Template1Plan<HasEndOp>>
{
private:
    template <bool EndOp>
    friend constexpr cfg<detail::Template1Plan<EndOp>> detail::make_loop(std::uint32_t, std::uint32_t, InnerLoop, std::uint32_t, std::uint32_t);
    template <typename Plan>
    friend void program(const cfg<Plan> &, Bank);
    template <typename Plan>
    friend void program_queued(const cfg<Plan> &);

    std::uint32_t outer_count_;
    std::uint32_t inner_count_;
    std::uint32_t start_op_;
    std::uint32_t end_op_;
    std::uint32_t second_end_op_;
    std::uint32_t op_;
    std::uint32_t alternate_op_;
    std::uint32_t last_outer_op_;
    std::uint32_t last_inner_op_;

    constexpr cfg(
        const std::uint32_t outer_count,
        const std::uint32_t inner_count,
        const std::uint32_t start_op,
        const std::uint32_t end_op,
        const std::uint32_t second_end_op,
        const std::uint32_t op,
        const std::uint32_t alternate_op,
        const std::uint32_t last_outer_op,
        const std::uint32_t last_inner_op) :
        outer_count_(outer_count),
        inner_count_(inner_count),
        start_op_(start_op),
        end_op_(end_op),
        second_end_op_(second_end_op),
        op_(op),
        alternate_op_(alternate_op),
        last_outer_op_(last_outer_op),
        last_inner_op_(last_inner_op)
    {
    }

    template <bool Queued>
    inline __attribute__((always_inline)) void commit(const Bank bank) const
    {
        const std::uint32_t outer_count   = outer_count_;
        const std::uint32_t inner_count   = inner_count_;
        const std::uint32_t start_op      = start_op_;
        const std::uint32_t end_op        = end_op_;
        const std::uint32_t second_end_op = second_end_op_;
        const std::uint32_t op            = op_;
        const std::uint32_t alternate_op  = alternate_op_;
        const std::uint32_t last_outer_op = last_outer_op_;
        const std::uint32_t last_inner_op = last_inner_op_;

        if constexpr (!Queued)
        {
            hal::sync::wait::mop_expander_idle();
            *detail::mop_config_ptr() = detail::MOP_CONFIG_SW_CONTROL;
        }

        volatile std::uint32_t *const bank_words = detail::bank_words_ptr(Queued ? Bank::Bank0 : bank);
        bank_words[detail::OUTER_COUNT_WORD]     = outer_count;
        bank_words[detail::INNER_COUNT_WORD]     = inner_count;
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
    constexpr cfg(const cfg &)            = default;
    constexpr cfg &operator=(const cfg &) = default;

    /**
     * @brief Return a copy that issues instruction in place of the selected last-iteration op.
     *
     * @param last: Iteration whose final inner op is replaced, values = <last_outer/last_inner>.
     * @param instruction: Encoded instruction issued instead.
     * @note Without a patch, both last-iteration ops repeat the last op of the inner loop body.
     *       With an outer count of 1, last_inner takes effect once an @ref update or issue-time
     *       outer_count override raises the outer count above 1.
     */
    template <std::uint32_t Word>
    [[nodiscard]] constexpr cfg patch(const Field<Word> last, const std::uint32_t instruction) const
    {
        static_assert(Word == detail::LOOP0_LAST_WORD || Word == detail::LOOP1_LAST_WORD, "Template 1 MOP patch replaces last_outer or last_inner");

        cfg patched = *this;
        if constexpr (Word == detail::LOOP0_LAST_WORD)
        {
            patched.last_outer_op_ = last(instruction).value;
        }
        else
        {
            patched.last_inner_op_ = last(instruction).value;
        }
        return patched;
    }
};

/**
 * @brief Build a Template 1 inner loop that issues op count times.
 *
 * @param count: Programmed inner iteration count (register width = 10 bits, valid values = <1-1023>).
 * @param op: Op issued every iteration (LoopOp).
 */
constexpr InnerLoop loop(const std::uint32_t count, const std::uint32_t op)
{
    return {count, op, TT_OP_NOP};
}

/**
 * @brief Build a Template 1 inner loop that issues op, then alternate_op, count times.
 *
 * @param count: Programmed inner iteration count (register width = 10 bits, valid values = <1-1023>).
 * @param op: First op of every iteration (LoopOp).
 * @param alternate_op: Second op of every iteration (LoopOp1); a NOP disables it.
 */
constexpr InnerLoop loop(const std::uint32_t count, const std::uint32_t op, const std::uint32_t alternate_op)
{
    return {count, op, alternate_op};
}

namespace detail
{
template <bool HasEndOp>
constexpr cfg<Template1Plan<HasEndOp>> make_loop(
    const std::uint32_t outer_count, const std::uint32_t start_op, const InnerLoop inner, const std::uint32_t end_op, const std::uint32_t second_end_op)
{
    hal::detail::require(is_valid_register_count(outer_count), "Template 1 MOP register loop count must be in [1, 1023]");
    hal::detail::require(is_valid_register_count(inner.count), "Template 1 MOP register loop count must be in [1, 1023]");
    hal::detail::require(!is_nop(end_op) || is_nop(second_end_op), "Template 1 MOP second end op is never issued without an end op");

    // The expander replaces the last op of the body, so repeating it keeps the issued sequence unchanged.
    const std::uint32_t last_op = is_nop(inner.alternate_op) ? inner.op : inner.alternate_op;

    return cfg<Template1Plan<HasEndOp>>(outer_count, inner.count, start_op, end_op, second_end_op, inner.op, inner.alternate_op, last_op, last_op);
}
} // namespace detail

/**
 * @brief Build a Template 1 configuration around an inner loop.
 *
 * @param count: Programmed outer iteration count (register width = 10 bits, valid values = <1-1023>).
 * @param inner: Inner loop built by the two- or three-argument @ref loop.
 * @note Overloads add a start op before the inner loop and up to two end ops after it.
 *       Both loop counts must be non-zero to avoid zero-length MOP hangs and empty-inner-loop
 *       hardware anomalies; issue-time overrides on @ref Runner<MopTemplate::Template1> still
 *       override the programmed counts when non-zero.
 */
constexpr cfg<detail::Template1Plan<false>> loop(const std::uint32_t count, const InnerLoop inner)
{
    return detail::make_loop<false>(count, TT_OP_NOP, inner, TT_OP_NOP, TT_OP_NOP);
}

/** @brief Build a Template 1 configuration that issues start_op before each inner loop. */
constexpr cfg<detail::Template1Plan<false>> loop(const std::uint32_t count, const std::uint32_t start_op, const InnerLoop inner)
{
    return detail::make_loop<false>(count, start_op, inner, TT_OP_NOP, TT_OP_NOP);
}

/** @brief Build a Template 1 configuration that issues end_op after each inner loop. */
constexpr cfg<detail::Template1Plan<true>> loop(const std::uint32_t count, const InnerLoop inner, const std::uint32_t end_op)
{
    return detail::make_loop<true>(count, TT_OP_NOP, inner, end_op, TT_OP_NOP);
}

/** @brief Build a Template 1 configuration that issues end_op, then second_end_op, after each inner loop. */
constexpr cfg<detail::Template1Plan<true>> loop(const std::uint32_t count, const InnerLoop inner, const std::uint32_t end_op, const std::uint32_t second_end_op)
{
    return detail::make_loop<true>(count, TT_OP_NOP, inner, end_op, second_end_op);
}

/** @brief Build a Template 1 configuration that issues start_op before and end_op after each inner loop. */
constexpr cfg<detail::Template1Plan<true>> loop(const std::uint32_t count, const std::uint32_t start_op, const InnerLoop inner, const std::uint32_t end_op)
{
    return detail::make_loop<true>(count, start_op, inner, end_op, TT_OP_NOP);
}

/** @brief Build a Template 1 configuration that issues start_op before and two end ops after each inner loop. */
constexpr cfg<detail::Template1Plan<true>> loop(
    const std::uint32_t count, const std::uint32_t start_op, const InnerLoop inner, const std::uint32_t end_op, const std::uint32_t second_end_op)
{
    return detail::make_loop<true>(count, start_op, inner, end_op, second_end_op);
}

// ---------------- Programming ----------------

/**
 * @brief Program one explicit MopCfg bank in SW bank-control mode.
 *
 * Waits for preceding MOP expansions, selects SW bank control (MOP_CONFIG = 2), and writes the
 * active words of @p config (skipping disabled Template 0 InsnA1-3 / InsnB+SkipB groups and
 * Template 1 EndOp1 when unused).
 *
 * @param config: Configuration built by @ref foreach_mask_bit or @ref loop (optionally @ref cfg::patch).
 * @param bank: Destination bank, values = <Bank0/Bank1>.
 * @note Run with @ref Runner::run using the same @p bank. Wait for
 *       @ref hal::sync::wait::mop_expander_idle before issuing a MOP for the other SW bank while
 *       one bank is still expanding. Do not mix SW-controlled programming with @ref program_queued
 *       within the same kernel without reconciling bank state.
 */
template <typename Plan>
inline __attribute__((always_inline)) void program(const cfg<Plan> &config, const Bank bank)
{
    hal::detail::require(detail::is_valid(bank), "MOP bank must be Bank0 or Bank1");
    config.template commit<false>(bank);
}

/**
 * @brief Stage and publish a configuration in HW automatic-handoff mode.
 *
 * Writes the active words of @p config to the hardware-aliased Bank 0 register window (blocking
 * automatically if both banks are occupied, so no mop_expander_idle() is required) and publishes
 * the bank by writing MOP_CONFIG = 1 (cfg_done = 1, sw_control = 0).
 *
 * @param config: Configuration built by @ref foreach_mask_bit or @ref loop (optionally @ref cfg::patch).
 * @note Run with @ref Runner::run_queued, ending with @ref BankAction::Release to hand off the
 *       bank. If the queued template invokes REPLAY, coordinate replay bank ownership separately.
 *       Do not mix with SW-controlled @ref program within the same kernel without reconciling bank
 *       state.
 */
template <typename Plan>
inline __attribute__((always_inline)) void program_queued(const cfg<Plan> &config)
{
    config.template commit<true>(Bank::Bank0);
}

// ---------------- Updates ----------------

namespace detail
{
template <std::uint32_t Word, std::uint32_t... Words>
inline constexpr std::uint32_t occurrences = (0u + ... + static_cast<std::uint32_t>(Word == Words));
} // namespace detail

/**
 * @brief Replace Template 1 MopCfg words in an explicit SW-controlled bank, waiting once.
 *
 * @param bank: Destination bank, values = <Bank0/Bank1>.
 * @param updates: Distinct words built with @ref outer_count, @ref inner_count, @ref last_outer or @ref last_inner.
 * @note Program a Template 1 configuration into @p bank with @ref program first.
 */
template <std::uint32_t... Words>
inline __attribute__((always_inline)) void update(const Bank bank, const Update<Words>... updates)
{
    static_assert(sizeof...(Words) >= 1, "Template 1 MOP update takes at least one word");
    static_assert(((detail::occurrences<Words, Words...> == 1) && ...), "Template 1 MOP update takes each word at most once");
    static_assert((detail::is_updatable_word(Words) && ...), "Template 1 MOP update takes outer_count/inner_count/last_outer/last_inner words");

    hal::detail::require(detail::is_valid(bank), "MOP bank must be Bank0 or Bank1");
    (hal::detail::require(
         !detail::is_count_word(Words) || detail::is_valid_register_count(updates.value), "Template 1 MOP register loop count must be in [1, 1023]"),
     ...);

    hal::sync::wait::mop_expander_idle();

    *detail::mop_config_ptr()               = detail::MOP_CONFIG_SW_CONTROL;
    volatile std::uint32_t *const bank_regs = detail::bank_words_ptr(bank);
    ((bank_regs[Words] = updates.value), ...);
}

/**
 * @brief Replace Template 1 MopCfg words in SW Bank0, waiting once.
 *
 * @param updates: Distinct words built with @ref outer_count, @ref inner_count, @ref last_outer or @ref last_inner.
 */
template <std::uint32_t... Words>
inline __attribute__((always_inline)) void update(const Update<Words>... updates)
{
    update(Bank::Bank0, updates...);
}

/**
 * @brief Replace one Template 1 MopCfg word in an explicit SW-controlled bank.
 *
 * @param bank: Destination bank, values = <Bank0/Bank1>.
 * @param field: Word to replace, values = <outer_count/inner_count/last_outer/last_inner>.
 * @param value: New register count (valid values = <1-1023>) or encoded instruction.
 */
template <std::uint32_t Word>
inline __attribute__((always_inline)) void update(const Bank bank, const Field<Word> field, const std::uint32_t value)
{
    update(bank, field(value));
}

/**
 * @brief Replace one Template 1 MopCfg word in SW Bank0.
 *
 * @param field: Word to replace, values = <outer_count/inner_count/last_outer/last_inner>.
 * @param value: New register count (valid values = <1-1023>) or encoded instruction.
 */
template <std::uint32_t Word>
inline __attribute__((always_inline)) void update(const Field<Word> field, const std::uint32_t value)
{
    update(Bank::Bank0, field(value));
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

namespace detail
{
constexpr bool is_valid(const MaskHigh mask_high)
{
    return mask_high == MaskHigh::Auto || mask_high == MaskHigh::Preset;
}
} // namespace detail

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
 * `Runner<MopTemplate::Template0> {.count = 3, .mask = faces}.operation()` returns the SW-bank MOP
 * instruction; `.operation(BankAction::Release)` returns the HW automatic-handoff MOP instruction.
 */
template <>
struct Runner<MopTemplate::Template0>
{
private:
    // Inline MOP/MOP_CFG opcode field widths (independent of MopCfg register widths).
    static constexpr std::uint32_t INLINE_COUNT_WIDTH = 7;
    static constexpr std::uint32_t MASK_LO_WIDTH      = 8;
    static constexpr std::uint32_t MASK_LO            = (1u << MASK_LO_WIDTH) - 1u;

    static constexpr bool is_valid_count(const std::uint32_t count)
    {
        return count != 0u && count <= (1u << INLINE_COUNT_WIDTH);
    }

    static constexpr bool reads_mask_high(const std::uint32_t count)
    {
        return count > MASK_LO_WIDTH;
    }

    static constexpr hal::Operation encode(const std::uint32_t done, const std::uint32_t count, const std::uint32_t mask, const MaskHigh mask_high)
    {
        hal::detail::require(is_valid_count(count), "Template 0 MOP inline count must be in [1, 128]");
        hal::detail::require(detail::is_valid(mask_high), "Template 0 MOP MaskHigh must be Auto or Preset");
        if (mask_high == MaskHigh::Auto)
        {
            hal::detail::require(
                !reads_mask_high(count),
                "Template 0 MOP operation cannot write the high 24 mask bits; write them with configure_mask_high and set mask_high to MaskHigh::Preset");
        }
        return hal::detail::make_operation(TT_OP_MOP(0 /*mop_type*/, done, count - 1u, mask & MASK_LO));
    }

    template <MaskHigh High>
    inline __attribute__((always_inline)) static void execute(const std::uint32_t done, const std::uint32_t count, const std::uint32_t mask)
    {
        static_assert(detail::is_valid(High), "Template 0 MOP MaskHigh must be Auto or Preset");
        hal::detail::require(is_valid_count(count), "Template 0 MOP inline count must be in [1, 128]");

        if constexpr (High == MaskHigh::Auto)
        {
            if (reads_mask_high(count))
            {
                configure_mask_high(mask);
            }
        }
        const std::uint32_t mop_word = TT_OP_MOP(0 /*mop_type*/, done, count - 1u, mask & MASK_LO);
        hal::run(hal::detail::make_operation(mop_word));
    }

public:
    std::uint32_t count;    // number of expansion iterations, valid values = <1-128>
    std::uint32_t mask = 0; // per-iteration selector mask, consumed least-significant bit first
    MaskHigh mask_high = MaskHigh::Auto;
    Bank bank          = Bank::Bank0; // SW-mode bank selected by operation()

    /**
     * @brief Encode this run as a SW-bank MOP instruction.
     *
     * @note With @ref MaskHigh::Auto, count must be at most 8, since runs of more than 8 iterations
     *       read the high 24 mask bits that the single-instruction encoding cannot write with MOP_CFG.
     */
    constexpr hal::Operation operation() const
    {
        hal::detail::require(detail::is_valid(bank), "MOP bank must be Bank0 or Bank1");
        return encode(hal::to_underlying(bank), count, mask, mask_high);
    }

    /**
     * @brief Encode this run as a HW automatic-handoff MOP instruction.
     *
     * @param action: Handoff action, values = <Keep/Release>.
     * @note With @ref MaskHigh::Auto, count must be at most 8, since runs of more than 8 iterations
     *       read the high 24 mask bits that the single-instruction encoding cannot write with MOP_CFG.
     */
    constexpr hal::Operation operation(const BankAction action) const
    {
        hal::detail::require(detail::is_valid(action), "MOP bank action must be Keep or Release");
        return encode(hal::to_underlying(action), count, mask, mask_high);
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
     * @tparam High: Who writes the high 24 mask bits, values = <Auto/Preset>.
     * @param count: Number of expansion iterations, valid values = <1-128>.
     * @param mask: Per-iteration selector mask, consumed least-significant bit first.
     * @param bank: Bank to execute, values = <Bank0/Bank1>.
     * @note Program @p bank with a Template 0 configuration via @ref program first.
     */
    template <MaskHigh High = MaskHigh::Auto>
    inline __attribute__((always_inline)) static void run(const std::uint32_t count, const std::uint32_t mask, const Bank bank = Bank::Bank0)
    {
        hal::detail::require(detail::is_valid(bank), "MOP bank must be Bank0 or Bank1");
        execute<High>(hal::to_underlying(bank), count, mask);
    }

    /**
     * @brief Run the active HW automatic-handoff Template 0 configuration.
     *
     * @tparam High: Who writes the high 24 mask bits, values = <Auto/Preset>.
     * @param count: Number of expansion iterations, valid values = <1-128>.
     * @param mask: Per-iteration selector mask, consumed least-significant bit first.
     * @param action: Handoff action, values = <Keep/Release>.
     * @note Stage and publish a Template 0 configuration via @ref program_queued first.
     */
    template <MaskHigh High = MaskHigh::Auto>
    inline __attribute__((always_inline)) static void run_queued(
        const std::uint32_t count, const std::uint32_t mask, const BankAction action = BankAction::Release)
    {
        hal::detail::require(detail::is_valid(action), "MOP bank action must be Keep or Release");
        execute<High>(hal::to_underlying(action), count, mask);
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

    static constexpr hal::Operation encode(const std::uint32_t done, const std::uint32_t outer_override, const std::uint32_t inner_override)
    {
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
    std::uint32_t outer_count = 0; // inline outer override, [1, 1023] or 0 to use programmed LOOP0_LEN
    std::uint32_t inner_count = 0; // inline inner override, [1, 511] or 0 to use programmed LOOP1_LEN
    Bank bank                 = Bank::Bank0;

    /** @brief Encode this run as a SW-bank MOP instruction. */
    constexpr hal::Operation operation() const
    {
        hal::detail::require(detail::is_valid(bank), "MOP bank must be Bank0 or Bank1");
        return encode(hal::to_underlying(bank), outer_count, inner_count);
    }

    /**
     * @brief Encode this run as a HW automatic-handoff MOP instruction.
     *
     * @param action: Handoff action, values = <Keep/Release>.
     */
    constexpr hal::Operation operation(const BankAction action) const
    {
        hal::detail::require(detail::is_valid(action), "MOP bank action must be Keep or Release");
        return encode(hal::to_underlying(action), outer_count, inner_count);
    }

    /**
     * @brief Run a SW-bank Template 1 configuration with optional inline loop-count overrides.
     *
     * @param bank: Bank to execute, values = <Bank0/Bank1>.
     * @param outer_override: Issue-time outer count override ([1, 1023]), or 0 to use programmed LOOP0_LEN.
     * @param inner_override: Issue-time inner count override ([1, 511]), or 0 to use programmed LOOP1_LEN.
     * @note Program @p bank with a Template 1 configuration via @ref program first.
     */
    inline __attribute__((always_inline)) static void run(
        const Bank bank = Bank::Bank0, const std::uint32_t outer_override = 0, const std::uint32_t inner_override = 0)
    {
        hal::detail::require(detail::is_valid(bank), "MOP bank must be Bank0 or Bank1");
        hal::run(encode(hal::to_underlying(bank), outer_override, inner_override));
    }

    /**
     * @brief Run SW Bank0's Template 1 configuration with issue-time loop-count overrides.
     *
     * @param outer_override: Issue-time outer count override ([1, 1023]), or 0 to use programmed LOOP0_LEN.
     * @param inner_override: Issue-time inner count override ([1, 511]), or 0 to use programmed LOOP1_LEN.
     */
    inline __attribute__((always_inline)) static void run(const std::uint32_t outer_override, const std::uint32_t inner_override = 0)
    {
        run(Bank::Bank0, outer_override, inner_override);
    }

    /**
     * @brief Run the active HW automatic-handoff Template 1 configuration with optional inline overrides.
     *
     * @param action: Handoff action, values = <Keep/Release>.
     * @param outer_override: Issue-time outer count override ([1, 1023]), or 0 to use programmed LOOP0_LEN.
     * @param inner_override: Issue-time inner count override ([1, 511]), or 0 to use programmed LOOP1_LEN.
     * @note Stage and publish a Template 1 configuration via @ref program_queued first.
     */
    inline __attribute__((always_inline)) static void run_queued(
        const BankAction action = BankAction::Release, const std::uint32_t outer_override = 0, const std::uint32_t inner_override = 0)
    {
        hal::detail::require(detail::is_valid(action), "MOP bank action must be Keep or Release");
        hal::run(encode(hal::to_underlying(action), outer_override, inner_override));
    }
};

} // namespace hal::mop
