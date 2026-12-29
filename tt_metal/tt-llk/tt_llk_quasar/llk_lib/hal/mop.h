// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "ckernel_ops.h"
#include "nop.h"
#include "sync.h"
#include "t6_mop_config_map.h"
#include "tt_t6_trisc_map.h"
#include "utils/helpers.h"
#include "utils/operation.h"
#include "utils/sequence.h"
#include "utils/validate.h"

namespace hal::mop
{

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
 * @brief Hold a complete MOP expander configuration built by @ref foreach_mask_bit or @ref loop.
 *
 * @tparam Plan: Compile-time shape that selects which MopCfg words @ref Slot::program writes.
 * @note Spell the type as `mop::cfg`; class template argument deduction recovers the plan.
 */
template <typename Plan>
struct cfg;

namespace detail
{
struct Committer;
} // namespace detail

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
    static_assert(
        count == 1 || count == 2 || count == 4 || count == 5, "Template 0 MOP if_clear must be {a0}, {a0, b}, {a0, a1, a2, a3}, or {a0, a1, a2, a3, b}");
    static_assert((std::is_same_v<Instructions, Operation> && ...), "Template 0 MOP if_clear must take hal::Operation instructions");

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
        "Template 0 MOP if_clear must be a sequence of 1, 2, 4, or 5 instructions");
    return if_clear(Ops...);
}

/** @brief Issue a planned sequence of one or two instructions (skip_a0, then skip_b) on a set mask bit. */
template <Operation... Ops>
constexpr auto otherwise(Sequence<Ops...>)
{
    static_assert(sizeof...(Ops) <= 2, "Template 0 MOP otherwise must be a sequence of 1 or 2 instructions");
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
    friend struct detail::Committer;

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
    static_assert(HasB == HasSkipB, "Template 0 MOP if_clear must have a b op exactly when otherwise has a skip_b op (InsnB and SkipB share one flag)");

    return cfg<detail::Template0Plan<HasA123, HasB>>(clear, set);
}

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
    static_assert(sizeof...(Ops) == 1, "MOP slot must be a sequence of exactly 1 instruction");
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
    friend struct detail::Committer;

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
constexpr InnerLoop<Count> loop(const Operation op, const Operation alternate_op = nop::operation::thread())
{
    return {op, alternate_op};
}

/** @brief Build a Template 1 inner loop from a planned sequence of one or two instructions (op, then alternate_op). */
template <std::uint32_t Count, Operation... Ops>
constexpr InnerLoop<Count> loop(Sequence<Ops...>)
{
    static_assert(sizeof...(Ops) <= 2, "Template 1 MOP inner loop must be a sequence of 1 or 2 instructions");
    return loop<Count>(Ops...);
}

namespace detail
{
template <std::uint32_t Outer, bool HasEndOp, std::uint32_t Inner>
constexpr cfg<Template1Plan<Outer, Inner, HasEndOp>> make_loop(
    const Operation start_op, const InnerLoop<Inner> inner, const Operation end_op, const Operation second_end_op)
{
    hal::detail::require(!is_nop(end_op) || is_nop(second_end_op), "Template 1 MOP second end op requires a first end op");

    // The expander replaces the last op of the body, so repeating it keeps the issued sequence unchanged.
    const Operation last_op = is_nop(inner.alternate_op) ? inner.op : inner.alternate_op;

    return cfg<Template1Plan<Outer, Inner, HasEndOp>>(start_op, inner, end_op, second_end_op, last_op, last_op);
}
} // namespace detail

/**
 * @brief Build a Template 1 configuration around an inner loop.
 *
 * @tparam Outer: Programmed outer iteration count (register width = 10 bits, valid values = <1-1023>).
 * @param inner: Inner loop, built by @ref loop, as in `mop::loop<2>(mop::loop<4>(op))`.
 * @note Overloads add a start op before the inner loop and up to two end ops after it.
 *       Both loop counts must be non-zero to avoid zero-length MOP hangs and empty-inner-loop
 *       hardware anomalies; non-zero @ref Overrides on a run replace the programmed counts.
 */
template <std::uint32_t Outer, std::uint32_t Inner>
constexpr auto loop(const InnerLoop<Inner> inner)
{
    return detail::make_loop<Outer, false>(nop::operation::thread(), inner, nop::operation::thread(), nop::operation::thread());
}

/** @brief Build a Template 1 configuration that issues start_op before each inner loop. */
template <std::uint32_t Outer, std::uint32_t Inner>
constexpr auto loop(const Operation start_op, const InnerLoop<Inner> inner)
{
    return detail::make_loop<Outer, false>(start_op, inner, nop::operation::thread(), nop::operation::thread());
}

/** @brief Issue one or two end ops after each inner loop. */
template <std::uint32_t Outer, std::uint32_t Inner>
constexpr auto loop(const InnerLoop<Inner> inner, const Operation end_op, const Operation second_end_op = nop::operation::thread())
{
    return detail::make_loop<Outer, true>(nop::operation::thread(), inner, end_op, second_end_op);
}

/** @brief Issue start_op before and one or two end ops after each inner loop. */
template <std::uint32_t Outer, std::uint32_t Inner>
constexpr auto loop(const Operation start_op, const InnerLoop<Inner> inner, const Operation end_op, const Operation second_end_op = nop::operation::thread())
{
    return detail::make_loop<Outer, true>(start_op, inner, end_op, second_end_op);
}

/** @brief As the start-op form, with the start op given as a planned sequence of one instruction. */
template <std::uint32_t Outer, std::uint32_t Inner, Operation... Start>
constexpr auto loop(const Sequence<Start...> start, const InnerLoop<Inner> inner)
{
    return loop<Outer>(detail::single(start), inner);
}

/** @brief As the end-op form, with the end ops given as a planned sequence of one or two instructions. */
template <std::uint32_t Outer, std::uint32_t Inner, Operation... End>
constexpr auto loop(const InnerLoop<Inner> inner, Sequence<End...>)
{
    static_assert(sizeof...(End) <= 2, "Template 1 MOP end ops must be a sequence of 1 or 2 instructions");
    return loop<Outer>(inner, End...);
}

/** @brief As the start- and end-op form, with the end ops given as a planned sequence of one or two instructions. */
template <std::uint32_t Outer, std::uint32_t Inner, Operation... End>
constexpr auto loop(const Operation start_op, const InnerLoop<Inner> inner, Sequence<End...>)
{
    static_assert(sizeof...(End) <= 2, "Template 1 MOP end ops must be a sequence of 1 or 2 instructions");
    return loop<Outer>(start_op, inner, End...);
}

/** @brief As the start- and end-op form, with the start op given as a planned sequence of one instruction. */
template <std::uint32_t Outer, std::uint32_t Inner, Operation... Start>
constexpr auto loop(
    const Sequence<Start...> start, const InnerLoop<Inner> inner, const Operation end_op, const Operation second_end_op = nop::operation::thread())
{
    return loop<Outer>(detail::single(start), inner, end_op, second_end_op);
}

/** @brief As the start- and end-op form, with both given as planned sequences (one start instruction, one or two end instructions). */
template <std::uint32_t Outer, std::uint32_t Inner, Operation... Start, Operation... End>
constexpr auto loop(const Sequence<Start...> start, const InnerLoop<Inner> inner, const Sequence<End...> end)
{
    return loop<Outer>(detail::single(start), inner, end);
}

/**
 * @brief Select who writes the high 24 bits of a Template 0 mask, which runs of more than 8 iterations read.
 */
enum class MaskHigh : std::uint8_t
{
    Auto,   // run writes them with MOP_CFG when needed; operation rejects a run that reads them
    Preset, // the caller wrote them with configure_mask_high; nothing writes or checks them
};

/**
 * @brief Template 1 issue-time loop counts, a compile-time argument. Zero keeps the corresponding programmed count.
 *
 * The inline fields are narrower than the MopCfg loop-length registers: `outer` is 10 bits ([1, 1023]) and
 * `inner` is 9 bits ([1, 511], although the programmed LOOP1_LEN accepts up to 1023).
 */
struct Overrides
{
    std::uint32_t outer = 0; ///< Outer count override, or 0 for the programmed LOOP0_LEN.
    std::uint32_t inner = 0; ///< Inner count override, or 0 for the programmed LOOP1_LEN.
};

namespace detail
{
struct Committer
{
    template <bool Queued, Bank Selected, typename Plan>
    static inline __attribute__((always_inline)) void commit(const cfg<Plan> &config)
    {
        config.template commit<Queued, Selected>();
    }
};

template <typename Config>
struct ConfigTraits
{
    static constexpr bool is_cfg = false;
};

template <typename Plan>
struct ConfigTraits<cfg<Plan>>
{
    static constexpr bool is_cfg      = true;
    static constexpr MopTemplate tmpl = Plan::tmpl;
};

template <MopTemplate Tmpl, bool Queued, Bank Selected, typename Config>
inline __attribute__((always_inline)) void program_config(const Config &config)
{
    static_assert(ConfigTraits<Config>::is_cfg, "MOP program must take a configuration built by mop::foreach_mask_bit or two nested mop::loop calls");
    if constexpr (ConfigTraits<Config>::is_cfg)
    {
        constexpr MopTemplate given = ConfigTraits<Config>::tmpl;
        static_assert(
            Tmpl != MopTemplate::Template0 || given == MopTemplate::Template0,
            "MOP Template0 slot must be programmed with a configuration built by mop::foreach_mask_bit, not mop::loop");
        static_assert(
            Tmpl != MopTemplate::Template1 || given == MopTemplate::Template1,
            "MOP Template1 slot must be programmed with a configuration built by mop::loop, not mop::foreach_mask_bit");
        if constexpr (given == Tmpl)
        {
            Committer::commit<Queued, Selected>(config);
        }
    }
}

/**
 * Quasar splits Template 0's 32-bit z-mask into 8 inline low bits in MOP and 24 high bits in MOP_CFG.
 * Iteration i reads mask bit i; iterations from 32 on read a clear bit.
 */
struct Template0Issue
{
    // Inline MOP/MOP_CFG opcode field widths (independent of MopCfg register widths).
    static constexpr std::uint32_t INLINE_COUNT_WIDTH = 7;
    static constexpr std::uint32_t MASK_LO_WIDTH      = 8;
    static constexpr std::uint32_t MASK_LO            = (1u << MASK_LO_WIDTH) - 1u;
    static constexpr std::uint32_t MASK_WIDTH         = 32;

    template <std::uint32_t Count, std::uint32_t Mask>
    static constexpr void check_mask()
    {
        static_assert(Count != 0u && Count <= (1u << INLINE_COUNT_WIDTH), "Template 0 MOP inline count must be in [1, 128]");
        static_assert(Count >= MASK_WIDTH || (Mask >> Count) == 0u, "Template 0 MOP mask must not set bits at or above Count; no iteration reads them");
    }

    template <std::uint32_t Count, std::uint32_t Mask, MaskHigh High, auto Selection>
    static constexpr Operation encode()
    {
        check_mask<Count, Mask>();
        static_assert(High == MaskHigh::Auto || High == MaskHigh::Preset, "Template 0 MOP MaskHigh must be Auto or Preset");
        static_assert(
            High != MaskHigh::Auto || Count <= MASK_LO_WIDTH,
            "Template 0 MOP operation cannot write the high 24 mask bits; use configure_mask_high and MaskHigh::Preset");
        constexpr auto done = bank_bit<Selection>();
        return hal::detail::make_operation(TT_OP_MOP(0 /*mop_type*/, done, Count - 1u, Mask & MASK_LO));
    }

    template <std::uint32_t Mask>
    static inline __attribute__((always_inline)) void configure_mask_high()
    {
        hal::detail::run_immediate<TT_OP_MOP_CFG(Mask >> MASK_LO_WIDTH)>();
    }

    template <std::uint32_t Count, std::uint32_t Mask, MaskHigh High, auto Selection>
    static inline __attribute__((always_inline)) void run()
    {
        if constexpr (High == MaskHigh::Auto && Count > MASK_LO_WIDTH)
        {
            configure_mask_high<Mask>();
            hal::run(encode<Count, Mask, MaskHigh::Preset, Selection>());
        }
        else
        {
            hal::run(encode<Count, Mask, High, Selection>());
        }
    }
};

struct Template1Issue
{
    // Inline Template 1 MOP opcode override widths (derived from TT_OP_MOP, independent of register widths).
    static constexpr std::uint32_t INLINE_OUTER_OVERRIDE_WIDTH = 10;
    static constexpr std::uint32_t INLINE_INNER_OVERRIDE_WIDTH = 9;

    template <Overrides Counts, auto Selection>
    static constexpr Operation encode()
    {
        static_assert(
            fits_in_bits(Counts.outer, INLINE_OUTER_OVERRIDE_WIDTH), "Template 1 MOP outer count override must be in [1, 1023], or 0 to keep LOOP0_LEN");
        static_assert(
            fits_in_bits(Counts.inner, INLINE_INNER_OVERRIDE_WIDTH), "Template 1 MOP inner count override must be in [1, 511], or 0 to keep LOOP1_LEN");
        constexpr auto done = bank_bit<Selection>();
        // outer occupies bits [18:9] and inner bits [8:0] of the MOP word.
        return hal::detail::make_operation(TT_OP_MOP(1 /*mop_type*/, done, 0 /*loop_count*/, (Counts.outer << INLINE_INNER_OVERRIDE_WIDTH) | Counts.inner));
    }
};
} // namespace detail

/**
 * @brief Name one MopCfg bank in SW bank-control mode (MOP_CONFIG.sw_control = 1) and the template it holds.
 *
 * Declare a slot once where both the init and the execute halves of an op see it, program it in init,
 * and run it in execute:
 * @code
 * inline constexpr hal::mop::Slot<hal::mop::MopTemplate::Template1> ELTWISE_MOP {};
 * ELTWISE_MOP.program(hal::mop::loop<2>(hal::mop::loop<4>(op))); // init
 * ELTWISE_MOP.run<hal::mop::Overrides {.inner = 2}>();            // execute
 * @endcode
 * A slot is empty; it holds no state and costs nothing to copy or name.
 *
 * @tparam Tmpl: MOP template the bank holds, values = <Template0/Template1>.
 * @tparam Selected: MopCfg bank, values = <Bank0/Bank1>.
 * @note Program the slot before running it; reprogramming its bank through another slot replaces the contents.
 *       Wait for @ref hal::sync::wait::mop_expander_idle before running the other SW bank while one bank is
 *       still expanding. Do not mix SW slots with a @ref Queue in one kernel without reconciling bank state.
 */
template <MopTemplate Tmpl, Bank Selected = Bank::Bank0>
struct Slot
{
    static_assert(Tmpl == MopTemplate::Template0 || Tmpl == MopTemplate::Template1, "MOP template must be Template0 or Template1");
};

/**
 * @brief Name the HW automatic-handoff MOP queue (MOP_CONFIG.sw_control = 0) and the template it holds.
 *
 * Use a @ref Slot by default; use a queue only to program the next configuration while the current one is
 * still expanding. Declare, program and run it as a @ref Slot. Each run ends with a @ref BankAction: @ref BankAction::Keep
 * for repeated runs, @ref BankAction::Release (the default) on the last run to hand the bank back.
 *
 * @tparam Tmpl: MOP template the queued bank holds, values = <Template0/Template1>.
 * @note If the queued template invokes REPLAY, coordinate replay bank ownership separately.
 *       Do not mix with a SW @ref Slot in one kernel without reconciling bank state.
 */
template <MopTemplate Tmpl>
struct Queue
{
    static_assert(Tmpl == MopTemplate::Template0 || Tmpl == MopTemplate::Template1, "MOP template must be Template0 or Template1");
};

/**
 * @brief A SW-bank Template 0 slot, programmed with @ref foreach_mask_bit.
 *
 * Runs take a compile-time count (1-128) and mask: iteration i issues the if_clear ops when mask bit i
 * is clear and the otherwise ops when it is set.
 */
template <Bank Selected>
struct Slot<MopTemplate::Template0, Selected>
{
private:
    // Instantiated with the slot, so an invalid bank fails where the slot is declared.
    static constexpr std::uint32_t DONE = detail::bank_bit<Selected>();

public:
    /**
     * @brief Program this bank in SW bank-control mode.
     *
     * Waits for preceding MOP expansions, selects SW bank control (MOP_CONFIG = 2), and writes the active
     * words of @p config (skipping disabled InsnA1-3 and InsnB/SkipB groups).
     *
     * @param config: Configuration built by @ref foreach_mask_bit.
     */
    template <typename Config>
    static inline __attribute__((always_inline)) void program(const Config &config)
    {
        detail::program_config<MopTemplate::Template0, false, Selected>(config);
    }

    /**
     * @brief Run this slot.
     *
     * @tparam Count: Number of expansion iterations, valid values = <1-128>.
     * @tparam Mask: Per-iteration selector mask, consumed least-significant bit first; bits at or above Count must be
     *         clear, and iterations from 32 on read a clear bit.
     * @tparam High: Who writes the high 24 mask bits, values = <Auto/Preset>.
     */
    template <std::uint32_t Count, std::uint32_t Mask = 0, MaskHigh High = MaskHigh::Auto>
    static inline __attribute__((always_inline)) void run()
    {
        detail::Template0Issue::run<Count, Mask, High, Selected>();
    }

    /** @brief Encode the MOP that @ref run issues, without issuing it. Counts above 8 require @ref MaskHigh::Preset. */
    template <std::uint32_t Count, std::uint32_t Mask = 0, MaskHigh High = MaskHigh::Auto>
    static constexpr Operation operation()
    {
        return detail::Template0Issue::encode<Count, Mask, High, Selected>();
    }

    /**
     * @brief Write the high 24 bits of a mask with MOP_CFG for later runs with @ref MaskHigh::Preset.
     *
     * @tparam Mask: Full 32-bit per-iteration selector mask; bits 8-31 are written.
     */
    template <std::uint32_t Mask>
    static inline __attribute__((always_inline)) void configure_mask_high()
    {
        detail::Template0Issue::configure_mask_high<Mask>();
    }
};

/**
 * @brief A SW-bank Template 1 slot, programmed with @ref loop.
 *
 * Runs take optional compile-time loop-count @ref Overrides; zero fields keep the programmed counts.
 */
template <Bank Selected>
struct Slot<MopTemplate::Template1, Selected>
{
private:
    // Instantiated with the slot, so an invalid bank fails where the slot is declared.
    static constexpr std::uint32_t DONE = detail::bank_bit<Selected>();

public:
    /**
     * @brief Program this bank in SW bank-control mode.
     *
     * Waits for preceding MOP expansions, selects SW bank control (MOP_CONFIG = 2), and writes the active
     * words of @p config (skipping EndOp1 when unused).
     *
     * @param config: Configuration built by @ref loop.
     */
    template <typename Config>
    static inline __attribute__((always_inline)) void program(const Config &config)
    {
        detail::program_config<MopTemplate::Template1, false, Selected>(config);
    }

    /** @brief Run this slot; @p Counts zero fields keep the programmed counts. */
    template <Overrides Counts = Overrides {}>
    static inline __attribute__((always_inline)) void run()
    {
        hal::run(operation<Counts>());
    }

    /** @brief Encode the MOP that @ref run issues, without issuing it. */
    template <Overrides Counts = Overrides {}>
    static constexpr Operation operation()
    {
        return detail::Template1Issue::encode<Counts, Selected>();
    }
};

/** @brief The HW automatic-handoff Template 0 queue, programmed with @ref foreach_mask_bit. */
template <>
struct Queue<MopTemplate::Template0>
{
    /**
     * @brief Stage and publish a configuration.
     *
     * Writes the active words of @p config to the hardware-aliased Bank 0 register window (the writes
     * block while both banks are occupied) and publishes the bank by writing MOP_CONFIG = 1
     * (cfg_done = 1, sw_control = 0).
     *
     * @param config: Configuration built by @ref foreach_mask_bit.
     */
    template <typename Config>
    static inline __attribute__((always_inline)) void program(const Config &config)
    {
        detail::program_config<MopTemplate::Template0, true, Bank::Bank0>(config);
    }

    /**
     * @brief Run the active queued configuration.
     *
     * @tparam Count: Number of expansion iterations, valid values = <1-128>.
     * @tparam Mask: Per-iteration selector mask, as for @ref Slot::run.
     * @tparam High: Who writes the high 24 mask bits, values = <Auto/Preset>.
     * @tparam Action: Handoff action, values = <Keep/Release>.
     */
    template <std::uint32_t Count, std::uint32_t Mask = 0, MaskHigh High = MaskHigh::Auto, BankAction Action = BankAction::Release>
    static inline __attribute__((always_inline)) void run()
    {
        detail::Template0Issue::run<Count, Mask, High, Action>();
    }

    /** @brief Encode the MOP that @ref run issues, without issuing it. Counts above 8 require @ref MaskHigh::Preset. */
    template <std::uint32_t Count, std::uint32_t Mask = 0, MaskHigh High = MaskHigh::Auto, BankAction Action = BankAction::Release>
    static constexpr Operation operation()
    {
        return detail::Template0Issue::encode<Count, Mask, High, Action>();
    }

    /** @brief As @ref Slot::configure_mask_high. */
    template <std::uint32_t Mask>
    static inline __attribute__((always_inline)) void configure_mask_high()
    {
        detail::Template0Issue::configure_mask_high<Mask>();
    }
};

/** @brief The HW automatic-handoff Template 1 queue, programmed with @ref loop. */
template <>
struct Queue<MopTemplate::Template1>
{
    /**
     * @brief Stage and publish a configuration, as for the Template 0 queue.
     *
     * @param config: Configuration built by @ref loop.
     */
    template <typename Config>
    static inline __attribute__((always_inline)) void program(const Config &config)
    {
        detail::program_config<MopTemplate::Template1, true, Bank::Bank0>(config);
    }

    /**
     * @brief Run the active queued configuration.
     *
     * @tparam Counts: Issue-time loop counts; zero fields keep the programmed counts.
     * @tparam Action: Handoff action, values = <Keep/Release>.
     */
    template <Overrides Counts = Overrides {}, BankAction Action = BankAction::Release>
    static inline __attribute__((always_inline)) void run()
    {
        hal::run(operation<Counts, Action>());
    }

    /** @brief Encode the MOP that @ref run issues, without issuing it. */
    template <Overrides Counts = Overrides {}, BankAction Action = BankAction::Release>
    static constexpr Operation operation()
    {
        return detail::Template1Issue::encode<Counts, Action>();
    }
};

} // namespace hal::mop
