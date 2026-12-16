// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>
#include <utility>

#include "counters.h"

/**
 * @brief Compile-time multi-counter instruction fusion for Quasar RWC updates (`SETRWC`, `INCRWC`).
 *
 * Each requested counter transition in @ref hal::rwc::Counters maps directly to at most one hardware
 * instruction (potentially shared with other transitions), yielding at most four instructions total
 * and minimal `(instruction count, SETRWC count)` among direct, unsplit plans.
 *
 * Instruction ordering guarantees:
 * - Deterministic `SETRWC` slot order (`src_a`, `src_b`, `dest`, `sfpu_sp` creation order).
 * - `fidelity` and `clear_dvalid` controls attached exactly once (to `sets[0]`).
 * - `INCRWC` emitted last.
 * - `INCRWC` preferred on equal-cost plans to avoid the `SETRWC` math pipeline stall.
 *
 * @note `Step(0)` normalizes to a no-op during construction (unlike `Rewind {}`, `Save(0)`, and
 *       `Clear {}`, which all have counter side effects): `Step(0)` alongside other updates is
 *       dropped instead of emitting an empty `INCRWC`, while a descriptor whose only entry is
 *       `Step(0)` is rejected as empty. Contrast with Layer 1 @ref hal::rwc::IncRwc, which permits
 *       explicit `Step(0)` for dynamic runtime strides.
 */
namespace hal::rwc
{

namespace detail
{

enum class Op : std::uint8_t
{
    None      = 0u,
    Set       = 1u,
    Step      = 2u,
    AdvanceCr = 3u,
    Save      = 4u,
};

inline constexpr std::uint32_t MAX_PLAN_OPS = 4u;

} // namespace detail

/** @brief Optional `SrcA`/`SrcB` (`AllowSave = false`) or `Dest` (`AllowSave = true`) update for @ref Counters. */
template <bool AllowSave>
struct CounterUpdate
{
    detail::Op op       = detail::Op::None;
    std::uint32_t value = 0u;

    constexpr CounterUpdate() = default;

    constexpr __attribute__((always_inline)) CounterUpdate(const Set s) : op(detail::Op::Set), value(s.value)
    {
    }

    constexpr __attribute__((always_inline)) CounterUpdate(Clear) : op(detail::Op::Set), value(0u)
    {
    }

    // Step(0) has no counter side effect; normalize it to Op::None immediately.
    constexpr __attribute__((always_inline)) CounterUpdate(const Step s) : op(s.value == 0u ? detail::Op::None : detail::Op::Step), value(s.value)
    {
    }

    constexpr __attribute__((always_inline)) CounterUpdate(const AdvanceCr s) : op(detail::Op::AdvanceCr), value(s.value)
    {
    }

    constexpr __attribute__((always_inline)) CounterUpdate(Rewind) : op(detail::Op::AdvanceCr), value(0u)
    {
    }

    template <bool Enabled = AllowSave, std::enable_if_t<Enabled, int> = 0>
    constexpr __attribute__((always_inline)) CounterUpdate(const Save s) : op(detail::Op::Save), value(s.value)
    {
    }
};

using SrcUpdate  = CounterUpdate<false>;
using DestUpdate = CounterUpdate<true>;

/** @brief Optional `SfpuSp` update (`Set` or `Clear`) for @ref Counters. */
struct SpUpdate
{
    bool set            = false;
    std::uint32_t value = 0u;

    constexpr SpUpdate() = default;

    constexpr __attribute__((always_inline)) SpUpdate(const Set s) : set(true), value(s.value)
    {
    }

    constexpr __attribute__((always_inline)) SpUpdate(Clear) : set(true), value(0u)
    {
    }
};

/**
 * @brief Compile-time descriptor updating any subset of Quasar's RWC counters and source bank clears.
 *
 * @note `Step(0)` normalizes to a no-op (dropped alongside other updates; rejected alone as empty).
 */
struct Counters
{
    SrcUpdate src_a          = {};
    SrcUpdate src_b          = {};
    DestUpdate dest          = {};
    FidelityUpdate fidelity  = {};
    SpUpdate sfpu_sp         = {};
    ClearDvalid clear_dvalid = ClearDvalid::None;

    constexpr bool has_step() const
    {
        return src_a.op == detail::Op::Step || src_b.op == detail::Op::Step || dest.op == detail::Op::Step;
    }

    constexpr bool empty() const
    {
        return src_a.op == detail::Op::None && src_b.op == detail::Op::None && dest.op == detail::Op::None && !fidelity.clear && !sfpu_sp.set &&
               clear_dvalid == ClearDvalid::None;
    }
};

/** @brief Build a @ref Counters descriptor resetting all math counters (`SrcA`, `SrcB`, `Dest`, `Fidelity`). */
[[nodiscard]] constexpr Counters reset_all_math(const ClearDvalid clear = ClearDvalid::None)
{
    return {
        .src_a        = Clear {},
        .src_b        = Clear {},
        .dest         = Clear {},
        .fidelity     = Clear {},
        .clear_dvalid = clear,
    };
}

namespace detail
{

struct Plan
{
    SetRwc sets[MAX_PLAN_OPS] {};
    std::uint32_t set_count = 0u;
    IncRwc increment {};
    bool has_increment = false;

    constexpr std::uint32_t total_instructions() const
    {
        return set_count + (has_increment ? 1u : 0u);
    }

    constexpr hal::Operation operation(const std::size_t index) const
    {
        return (index < set_count) ? sets[index].operation() : increment.operation();
    }
};

// Target-specific validation (also rejects forged `op` mutations).
template <bool AllowSave>
constexpr bool is_valid(const CounterUpdate<AllowSave> update, const std::uint32_t inc_max)
{
    switch (update.op)
    {
        case Op::None:
            return true;
        case Op::Step:
            return update.value <= inc_max;
        case Op::Set:
        case Op::AdvanceCr:
            return update.value <= SETRWC_VAL_MAX;
        case Op::Save:
            return AllowSave && update.value <= SETRWC_VAL_MAX;
        default:
            return false;
    }
}

constexpr bool is_valid(const SpUpdate update)
{
    return !update.set || update.value <= SETRWC_VAL_MAX;
}

constexpr SetRwc& add_to_setrwc(Plan& p, const std::uint32_t value, const bool add_save, const bool add_sp)
{
    for (std::uint32_t i = 0u; i < p.set_count; ++i)
    {
        // Dest Save (C_TO_CR_MODE) cannot share a SETRWC with SfpuSp.
        const bool compatible = !((p.sets[i].dest == DestSetMode::Save) && add_sp) && !(add_save && p.sets[i].sfpu_sp);
        if (p.sets[i].value == value && compatible)
        {
            return p.sets[i];
        }
    }
    SetRwc& slot = p.sets[p.set_count++];
    slot.value   = value;
    return slot;
}

template <typename SetModeT>
constexpr SetModeT to_set_mode(const Op op)
{
    switch (op)
    {
        case Op::Set:
            return SetModeT::Set;
        case Op::AdvanceCr:
            return SetModeT::AdvanceCr;
        case Op::Save:
            if constexpr (std::is_same_v<SetModeT, DestSetMode>)
            {
                return DestSetMode::Save;
            }
            __builtin_trap();
        default:
            __builtin_trap();
    }
}

template <bool AllowSave, typename SetModeT>
constexpr void route_counter(
    Plan& p,
    const CounterUpdate<AllowSave> update,
    const std::uint32_t inc_max,
    const bool allow_incrwc,
    SetModeT SetRwc::* set_field,
    IncStep IncRwc::* inc_field)
{
    if (update.op == Op::None)
    {
        return;
    }
    if (allow_incrwc && (update.op == Op::Step || (update.op == Op::AdvanceCr && update.value <= inc_max)))
    {
        p.increment.*inc_field = (update.op == Op::AdvanceCr) ? IncStep(AdvanceCr(update.value)) : IncStep(Step(update.value));
        p.has_increment        = true;
        return;
    }
    add_to_setrwc(p, update.value, update.op == Op::Save /*add_save*/, false /*add_sp*/).*set_field = to_set_mode<SetModeT>(update.op);
}

constexpr Plan build_plan(const Counters& d, const bool allow_incrwc)
{
    Plan p {};
    route_counter(p, d.src_a, INCRWC_SRC_MAX, allow_incrwc, &SetRwc::src_a, &IncRwc::src_a);
    route_counter(p, d.src_b, INCRWC_SRC_MAX, allow_incrwc, &SetRwc::src_b, &IncRwc::src_b);
    route_counter(p, d.dest, INCRWC_DEST_MAX, allow_incrwc, &SetRwc::dest, &IncRwc::dest);
    if (d.sfpu_sp.set)
    {
        add_to_setrwc(p, d.sfpu_sp.value, false /*add_save*/, true /*add_sp*/).sfpu_sp = true;
    }
    if (d.fidelity.clear || d.clear_dvalid != ClearDvalid::None)
    {
        if (p.set_count == 0u)
        {
            p.set_count = 1u;
        }
        p.sets[0].fidelity     = d.fidelity;
        p.sets[0].clear_dvalid = d.clear_dvalid;
    }
    return p;
}

// Without INCRWC, all updates must use SETRWC (candidate A).
// With INCRWC, moving every eligible transition into it cannot
// increase the number of SETRWC instructions (candidate B).
// Minimize (total_instructions, set_count) to avoid unnecessary SETRWC stalls.
constexpr Plan plan(const Counters& d)
{
    const Plan b = build_plan(d, true /*allow_incrwc*/);
    if (d.has_step())
    {
        return b;
    }
    const Plan a = build_plan(d, false /*allow_incrwc*/);
    return a.total_instructions() < b.total_instructions() ? a : b;
}

template <Counters Descriptor>
constexpr bool check_descriptor()
{
    static_assert(is_valid(Descriptor.clear_dvalid), "Counters clear_dvalid must be None, SrcA, SrcB, or Both");
    static_assert(!Descriptor.empty(), "Counters descriptor must update at least one counter or clear a source bank");
    static_assert(is_valid(Descriptor.src_a, INCRWC_SRC_MAX), "Counters src_a operation or value is invalid (Step <= 31, Set/AdvanceCr <= 1023)");
    static_assert(is_valid(Descriptor.src_b, INCRWC_SRC_MAX), "Counters src_b operation or value is invalid (Step <= 31, Set/AdvanceCr <= 1023)");
    static_assert(is_valid(Descriptor.dest, INCRWC_DEST_MAX), "Counters dest operation or value is invalid (Step <= 255, Set/AdvanceCr/Save <= 1023)");
    static_assert(is_valid(Descriptor.sfpu_sp), "Counters sfpu_sp value must fit in 10 bits (<= 1023)");
    return is_valid(Descriptor.clear_dvalid) && !Descriptor.empty() && is_valid(Descriptor.src_a, INCRWC_SRC_MAX) &&
           is_valid(Descriptor.src_b, INCRWC_SRC_MAX) && is_valid(Descriptor.dest, INCRWC_DEST_MAX) && is_valid(Descriptor.sfpu_sp);
}

template <Counters Descriptor, std::size_t... Is>
inline __attribute__((always_inline)) void emit_plan(std::index_sequence<Is...>)
{
    constexpr Plan p = plan(Descriptor);
    (hal::detail::run_immediate<static_cast<std::uint32_t>(p.operation(Is))>(), ...);
}

} // namespace detail

/**
 * @brief Encode a compile-time @ref Counters descriptor as one `SETRWC` or `INCRWC` instruction for MOP/replay.
 *
 * Fails compilation via `static_assert` if @p Descriptor requires more than one instruction.
 * `Step(0)` normalizes to a no-op (dropped alongside other updates; rejected alone as empty).
 */
template <Counters Descriptor>
[[nodiscard]] constexpr hal::Operation operation()
{
    if constexpr (detail::check_descriptor<Descriptor>())
    {
        constexpr detail::Plan p = detail::plan(Descriptor);
        static_assert(p.total_instructions() == 1u, "Expected a single RWC instruction; use set<Descriptor>() instead");
        if constexpr (p.total_instructions() == 1u)
        {
            return p.operation(0u);
        }
    }
    return hal::detail::make_operation(TT_OP_NOP);
}

/**
 * @brief Issue a compile-time @ref Counters update as immediate `SETRWC` / `INCRWC` instructions.
 *
 * Emits at most four instructions total and minimizes `(instruction count, SETRWC count)` among
 * direct, unsplit plans (each transition maps to one hardware instruction, `INCRWC` preferred on
 * equal-cost ties, `fidelity`/`clear_dvalid` attached once to `sets[0]`, and `INCRWC` emitted last).
 * `Step(0)` normalizes to a no-op (dropped alongside other updates; rejected alone as empty).
 */
template <Counters Descriptor>
inline __attribute__((always_inline)) void set()
{
    if constexpr (detail::check_descriptor<Descriptor>())
    {
        constexpr std::size_t count = detail::plan(Descriptor).total_instructions();
        detail::emit_plan<Descriptor>(std::make_index_sequence<count> {});
    }
}

} // namespace hal::rwc
