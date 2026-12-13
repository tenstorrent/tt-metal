// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Configured state between calls (spec draft A1). Opt-in per kernel: LLK2_KEEP_CONFIGURED 1, defined before any
// LLK 2.0 header (default 0: every call configures, and none of this is compiled in).
//
// With it on, each thread keeps `held`: the tag of the plan whose configuration its units still hold, or null when
// unknown. An llk_lib entry whose plan is cacheable (see each op) then configures only when `held` is not its own
// tag, and records its tag after a full configure; when the tag matches it runs execute alone (after the counter
// resets its configure would end with). Each thread (TRISC) is its own ELF, so `held` is per thread.
//
// Invalidation: EVERY configure in llk_lib starts with forget() (cacheable or not, on every thread), so anything
// a configure programs (config registers, address modifiers, MOP, replay buffer) clears the state, and the state
// is only ever a tag set right after that tag's own configure with no configure since. An op whose execute leaves
// its unit unlike its configure did is not cacheable (it still forgets). Kernel .bss is zeroed at every launch, so
// a kernel starts with null. Code outside llk2 that writes Tensix config (1.0 calls in a 2.0 kernel) must call
// llk::forget_configured_state() after it. LLK2_TEST_CONFIGURED_NEG (tests only): every held tag counts as a match.

#include <cstdint>

#ifndef LLK2_KEEP_CONFIGURED
#define LLK2_KEEP_CONFIGURED 0
#endif
static_assert(LLK2_KEEP_CONFIGURED == 0 || LLK2_KEEP_CONFIGURED == 1, "LLK2_KEEP_CONFIGURED must be 0 or 1");
// One run-time mechanism per kernel: the whole-plan tags here (LLK2_KEEP_CONFIGURED, today only the checker of
// .kept claims, LLK2_CHECK_KEPT) or the part-wise held state of the SDPA kernels (LLK2_PACK_KEEP_BASE,
// LLK2_UNPACK_KEEP_BASE in pack.h / unpack.h), never both. The compile-time scope (.kept, llk::prepare_*) sits on top
// of either: a kept call writes nothing, so it leaves whichever held state unchanged.
#if LLK2_KEEP_CONFIGURED && (defined(LLK2_PACK_KEEP_BASE) || defined(LLK2_UNPACK_KEEP_BASE))
#error "LLK2_KEEP_CONFIGURED and LLK2_PACK_KEEP_BASE / LLK2_UNPACK_KEEP_BASE are two run-time configured-state mechanisms: pick one"
#endif

namespace llk::llk_lib::configured
{

// LLK2_KEEP_CONFIGURED_THREADS (measurement aid): which threads keep their state, bit 0 unpack, 1 math, 2 pack;
// default all. A thread left out configures at every call, as with LLK2_KEEP_CONFIGURED 0.
#ifndef LLK2_KEEP_CONFIGURED_THREADS
#define LLK2_KEEP_CONFIGURED_THREADS 7
#endif
#if defined(UCK_CHLKC_UNPACK)
inline constexpr unsigned this_thread_bit = 1;
#elif defined(UCK_CHLKC_MATH)
inline constexpr unsigned this_thread_bit = 2;
#elif defined(UCK_CHLKC_PACK)
inline constexpr unsigned this_thread_bit = 4;
#else
inline constexpr unsigned this_thread_bit = 0;
#endif

inline constexpr bool enabled = LLK2_KEEP_CONFIGURED != 0 && (LLK2_KEEP_CONFIGURED_THREADS & this_thread_bit) != 0;

// The configuration this thread holds: a tag's address, or null (unknown).
inline const void* held = nullptr;

// Part of it, for an op whose configure splits in two (unpack: formats, then the walk): the tag of the first
// part, or null. Set only together with `held` (the full tag of a plan sharing that part).
inline const void* held_part = nullptr;

// Whether that configuration survives an SFPU op's configure and SFPI code (see forget_for_sfpu).
inline bool held_through_sfpu = false;

// The SFPU configuration this thread holds (a vec plan's tag), or null. Only kept for the check of a kept call.
inline const void* held_sfpu = nullptr;

// Nothing is known about this thread's configuration any more.
inline __attribute__((always_inline)) void forget()
{
    if constexpr (enabled)
    {
        held      = nullptr;
        held_part = nullptr;
        held_sfpu = nullptr;
    }
}

// An SFPU op's configure (vec*, on the math or the pack thread). It writes the SFPU's Dest mode and ADDR_MOD_7 with
// the values every FPU and pack configure gives them, ADDR_MOD_6 with math_configure_common's value or ADDR_MOD_5,
// SFPU-internal state, and replay slots from 0 (its own records, and the stock compiler's for SFPI code); never
// the MOP, the packer or unpacker config, ALU format fields, or address modifiers 0-4. A held configuration that
// uses none of those (copy, eltwise_binary, a Tiled pack: SurvivesSfpu below) is kept; any other is forgotten.
inline __attribute__((always_inline)) void forget_for_sfpu()
{
    if constexpr (enabled)
    {
        if (!held_through_sfpu)
        {
            held      = nullptr;
            held_part = nullptr;
        }
    }
}

// Run `configure` unless this thread still holds `tag`'s configuration; `skipped` runs instead when it does.
// SurvivesSfpu: the configuration uses no replay slot and no address modifier 5 or 6 of its own (forget_for_sfpu).
template <bool SurvivesSfpu = false, class Configure, class Skipped>
inline __attribute__((always_inline)) void configure_or_keep(const void* const tag, Configure&& configure, Skipped&& skipped)
{
    if constexpr (enabled)
    {
#if defined(LLK2_TEST_CONFIGURED_NEG)
        const bool keep = held != nullptr; // tests only: any held configuration counts as this one's
#else
        const bool keep = held == tag;
#endif
        if (keep)
        {
            skipped();
        }
        else
        {
            configure(); // starts with forget()
            held              = tag;
            held_through_sfpu = SurvivesSfpu;
        }
    }
    else
    {
        configure();
    }
}

// The two-part form: `configure` (both parts, starts with forget()) unless this thread holds `tag`'s whole
// configuration (`skipped` runs), or holds its first part (`tag`'s part_tag: `configure_rest` runs, the second
// part only, which must leave nothing of another plan's second part that this plan relies on).
template <bool SurvivesSfpu = false, class Configure, class ConfigureRest, class Skipped>
inline __attribute__((always_inline)) void configure_or_keep_part(
    const void* const tag, const void* const part_tag, Configure&& configure, ConfigureRest&& configure_rest, Skipped&& skipped)
{
    if constexpr (enabled)
    {
#if defined(LLK2_TEST_CONFIGURED_NEG)
        const bool keep = held != nullptr;
#else
        const bool keep = held == tag;
#endif
        if (keep)
        {
            skipped();
        }
        else if (held_part == part_tag)
        {
            configure_rest();
            held              = tag;
            held_through_sfpu = SurvivesSfpu;
        }
        else
        {
            configure(); // starts with forget()
            held              = tag;
            held_part         = part_tag;
            held_through_sfpu = SurvivesSfpu;
        }
    }
    else
    {
        configure();
    }
}

// Compile-time configured state (the scope form): a call made with Kept = true does not configure at all, by
// construction (no tag, no branch); the kernel states that its thread still holds this plan's configuration, from
// an llk::prepare_* call or an earlier call of the same plan with nothing configuring that unit in between.
// LLK2_CHECK_KEPT (tests, with LLK2_KEEP_CONFIGURED 1): a kept call whose plan is not held hangs, so a wrong claim
// fails a test run (and the default runtime state records what every configure leaves).
#ifndef LLK2_CHECK_KEPT
#define LLK2_CHECK_KEPT 0
#endif

inline __attribute__((always_inline)) void check_kept([[maybe_unused]] const void* const tag)
{
#if LLK2_CHECK_KEPT
    static_assert(LLK2_KEEP_CONFIGURED == 1, "LLK2_CHECK_KEPT needs LLK2_KEEP_CONFIGURED 1");
    if constexpr (enabled)
    {
        // A volatile read: an empty loop on a plain one may be assumed to end (and be dropped).
        while (*static_cast<const void* const volatile*>(&held) != tag)
        {
        }
    }
#endif
}

inline __attribute__((always_inline)) void check_kept_sfpu([[maybe_unused]] const void* const tag)
{
#if LLK2_CHECK_KEPT
    if constexpr (enabled)
    {
        while (*static_cast<const void* const volatile*>(&held_sfpu) != tag)
        {
        }
    }
#endif
}

} // namespace llk::llk_lib::configured
