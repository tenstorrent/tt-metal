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

namespace llk::llk_lib::configured
{

inline constexpr bool enabled = LLK2_KEEP_CONFIGURED != 0;

// The configuration this thread holds: a tag's address, or null (unknown).
inline const void* held = nullptr;

// Nothing is known about this thread's configuration any more.
inline __attribute__((always_inline)) void forget()
{
    if constexpr (enabled)
    {
        held = nullptr;
    }
}

// Run `configure` unless this thread still holds `tag`'s configuration; `skipped` runs instead when it does.
template <class Configure, class Skipped>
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
            held = tag;
        }
    }
    else
    {
        configure();
    }
}

} // namespace llk::llk_lib::configured
