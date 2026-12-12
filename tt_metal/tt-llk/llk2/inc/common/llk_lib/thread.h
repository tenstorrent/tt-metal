// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// The thread split. Every TRISC compiles the same kernel; each per-thread llk-lib call is kept only on the thread
// that runs it (`if constexpr (runs_on<On>)`), so each ELF carries only its own thread's code.
//
// The shape of every llk-lib op (one header per op, five parts, no init and no state kept between ops):
//   struct <op>_params { ... };                          compile-time values; configure and execute take the same one
//   constexpr <op>_params <op>_params_from(const Plan&); the Resolver's Plan -> this thread's view
//   template <<op>_params P> void <op>_configure();      programs everything the unit needs, on every call
//   template <<op>_params P> void <op>_execute(...);     every tile; addresses, run-time scalars, ct/rt counts
//   template <Thread On, Plan Pl> void <op>(counts, ...); the entry the Compute API calls

#include "tensor/tensor.h"

namespace llk
{

#if defined(LLK_TRISC_UNPACK) || defined(TRISC_UNPACK)
inline constexpr Thread current_thread = Thread::Unpack;
#elif defined(LLK_TRISC_MATH) || defined(TRISC_MATH)
inline constexpr Thread current_thread = Thread::Math;
#elif defined(LLK_TRISC_PACK) || defined(TRISC_PACK)
inline constexpr Thread current_thread = Thread::Pack;
#else
inline constexpr Thread current_thread = Thread::None; // host: plan only
#endif

template <Thread On>
inline constexpr bool runs_on = current_thread == On;

inline constexpr bool on_device = current_thread != Thread::None;

} // namespace llk
