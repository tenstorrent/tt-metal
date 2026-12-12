// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Owner hand-offs. Every op calls acquire<T, E, S>() on every operand, on every thread, before it runs; the owner
// in S (the thread and unit that last wrote it) picks the code at compile time:
//   None                          nothing: no one has written it
//   same thread, same unit        nothing: the unit runs in order
//   same thread, other unit       STALLWAIT holding E's instruction class until S's unit is idle
//   other thread                  owner: wait until its unit is idle, then SEMPOST; T: SEMWAIT (every class
//                                 held), then SEMGET. Only math -> pack and pack -> math have a semaphore.
// Not an op: no unit to configure.

#include <cstdint>

#include "hal/sync.h"
#include "llk_lib/semaphores.h"
#include "llk_lib/thread.h"
#include "tensor/tensor.h"

namespace llk::llk_lib
{

using hal::sync::StallCondition;
using hal::sync::StallTarget;

// The instruction classes a unit's work issues from.
constexpr StallTarget classes_of(const Exu e)
{
    switch (e)
    {
        case Exu::Unpacker:
            return StallTarget::Unpack;
        case Exu::Fpu:
            return StallTarget::Math;
        case Exu::Sfpu:
            return StallTarget::Sfpu;
        case Exu::Packer:
            return StallTarget::Pack;
        default:
            return StallTarget::All;
    }
}

// The condition that holds once a unit has finished its work. The FPU's includes the SFPU, as 1.0's math
// hand-offs wait for both.
constexpr StallCondition idle_of(const Exu e)
{
    switch (e)
    {
        case Exu::Unpacker:
            return StallCondition::Unpacker0Idle | StallCondition::Unpacker1Idle;
        case Exu::Fpu:
            return StallCondition::MathIdle | StallCondition::SfpuIdle;
        case Exu::Sfpu:
            return StallCondition::SfpuIdle;
        case Exu::Packer:
            return StallCondition::PackerIdle;
        default:
            return StallCondition::HardwareDefault;
    }
}

template <Thread From, Thread To>
inline constexpr bool has_handoff = (From == Thread::Math && To == Thread::Pack) || (From == Thread::Pack && To == Thread::Math);

template <Thread From>
inline constexpr hal::sync::Semaphore handoff_semaphore = From == Thread::Math ? sem::math_pack_sync : sem::pack_math_sync;

// The owner's side of a cross-thread hand-off: its unit drains, then the count goes up.
template <Thread From, Exu Unit>
inline __attribute__((always_inline)) void handoff_post()
{
    constexpr hal::sync::Semaphore S = handoff_semaphore<From>;
    sem::setup_once<S, sem::handoff_max>();
    hal::sync::wait::semaphore<StallTarget::Sync, hal::sync::SemaphoreCondition::WhileMaximum, S>();
    hal::sync::wait::stall<StallTarget::Sync, idle_of(Unit)>();
    hal::sync::semaphore::post<S>();
}

// The receiver's side: every class waits for the count, then takes one.
template <Thread From>
inline __attribute__((always_inline)) void handoff_take()
{
    constexpr hal::sync::Semaphore S = handoff_semaphore<From>;
    hal::sync::wait::semaphore<StallTarget::All, hal::sync::SemaphoreCondition::WhileZero, S>();
    hal::sync::semaphore::get<S>();
}

template <Thread T, Exu E, const auto& S>
inline __attribute__((always_inline)) void acquire()
{
    constexpr Thread owner = S.thread;
    constexpr Exu unit     = S.exu;
    if constexpr (owner == Thread::None || T == Thread::None)
    {
        // nobody's yet, or a host build
    }
    else if constexpr (owner == T)
    {
        if constexpr (unit != E && unit != Exu::None && runs_on<T>)
        {
            hal::sync::wait::stall<classes_of(E), idle_of(unit)>();
        }
    }
    else
    {
        static_assert(has_handoff<owner, T>, "this hand-off has no semaphore yet: only math -> pack and pack -> math");
        if constexpr (runs_on<owner>)
        {
            handoff_post<owner, unit>();
        }
        if constexpr (runs_on<T>)
        {
            handoff_take<owner>();
        }
    }
}

// Write-after-read is not implicit: complete<T>(t) waits on thread T until t's owner is done with it.
template <Thread T, const auto& S>
inline __attribute__((always_inline)) void complete()
{
    acquire<T, Exu::None, S>();
}

} // namespace llk::llk_lib
