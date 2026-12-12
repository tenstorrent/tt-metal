// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Semaphore numbering, with ckernel's numbers so 1.0 and llk-lib code agree, and their one-time setup.
//
//   S0 FPU_SFPU        pack_math_sync       tensors pack handed to math, not yet taken      set up by the first poster
//   S1 MATH_PACK       math_pack_sync       tensors math handed to pack, not yet taken      set up by the first poster
//   S2 UNPACK_TO_DEST  unpack_to_dest_sync  tiles unpacked to Dest, not yet taken by math   -
//   S4 PACK_DONE       dest_ring_sync       ring sections math reserved, pack not released  math's first reserve
//   S5 UNPACK_SYNC     unpack_sync          unpacker config contexts in flight (at most 2)  -
//   S7 MATH_DONE       math_done_sync       math and SFPU idle, before an unpack to Dest    -

#include <cstdint>

#include "hal/sync.h"

namespace llk::sem
{

using hal::sync::Semaphore;

inline constexpr Semaphore pack_math_sync      = Semaphore::S0;
inline constexpr Semaphore math_pack_sync      = Semaphore::S1;
inline constexpr Semaphore unpack_to_dest_sync = Semaphore::S2;
inline constexpr Semaphore dest_ring_sync      = Semaphore::S4;
inline constexpr Semaphore unpack_sync         = Semaphore::S5;
inline constexpr Semaphore math_done_sync      = Semaphore::S7;

// The count a hand-off semaphore may reach: more posts than this wait for the receiver.
inline constexpr std::uint32_t handoff_max = 15;

// Set up S once per kernel launch, on the thread that posts it first. With no init call this happens lazily; the
// flag is per thread and lives in .bss, which every launch clears. It first waits for the count to reach 0, so a
// count a previous kernel left behind is not read as this kernel's.
template <Semaphore S, std::uint32_t Max>
inline __attribute__((always_inline)) void setup_once()
{
    static bool done;
    if (!done)
    {
        while (hal::sync::semaphore::read<S>() != 0)
        {
        }
        hal::sync::semaphore::init<0, Max, S>();
        done = true;
    }
}

} // namespace llk::sem
