// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// RUN: %{quasar_tensix_compile} %{quasar_math_thread} -ffunction-sections -fno-ipa-icf -c %s -o %t.o
// RUN: %{quasar_objdump} -drz %t.o > %t.dump
// RUN: %{quasar_compare_codegen} %t.dump
// RUN: FileCheck %s < %t.dump

#include <cstdint>

#include "hal/utils/operation.h"

// A test encoder keeps the issue tests independent of the replay API.
constexpr hal::Operation replay(const std::uint32_t start, const std::uint32_t length)
{
    return hal::detail::make_operation(TT_OP_REPLAY(start, length, 0, 0, 0, 0));
}

inline constexpr hal::Operation table[] = {replay(0, 4), replay(4, 6), replay(10, 3), replay(13, 5)};

static_assert(sizeof(hal::Operation) == sizeof(std::uint32_t));
static_assert(table[0] == TT_OP_REPLAY(0, 4, 0, 0, 0, 0));
static_assert(table[1] == TT_OP_REPLAY(4, 6, 0, 0, 0, 0));
static_assert(table[2] == TT_OP_REPLAY(10, 3, 0, 0, 0, 0));
static_assert(table[3] == TT_OP_REPLAY(13, 5, 0, 0, 0, 0));

extern "C" __attribute__((noinline, used)) void run_table(const std::uint32_t index)
{
    hal::run(table[index & 3]);
}

extern "C" __attribute__((noinline, used)) void reference_run_table(const std::uint32_t index)
{
    TT_INSN(static_cast<std::uint32_t>(table[index & 3]));
}

extern "C" __attribute__((noinline, used)) void run_constant()
{
    hal::run(replay(4, 6));
}

extern "C" __attribute__((noinline, used)) void reference_run_constant()
{
    TTI_INSN(TT_OP_REPLAY(4, 6, 0, 0, 0, 0));
}

// The four words depend on the runtime start slot, but not on the tile.
// Even if the raw reference regresses too, the loop must contain only stores and loop control.
// CHECK-LABEL: <run_tiles>:
// CHECK: <[[LOOP:\.L[0-9]+]]>:
// CHECK-NEXT: sw
// CHECK-NEXT: sw
// CHECK-NEXT: sw
// CHECK-NEXT: sw
// CHECK-NEXT: addi
// CHECK-NEXT: bne {{.*}}<[[LOOP]]>
template <bool UseHal>
inline __attribute__((always_inline)) void issue_tiles(const std::uint32_t start, const std::uint32_t tiles)
{
    for (std::uint32_t tile = 0; tile < tiles; ++tile)
    {
#pragma GCC unroll 4
        for (std::uint32_t i = 0; i < 4; ++i)
        {
            if constexpr (UseHal)
            {
                hal::run(replay(start + 4 * i, 4));
            }
            else
            {
                TT_INSN(TT_OP_REPLAY(start + 4 * i, 4, 0, 0, 0, 0));
            }
        }
    }
}

extern "C" __attribute__((noinline, used)) void run_tiles(const std::uint32_t start, const std::uint32_t tiles)
{
    issue_tiles<true>(start, tiles);
}

extern "C" __attribute__((noinline, used)) void reference_run_tiles(const std::uint32_t start, const std::uint32_t tiles)
{
    issue_tiles<false>(start, tiles);
}
