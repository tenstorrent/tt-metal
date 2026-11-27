// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

// Dependency-free so the same reader runs in device kernels (register reads) and in host unit tests (scripted reads).
namespace kernel_profiler {

constexpr uint32_t WALL_CLOCK_WORD_BITS = 32;

// Read a 64-bit counter that is exposed as two 32-bit words and cannot be loaded atomically: read HIGH, LOW, HIGH and
// retry until both HIGH reads agree.
//
// Why this returns a coherent value: HIGH changes only when LOW wraps from 0xFFFFFFFF to 0. If both HIGH reads return
// the same value H, no wrap happened between them, so the LOW read in between belongs to H and (H << 32) | LOW is a
// value the counter actually held. If a wrap happened between the HIGH reads, they differ and the loop retries; a
// wrap needs 2^32 counter ticks, so the retry succeeds on its next pass.
//
// Requirements on the callables (not checked here):
// - the three reads take effect in program order (see blackhole_read_wall_clock_64 for the device-side argument);
// - the counter is monotonic and HIGH advances only on a LOW wrap (a free-running up-counter).
template <typename ReadHighWord, typename ReadLowWord>
inline __attribute__((always_inline)) uint64_t
read_split_wall_clock_64(ReadHighWord read_high_word, ReadLowWord read_low_word) {
    uint32_t high_before, low, high_after;
    do {
        high_before = read_high_word();
        low = read_low_word();
        high_after = read_high_word();
    } while (high_before != high_after);
    return (static_cast<uint64_t>(high_after) << WALL_CLOCK_WORD_BITS) | low;
}

}  // namespace kernel_profiler
