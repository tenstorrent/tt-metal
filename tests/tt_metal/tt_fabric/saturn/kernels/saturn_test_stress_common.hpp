// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// OrderingStress layout shared by saturn_test_stress_sender.cpp, saturn_test_stress_receiver.cpp and the host test.
//
// Source `src` (one sender core) writes sequence numbers s = 0..num_writes-1. Write s carries stress_size(s) bytes of
// stress_word(src, s, i) and lands at buf_base + (src * num_writes + s) * kStressSlotBytes on every receiver it
// multicasts to. After every atomic_every writes it multicasts an atomic inc of 1 to sem_base + src * 16.

#include <cstdint>

namespace saturn_stress {

constexpr uint32_t kStressSlotBytes = 4608;  // largest stress_size; above the 4352 B max chunk, so it splits in two
constexpr uint32_t kSemStride = 16;          // NoC atomics only hit word 0 of a 16 B block
constexpr uint32_t kMaxSources = 32;
constexpr uint32_t kMaxWrites = 64;

constexpr uint32_t stress_size(uint32_t s) {
    constexpr uint32_t kSizes[8] = {256, 1024, 64, 4608, 512, 2048, 128, 4352};
    return kSizes[s % 8];
}

constexpr uint32_t stress_word(uint32_t src, uint32_t s, uint32_t i) {
    return 0x80000000u | (src << 26) | (s << 14) | i;  // matches saturn_test_producer.cpp pattern 1
}

}  // namespace saturn_stress
