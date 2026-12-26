// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// greedy_rows: layouts shared by its kernels (ttnn/fused/greedy_rows/__init__.py has the data flow).

#pragma once

#include <cstdint>

namespace greedy_rows {

constexpr uint32_t DEVICES = 4;
constexpr uint32_t ROWS_MAX = 8;    // a packed row of pairs is one 64 B packet
constexpr uint32_t PAIR_BYTES = 8;  // [value as fp32 bits, id as uint32]
constexpr uint32_t PACKED_BYTES = ROWS_MAX * PAIR_BYTES;
constexpr uint32_t FACE16 = 512, ROW_HALF = 32, FP32_TILE = 4096;

// program semaphores: scan cores that posted their pairs; NCRISC -> BRISC steps; BRISC is done
constexpr uint32_t SEM_POSTS = 0, SEM_STEP = 1, SEM_SENT = 2;

// A uint32 order of float bits in which both zeros are equal: the first strict maximum in id order is the lowest id.
inline uint32_t order_key(uint32_t bits) {
    if ((bits & 0x7FFFFFFFu) == 0) {
        return 0x80000000u;
    }
    return (bits & 0x80000000u) ? ~bits : bits | 0x80000000u;
}

}  // namespace greedy_rows
