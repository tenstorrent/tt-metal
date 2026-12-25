// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// L1 layout of the sampler's cores (tt/sampler.py allocates it, zeroed) and the scan every RISC of a logits core shares.
#pragma once
#include <cstdint>

#include "core.hpp"

namespace sampler {

// Control words, 16 B apart, at the start of every core's scratch.
constexpr uint32_t SEQ = 0;      // hub: runs so far
constexpr uint32_t ARRIVED = 16;  // owner: logits cores heard from; hub: rows heard from
constexpr uint32_t LISTS = 32;   // owner: the four chips' candidates are here
constexpr uint32_t TOKENS = 48;  // hub: tokens written
constexpr uint32_t CHIP = 64;    // hub: + 16 c: runs whose packet from chip c arrived
constexpr uint32_t DONE = 128;   // logits core: + 16 i: RISC i finished its part
constexpr uint32_t TIMES = 256;  // hub: cycles from start to rows in / exchanged / end
constexpr uint32_t DATA = 512;

constexpr uint32_t MAXIMA = 256;                 // bytes of one row's tile maxima from one core (64 tiles)
constexpr uint32_t LIST = K * sizeof(Cand);      // bytes of one row's candidates from one chip

template <typename T = uint32_t>
inline volatile T* at(uint32_t address) {
    return reinterpret_cast<volatile T*>(address);
}

// Part `part` of `parts` of the (row, tile) pairs: maximum of each tile's row -> out[row][tile].
inline void scan(uint32_t logits, uint32_t tiles, uint32_t rows, uint32_t face, uint32_t out, uint32_t part, uint32_t parts) {
    const uint32_t n = rows * tiles, end = n * (part + 1) / parts;
    uint32_t i = n * part / parts, row = i / tiles, t = i % tiles;
    for (; i < end; i++) {
        const uint32_t v = logits + 2 * face * t + 64 * row;
        *reinterpret_cast<int32_t*>(out + MAXIMA * row + 4 * t) =
            tile_row_max(reinterpret_cast<const int32_t*>(v), reinterpret_cast<const int32_t*>(v + face));
        if (++t == tiles) {
            t = 0;
            row++;
        }
    }
}

}  // namespace sampler
