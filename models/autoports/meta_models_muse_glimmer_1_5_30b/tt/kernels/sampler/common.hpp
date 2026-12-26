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
constexpr uint32_t DONE = 128;   // logits core, owner: + 16 i: RISC i finished its part
constexpr uint32_t GO = 208;     // owner: + 16 i: RISC i may start: 1 + candidates to weigh
constexpr uint32_t TIMES = 288;  // hub: cycles from start to rows in / exchanged / tokens in / end; owner: see there
constexpr uint32_t PARTS = 5;
constexpr uint32_t DATA = 512;  // bytes of the control words; the data are elsewhere (defines SCAN_DATA, OWNER_DATA, HUB_DATA)

constexpr uint32_t MAXIMA = 256;                 // bytes of one row's tile maxima from one core (64 tiles)
// TILE_BYTES (define): bytes from a tile of logits to the next; a row's two halves are `face` bytes apart
constexpr uint32_t LIST = K * sizeof(Cand);      // bytes of one row's candidates from one chip

// The RISCs' small L1 cache is off by default: a word of L1 costs ~24 cycles without it. Write-through, not coherent:
// everything another RISC or the NoC wrote is read after an invalidate.
struct Cached {
    Cached() {
        set_l1_data_cache<true>();
        invalidate_l1_cache();
    }
    ~Cached() { set_l1_data_cache<false>(); }
};

template <typename T = uint32_t>
inline volatile T* at(uint32_t address) {
    return reinterpret_cast<volatile T*>(address);
}

// Which of a Tensix core's five RISCs this is.
#if defined(COMPILE_FOR_BRISC)
constexpr uint32_t PART = 0;
#elif defined(COMPILE_FOR_NCRISC)
constexpr uint32_t PART = 1;
#else
constexpr uint32_t PART = 2 + COMPILE_FOR_TRISC;
#endif

// Part `part` of `parts` of the (row, tile) pairs: maximum of each tile's row -> out[row][tile].
inline void scan(uint32_t logits, uint32_t tiles, uint32_t rows, uint32_t face, uint32_t out, uint32_t part, uint32_t parts) {
    const uint32_t n = rows * tiles, end = n * (part + 1) / parts;
    uint32_t i = n * part / parts, row = i / tiles, t = i % tiles;
    bool negative = false;
    for (; i < end; i++) {
        const uint32_t v = logits + TILE_BYTES * t + 64 * row;
        *reinterpret_cast<int32_t*>(out + MAXIMA * row + 4 * t) =
            tile_row_max(reinterpret_cast<const int32_t*>(v), reinterpret_cast<const int32_t*>(v + face), negative);
        if (++t == tiles) {
            t = 0;
            row++;
        }
    }
}

}  // namespace sampler
