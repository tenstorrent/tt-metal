// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shape.hpp"
namespace ink::attn::wide {
// Measure wall time at the pack RISC. This includes any wait for the unpack or math RISCs.
struct Meter {
#if defined(INKLING_PROFILE) && defined(TRISC_PACK)
    uint32_t ticks[10] = {};
    uint32_t last;
    static inline uint32_t now() {
        return *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    }
    Meter() : last(now()) {}
    inline void lap(unsigned i) {
        auto t = now();
        ticks[i] += t - last;
        last = t;
    }
    inline void publish() {
        DataflowBuffer cb(23);
        cb.reserve_back(1);
        auto out = reinterpret_cast<volatile uint16_t*>(cb.get_write_ptr() << 4);
        // Encode as normal BF16 bit patterns to preserve every byte on host transfer.
        for (unsigned i = 0; i < 10; ++i) {
            for (unsigned j = 0; j < 4; ++j) {
                out[tile_offset(i, 0) + j] = 0x3f00 + ((ticks[i] >> (j * 8)) & 255);
            }
            ticks[i] = 0;
        }
        cb.push_back(1);
        last = now();
    }
#else
    inline void lap(unsigned) {}
    inline void publish() {}
#endif
};
}  // namespace ink::attn::wide
