// SPDX-License-Identifier: Apache-2.0
#pragma once

// The boundary worker is the same across all sublayers and buckets.
// Its private L1 page retains one eight-word record per program.
struct Substep {
#ifdef NEMO_SUBSTEP
    volatile uint32_t tt_l1_ptr* const events;
    explicit Substep(uint32_t addr) : events(reinterpret_cast<volatile uint32_t tt_l1_ptr*>(addr)) {}
    inline void mark(uint32_t slot) {
        if (events) {
            events[slot] = *reinterpret_cast<volatile uint32_t tt_reg_ptr*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
        }
    }
#else
    inline void mark(uint32_t) {}
#endif
};
