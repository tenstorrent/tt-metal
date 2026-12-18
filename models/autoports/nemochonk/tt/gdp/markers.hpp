// SPDX-License-Identifier: Apache-2.0
#pragma once

#ifdef NEMO_PROFILE
#include "ckernel.h"
#include "ckernel_defs.h"
#endif

// Event slots belong to a single data movement processor. The host unwraps
// 32-bit timestamps relative to one worker's first event on the same chip.
struct Markers {
#ifdef NEMO_PROFILE
#if defined(NEMO_HELPER_DOWN) || defined(NEMO_TIMED_READER)
    static constexpr uint32_t slot = 55;
#else
    static constexpr uint32_t slot = 51;
#endif
    volatile uint32_t tt_l1_ptr* data;
    Markers() {
        cb_reserve_back(slot, 1);
        data = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(get_write_ptr(slot));
    }
    inline void mark(uint32_t i) {
        data[i] = *reinterpret_cast<volatile uint32_t tt_reg_ptr*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    }
    template <class Args>
    inline void write(const Args& args, uint32_t row, uint32_t offset = 0, uint32_t count = 1) {
        const auto tape = TensorAccessor(args, NEMO_PROFILE, 64);
        for (uint32_t j = 0; j < count; ++j) {
            noc_async_write(get_write_ptr(slot) + 64 * (offset + j), tape.get_noc_addr(row + j), 64);
        }
        noc_async_write_barrier();
    }
#else
    inline void mark(uint32_t) {}
    template <class Args>
    inline void write(const Args&, uint32_t) {}
#endif
};
