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
    // Keep the first 128 words for the summary and operand stalls.
    // Later words hold contiguous 16- or 32-panel event arrays.
    static constexpr uint32_t detail = 128;
    static constexpr uint32_t w1_page = 128, prep_page = 608;
    static constexpr uint32_t reader_page = 648, writer_page = 708, stalls_page = 744;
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
    inline uint32_t cycles() { return *reinterpret_cast<volatile uint32_t tt_reg_ptr*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
    inline void mark(uint32_t i) { data[i] = cycles(); }
#ifdef NEMO_GDP_CADENCE
    // Helpers and TP senders have one private 2 KiB marker CB per
    // processor. Keep the summary intact and fill seven 64-wave strips.
    inline void wave(uint32_t event, uint32_t row) { mark(64 + event * 64 + row / 64); }
    template <class Args>
    inline void save_waves(const Args& args, uint32_t id, uint32_t fields = 7) {
        write(args, NEMO_GDP_CADENCE + 28 * id, 4, 4 * fields);
    }
#endif
    inline void clear_totals(uint32_t first) {
        for (uint32_t i = first; i < 16; ++i) {
            data[i] = 0;
        }
    }
    template <class Fn>
    inline void accumulate(uint32_t slot, Fn op) {
        const uint32_t before = cycles();
        op();
        data[slot] = data[slot] + (cycles() - before);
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
    inline void clear_totals(uint32_t) {}
    template <class Fn>
    inline void accumulate(uint32_t, Fn op) {
        op();
    }
    template <class Args>
    inline void write(const Args&, uint32_t) {}
#endif
};
