// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"

// Untraced bringup runs can sample one representative of each stage. All
// producers write disjoint 128-byte lines in one DRAM page, on each rank.
namespace events {
struct Stalls {
#ifdef NEMO_MOE_STALLS
    uint32_t last;
    uint32_t values[6] = {};
    static inline uint32_t read() {
        return *reinterpret_cast<volatile uint32_t tt_reg_ptr*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    }
    inline void start() { last = read(); }
    inline void charge(uint32_t i) {
        const auto now = read();
        values[i] += now - last;
        last = now;
    }
    inline void finish(uint32_t groups, uint32_t offset = 0) {
        auto dst = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(29) + offset);
        for (uint32_t i = 0; i < 6; ++i) {
            dst[24 + i] = values[i];
        }
        dst[30] = groups;
    }
#else
    inline void start() {}
    inline void charge(uint32_t) {}
    inline void finish(uint32_t) {}
#endif
};

#ifdef NEMO_PROMPT_EVENTS
#ifdef NEMO_GUARD_PROJECTION
constexpr uint32_t offset = 8192;
inline void seed() {
    auto mem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(29));
    for (uint32_t i = 0; i < offset / 4; ++i) {
        mem[i] = 0x55aaaa55;
    }
    auto marks = mem + offset / 4;
    for (uint32_t i = 0; i < 5; ++i) {
        marks[7 + i] = get_write_ptr(25 + i);
    }
}
inline void check(uint32_t pass) {
    invalidate_l1_cache();
    auto mem = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(29));
    auto marks = mem + offset / 4 + 12 + 4 * pass;
    uint32_t first = offset, last = 0, word = 0, n = 0;
    for (uint32_t i = 0; i < offset / 4; ++i) {
        uint32_t v = mem[i];
        if (v != 0x55aaaa55) {
            if (n == 0) {
                first = i * 4;
                word = v;
            }
            last = i * 4;
            n += 1;
            mem[i] = 0x55aaaa55;
        }
    }
    marks[0] = first;
    marks[1] = last;
    marks[2] = word;
    marks[3] = n;
}
#else
constexpr uint32_t offset = 0;
#endif
inline void stamp(uint32_t slot) {
    auto marks = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(29) + offset);
    marks[slot] = *reinterpret_cast<volatile uint32_t tt_reg_ptr*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
}
inline void flush(uint32_t line) {
    auto dst = get_noc_addr_from_bank_id<true>(0, NEMO_PROMPT_EVENTS);
    noc_async_write_one_packet(get_write_ptr(29) + offset, dst + 128 * line, 128);
    noc_async_write_barrier();
}
#else
inline void stamp(uint32_t) {}
inline void flush(uint32_t) {}
#endif
}  // namespace events
