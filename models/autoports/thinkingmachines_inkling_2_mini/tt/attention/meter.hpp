// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "shape.hpp"
namespace ink::attn::wide {
// Measure wall time at the pack RISC. This includes any wait for the unpack or math RISCs.
struct Meter {
#if defined(INKLING_PROFILE) && defined(INK_PAGE_CLOCKS)
    static constexpr unsigned count = 12;
    uint32_t inner[count] = {};
    uint32_t previous = 0;
    static inline uint32_t page_now() {
        return *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    }
    inline void begin() { previous = page_now(); }
    inline void stage(unsigned slot) {
        auto t = page_now();
        inner[slot] += t - previous;
        previous = t;
    }

    // Finish the ordinary tile/address handshakes before exchanging
    // clocks. One counter at a time keeps every mailbox within depth.
    void clocks([[maybe_unused]] volatile uint16_t* out) {
        using namespace ckernel;
        for (unsigned i = 0; i < count; ++i) {
#ifdef TRISC_PACK
            uint32_t unp = mailbox_read(ThreadId::UnpackThreadId);
            uint32_t math = mailbox_read(ThreadId::MathThreadId);
            mailbox_write(ThreadId::UnpackThreadId, i);
            mailbox_write(ThreadId::MathThreadId, i);
            unsigned base = tile_offset(i, 0);
            for (unsigned j = 0; j < 4; ++j) {
                out[base + 4 + j] = 0x3f00 + ((unp >> (8 * j)) & 255);
                out[base + 8 + j] = 0x3f00 + ((math >> (8 * j)) & 255);
                out[base + 12 + j] = 0x3f00 + ((inner[i] >> (8 * j)) & 255);
            }
#else
            mailbox_write(ThreadId::PackThreadId, inner[i]);
            (void)mailbox_read(ThreadId::PackThreadId);
#endif
            inner[i] = 0;
        }
    }
#else
    inline void begin() {}
    inline void stage(unsigned) {}
#endif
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
#ifdef INK_PAGE_CLOCKS
        clocks(out);
#endif
        cb.push_back(1);
        last = now();
    }
#else
    inline void lap(unsigned) {}
    inline void publish() {
#if defined(INKLING_PROFILE) && defined(INK_PAGE_CLOCKS)
        clocks(nullptr);
#endif
    }
#endif
};
}  // namespace ink::attn::wide
