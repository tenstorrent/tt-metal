// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "ckernel.h"
#include "ckernel_defs.h"

// Diagnostic only. Lines 112..127 of the weight-stall tape are idle.
// Each link records eight words per 128 rows in a private 1 KiB CB29.
// Counter differences use unsigned arithmetic to permit clock wrap.
struct MoeSenderStalls {
    volatile uint32_t tt_l1_ptr* const samples = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(get_write_ptr(29));
    volatile uint32_t tt_l1_ptr* panel = samples;
    uint32_t odd = 0, announcement = 0, before = 0;

    static inline uint32_t cycles() {
        return *reinterpret_cast<volatile uint32_t tt_reg_ptr*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    }

    inline void clear_totals(uint32_t) {
        for (uint32_t i = 0; i < 256; ++i) {
            samples[i] = 0;
        }
    }
    inline void enter(uint32_t row) {
        announcement = row / 64 % 2;
        if (!announcement) {
            panel = samples + row / 128 * 8;
            panel[0] = cycles();
        }
    }
    inline void credit() {
        before = cycles();
        if (!announcement) {
            panel[1] = before - panel[0];
        }
    }
    inline void sent() { panel[2 + announcement] = cycles() - before; }
    inline void waiting(uint32_t row) {
        odd = row / 64 % 2;
        before = cycles();
    }
    inline void heartbeat() { panel[2 + odd] = panel[2 + odd] + (cycles() - before); }
    inline void end() { panel[7] = cycles() - panel[0]; }
    inline void mark(uint32_t) {}
    template <class Fn>
    inline void accumulate(uint32_t slot, Fn op) {
        const auto begin = cycles();
        op();
        const auto index = slot == 5 ? 4 + odd : 6;
        panel[index] = panel[index] + (cycles() - begin);
    }
    inline void flush(uint32_t link) {
        const auto dst = get_noc_addr_from_bank_id<true>(0, NEMO_MOE_SENDER_STALLS);
        noc_async_write_one_packet(get_write_ptr(29), dst + (112 + 8 * link) * 128, 1024);
        noc_async_write_barrier();
    }
};
