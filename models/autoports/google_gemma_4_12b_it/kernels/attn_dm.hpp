// SPDX-License-Identifier: Apache-2.0
// Data-movement helpers of the attention stage.
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "attn_common.hpp"
#include "attn_plan.hpp"

namespace attn {

FORCE_INLINE uint32_t xy_x(uint32_t v) { return v >> 16; }
FORCE_INLINE uint32_t xy_y(uint32_t v) { return v & 0xFFFF; }
FORCE_INLINE uint32_t ts() { return *reinterpret_cast<volatile uint32_t tt_reg_ptr*>(RISCV_DEBUG_REG_WALL_CLOCK_L); }
FORCE_INLINE void stamp(uint32_t dbg, uint32_t idx) {
#ifdef ATTN_DBG  // compiled in only for debug builds: every byte of binary counts (see attn_stage.py, config ring)
    if (dbg) {
        reinterpret_cast<volatile uint32_t*>(dbg)[idx] = ts();
    }
#endif
}

// multicast address; WH/BH want the rectangle reversed (high -> low) on NOC_1
FORCE_INLINE uint64_t mc_addr(uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t addr) {
    if (noc_index == 1) {
        return get_noc_multicast_addr(x1, y1, x0, y0, addr);
    }
    return get_noc_multicast_addr(x0, y0, x1, y1, addr);
}

// zero `bytes` (multiple of 16) of local L1 from the hardware zero region
inline void zero_l1(uint32_t dst, uint32_t bytes) {
    const uint64_t z = get_noc_addr(MEM_ZEROS_BASE);
    while (bytes) {
        uint32_t n = bytes < MEM_ZEROS_SIZE ? bytes : MEM_ZEROS_SIZE;
        noc_async_read(z, dst, n);
        dst += n;
        bytes -= n;
    }
    noc_async_read_barrier();
}

// Run op(x0, y0, x1, y1, n) on the given rectangles (virtual coords) with the core (my_x, my_y) cut out.
template <typename Op>
inline void rects_without_self(uint32_t nrect, uint32_t rect_arg0, uint32_t my_x, uint32_t my_y, Op op) {
    auto run = [&](uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
        if (x0 > x1 || y0 > y1) {
            return;
        }
        op(x0, y0, x1, y1, (x1 - x0 + 1) * (y1 - y0 + 1));
    };
    for (uint32_t r = 0; r < nrect; ++r) {
        uint32_t x0 = get_arg_val<uint32_t>(rect_arg0 + 4 * r), y0 = get_arg_val<uint32_t>(rect_arg0 + 4 * r + 1);
        uint32_t x1 = get_arg_val<uint32_t>(rect_arg0 + 4 * r + 2), y1 = get_arg_val<uint32_t>(rect_arg0 + 4 * r + 3);
        if (my_x < x0 || my_x > x1 || my_y < y0 || my_y > y1) {
            run(x0, y0, x1, y1);
            continue;
        }
        if (my_y > y0) {
            run(x0, y0, x1, my_y - 1);
        }
        if (my_y < y1) {
            run(x0, my_y + 1, x1, y1);
        }
        if (my_x > x0) {
            run(x0, my_y, my_x - 1, my_y);
        }
        if (my_x < x1) {
            run(my_x + 1, my_y, x1, my_y);
        }
    }
}

// Write `bytes` at local `addr` to the same address on every other core of the rectangles.
inline void mcast_data_rects(
    uint32_t addr, uint32_t bytes, uint32_t nrect, uint32_t rect_arg0, uint32_t my_x, uint32_t my_y) {
    rects_without_self(
        nrect, rect_arg0, my_x, my_y, [&](uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1, uint32_t n) {
            if (n == 1) {
                noc_async_write(addr, get_noc_addr(x0, y0, addr), bytes);
            } else {
                noc_async_write_multicast(addr, mc_addr(x0, y0, x1, y1, addr), bytes, n);
            }
        });
}

// Increment semaphore `sem_addr` by 1 on every core of the given rectangles (virtual coords), including self.
// A multicast atomic cannot target its sender, so the rectangle holding self is split around it.
inline void mcast_inc_rects(uint32_t sem_addr, uint32_t nrect, uint32_t rect_arg0, uint32_t my_x, uint32_t my_y) {
    auto inc = [&](uint32_t x0, uint32_t y0, uint32_t x1, uint32_t y1) {
        if (x0 > x1 || y0 > y1) {
            return;
        }
        uint32_t n = (x1 - x0 + 1) * (y1 - y0 + 1);
        if (n == 1) {
            noc_semaphore_inc(get_noc_addr(x0, y0, sem_addr), 1);
        } else {
            noc_semaphore_inc_multicast(mc_addr(x0, y0, x1, y1, sem_addr), 1, n);
        }
    };
    for (uint32_t r = 0; r < nrect; ++r) {
        uint32_t x0 = get_arg_val<uint32_t>(rect_arg0 + 4 * r), y0 = get_arg_val<uint32_t>(rect_arg0 + 4 * r + 1);
        uint32_t x1 = get_arg_val<uint32_t>(rect_arg0 + 4 * r + 2), y1 = get_arg_val<uint32_t>(rect_arg0 + 4 * r + 3);
        if (my_x < x0 || my_x > x1 || my_y < y0 || my_y > y1) {
            inc(x0, y0, x1, y1);
            continue;
        }
        if (my_y > y0) {
            inc(x0, y0, x1, my_y - 1);
        }
        if (my_y < y1) {
            inc(x0, my_y + 1, x1, y1);
        }
        if (my_x > x0) {
            inc(x0, my_y, my_x - 1, my_y);
        }
        if (my_x < x1) {
            inc(my_x + 1, my_y, x1, my_y);
        }
        noc_semaphore_inc(get_noc_addr(my_x, my_y, sem_addr), 1);
    }
}

// positions int32[32] from DRAM (single page) into local scratch
inline void read_positions(uint32_t pos_addr, uint32_t scratch) {
    InterleavedAddrGen<true> g{.bank_base_address = pos_addr, .page_size = 128};
    noc_async_read(g.get_noc_addr(0), scratch, 128);
    noc_async_read_barrier();
}

}  // namespace attn
