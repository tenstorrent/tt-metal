// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
namespace ink::attn {
#if defined(INK_ATTN_CLOCKS) && defined(TRISC_PACK)
inline void clock_begin() {
    DataflowBuffer cb(29);
    cb.reserve_back(1);
    auto ticks = reinterpret_cast<volatile uint32_t*>(cb.get_write_ptr() << 4);
    for (unsigned i = 0; i < 12; ++i) {
        ticks[i] = 0;
    }
}
inline void clock_mark(unsigned i) {
    auto ticks = reinterpret_cast<volatile uint32_t*>(DataflowBuffer(29).get_write_ptr() << 4);
    ticks[i] = *reinterpret_cast<volatile tt_reg_ptr uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
}
inline void clock_end() { DataflowBuffer(29).push_back(1); }
#else
inline void clock_begin() {}
inline void clock_mark(unsigned) {}
inline void clock_end() {}
#endif
}  // namespace ink::attn
