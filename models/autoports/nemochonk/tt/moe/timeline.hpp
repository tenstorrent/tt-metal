// SPDX-License-Identifier: Apache-2.0
#pragma once
// Sample representative workers into currently unused space after the 128
// selection bytes. Each processor owns a private 64-byte record and local CB.
template <uint32_t cb, uint32_t record>
struct Timeline {
#ifdef NEMO_MOE_PROFILE
    Timeline() { cb_reserve_back(cb, 1); }
    inline void mark(uint32_t i) {
        auto dst = reinterpret_cast<volatile uint32_t tt_l1_ptr*>(get_write_ptr(cb));
        dst[i] = *reinterpret_cast<volatile uint32_t tt_reg_ptr*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
    }
    inline void finish(uint32_t x, uint32_t y, uint32_t worker) {
#ifdef NEMO_WORKER_TIMES
        noc_async_write(
            get_write_ptr(cb), get_noc_addr(x, y, NEMO_MOE_PROFILE + 128 + 64 * (record * 32 + worker)), 64);
        noc_async_write_barrier();
#else
        if (worker == 0) {
            noc_async_write(get_write_ptr(cb), get_noc_addr(x, y, NEMO_MOE_PROFILE + 128 + 64 * record), 64);
            noc_async_write_barrier();
        }
#endif
    }
#else
    inline void mark(uint32_t) {}
    inline void finish(uint32_t, uint32_t, uint32_t) {}
#endif
};
