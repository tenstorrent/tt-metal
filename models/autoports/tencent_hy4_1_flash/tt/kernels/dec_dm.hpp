// helpers of the data-movement kernels of the decode program
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "dec.hpp"
namespace dec {
inline volatile tt_l1_ptr uint32_t* L(uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a); }
inline bool reached(uint32_t a, uint32_t v) { return (int32_t)(*L(a) - v) >= 0; }
uint32_t stuck_at;  // B + STUCK + 16 * who, set by DEC_WHO
inline void wait_for(uint32_t a, uint32_t v) {
#ifdef DEC_BAIL
    const uint32_t t0 = get_timestamp_32b();
#endif
    for (;;) {
        invalidate_l1_cache();
        if (reached(a, v)) return;
#ifdef DEC_BAIL
        if (get_timestamp_32b() - t0 > DEC_BAIL) {
            if (stuck_at && L(stuck_at)[0] == 0) { L(stuck_at)[1] = v; L(stuck_at)[2] = *L(a); L(stuck_at)[0] = a; }
            return;
        }
#endif
    }
}
#define DEC_WHO(w) dec::stuck_at = B + dec::STUCK + 16 * (w)
inline volatile tt_l1_ptr uint32_t* entry(uint32_t base, uint32_t item, uint32_t ntab) { return L(base + TABLE + item % ntab * 32); }
inline void stamp(uint32_t base, uint32_t who, uint32_t item, uint32_t k) { *L(base + stamp_at(who, item, k)) = get_timestamp_32b(); }
inline uint64_t at(uint32_t xy, uint32_t addr) { return get_noc_addr(xy & 0xFF, xy >> 8, addr); }
// CB handshakes with the compute kernel: one page = one event
inline void give(uint32_t cb) { cb_reserve_back(cb, 1); cb_push_back(cb, 1); }
inline void take(uint32_t cb) { cb_wait_front(cb, 1); cb_pop_front(cb, 1); }
}  // namespace dec
