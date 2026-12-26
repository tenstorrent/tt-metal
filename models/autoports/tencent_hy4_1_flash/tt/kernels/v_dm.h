// data-movement helpers of the selection for 16 users (v_map.h)
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "models/autoports/tencent_hy4_1_flash/tt/kernels/v_map.h"
#ifndef V_GIVE_UP
#define V_GIVE_UP(t0, a, v) false  // a wait that may end: started at t0, address, wanted
#endif
#define V_ONCE __attribute__((noinline, noclone))
namespace vs {
inline volatile tt_l1_ptr uint32_t* W(uint32_t a) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(a); }
inline uint32_t arg(uint32_t i) { return get_common_arg_val<uint32_t>(V_ARG0 + i); }
inline uint64_t at(uint32_t xy, uint32_t a) { return get_noc_addr(xy & 0xFF, xy >> 8 & 0xFF, a); }
V_ONCE inline void wait_eq(uint32_t a, uint32_t v) {
    [[maybe_unused]] const uint32_t t0 = get_timestamp_32b();
    do { invalidate_l1_cache(); } while (*W(a) != v && !(V_GIVE_UP(t0, a, v)));
}
inline uint32_t clock() { return get_timestamp_32b(); }
inline uint64_t pt_at(uint32_t slot, uint32_t byte) { return get_noc_addr_from_bank_id<true>(slot & 7, arg(A_PT) + (slot >> 3) * PTPAGE + byte); }
}  // namespace vs
