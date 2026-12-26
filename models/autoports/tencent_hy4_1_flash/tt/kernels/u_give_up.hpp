// waits of the selection's block (v_*.hpp) that give up in tests, noted like all others (U_BAIL)
#pragma once
#ifdef COMPILE_FOR_TRISC
#include "api/compute/common.h"
#else
#include "u_dm.hpp"
#endif
#include "u_dsa.hpp"
#ifdef U_BAIL
namespace d16 {
#ifdef COMPILE_FOR_TRISC
inline bool gave_up(uint32_t t0, uint32_t a, uint32_t v) {
    if (*reinterpret_cast<volatile uint32_t*>(RISCV_DEBUG_REG_WALL_CLOCK_L) - t0 <= U_BAIL) return false;
    volatile uint32_t* k = reinterpret_cast<volatile uint32_t*>(get_common_arg_val<uint32_t>(A_BASE) + STUCK + 16 * TR);
#else
inline bool gave_up(uint32_t t0, uint32_t a, uint32_t v) {
    if (get_timestamp_32b() - t0 <= U_BAIL) return false;
    volatile uint32_t* k = reinterpret_cast<volatile uint32_t*>(stuck_at);
#endif
    if (k[0] == 0) { k[1] = v; k[2] = *reinterpret_cast<volatile uint32_t*>(a); k[0] = a; }
    return true;
}
}  // namespace d16
#define V_GIVE_UP(t0, a, v) d16::gave_up(t0, a, v)
#endif
