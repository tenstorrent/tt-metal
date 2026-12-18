// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"

// Untraced bringup runs can sample one representative of each stage. All
// producers write disjoint 128-byte lines in one DRAM page, on each rank.
namespace events {
#ifdef NEMO_PROMPT_EVENTS
inline void stamp(uint32_t slot) {
    auto marks = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(29));
    marks[slot] = *reinterpret_cast<volatile uint32_t tt_reg_ptr*>(RISCV_DEBUG_REG_WALL_CLOCK_L);
}
inline void flush(uint32_t line) {
    auto dst = get_noc_addr_from_bank_id<true>(0, NEMO_PROMPT_EVENTS);
    noc_async_write_one_packet(get_write_ptr(29), dst + 128 * line, 128);
    noc_async_write_barrier();
}
#else
inline void stamp(uint32_t) {}
inline void flush(uint32_t) {}
#endif
}  // namespace events
