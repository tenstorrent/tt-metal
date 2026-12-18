// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "api/dataflow/dataflow_api.h"
#include "common.hpp"

namespace dsa {
inline uint64_t at(uint32_t xy, uint32_t addr) { return get_noc_addr(xy >> 16, xy & 65535, addr); }
inline uint32_t peer(uint32_t i) { return get_arg_val<uint32_t>(3 + i); }
inline void signal(uint32_t xy, uint32_t id) { noc_semaphore_inc(at(xy, get_semaphore(id)), 1); }
inline void wait_for(uint32_t id, uint32_t n) {
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(id)), n);
}
inline auto words(uint32_t addr) { return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(addr); }
inline void zero(uint32_t addr, uint32_t n) {
    for (uint32_t i = 0; i < n; i += MEM_ZEROS_SIZE) {
        noc_async_read(get_noc_addr(MEM_ZEROS_BASE), addr + i, n - i < MEM_ZEROS_SIZE ? n - i : MEM_ZEROS_SIZE);
    }
}
}  // namespace dsa
