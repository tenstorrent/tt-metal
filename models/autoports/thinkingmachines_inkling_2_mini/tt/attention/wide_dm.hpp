// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "prologue_dm.hpp"
#include "wide.hpp"

namespace ink::attn::wide {
inline Parameters params() {
    return {
        get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(1), get_arg_val<uint32_t>(2), bool(get_arg_val<uint32_t>(3))};
}
inline void wait_for(unsigned epoch) {
    noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), epoch);
}
inline void rendezvous(unsigned worker, unsigned epoch) {
#if defined(INK_CAPTURE_CONTEXT) || defined(INK_KV_WINDOW)
    constexpr unsigned peers = 9;
#elif defined(INKLING_LOW_WO)
    constexpr unsigned peers = 8;
#else
    constexpr unsigned peers = 7;
#endif
    auto xy = get_arg_val<uint32_t>(peers);
    auto count = get_semaphore(0);
    noc_semaphore_inc(get_noc_addr(xy & 255, xy >> 8, count), 1);
    if (worker == 0) {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(count), cores * epoch);
        auto flag = get_semaphore(1);
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(flag), epoch);
        broadcast<true>(peers + 1, flag, flag);
    }
    wait_for(epoch);
}
}  // namespace ink::attn::wide
