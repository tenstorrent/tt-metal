// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Hyper-connection read (tt/fused/hc_read.py), di reducer (j, g), reader. The workers of group g write their di partial
// tile j straight into their slot of cb_dgather (the same L1 address on every core); hand them to the compute once all
// of them landed. The root (g = 0) then also waits for the other groups' sums in cb_dsub.
//
// Named compile-time args: cb_dgather, cb_dsub, sem_d, sem_sub.
// Runtime args: 0 partials in the group, 1 is root, 2 other groups (root).

#include <cstdint>

#include "api/compile_time_args.h"
#include "api/dataflow/dataflow_api.h"
#include "tools/profiler/kernel_profiler.hpp"

void kernel_main() {
    const uint32_t count = get_arg_val<uint32_t>(0);
    const bool is_root = get_arg_val<uint32_t>(1) != 0;
    const uint32_t subs = get_arg_val<uint32_t>(2);
    constexpr uint32_t cb_dgather = get_named_compile_time_arg_val("cb_dgather");
    constexpr uint32_t cb_dsub = get_named_compile_time_arg_val("cb_dsub");
    constexpr uint32_t sem_d = get_named_compile_time_arg_val("sem_d");
    constexpr uint32_t sem_sub = get_named_compile_time_arg_val("sem_sub");
    {
        DeviceZoneScopedN("dsum-wait-workers");
        volatile tt_l1_ptr uint32_t* landed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_d));
        noc_semaphore_wait(landed, count);
        noc_semaphore_set(landed, 0);
    }
    cb_reserve_back(cb_dgather, count);
    cb_push_back(cb_dgather, count);
    if (is_root) {
        DeviceZoneScopedN("dsum-wait-groups");
        volatile tt_l1_ptr uint32_t* subbed = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem_sub));
        noc_semaphore_wait(subbed, subs);
        noc_semaphore_set(subbed, 0);
        cb_reserve_back(cb_dsub, subs);
        cb_push_back(cb_dsub, subs);
    }
}
