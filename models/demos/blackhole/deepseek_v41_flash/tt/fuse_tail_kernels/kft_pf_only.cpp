// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DSV41_KF_TAIL_FPF / _RPF on a core that has no other kernel in the fused-tail program: its prefetch jobs (the next
// programs' weight blocks into L1 buffers), nothing else. Same job layout as ft_expand_reader.cpp (KFT_PF): CT per job
// count, page bytes, stride + accessor; runtime arg per job the base page (0xFFFFFFFF = none); common args per job
// source and destination addresses.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

void kernel_main() {
    DeviceZoneScopedN("PF_ONLY");
#ifdef KFT_PF_REL_SEM
    {
        // DSV41_FZTAIL_PFGATE: start once every expand reader of the program has its x rows (kft_pf_gate.cpp)
        volatile tt_l1_ptr uint32_t* rel =
            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(KFT_PF_REL_SEM));
        noc_semaphore_wait_min(rel, 1);
        noc_semaphore_set(rel, 0);
    }
#endif
    constexpr auto a0 = TensorAccessorArgs<3>();
    const uint32_t b0 = get_arg_val<uint32_t>(0);
    if (b0 != 0xFFFFFFFFu) {
        constexpr uint32_t N0 = get_compile_time_arg_val(0), P0 = get_compile_time_arg_val(1),
                           S0 = get_compile_time_arg_val(2);
        const auto acc0 = TensorAccessor(a0, get_common_arg_val<uint32_t>(0), P0);
        const uint32_t d0 = get_common_arg_val<uint32_t>(1);
        for (uint32_t n = 0; n < N0; ++n) {
            noc_async_read(acc0.get_noc_addr(b0 + n * S0), d0 + n * P0, P0);
        }
    }
#if KFT_PF > 1
    constexpr uint32_t J1 = a0.next_compile_time_args_offset();
    constexpr auto a1 = TensorAccessorArgs<J1 + 3>();
    const uint32_t b1 = get_arg_val<uint32_t>(1);
    if (b1 != 0xFFFFFFFFu) {
        constexpr uint32_t N1 = get_compile_time_arg_val(J1), P1 = get_compile_time_arg_val(J1 + 1),
                           S1 = get_compile_time_arg_val(J1 + 2);
        const auto acc1 = TensorAccessor(a1, get_common_arg_val<uint32_t>(2), P1);
        const uint32_t d1 = get_common_arg_val<uint32_t>(3);
        for (uint32_t n = 0; n < N1; ++n) {
            noc_async_read(acc1.get_noc_addr(b1 + n * S1), d1 + n * P1, P1);
        }
    }
#endif
    noc_async_read_barrier();
}
