// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// DSV41_OVL_PFHOST: a guest kernel on a core the host program leaves idle. It copies this core's weight blocks of up to
// two later programs (tt/kft_fpf.py jobs) from DRAM into their L1 buffers while the host runs at latency with the DRAM
// mostly idle. Job layout as kft_pf_only.cpp: CT per job count, page bytes, stride + accessor; runtime arg per job the
// base page (0xFFFFFFFF = none); common args per job source and destination addresses. OVL_PF_DELAY_CYC: wait this many
// cycles before the first read, so the host's own early DRAM reads go first. OVL_PF_INFLIGHT: at most this many pages
// in flight per core (0 = all at once), so the guest never fills the DRAM queues ahead of the host's reads.

#include <stdint.h>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/kernel_profiler.hpp"

#ifndef OVL_PF_INFLIGHT
#define OVL_PF_INFLIGHT 0
#endif
constexpr uint32_t PF_GROUP = OVL_PF_INFLIGHT > 0 ? OVL_PF_INFLIGHT : 1;

template <typename Acc>
FORCE_INLINE void copy_pages(
    const Acc& acc, uint32_t base, uint32_t n_pages, uint32_t page, uint32_t stride, uint32_t dst) {
    for (uint32_t n = 0; n < n_pages; ++n) {
        noc_async_read(acc.get_noc_addr(base + n * stride), dst + n * page, page);
        if constexpr (OVL_PF_INFLIGHT > 0) {
            if ((n + 1) % PF_GROUP == 0) {
                noc_async_read_barrier();
            }
        }
    }
}

void kernel_main() {
    DeviceZoneScopedN("OVL_PF");
#if defined(OVL_PF_DELAY_CYC) && OVL_PF_DELAY_CYC > 0
    {
        const uint64_t t0 = get_timestamp();
        while (get_timestamp() - t0 < (uint64_t)OVL_PF_DELAY_CYC) {
        }
    }
#endif
    constexpr auto a0 = TensorAccessorArgs<3>();
    const uint32_t b0 = get_arg_val<uint32_t>(0);
    if (b0 != 0xFFFFFFFFu) {
        constexpr uint32_t N0 = get_compile_time_arg_val(0), P0 = get_compile_time_arg_val(1),
                           S0 = get_compile_time_arg_val(2);
        const auto acc0 = TensorAccessor(a0, get_common_arg_val<uint32_t>(0), P0);
        copy_pages(acc0, b0, N0, P0, S0, get_common_arg_val<uint32_t>(1));
    }
#if OVL_PF > 1
    constexpr uint32_t J1 = a0.next_compile_time_args_offset();
    constexpr auto a1 = TensorAccessorArgs<J1 + 3>();
    const uint32_t b1 = get_arg_val<uint32_t>(1);
    if (b1 != 0xFFFFFFFFu) {
        constexpr uint32_t N1 = get_compile_time_arg_val(J1), P1 = get_compile_time_arg_val(J1 + 1),
                           S1 = get_compile_time_arg_val(J1 + 2);
        const auto acc1 = TensorAccessor(a1, get_common_arg_val<uint32_t>(2), P1);
        copy_pages(acc1, b1, N1, P1, S1, get_common_arg_val<uint32_t>(3));
    }
#endif
    noc_async_read_barrier();
}
