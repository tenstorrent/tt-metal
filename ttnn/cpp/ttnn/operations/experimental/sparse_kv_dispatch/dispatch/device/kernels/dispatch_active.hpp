// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "dispatch_common.hpp"

// sparse_kv_dispatch active_from (data movement kernels): whether this call's chunk starts before `active_from`, read
// from the chunk start tensor; every kernel then returns at once, releasing its TRISCs to do the same. The tensor must
// hold the same value on every chip (replicated metadata): each chip decides alone, and a chip that returns leaves its
// neighbours waiting. Each data movement RISC (`risc` 0 BRISC, 1 NCRISC) reads into its own 64 B of the chunk start
// CB, which nothing else uses. The tensor's accessor args start at compile-time arg `chunk_start_args_base`.
template <uint32_t active_from, uint32_t chunk_start_cb>
bool dispatch_inactive(uint32_t risc) {
    if constexpr (active_from == 0) {
        return false;
    } else {
        constexpr auto start_args = TensorAccessorArgs<get_named_compile_time_arg_val("chunk_start_args_base")>();
        const auto start = TensorAccessor(start_args, get_common_arg_val<uint32_t>(DispatchRuntimeArgs::chunk_start));
        const uint32_t scratch = align64(get_write_ptr(chunk_start_cb)) + risc * 64;
        noc_async_read(start.get_noc_addr(0), scratch, sizeof(uint32_t));
        noc_async_read_barrier();
        return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch) < active_from;
    }
}
