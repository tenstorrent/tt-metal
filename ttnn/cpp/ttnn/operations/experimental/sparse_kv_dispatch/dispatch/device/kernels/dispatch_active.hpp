// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "dispatch_common.hpp"

// sparse_kv_dispatch active_from (data movement kernels): whether this call's chunk starts before `active_from`, read
// from the chunk start tensor (one interleaved DRAM page, so on bank 0); every kernel then returns at once, releasing
// its TRISCs to do the same. `scratch` is 64-byte aligned L1 of this RISC that nothing else uses at kernel start.
template <uint32_t active_from>
bool dispatch_inactive(uint32_t scratch) {
    if constexpr (active_from == 0) {
        return false;
    } else {
        const uint32_t start_address = get_common_arg_val<uint32_t>(DispatchRuntimeArgs::chunk_start);
        noc_async_read(get_noc_addr_from_bank_id<true>(0, start_address), scratch, sizeof(uint32_t));
        noc_async_read_barrier();
        return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch) < active_from;
    }
}
