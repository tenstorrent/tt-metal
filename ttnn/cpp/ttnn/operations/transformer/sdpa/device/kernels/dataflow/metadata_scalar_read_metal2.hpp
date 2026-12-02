// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/core_local_mem.h"
#include "api/tensor/tensor_accessor.h"

namespace trace_metadata {

// Read one metadata scalar -- page 0 of a 1-element uint32 DRAM tensor -- through `accessor` into L1 scratch at
// `dst_l1_addr` and return its value.
//
// This is read_metadata_scalar_u32 of metadata_scalar_read.hpp for a kernel that holds the tensor's accessor
// instead of its accessor args and address. The steps and the reasons for them are the same:
//
//   - `async_read_barrier()` orders the DMA but does NOT invalidate the RISC data cache. Since the
//     address is reused every chunk, a cached L1 line hands back the PRIOR chunk's value. Hence
//     `invalidate_l1_cache()` between the barrier and the load.
//   - the load itself must be volatile, or it can be hoisted above the DMA.
//
// `dst_l1_addr` is the caller's choice: which DFB's L1 may be borrowed as scratch is kernel-specific.
template <typename NocT, typename AccessorT>
inline uint32_t read_metadata_scalar_u32(NocT& noc, const AccessorT& accessor, uint32_t dst_l1_addr) {
    noc.async_read(accessor, CoreLocalMem<uint8_t>(dst_l1_addr), sizeof(uint32_t), {.page_id = 0}, {});
    noc.async_read_barrier();
    invalidate_l1_cache();
    return CoreLocalMem<volatile uint32_t>(dst_l1_addr)[0];
}

}  // namespace trace_metadata
