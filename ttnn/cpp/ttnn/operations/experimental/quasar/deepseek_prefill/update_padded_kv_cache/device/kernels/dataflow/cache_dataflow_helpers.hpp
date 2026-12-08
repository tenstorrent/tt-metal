// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/debug/assert.h"
#include "api/dataflow/noc.h"
#include "api/scratchpad.h"
#include "api/tensor/tensor_accessor.h"
#include "experimental/kernel_args.h"
#include "internal/local_mem/address_access.h"
#include "ttnn/cpp/ttnn/operations/experimental/quasar/deepseek_prefill/chip_position/kernels/chip_position.hpp"

namespace kv_cache_dataflow {

// Element [0] of a 1-element metadata tensor. Successive reads reuse the scratchpad's first word.
template <typename Accessor>
inline uint32_t read_metadata(Noc& noc, const Accessor& metadata, Scratchpad<uint32_t>& scratch) {
    noc.async_read(metadata, scratch, sizeof(uint32_t), {.page_id = 0}, {.offset_bytes = 0});
    noc.async_read_barrier();
    // Trace replay overwrites metadata at fixed addresses, and DMA completion does not make the CPU read coherent
    // with it: read past the RISC cache (the uncached L1 alias on Quasar DM, where invalidate_l1_cache is a no-op).
    uintptr_t address = local_mem::detail::AddressAccess::address(scratch.local_mem());
#if defined(ARCH_QUASAR) && defined(COMPILE_FOR_DM)
    address += MEM_L1_UNCACHED_BASE;
#else
    invalidate_l1_cache();
#endif
    return reinterpret_cast<volatile tt_l1_ptr uint32_t*>(address)[0];
}

// This chip's position on the linearized sp*tp axis: its entry of the whole-mesh chip table, or, without one (a
// per-chip program), the linear_coord common arg.
inline uint32_t linear_coord_from_chip_table() {
#ifdef CHIP_LOOKUP
    constexpr auto chip_table = get_arg(args::chip_table);
    const uint32_t index = deepseek_prefill::chip_table_index<true>();
    ASSERT(index < chip_table.size());
    return chip_table[index];
#else
    return get_arg(args::linear_coord);
#endif
}

}  // namespace kv_cache_dataflow
