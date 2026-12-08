// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/dataflow/dataflow_api.h"
#include "api/debug/assert.h"
#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>

namespace tt::tt_fabric {

static constexpr uint8_t edm_to_local_chip_noc = 1;

// When UDM_MODE and dynamic NOC are both enabled, all fabric transactions must use the same NOC
// to preserve packet ordering when multiple data movement kernels write to fabric.
// Using Noc0 for now until we get perf benchmark to indicate otherwise.
static constexpr uint8_t udm_dynamic_mode_worker_noc = 0;

// Helper to get the appropriate NOC for fabric worker operations.
// When UDM_MODE and dynamic NOC are both enabled, all fabric transactions must use the same NOC
// to preserve packet ordering when multiple data movement kernels write to fabric.
FORCE_INLINE constexpr uint8_t get_fabric_worker_noc() {
#if defined(UDM_MODE)
    if constexpr (NOC_MODE == DM_DYNAMIC_NOC) {
        return udm_dynamic_mode_worker_noc;
    } else {
        return noc_index;
    }
#else
    return noc_index;
#endif
}

enum EDM_IO_BLOCKING_MODE { FLUSH_BLOCKING, BLOCKING, NON_BLOCKING };

// Fabric sender APIs take local L1 source addresses as uintptr_t so callers can pass pointer-derived addresses
// without a forced downcast (pointers are 64 bits wide on RV64 targets such as Quasar). The NoC APIs, and the NoC
// command-buffer source-address fields they program, are 32 bits wide; every local L1 address fits in 32 bits on all
// supported architectures, so this narrowing is lossless. This is the single narrowing point for those addresses
// (a no-op on RV32, where uintptr_t is 32 bits).
// TODO: map Quasar uncached-alias L1 addresses to their l1_cached_view NoC operand here (follow-up).
FORCE_INLINE uint32_t to_noc_local_l1_addr(uintptr_t local_l1_address) {
    if constexpr (sizeof(uintptr_t) > sizeof(uint32_t)) {
        // Debug-only (watcher) guard: catch an address that would be truncated by the 32-bit NoC operand.
        ASSERT(static_cast<uint64_t>(local_l1_address) <= UINT32_MAX);
    }
    return static_cast<uint32_t>(local_l1_address);
}

template <bool stateful_api>
FORCE_INLINE void send_chunk_from_address_with_trid(
    uintptr_t local_l1_address,
    const uint32_t& num_pages,
    const uint32_t& page_size,
    uint32_t remote_l1_write_addr_h,
    uint32_t remote_l1_write_addr_l,
    uint8_t trid,
    uint8_t noc,
    uint8_t cmd_buf) {
#ifdef ARCH_BLACKHOLE
    // forced true
    constexpr bool update_counter = true;
#else
    constexpr bool update_counter = false;
#endif
    if constexpr (stateful_api) {
        noc_async_write_one_packet_with_trid_with_state<update_counter, true>(
            to_noc_local_l1_addr(local_l1_address), remote_l1_write_addr_l, page_size * num_pages, trid, cmd_buf, noc);
    } else {
        noc_async_write_one_packet_with_trid<update_counter, true>(
            to_noc_local_l1_addr(local_l1_address),
            get_noc_addr_helper(remote_l1_write_addr_h, remote_l1_write_addr_l),
            page_size * num_pages,
            trid,
            cmd_buf,
            noc);
    }
}

template <EDM_IO_BLOCKING_MODE blocking_mode = EDM_IO_BLOCKING_MODE::BLOCKING, bool posted = false>
FORCE_INLINE void send_chunk_from_address(
    uintptr_t local_l1_address,
    const uint32_t& num_pages,
    const uint32_t& page_size,
    uint64_t remote_l1_write_addr,
    uint8_t noc = get_fabric_worker_noc()) {
    noc_async_write<NOC_MAX_BURST_SIZE + 1, true, posted>(
        to_noc_local_l1_addr(local_l1_address), remote_l1_write_addr, page_size * num_pages, noc);
    if constexpr (blocking_mode == EDM_IO_BLOCKING_MODE::FLUSH_BLOCKING) {
        if constexpr (posted) {
            noc_async_posted_writes_flushed(noc);
        } else {
            noc_async_writes_flushed(noc);
        }
    } else if constexpr (blocking_mode == EDM_IO_BLOCKING_MODE::BLOCKING) {
        if constexpr (posted) {
            noc_async_posted_writes_flushed(noc);
        } else {
            noc_async_write_barrier(noc);
        }
    }
}

template <EDM_IO_BLOCKING_MODE blocking_mode = EDM_IO_BLOCKING_MODE::BLOCKING, bool posted = false>
FORCE_INLINE void send_chunk(
    const uint32_t& cb_id,
    const uint32_t& num_pages,
    const uint32_t& page_size,
    uint64_t remote_l1_write_addr,
    uint8_t noc = get_fabric_worker_noc()) {
    cb_wait_front(cb_id, num_pages);
    uint32_t l1_read_addr = get_read_ptr(cb_id);
    noc_async_write<NOC_MAX_BURST_SIZE + 1, true, posted>(
        l1_read_addr, remote_l1_write_addr, page_size * num_pages, noc);
    if constexpr (blocking_mode == EDM_IO_BLOCKING_MODE::FLUSH_BLOCKING) {
        if constexpr (posted) {
            noc_async_posted_writes_flushed(noc);
        } else {
            noc_async_writes_flushed(noc);
        }
        cb_pop_front(cb_id, num_pages);
    } else if constexpr (blocking_mode == EDM_IO_BLOCKING_MODE::BLOCKING) {
        if constexpr (posted) {
            noc_async_posted_writes_flushed(noc);
        } else {
            noc_async_write_barrier(noc);
        }
        cb_pop_front(cb_id, num_pages);
    }
}

}  // namespace tt::tt_fabric
