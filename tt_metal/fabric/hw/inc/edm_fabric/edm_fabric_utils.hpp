// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include "api/dataflow/dataflow_api.h"
#include "api/core_local_mem.h"
#include "api/dataflow/endpoints.h"
#include "api/dataflow/noc.h"
#include "api/debug/assert.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/router_data_cache.hpp"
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

// Explicit, debug-asserted narrowing of a local L1 source address to the 32-bit operand of the legacy NoC calls that
// the fabric adapters still issue directly: the trid writes in send_chunk_from_address_with_trid
// (noc_async_write_one_packet_with_trid[_with_state]) and the stateful sends in the worker adapter and mux-v2 sender
// (ncrisc_noc_write_with_state). Those paths issue on a caller-chosen command buffer, with a transaction ID on a
// stateful write and a per-write length on a single packet; the Noc API (api/dataflow/noc.h) can express none of
// these, so they cannot go through it. The NoC APIs take local L1 addresses as uint32_t today, including on Quasar
// (dataflow_api.h noc_async_write* / noc_async_write_one_packet_with_trid*, and Quasar noc_nonblocking_api_v1/v2/v3
// ncrisc_noc_write_with_state, which feed a 64-bit cmdbuf register), so on RV64 this is an explicit 64->32 narrowing,
// asserted in debug (watcher) builds; on RV32 (Wormhole/Blackhole) it is a no-op. Plain writes
// (send_chunk_from_address) go through the Noc API instead, which narrows (and maps Quasar's uncached L1 alias) once,
// in noc.h.
// TODO: once the NoC APIs take uintptr_t local addresses, remove this helper and pass uintptr_t straight through.
// TODO: map Quasar uncached-alias L1 addresses to their l1_cached_view NoC operand here (follow-up).
FORCE_INLINE uint32_t to_noc_local_l1_addr(uintptr_t local_l1_address) {
    if constexpr (sizeof(uintptr_t) > sizeof(uint32_t)) {
        // Debug-only (watcher) guard: catch an address that would be truncated by the 32-bit NoC operand.
        ASSERT(static_cast<uint64_t>(local_l1_address) <= UINT32_MAX);
    }
    return static_cast<uint32_t>(local_l1_address);
}

// Writes from the router's own L1 at @p local_l1_address, in either view (router_l1() or a plain offset).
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
            router_l1_offset(to_noc_local_l1_addr(local_l1_address)),
            remote_l1_write_addr_l,
            page_size * num_pages,
            trid,
            cmd_buf,
            noc);
    } else {
        noc_async_write_one_packet_with_trid<update_counter, true>(
            router_l1_offset(to_noc_local_l1_addr(local_l1_address)),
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
    constexpr NocOptions write_opts = posted ? NocOptions::POSTED : NocOptions::DEFAULT;
    Noc(noc).async_write<write_opts, NOC_MAX_BURST_SIZE + 1, /*enable_noc_tracing=*/true>(
        CoreLocalMem<uint8_t, uintptr_t>(local_l1_address),
        PrecomposedUnicastEndpoint{},
        page_size * num_pages,
        {},
        {.noc_addr = remote_l1_write_addr});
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
