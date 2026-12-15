// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Horizon (Quasar 2xx) all-to-all (a2a) API implementation.
// Direct crossbar writes via noc_async_write; no EDM routers, no packet headers.
// Stateless unicast and scatter write are implemented here.
// CM and stateful variants live in mesh/api_impl.h, which calls these functions.

#pragma once

#ifndef NOC_ATT_ENABLED
#error "quasar_horizon/a2a/api_impl.h requires ATT-enabled builds (TT_METAL_NOC_ATT must be set)"
#endif

#include <cstdint>
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/routing_plane_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/api_common.h"

namespace tt::tt_fabric::a2a::experimental {

// ATT endpoint parameters for Horizon x2 (values from horizon_2x3_att_config.h).
static constexpr uint32_t HORIZON_ATT_WORKER_GRID_X = 2;
static constexpr uint32_t HORIZON_ATT_ENDPOINT_SHIFT = 26;
static constexpr uint64_t HORIZON_ATT_OFFSET_MASK = (uint64_t(1) << HORIZON_ATT_ENDPOINT_SHIFT) - 1;
// A cross-chip routing table entry is a tile's 4 MB slot of flat addresses, its whole L1.
static constexpr uint64_t HORIZON_TILE_SLOT_BYTES = uint64_t(1) << 22;

namespace horizon_detail {
// Decodes a Horizon ATT-encoded noc_address and looks up the flat crossbar address.
static FORCE_INLINE uint64_t
resolve_destination_flat_address(uint64_t att_noc_addr, uint8_t dst_dev_id, uint16_t dst_mesh_id) {
    const uint64_t local_offset = att_noc_addr & HORIZON_ATT_OFFSET_MASK;
    const uint32_t selector = static_cast<uint32_t>((att_noc_addr >> HORIZON_ATT_ENDPOINT_SHIFT) & 0x3F);
    const uint32_t tile_x = selector % HORIZON_ATT_WORKER_GRID_X;
    const uint32_t tile_y = selector / HORIZON_ATT_WORKER_GRID_X;
    ASSERT(dst_mesh_id < tt::tt_fabric::MAX_HORIZON_MESHES);
    ASSERT(dst_dev_id < tt::tt_fabric::MAX_HORIZON_DEVS_PER_MESH);
    ASSERT(tile_x < HORIZON_ATT_WORKER_GRID_X);
    ASSERT(tile_y < tt::tt_fabric::MAX_HORIZON_NOC_Y);
    const auto* rt =
        reinterpret_cast<const tt_l1_ptr tt::tt_fabric::fabric_flat_address_routing_l1_info_t*>(ROUTING_TABLE_BASE);
    const uint64_t base = rt->flat_addr[dst_mesh_id][dst_dev_id][tile_x][tile_y];
    ASSERT(base != 0);
    return base + local_offset;
}

// A routing table entry is a REMOTE address on the sender's own device and a GLOBAL one on any other.
static FORCE_INLINE bool is_global(uint64_t flat_addr) {
    return (flat_addr >> tt::tt_fabric::HORIZON_GLOBAL_WINDOW_MASK_BITS) ==
           (tt::tt_fabric::HORIZON_GLOBAL_WINDOW_COMPARE >> tt::tt_fabric::HORIZON_GLOBAL_WINDOW_MASK_BITS);
}

// Adds val to the 32-bit word at a routing table flat address.
static FORCE_INLINE void atomic_inc_flat(uint64_t flat, uint32_t val) {
    if (!is_global(flat)) {
        // On the sender's own device, the NoC increments the word itself.
        noc_semaphore_inc(flat, val);
        return;
    }
    // Another device's word: the NOC2AXI it is reached through turns a write to its posted-atomic window into an
    // increment by the written value. The window sits at a fixed offset from the word's unicast flat address.
    const auto* rt =
        reinterpret_cast<const tt_l1_ptr tt::tt_fabric::fabric_flat_address_routing_l1_info_t*>(ROUTING_TABLE_BASE);
    ASSERT(rt->atomic_window_offset != 0);
    noc_inline_dw_write(flat + rt->atomic_window_offset, val);
}

// Adds val to the 32-bit word at an ATT-encoded NoC address. With flush, this core's earlier writes land before the
// increment does: the payload and the increment go through different crossbar windows, so their order is not
// guaranteed, and the wait is for the writes' acks rather than only for them to leave this core.
static FORCE_INLINE void atomic_inc(uint64_t noc_addr, uint8_t dst_dev_id, uint16_t dst_mesh_id, uint32_t val, bool flush) {
    if (flush) {
        noc_async_write_barrier();
    }
    atomic_inc_flat(resolve_destination_flat_address(noc_addr, dst_dev_id, dst_mesh_id), val);
}
}  // namespace horizon_detail

FORCE_INLINE void fabric_unicast_noc_unicast_write(
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastCommandHeader noc_unicast_command_header) {
    const uint64_t noc_addr = noc_unicast_command_header.noc_address;
    const uint64_t local_offset = noc_addr & HORIZON_ATT_OFFSET_MASK;
    ASSERT(local_offset + size <= HORIZON_TILE_SLOT_BYTES);
    const uint64_t remote_addr = horizon_detail::resolve_destination_flat_address(noc_addr, dst_dev_id, dst_mesh_id);
    noc_async_write(src_addr, remote_addr, size);
}

FORCE_INLINE void fabric_unicast_noc_scatter_write(
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterCommandHeader noc_unicast_scatter_command_header) {
    uint32_t src_offset = 0;
    const uint8_t chunk_count = noc_unicast_scatter_command_header.chunk_count;
    ASSERT(chunk_count >= NOC_SCATTER_WRITE_MIN_CHUNKS && chunk_count <= NOC_SCATTER_WRITE_MAX_CHUNKS);
    for (uint8_t i = 0; i < chunk_count; ++i) {
        const uint16_t chunk_size = (i < static_cast<uint8_t>(chunk_count - 1))
                                        ? noc_unicast_scatter_command_header.chunk_size[i]
                                        : static_cast<uint16_t>(size - src_offset);
        ASSERT(
            (noc_unicast_scatter_command_header.noc_address[i] & HORIZON_ATT_OFFSET_MASK) + chunk_size <= HORIZON_TILE_SLOT_BYTES);
        const uint64_t flat = horizon_detail::resolve_destination_flat_address(
            noc_unicast_scatter_command_header.noc_address[i], dst_dev_id, dst_mesh_id);
        noc_async_write(src_addr + src_offset, flat, chunk_size);
        src_offset += chunk_size;
    }
}

// Multicast: loop over an array of destination device IDs, one unicast/scatter per device.
// The mesh layer calls these after converting a MeshMcastRange to a device ID list.
FORCE_INLINE void fabric_multicast_noc_unicast_write(
    const uint8_t* dst_dev_ids,
    uint8_t num_devs,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastCommandHeader noc_unicast_command_header) {
    for (uint8_t i = 0; i < num_devs; ++i) {
        fabric_unicast_noc_unicast_write(dst_dev_ids[i], dst_mesh_id, src_addr, size, noc_unicast_command_header);
    }
}

FORCE_INLINE void fabric_multicast_noc_scatter_write(
    const uint8_t* dst_dev_ids,
    uint8_t num_devs,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterCommandHeader noc_unicast_scatter_command_header) {
    for (uint8_t i = 0; i < num_devs; ++i) {
        fabric_unicast_noc_scatter_write(
            dst_dev_ids[i], dst_mesh_id, src_addr, size, noc_unicast_scatter_command_header);
    }
}

FORCE_INLINE void fabric_unicast_noc_unicast_atomic_inc(
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    tt::tt_fabric::NocUnicastAtomicIncCommandHeader noc_unicast_atomic_inc_command_header) {
    horizon_detail::atomic_inc(
        noc_unicast_atomic_inc_command_header.noc_address,
        dst_dev_id,
        dst_mesh_id,
        noc_unicast_atomic_inc_command_header.val,
        noc_unicast_atomic_inc_command_header.flush);
}

FORCE_INLINE void fabric_unicast_noc_fused_unicast_with_atomic_inc(
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader noc_fused_unicast_atomic_inc_command_header) {
    // The flush is unconditional: a fused op's receiver must see the payload once it sees the increment.
    fabric_unicast_noc_unicast_write(
        dst_dev_id,
        dst_mesh_id,
        src_addr,
        size,
        tt::tt_fabric::NocUnicastCommandHeader{noc_fused_unicast_atomic_inc_command_header.noc_address});
    horizon_detail::atomic_inc(
        noc_fused_unicast_atomic_inc_command_header.semaphore_noc_address,
        dst_dev_id,
        dst_mesh_id,
        noc_fused_unicast_atomic_inc_command_header.val,
        /*flush=*/true);
}

FORCE_INLINE void fabric_unicast_noc_fused_scatter_write_atomic_inc(
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader noc_unicast_scatter_atomic_inc_fused_command_header) {
    static_assert(NOC_SCATTER_WRITE_ATOMIC_INC_FUSED_WRITE_CHUNKS == 2, "Horizon fused scatter expects 2 chunks");
    const auto& hdr = noc_unicast_scatter_atomic_inc_fused_command_header;
    const uint32_t chunk_size_0 = hdr.chunk_size[0];
    ASSERT(chunk_size_0 > 0 && chunk_size_0 < size);
    fabric_unicast_noc_unicast_write(
        dst_dev_id, dst_mesh_id, src_addr, chunk_size_0, tt::tt_fabric::NocUnicastCommandHeader{hdr.noc_address[0]});
    fabric_unicast_noc_unicast_write(
        dst_dev_id,
        dst_mesh_id,
        src_addr + chunk_size_0,
        size - chunk_size_0,
        tt::tt_fabric::NocUnicastCommandHeader{hdr.noc_address[1]});
    horizon_detail::atomic_inc(hdr.semaphore_noc_address, dst_dev_id, dst_mesh_id, hdr.val, /*flush=*/true);
}

FORCE_INLINE void fabric_multicast_noc_unicast_atomic_inc(
    const uint8_t* dst_dev_ids,
    uint8_t num_devs,
    uint16_t dst_mesh_id,
    tt::tt_fabric::NocUnicastAtomicIncCommandHeader noc_unicast_atomic_inc_command_header) {
    for (uint8_t i = 0; i < num_devs; ++i) {
        fabric_unicast_noc_unicast_atomic_inc(dst_dev_ids[i], dst_mesh_id, noc_unicast_atomic_inc_command_header);
    }
}

FORCE_INLINE void fabric_multicast_noc_fused_unicast_with_atomic_inc(
    const uint8_t* dst_dev_ids,
    uint8_t num_devs,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader noc_fused_unicast_atomic_inc_command_header) {
    for (uint8_t i = 0; i < num_devs; ++i) {
        fabric_unicast_noc_fused_unicast_with_atomic_inc(
            dst_dev_ids[i], dst_mesh_id, src_addr, size, noc_fused_unicast_atomic_inc_command_header);
    }
}

FORCE_INLINE void fabric_multicast_noc_fused_scatter_write_atomic_inc(
    const uint8_t* dst_dev_ids,
    uint8_t num_devs,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader noc_unicast_scatter_atomic_inc_fused_command_header) {
    for (uint8_t i = 0; i < num_devs; ++i) {
        fabric_unicast_noc_fused_scatter_write_atomic_inc(
            dst_dev_ids[i], dst_mesh_id, src_addr, size, noc_unicast_scatter_atomic_inc_fused_command_header);
    }
}

}  // namespace tt::tt_fabric::a2a::experimental
