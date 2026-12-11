// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Horizon (Quasar 2xx) all-to-all (a2a) API implementation.
// Direct crossbar writes via noc_async_write; no EDM routers, no packet headers.
// Stateless unicast and scatter write are implemented here.
// CM and stateful variants live in mesh/api_impl.h, which calls these functions.
// Every other a2a/api.h declaration is defined below as a compile error that names the call, so a kernel that uses
// one fails to build instead of linking against nothing.

#pragma once

#ifndef NOC_ATT_ENABLED
#error "quasar_horizon/a2a/api_impl.h requires ATT-enabled builds (TT_METAL_NOC_ATT must be set)"
#endif

#include <cstdint>
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/api_common.h"

namespace tt::tt_fabric::a2a::experimental {

// ATT endpoint parameters for Horizon x2 (values from horizon_2x3_att_config.h).
static constexpr uint32_t HORIZON_ATT_WORKER_GRID_X = 2;
static constexpr uint32_t HORIZON_ATT_ENDPOINT_SHIFT = 26;
static constexpr uint64_t HORIZON_ATT_OFFSET_MASK = (uint64_t(1) << HORIZON_ATT_ENDPOINT_SHIFT) - 1;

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

// Never defined. A call to it that survives inlining is a compile error: only the not-yet-implemented a2a calls
// below make one.
[[gnu::error(
    "a2a: this call is not implemented on Horizon yet (Horizon implements fabric_unicast_noc_unicast_write and "
    "fabric_unicast_noc_scatter_write)")]] void
not_implemented_on_horizon();
}  // namespace horizon_detail

FORCE_INLINE void fabric_unicast_noc_unicast_write(
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastCommandHeader noc_unicast_command_header) {
    const uint64_t noc_addr = noc_unicast_command_header.noc_address;
    const uint64_t local_offset = noc_addr & HORIZON_ATT_OFFSET_MASK;
    ASSERT(local_offset + size <= (1u << 20));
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
            (noc_unicast_scatter_command_header.noc_address[i] & HORIZON_ATT_OFFSET_MASK) + chunk_size <= (1u << 20));
        const uint64_t flat = horizon_detail::resolve_destination_flat_address(
            noc_unicast_scatter_command_header.noc_address[i], dst_dev_id, dst_mesh_id);
        noc_async_write(src_addr + src_offset, flat, chunk_size);
        src_offset += chunk_size;
    }
}

// ============================================================================
// Not implemented on Horizon yet
// ============================================================================

FORCE_INLINE void fabric_unicast_noc_unicast_inline_write(
    [[maybe_unused]] uint8_t dst_dev_id,
    [[maybe_unused]] uint16_t dst_mesh_id,
    [[maybe_unused]] tt::tt_fabric::NocUnicastInlineWriteCommandHeader noc_unicast_inline_write_command_header) {
    horizon_detail::not_implemented_on_horizon();
}

FORCE_INLINE void fabric_unicast_noc_unicast_atomic_inc(
    [[maybe_unused]] uint8_t dst_dev_id,
    [[maybe_unused]] uint16_t dst_mesh_id,
    [[maybe_unused]] tt::tt_fabric::NocUnicastAtomicIncCommandHeader noc_unicast_atomic_inc_command_header) {
    horizon_detail::not_implemented_on_horizon();
}

FORCE_INLINE void fabric_unicast_noc_fused_unicast_with_atomic_inc(
    [[maybe_unused]] uint8_t dst_dev_id,
    [[maybe_unused]] uint16_t dst_mesh_id,
    [[maybe_unused]] uint32_t src_addr,
    [[maybe_unused]] uint32_t size,
    [[maybe_unused]] tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader noc_fused_unicast_atomic_inc_command_header) {
    horizon_detail::not_implemented_on_horizon();
}

FORCE_INLINE void fabric_unicast_noc_fused_scatter_write_atomic_inc(
    [[maybe_unused]] uint8_t dst_dev_id,
    [[maybe_unused]] uint16_t dst_mesh_id,
    [[maybe_unused]] uint32_t src_addr,
    [[maybe_unused]] uint32_t size,
    [[maybe_unused]] tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader
        noc_fused_scatter_write_atomic_inc_command_header) {
    horizon_detail::not_implemented_on_horizon();
}

template <typename... DevIdTs, typename>
FORCE_INLINE void fabric_multicast_noc_unicast_write(
    [[maybe_unused]] uint16_t dst_mesh_id,
    [[maybe_unused]] uint32_t src_addr,
    [[maybe_unused]] uint32_t size,
    [[maybe_unused]] tt::tt_fabric::NocUnicastCommandHeader noc_unicast_command_header,
    [[maybe_unused]] DevIdTs... dst_dev_ids) {
    static_assert(sizeof...(DevIdTs) == 0, "a2a: fabric_multicast_noc_unicast_write is not implemented on Horizon yet");
}

FORCE_INLINE void fabric_multicast_noc_unicast_write(
    [[maybe_unused]] uint16_t dst_mesh_id,
    [[maybe_unused]] uint32_t src_addr,
    [[maybe_unused]] uint32_t size,
    [[maybe_unused]] tt::tt_fabric::NocUnicastCommandHeader noc_unicast_command_header,
    [[maybe_unused]] DstDevIds dst_dev_ids) {
    horizon_detail::not_implemented_on_horizon();
}

template <typename... DevIdTs, typename>
FORCE_INLINE void fabric_multicast_noc_unicast_inline_write(
    [[maybe_unused]] uint16_t dst_mesh_id,
    [[maybe_unused]] tt::tt_fabric::NocUnicastInlineWriteCommandHeader noc_unicast_inline_write_command_header,
    [[maybe_unused]] DevIdTs... dst_dev_ids) {
    static_assert(
        sizeof...(DevIdTs) == 0, "a2a: fabric_multicast_noc_unicast_inline_write is not implemented on Horizon yet");
}

FORCE_INLINE void fabric_multicast_noc_unicast_inline_write(
    [[maybe_unused]] uint16_t dst_mesh_id,
    [[maybe_unused]] tt::tt_fabric::NocUnicastInlineWriteCommandHeader noc_unicast_inline_write_command_header,
    [[maybe_unused]] DstDevIds dst_dev_ids) {
    horizon_detail::not_implemented_on_horizon();
}

template <typename... DevIdTs, typename>
FORCE_INLINE void fabric_multicast_noc_unicast_atomic_inc(
    [[maybe_unused]] uint16_t dst_mesh_id,
    [[maybe_unused]] tt::tt_fabric::NocUnicastAtomicIncCommandHeader noc_unicast_atomic_inc_command_header,
    [[maybe_unused]] DevIdTs... dst_dev_ids) {
    static_assert(
        sizeof...(DevIdTs) == 0, "a2a: fabric_multicast_noc_unicast_atomic_inc is not implemented on Horizon yet");
}

FORCE_INLINE void fabric_multicast_noc_unicast_atomic_inc(
    [[maybe_unused]] uint16_t dst_mesh_id,
    [[maybe_unused]] tt::tt_fabric::NocUnicastAtomicIncCommandHeader noc_unicast_atomic_inc_command_header,
    [[maybe_unused]] DstDevIds dst_dev_ids) {
    horizon_detail::not_implemented_on_horizon();
}

template <typename... DevIdTs, typename>
FORCE_INLINE void fabric_multicast_noc_scatter_write(
    [[maybe_unused]] uint16_t dst_mesh_id,
    [[maybe_unused]] uint32_t src_addr,
    [[maybe_unused]] uint32_t size,
    [[maybe_unused]] tt::tt_fabric::NocUnicastScatterCommandHeader noc_unicast_scatter_command_header,
    [[maybe_unused]] DevIdTs... dst_dev_ids) {
    static_assert(sizeof...(DevIdTs) == 0, "a2a: fabric_multicast_noc_scatter_write is not implemented on Horizon yet");
}

FORCE_INLINE void fabric_multicast_noc_scatter_write(
    [[maybe_unused]] uint16_t dst_mesh_id,
    [[maybe_unused]] uint32_t src_addr,
    [[maybe_unused]] uint32_t size,
    [[maybe_unused]] tt::tt_fabric::NocUnicastScatterCommandHeader noc_unicast_scatter_command_header,
    [[maybe_unused]] DstDevIds dst_dev_ids) {
    horizon_detail::not_implemented_on_horizon();
}

template <typename... DevIdTs, typename>
FORCE_INLINE void fabric_multicast_noc_fused_unicast_with_atomic_inc(
    [[maybe_unused]] uint16_t dst_mesh_id,
    [[maybe_unused]] uint32_t src_addr,
    [[maybe_unused]] uint32_t size,
    [[maybe_unused]] tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader noc_fused_unicast_atomic_inc_command_header,
    [[maybe_unused]] DevIdTs... dst_dev_ids) {
    static_assert(
        sizeof...(DevIdTs) == 0,
        "a2a: fabric_multicast_noc_fused_unicast_with_atomic_inc is not implemented on Horizon yet");
}

FORCE_INLINE void fabric_multicast_noc_fused_unicast_with_atomic_inc(
    [[maybe_unused]] uint16_t dst_mesh_id,
    [[maybe_unused]] uint32_t src_addr,
    [[maybe_unused]] uint32_t size,
    [[maybe_unused]] tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader noc_fused_unicast_atomic_inc_command_header,
    [[maybe_unused]] DstDevIds dst_dev_ids) {
    horizon_detail::not_implemented_on_horizon();
}

template <typename... DevIdTs, typename>
FORCE_INLINE void fabric_multicast_noc_fused_scatter_write_atomic_inc(
    [[maybe_unused]] uint16_t dst_mesh_id,
    [[maybe_unused]] uint32_t src_addr,
    [[maybe_unused]] uint32_t size,
    [[maybe_unused]] tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader
        noc_fused_scatter_write_atomic_inc_command_header,
    [[maybe_unused]] DevIdTs... dst_dev_ids) {
    static_assert(
        sizeof...(DevIdTs) == 0,
        "a2a: fabric_multicast_noc_fused_scatter_write_atomic_inc is not implemented on Horizon yet");
}

FORCE_INLINE void fabric_multicast_noc_fused_scatter_write_atomic_inc(
    [[maybe_unused]] uint16_t dst_mesh_id,
    [[maybe_unused]] uint32_t src_addr,
    [[maybe_unused]] uint32_t size,
    [[maybe_unused]] tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader
        noc_fused_scatter_write_atomic_inc_command_header,
    [[maybe_unused]] DstDevIds dst_dev_ids) {
    horizon_detail::not_implemented_on_horizon();
}

}  // namespace tt::tt_fabric::a2a::experimental
