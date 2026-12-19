// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Saturn (Quasar 2xx) a2a API implementation. Included from a2a/api.h only.
//
// Saturn has no crossbar flat addresses: a worker reaches other fabric nodes only through the fabric router on its
// module's DE core. Each call builds one SaturnPacketHeader in this DM's staging slot (SaturnWorkerConnectionL1::
// header_staging) with the destination devices as its peer mask, and publishes it through the same dedicated request
// queue as the linear API (saturn::SaturnWorkerSender). The router pulls any payload out of this core's L1 and writes
// it on every destination.
//
// Differences from Horizon:
// - Device ids are Saturn fabric node ids (peer-mask bits), in one mesh.
// - A multicast is one request: the router fans it out over the peer mask.
// - A destination that is this core's own node is written directly from this core over the NoC; the router never
//   sends to its own node.
// - Completion: a call that carries a payload returns once the router has read the payload for every remote
//   destination, so src_addr may be reused when it returns. The router writes the destinations later. Requests from one
//   DM are carried out in publish order, each after the previous one has landed, so a later atomic increment (flush or
//   not) cannot overtake earlier writes; the NoC barriers on this core cover only the writes to its own node.
// - Requests go out through saturn::SaturnWorkerSender::publish(), under the transaction-id rule stated there: these
//   calls have no transaction-id parameter, so payload requests count under the sender's own id
//   (SaturnWorkerSender::kOwnTransactionId), which FabricDataflowBuffer never hands out.
// - Scatter writes (and the scatter half of the fused scatter + atomic increment) carry at most 64 KiB - 1 bytes;
//   other writes are split into requests of kMaxRequestPayloadBytes.

#pragma once

#include <cstdint>

#include "api/debug/assert.h"
#include "api/dataflow/dataflow_api.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "hostdev/saturn_packet_header.hpp"
#include "internal/hw_thread.h"
#include "tt_metal/fabric/hw/inc/saturn/router_types.hpp"
#include "tt_metal/fabric/hw/inc/saturn/saturn_worker_sender.hpp"

namespace tt::tt_fabric::a2a::experimental {

namespace detail {

// Payload bytes per write request: below the header's 16-bit payload size, and a multiple of 16 B so every split keeps
// the source and destination alignment.
static constexpr uint32_t kMaxRequestPayloadBytes = 32 * 1024;
static constexpr uint32_t kMaxScatterPayloadBytes = 0xFFFF;

FORCE_INLINE volatile tt_l1_ptr tt::tt_fabric::SaturnPacketHeader* staged_header() {
    return reinterpret_cast<volatile tt_l1_ptr tt::tt_fabric::SaturnPacketHeader*>(
        &saturn::worker_connection_record()->header_staging[0]);
}

FORCE_INLINE uint32_t node_bit(uint8_t dst_dev_id, uint16_t dst_mesh_id) {
    // Saturn is one mesh, like Horizon (MAX_HORIZON_MESHES == 1).
    ASSERT(dst_mesh_id == 0);
    ASSERT(dst_dev_id < saturn::kMaxFabricNodes);
    return uint32_t(1) << dst_dev_id;
}

FORCE_INLINE uint32_t node_mask(uint16_t dst_mesh_id, DstDevIds dst_dev_ids) {
    ASSERT(dst_dev_ids.size() > 0);
    uint32_t mask = 0;
    for (uint8_t dst_dev_id : dst_dev_ids) {
        mask |= node_bit(dst_dev_id, dst_mesh_id);
    }
    return mask;
}

// A peer mask split into this core's own node, which this core writes itself, and the remote nodes the router serves.
struct Destinations {
    bool self;
    uint32_t remote;
};

FORCE_INLINE Destinations split_destinations(uint32_t mask) {
    const uint32_t local_node = saturn::worker_connection_record()->local_node;
    return {((mask >> local_node) & 1) != 0, saturn::remote_node_mask(mask, static_cast<uint8_t>(local_node))};
}

// The payload requests of one call owe num_source_reads source reads in all (one per request per remote destination).
FORCE_INLINE void expect_source_reads(uint32_t num_source_reads) {
    saturn::SaturnWorkerSender::arm_own_transaction(num_source_reads);
}

FORCE_INLINE void wait_for_source_reads() { saturn::SaturnWorkerSender::wait_own_transaction(); }

// Publishes the staged header, its command fields already set, to the remote nodes. src_l1_address is where the router
// reads the payload from (0 for header-only requests).
FORCE_INLINE void publish(uint32_t remote, uint32_t src_l1_address) {
    saturn::SaturnWorkerSender sender;
    sender.init_from_connection_record();
    sender.publish(staged_header(), remote, src_l1_address, saturn::SaturnWorkerSender::kOwnTransactionId);
}

FORCE_INLINE void remote_write(uint32_t remote, uint32_t src_addr, uint32_t size, uint64_t noc_address) {
    if (remote == 0 || size == 0) {
        return;
    }
    const uint32_t num_requests = (size + kMaxRequestPayloadBytes - 1) / kMaxRequestPayloadBytes;
    expect_source_reads(num_requests * __builtin_popcount(remote));
    for (uint32_t offset = 0; offset < size; offset += kMaxRequestPayloadBytes) {
        const uint32_t chunk = size - offset < kMaxRequestPayloadBytes ? size - offset : kMaxRequestPayloadBytes;
        staged_header()->to_noc_unicast_write(tt::tt_fabric::NocUnicastCommandHeader{noc_address + offset}, chunk);
        publish(remote, src_addr + offset);
    }
    wait_for_source_reads();
}

FORCE_INLINE void remote_atomic_inc(
    uint32_t remote, const tt::tt_fabric::NocUnicastAtomicIncCommandHeader& noc_unicast_atomic_inc_command_header) {
    if (remote == 0) {
        return;
    }
    staged_header()->to_noc_unicast_atomic_inc(noc_unicast_atomic_inc_command_header);
    publish(remote, 0);
}

FORCE_INLINE void remote_scatter_write(
    uint32_t remote,
    uint32_t src_addr,
    uint32_t size,
    const tt::tt_fabric::NocUnicastScatterCommandHeader& noc_unicast_scatter_command_header) {
    if (remote == 0) {
        return;
    }
    ASSERT(size <= kMaxScatterPayloadBytes);
    expect_source_reads(__builtin_popcount(remote));
    staged_header()->to_noc_unicast_scatter_write(noc_unicast_scatter_command_header, size);
    publish(remote, src_addr);
    wait_for_source_reads();
}

FORCE_INLINE void local_scatter_write(
    uint32_t src_addr,
    uint32_t size,
    const tt::tt_fabric::NocUnicastScatterCommandHeader& noc_unicast_scatter_command_header) {
    const auto& header = noc_unicast_scatter_command_header;
    ASSERT(header.chunk_count >= NOC_SCATTER_WRITE_MIN_CHUNKS && header.chunk_count <= NOC_SCATTER_WRITE_MAX_CHUNKS);
    uint32_t offset = 0;
    for (uint8_t i = 0; i < header.chunk_count; i++) {
        // The last chunk's size is implicit: whatever remains of the payload.
        ASSERT(offset < size);
        const uint32_t chunk_size = i + 1 == header.chunk_count ? size - offset : header.chunk_size[i];
        noc_async_write(src_addr + offset, header.noc_address[i], chunk_size);
        offset += chunk_size;
    }
}

FORCE_INLINE void local_atomic_inc(
    const tt::tt_fabric::NocUnicastAtomicIncCommandHeader& noc_unicast_atomic_inc_command_header) {
    // This core's own writes are ordered by the NoC only once acked.
    if (noc_unicast_atomic_inc_command_header.flush) {
        noc_async_write_barrier();
    }
    noc_semaphore_inc(noc_unicast_atomic_inc_command_header.noc_address, noc_unicast_atomic_inc_command_header.val);
}

// ---- The ops on a peer mask. Unicast passes one node, multicast the union of its device ids. ----

FORCE_INLINE void unicast_write(
    uint32_t mask,
    uint32_t src_addr,
    uint32_t size,
    const tt::tt_fabric::NocUnicastCommandHeader& noc_unicast_command_header) {
    const Destinations dst = split_destinations(mask);
    if (dst.self && size > 0) {
        noc_async_write(src_addr, noc_unicast_command_header.noc_address, size);
    }
    remote_write(dst.remote, src_addr, size, noc_unicast_command_header.noc_address);
}

FORCE_INLINE void unicast_inline_write(
    uint32_t mask, const tt::tt_fabric::NocUnicastInlineWriteCommandHeader& noc_unicast_inline_write_command_header) {
    const Destinations dst = split_destinations(mask);
    if (dst.self) {
        noc_inline_dw_write(
            noc_unicast_inline_write_command_header.noc_address, noc_unicast_inline_write_command_header.value);
    }
    if (dst.remote != 0) {
        staged_header()->to_noc_unicast_inline_write(noc_unicast_inline_write_command_header);
        publish(dst.remote, 0);
    }
}

FORCE_INLINE void unicast_atomic_inc(
    uint32_t mask, const tt::tt_fabric::NocUnicastAtomicIncCommandHeader& noc_unicast_atomic_inc_command_header) {
    const Destinations dst = split_destinations(mask);
    if (dst.self) {
        local_atomic_inc(noc_unicast_atomic_inc_command_header);
    }
    remote_atomic_inc(dst.remote, noc_unicast_atomic_inc_command_header);
}

FORCE_INLINE void scatter_write(
    uint32_t mask,
    uint32_t src_addr,
    uint32_t size,
    const tt::tt_fabric::NocUnicastScatterCommandHeader& noc_unicast_scatter_command_header) {
    const Destinations dst = split_destinations(mask);
    if (dst.self) {
        local_scatter_write(src_addr, size, noc_unicast_scatter_command_header);
    }
    remote_scatter_write(dst.remote, src_addr, size, noc_unicast_scatter_command_header);
}

FORCE_INLINE void fused_unicast_with_atomic_inc(
    uint32_t mask,
    uint32_t src_addr,
    uint32_t size,
    const tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader& noc_fused_unicast_atomic_inc_command_header) {
    const auto& header = noc_fused_unicast_atomic_inc_command_header;
    const tt::tt_fabric::NocUnicastAtomicIncCommandHeader atomic_inc_header(
        header.semaphore_noc_address, header.val, header.flush);
    const Destinations dst = split_destinations(mask);
    if (dst.self) {
        if (size > 0) {
            noc_async_write(src_addr, header.noc_address, size);
        }
        local_atomic_inc(atomic_inc_header);
    }
    if (dst.remote == 0) {
        return;
    }
    if (size == 0 || size > kMaxRequestPayloadBytes) {
        // No payload, or more than one request carries: the writes, then the increment. The router keeps them in order.
        remote_write(dst.remote, src_addr, size, header.noc_address);
        remote_atomic_inc(dst.remote, atomic_inc_header);
        return;
    }
    expect_source_reads(__builtin_popcount(dst.remote));
    staged_header()->to_noc_fused_unicast_write_atomic_inc(header, size);
    publish(dst.remote, src_addr);
    wait_for_source_reads();
}

FORCE_INLINE void fused_scatter_write_atomic_inc(
    uint32_t mask,
    uint32_t src_addr,
    uint32_t size,
    const tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader&
        noc_fused_scatter_write_atomic_inc_command_header) {
    const auto& header = noc_fused_scatter_write_atomic_inc_command_header;
    const tt::tt_fabric::NocUnicastAtomicIncCommandHeader atomic_inc_header(
        header.semaphore_noc_address, header.val, header.flush);
    // The router has no fused scatter + increment request: the scatter write, then the increment, which the router
    // keeps in order.
    scatter_write(
        mask,
        src_addr,
        size,
        tt::tt_fabric::NocUnicastScatterCommandHeader(
            header.noc_address, header.chunk_size, NOC_SCATTER_WRITE_ATOMIC_INC_FUSED_WRITE_CHUNKS));
    unicast_atomic_inc(mask, atomic_inc_header);
}

}  // namespace detail

// ============================================================================
// Unicast
// ============================================================================

FORCE_INLINE void fabric_unicast_noc_unicast_write(
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastCommandHeader noc_unicast_command_header) {
    detail::unicast_write(detail::node_bit(dst_dev_id, dst_mesh_id), src_addr, size, noc_unicast_command_header);
}

FORCE_INLINE void fabric_unicast_noc_unicast_inline_write(
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    tt::tt_fabric::NocUnicastInlineWriteCommandHeader noc_unicast_inline_write_command_header) {
    detail::unicast_inline_write(detail::node_bit(dst_dev_id, dst_mesh_id), noc_unicast_inline_write_command_header);
}

FORCE_INLINE void fabric_unicast_noc_unicast_atomic_inc(
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    tt::tt_fabric::NocUnicastAtomicIncCommandHeader noc_unicast_atomic_inc_command_header) {
    detail::unicast_atomic_inc(detail::node_bit(dst_dev_id, dst_mesh_id), noc_unicast_atomic_inc_command_header);
}

FORCE_INLINE void fabric_unicast_noc_scatter_write(
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterCommandHeader noc_unicast_scatter_command_header) {
    detail::scatter_write(
        detail::node_bit(dst_dev_id, dst_mesh_id), src_addr, size, noc_unicast_scatter_command_header);
}

FORCE_INLINE void fabric_unicast_noc_fused_unicast_with_atomic_inc(
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader noc_fused_unicast_atomic_inc_command_header) {
    detail::fused_unicast_with_atomic_inc(
        detail::node_bit(dst_dev_id, dst_mesh_id), src_addr, size, noc_fused_unicast_atomic_inc_command_header);
}

FORCE_INLINE void fabric_unicast_noc_fused_scatter_write_atomic_inc(
    uint8_t dst_dev_id,
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader noc_fused_scatter_write_atomic_inc_command_header) {
    detail::fused_scatter_write_atomic_inc(
        detail::node_bit(dst_dev_id, dst_mesh_id), src_addr, size, noc_fused_scatter_write_atomic_inc_command_header);
}

// ============================================================================
// Multicast
//
// The DstDevIds overloads hold the implementation: one request to the union of the devices. The variadic overloads
// pack their ids into a local array and forward, as on Horizon.
// ============================================================================

FORCE_INLINE void fabric_multicast_noc_unicast_write(
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastCommandHeader noc_unicast_command_header,
    DstDevIds dst_dev_ids) {
    detail::unicast_write(detail::node_mask(dst_mesh_id, dst_dev_ids), src_addr, size, noc_unicast_command_header);
}

template <typename... DevIdTs, typename>
FORCE_INLINE void fabric_multicast_noc_unicast_write(
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastCommandHeader noc_unicast_command_header,
    DevIdTs... dst_dev_ids) {
    const uint8_t ids[] = {static_cast<uint8_t>(dst_dev_ids)...};
    fabric_multicast_noc_unicast_write(dst_mesh_id, src_addr, size, noc_unicast_command_header, DstDevIds(ids));
}

FORCE_INLINE void fabric_multicast_noc_unicast_inline_write(
    uint16_t dst_mesh_id,
    tt::tt_fabric::NocUnicastInlineWriteCommandHeader noc_unicast_inline_write_command_header,
    DstDevIds dst_dev_ids) {
    detail::unicast_inline_write(detail::node_mask(dst_mesh_id, dst_dev_ids), noc_unicast_inline_write_command_header);
}

template <typename... DevIdTs, typename>
FORCE_INLINE void fabric_multicast_noc_unicast_inline_write(
    uint16_t dst_mesh_id,
    tt::tt_fabric::NocUnicastInlineWriteCommandHeader noc_unicast_inline_write_command_header,
    DevIdTs... dst_dev_ids) {
    const uint8_t ids[] = {static_cast<uint8_t>(dst_dev_ids)...};
    fabric_multicast_noc_unicast_inline_write(dst_mesh_id, noc_unicast_inline_write_command_header, DstDevIds(ids));
}

FORCE_INLINE void fabric_multicast_noc_unicast_atomic_inc(
    uint16_t dst_mesh_id,
    tt::tt_fabric::NocUnicastAtomicIncCommandHeader noc_unicast_atomic_inc_command_header,
    DstDevIds dst_dev_ids) {
    detail::unicast_atomic_inc(detail::node_mask(dst_mesh_id, dst_dev_ids), noc_unicast_atomic_inc_command_header);
}

template <typename... DevIdTs, typename>
FORCE_INLINE void fabric_multicast_noc_unicast_atomic_inc(
    uint16_t dst_mesh_id,
    tt::tt_fabric::NocUnicastAtomicIncCommandHeader noc_unicast_atomic_inc_command_header,
    DevIdTs... dst_dev_ids) {
    const uint8_t ids[] = {static_cast<uint8_t>(dst_dev_ids)...};
    fabric_multicast_noc_unicast_atomic_inc(dst_mesh_id, noc_unicast_atomic_inc_command_header, DstDevIds(ids));
}

FORCE_INLINE void fabric_multicast_noc_scatter_write(
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterCommandHeader noc_unicast_scatter_command_header,
    DstDevIds dst_dev_ids) {
    detail::scatter_write(
        detail::node_mask(dst_mesh_id, dst_dev_ids), src_addr, size, noc_unicast_scatter_command_header);
}

template <typename... DevIdTs, typename>
FORCE_INLINE void fabric_multicast_noc_scatter_write(
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterCommandHeader noc_unicast_scatter_command_header,
    DevIdTs... dst_dev_ids) {
    const uint8_t ids[] = {static_cast<uint8_t>(dst_dev_ids)...};
    fabric_multicast_noc_scatter_write(dst_mesh_id, src_addr, size, noc_unicast_scatter_command_header, DstDevIds(ids));
}

FORCE_INLINE void fabric_multicast_noc_fused_unicast_with_atomic_inc(
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader noc_fused_unicast_atomic_inc_command_header,
    DstDevIds dst_dev_ids) {
    detail::fused_unicast_with_atomic_inc(
        detail::node_mask(dst_mesh_id, dst_dev_ids), src_addr, size, noc_fused_unicast_atomic_inc_command_header);
}

template <typename... DevIdTs, typename>
FORCE_INLINE void fabric_multicast_noc_fused_unicast_with_atomic_inc(
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader noc_fused_unicast_atomic_inc_command_header,
    DevIdTs... dst_dev_ids) {
    const uint8_t ids[] = {static_cast<uint8_t>(dst_dev_ids)...};
    fabric_multicast_noc_fused_unicast_with_atomic_inc(
        dst_mesh_id, src_addr, size, noc_fused_unicast_atomic_inc_command_header, DstDevIds(ids));
}

FORCE_INLINE void fabric_multicast_noc_fused_scatter_write_atomic_inc(
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader noc_fused_scatter_write_atomic_inc_command_header,
    DstDevIds dst_dev_ids) {
    detail::fused_scatter_write_atomic_inc(
        detail::node_mask(dst_mesh_id, dst_dev_ids), src_addr, size, noc_fused_scatter_write_atomic_inc_command_header);
}

template <typename... DevIdTs, typename>
FORCE_INLINE void fabric_multicast_noc_fused_scatter_write_atomic_inc(
    uint16_t dst_mesh_id,
    uint32_t src_addr,
    uint32_t size,
    tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader noc_fused_scatter_write_atomic_inc_command_header,
    DevIdTs... dst_dev_ids) {
    const uint8_t ids[] = {static_cast<uint8_t>(dst_dev_ids)...};
    fabric_multicast_noc_fused_scatter_write_atomic_inc(
        dst_mesh_id, src_addr, size, noc_fused_scatter_write_atomic_inc_command_header, DstDevIds(ids));
}

}  // namespace tt::tt_fabric::a2a::experimental
