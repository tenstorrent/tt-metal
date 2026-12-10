// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Quasar Saturn implementation of the linear fabric API (included by linear/api.h under
// ARCH_QUASAR && IP_VARIANT_SATURN).
//
// Saturn has no EDM channels: a worker publishes a header-only SaturnPacketHeader to the fabric router on its
// module's DE core, which pulls the payload out of worker L1 itself (tt_metal/fabric/hw/inc/saturn/). On Saturn
// device builds PACKET_HEADER_TYPE is tt::tt_fabric::SaturnPacketHeader (hostdev/fabric_edm_packet_header.hpp), so
// the definitions below are the standard declarations in linear/api.h, with their exact signatures. Implemented
// here: the multicast stateful write / atomic inc / inline write / fused write+atomic inc / scatter write calls that
// take a fabric sender and a packet header. Every other declaration in linear/api.h has no Saturn implementation.
//
// Differences from the push-fabric versions:
// - Nothing rides along with the header. `src_addr` (payload ops) is the worker L1 address the router pulls the
//   payload from; this core's NoC x/y are stamped as the pull source.
// - The source-read transaction id is header state: a payload op publishes whatever the caller stored in
//   packet_header->transaction_id (the id FabricDataflowBuffer::prepare_transaction() returned). Header-only ops
//   (atomic inc, inline write) consume no transaction id and publish it as 0, with no source address.
// - Destination NoC addresses are used as given: Quasar has one NoC, so there is no NoC-1 translation.
// - The router orders requests per request queue (one per sender DM), not by source NoC x/y.
//
// Definitions only: default template and function arguments live on the declarations in linear/api.h.

#include <cstdint>
#include <type_traits>

#include "hostdev/fabric_edm_packet_header.hpp"
#include "hostdev/saturn_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/api_common.h"

static_assert(
    std::is_same_v<PACKET_HEADER_TYPE, tt::tt_fabric::SaturnPacketHeader>,
    "Quasar Saturn device builds use SaturnPacketHeader as PACKET_HEADER_TYPE");

using namespace tt::tt_fabric::common::experimental;
namespace tt::tt_fabric::linear::experimental {

namespace detail {

// Stamps the pull source (worker L1 address and this core's NoC x/y) and publishes an already-filled Saturn header.
// transaction_id is published as the caller left it in the header. Header only: payload_size_bytes tells the router
// how much to pull, nothing rides along.
template <typename FabricSenderType>
FORCE_INLINE void saturn_publish_header(
    FabricSenderType* client_interface,
    volatile tt::tt_fabric::SaturnPacketHeader* packet_header,
    uint32_t src_l1_address) {
    packet_header->src_l1_address = src_l1_address;
    packet_header->src_noc_x = my_x[noc_index];
    packet_header->src_noc_y = my_y[noc_index];

    client_interface->wait_for_empty_write_slot();
    client_interface->template send_header_only_non_blocking_from_address<tt::tt_fabric::SaturnPacketHeader>(
        reinterpret_cast<uintptr_t>(packet_header));
}

// Header-only ops (atomic inc, inline write) pull nothing: no payload, no source address, no transaction id.
template <typename FabricSenderType>
FORCE_INLINE void saturn_publish_header_only(
    FabricSenderType* client_interface, volatile tt::tt_fabric::SaturnPacketHeader* packet_header) {
    packet_header->payload_size_bytes = 0;
    packet_header->transaction_id = 0;
    saturn_publish_header(client_interface, packet_header, /*src_l1_address=*/0);
}

}  // namespace detail

// Saturn (Quasar) has one NoC and its own NoC address layout, so a caller's get_noc_addr() result is already in the
// router's coordinate frame: no NoC-1 translation (edm_to_local_chip_noc) and no 32-bit split, unlike the
// populate_*_fields helpers in api_common.h.

template <UnicastWriteUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_write_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_command_header,
    uint16_t packet_size_bytes) {
    if constexpr (std::is_same_v<CommandHeaderT, std::nullptr_t>) {
        static_assert(
            !has_flag(UpdateMask, UnicastWriteUpdateMask::DstAddr),
            "UnicastWriteUpdateMask requires command_header but std::nullptr_t was provided");
    }
    if constexpr (has_flag(UpdateMask, UnicastWriteUpdateMask::DstAddr)) {
        packet_header->command_fields.unicast_write.noc_address = noc_unicast_command_header.noc_address;
    }
    if constexpr (has_flag(UpdateMask, UnicastWriteUpdateMask::PayloadSize)) {
        packet_header->payload_size_bytes = packet_size_bytes;
    }
    detail::saturn_publish_header(client_interface, packet_header, src_addr);
}

template <UnicastAtomicIncUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_atomic_inc_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    CommandHeaderT noc_unicast_atomic_inc_command_header) {
    if constexpr (std::is_same_v<CommandHeaderT, std::nullptr_t>) {
        static_assert(
            !has_flag(UpdateMask, UnicastAtomicIncUpdateMask::DstAddr) &&
                !has_flag(UpdateMask, UnicastAtomicIncUpdateMask::Val) &&
                !has_flag(UpdateMask, UnicastAtomicIncUpdateMask::Flush),
            "UnicastAtomicIncUpdateMask requires command_header but std::nullptr_t was provided");
    }
    if constexpr (has_flag(UpdateMask, UnicastAtomicIncUpdateMask::DstAddr)) {
        packet_header->command_fields.unicast_seminc.noc_address = noc_unicast_atomic_inc_command_header.noc_address;
    }
    if constexpr (has_flag(UpdateMask, UnicastAtomicIncUpdateMask::Val)) {
        packet_header->command_fields.unicast_seminc.val = noc_unicast_atomic_inc_command_header.val;
    }
    if constexpr (has_flag(UpdateMask, UnicastAtomicIncUpdateMask::Flush)) {
        packet_header->command_fields.unicast_seminc.flush = noc_unicast_atomic_inc_command_header.flush;
    }
    detail::saturn_publish_header_only(client_interface, packet_header);
}

template <UnicastInlineWriteUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_unicast_inline_write_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    CommandHeaderT noc_unicast_inline_write_command_header) {
    if constexpr (std::is_same_v<CommandHeaderT, std::nullptr_t>) {
        static_assert(
            !has_flag(UpdateMask, UnicastInlineWriteUpdateMask::DstAddr) &&
                !has_flag(UpdateMask, UnicastInlineWriteUpdateMask::Value),
            "UnicastInlineWriteUpdateMask requires command_header but std::nullptr_t was provided");
    }
    if constexpr (has_flag(UpdateMask, UnicastInlineWriteUpdateMask::DstAddr)) {
        packet_header->command_fields.unicast_inline_write.noc_address =
            noc_unicast_inline_write_command_header.noc_address;
    }
    if constexpr (has_flag(UpdateMask, UnicastInlineWriteUpdateMask::Value)) {
        packet_header->command_fields.unicast_inline_write.value = noc_unicast_inline_write_command_header.value;
    }
    detail::saturn_publish_header_only(client_interface, packet_header);
}

template <UnicastFusedAtomicIncUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_fused_unicast_with_atomic_inc_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    CommandHeaderT noc_fused_unicast_atomic_inc_command_header,
    uint16_t packet_size_bytes) {
    if constexpr (std::is_same_v<CommandHeaderT, std::nullptr_t>) {
        static_assert(
            !has_flag(UpdateMask, UnicastFusedAtomicIncUpdateMask::WriteDstAddr) &&
                !has_flag(UpdateMask, UnicastFusedAtomicIncUpdateMask::SemaphoreAddr) &&
                !has_flag(UpdateMask, UnicastFusedAtomicIncUpdateMask::Val) &&
                !has_flag(UpdateMask, UnicastFusedAtomicIncUpdateMask::Flush),
            "UnicastFusedAtomicIncUpdateMask requires command_header but std::nullptr_t was provided");
    }
    auto& fused = packet_header->command_fields.unicast_seminc_fused;
    if constexpr (has_flag(UpdateMask, UnicastFusedAtomicIncUpdateMask::WriteDstAddr)) {
        fused.noc_address = noc_fused_unicast_atomic_inc_command_header.noc_address;
    }
    if constexpr (has_flag(UpdateMask, UnicastFusedAtomicIncUpdateMask::SemaphoreAddr)) {
        fused.semaphore_noc_address = noc_fused_unicast_atomic_inc_command_header.semaphore_noc_address;
    }
    if constexpr (has_flag(UpdateMask, UnicastFusedAtomicIncUpdateMask::Val)) {
        fused.val = noc_fused_unicast_atomic_inc_command_header.val;
    }
    if constexpr (has_flag(UpdateMask, UnicastFusedAtomicIncUpdateMask::Flush)) {
        fused.flush = noc_fused_unicast_atomic_inc_command_header.flush;
    }
    if constexpr (has_flag(UpdateMask, UnicastFusedAtomicIncUpdateMask::PayloadSize)) {
        packet_header->payload_size_bytes = packet_size_bytes;
    }
    detail::saturn_publish_header(client_interface, packet_header, src_addr);
}

template <UnicastScatterWriteUpdateMask UpdateMask, typename FabricSenderType, typename CommandHeaderT>
FORCE_INLINE void fabric_multicast_noc_scatter_write_with_state(
    tt_l1_ptr FabricSenderType* client_interface,
    volatile PACKET_HEADER_TYPE* packet_header,
    uint32_t src_addr,
    CommandHeaderT noc_unicast_scatter_command_header,
    uint16_t packet_size_bytes) {
    constexpr bool update_addresses = has_flag(UpdateMask, UnicastScatterWriteUpdateMask::DstAddrs);
    constexpr bool update_chunk_sizes = has_flag(UpdateMask, UnicastScatterWriteUpdateMask::ChunkSizes);
    if constexpr (std::is_same_v<CommandHeaderT, std::nullptr_t>) {
        static_assert(
            !update_addresses && !update_chunk_sizes,
            "UnicastScatterWriteUpdateMask requires command_header but std::nullptr_t was provided");
    }
    auto& scatter = packet_header->command_fields.unicast_scatter_write;
    if constexpr (update_addresses || update_chunk_sizes) {
        const uint8_t chunk_count = noc_unicast_scatter_command_header.chunk_count;
        ASSERT(chunk_count >= NOC_SCATTER_WRITE_MIN_CHUNKS && chunk_count <= NOC_SCATTER_WRITE_MAX_CHUNKS);
        scatter.chunk_count = chunk_count;
    }
    if constexpr (update_addresses) {
        for (uint8_t i = 0; i < NOC_SCATTER_WRITE_MAX_CHUNKS; i++) {
            scatter.noc_address[i] = i < noc_unicast_scatter_command_header.chunk_count
                                         ? noc_unicast_scatter_command_header.noc_address[i]
                                         : 0;
        }
    }
    if constexpr (has_flag(UpdateMask, UnicastScatterWriteUpdateMask::PayloadSize)) {
        packet_header->payload_size_bytes = packet_size_bytes;
    }
    if constexpr (update_chunk_sizes) {
        // The last chunk's size is implicit: whatever of the payload the explicit chunks leave.
        const uint8_t chunk_size_count = noc_unicast_scatter_command_header.chunk_count - 1;
        for (uint8_t i = 0; i < NOC_SCATTER_WRITE_MAX_CHUNKS - 1; i++) {
            scatter.chunk_size[i] = i < chunk_size_count ? noc_unicast_scatter_command_header.chunk_size[i] : 0;
        }
    }
    scatter.chunk_encoding = tt::tt_fabric::expand_encoding_to_all_chunks(
        tt::tt_fabric::NocScatterWriteChunkEncoding::CHUNK_ENCODING_UNICAST_WRITE);
    detail::saturn_publish_header(client_interface, packet_header, src_addr);
}

}  // namespace tt::tt_fabric::linear::experimental
