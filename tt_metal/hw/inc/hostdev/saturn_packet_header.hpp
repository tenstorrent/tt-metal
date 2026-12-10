// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Saturn (Quasar AllToAll) pull packet header. Split out of fabric_edm_packet_header.hpp, which includes it only for
// device builds of the Saturn variant (ARCH_QUASAR && IP_VARIANT_SATURN). Host code and Saturn router/API code that
// need SaturnPacketHeader regardless of that guard include this header directly.

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "fabric_edm_packet_header.hpp"

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"

// NOLINTBEGIN(misc-unused-parameters)
namespace tt::tt_fabric {

// Saturn (AllToAll) pull packet header. A worker publishes it header-only; the router on the DE core reads
// src_l1_address/transaction_id/src_noc_* to DMA the payload out of the worker's L1, and peer_mask names the
// destination chips directly (nothing forwards, so there is no route and no route index).
//
// Standalone (not a PacketHeaderBase): there is no EDM channel hop, so no src_ch_id; that byte is padding.
//
// Layout (64B):
//   0   command_fields      (40B)
//   40  payload_size_bytes  (2B)
//   42  noc_send_type       (1B)
//   43  reserved0           (1B)
//   44  peer_mask           (4B)
//   48  src_l1_address      (4B)
//   52  transaction_id      (1B)
//   53  src_noc_x           (1B)
//   54  src_noc_y           (1B)
//   55  padding             (9B)
//
// The to_noc_* setters mirror PacketHeaderBase's for the same command types. On device the destination NOC
// addresses are translated (safe_get_noc_addr) exactly as the base does; on host (unit tests) they are stored as
// given, since there is no NOC to translate for.
// ASSERT is device-only (as in PacketHeaderBase's setters); host builds skip the checks.
#if defined(KERNEL_BUILD) || defined(FW_BUILD)
#define SATURN_HEADER_ASSERT(cond) ASSERT(cond)
#else
#define SATURN_HEADER_ASSERT(cond) ((void)(cond))
#endif
// NOLINTBEGIN(cppcoreguidelines-pro-type-member-init,hicpp-member-init)
struct SaturnPacketHeader {
    NocCommandFields command_fields;  // size = 40B due to scatter metadata
    uint16_t payload_size_bytes;
    NocSendType noc_send_type;
    uint8_t reserved0;
    uint32_t peer_mask;
    uint32_t src_l1_address;
    uint8_t transaction_id;
    uint8_t src_noc_x;
    uint8_t src_noc_y;
    uint8_t padding0[9];

    volatile SaturnPacketHeader* to_chip_peer_multicast(uint32_t mask) volatile {
        this->peer_mask = mask;
        return this;
    }

    volatile SaturnPacketHeader* to_noc_unicast_write(
        const NocUnicastCommandHeader& header, size_t payload_size_bytes) volatile {
        this->noc_send_type = NOC_UNICAST_WRITE;
        this->command_fields.unicast_write.noc_address = translate_noc_address(header.noc_address);
        this->payload_size_bytes = static_cast<uint16_t>(payload_size_bytes);
        return this;
    }

    volatile SaturnPacketHeader* to_noc_unicast_atomic_inc(const NocUnicastAtomicIncCommandHeader& header) volatile {
        this->noc_send_type = NOC_UNICAST_ATOMIC_INC;
        this->command_fields.unicast_seminc.noc_address = translate_noc_address(header.noc_address);
        this->command_fields.unicast_seminc.val = header.val;
        this->command_fields.unicast_seminc.flush = header.flush;
        this->payload_size_bytes = 0;
        return this;
    }

    volatile SaturnPacketHeader* to_noc_unicast_inline_write(
        const NocUnicastInlineWriteCommandHeader& header) volatile {
        this->noc_send_type = NOC_UNICAST_INLINE_WRITE;
        this->command_fields.unicast_inline_write.noc_address = translate_noc_address(header.noc_address);
        this->command_fields.unicast_inline_write.value = header.value;
        this->payload_size_bytes = 0;
        return this;
    }

    volatile SaturnPacketHeader* to_noc_fused_unicast_write_atomic_inc(
        const NocUnicastAtomicIncFusedCommandHeader& header, size_t payload_size_bytes) volatile {
        this->noc_send_type = NOC_FUSED_UNICAST_ATOMIC_INC;
        this->command_fields.unicast_seminc_fused.noc_address = translate_noc_address(header.noc_address);
        this->command_fields.unicast_seminc_fused.semaphore_noc_address =
            translate_noc_address(header.semaphore_noc_address);
        this->command_fields.unicast_seminc_fused.val = header.val;
        this->command_fields.unicast_seminc_fused.flush = header.flush;
        this->payload_size_bytes = static_cast<uint16_t>(payload_size_bytes);
        return this;
    }

    volatile SaturnPacketHeader* to_noc_unicast_scatter_write(
        const NocUnicastScatterCommandHeader& header, size_t payload_size_bytes) volatile {
        this->noc_send_type = NOC_UNICAST_SCATTER_WRITE;
        const uint8_t chunk_count = header.chunk_count;
        SATURN_HEADER_ASSERT(
            chunk_count >= NOC_SCATTER_WRITE_MIN_CHUNKS && chunk_count <= NOC_SCATTER_WRITE_MAX_CHUNKS);
        this->command_fields.unicast_scatter_write.chunk_count = chunk_count;
        this->command_fields.unicast_scatter_write.chunk_encoding =
            expand_encoding_to_all_chunks(NocScatterWriteChunkEncoding::CHUNK_ENCODING_UNICAST_WRITE);
        for (uint8_t i = 0; i < chunk_count; i++) {
            this->command_fields.unicast_scatter_write.noc_address[i] = translate_noc_address(header.noc_address[i]);
        }
        for (uint8_t i = chunk_count; i < NOC_SCATTER_WRITE_MAX_CHUNKS; i++) {
            this->command_fields.unicast_scatter_write.noc_address[i] = 0;
        }
        const uint8_t chunk_size_count = chunk_count - 1;
        size_t accumulated_chunk_bytes = 0;
        for (uint8_t i = 0; i < chunk_size_count; i++) {
            const uint16_t chunk_bytes = header.chunk_size[i];
            SATURN_HEADER_ASSERT(chunk_bytes > 0);
            accumulated_chunk_bytes += chunk_bytes;
            this->command_fields.unicast_scatter_write.chunk_size[i] = chunk_bytes;
        }
        for (uint8_t i = chunk_size_count; i < NOC_SCATTER_WRITE_MAX_CHUNKS - 1; i++) {
            this->command_fields.unicast_scatter_write.chunk_size[i] = 0;
        }
        SATURN_HEADER_ASSERT(accumulated_chunk_bytes < payload_size_bytes);
        this->payload_size_bytes = static_cast<uint16_t>(payload_size_bytes);
        return this;
    }

private:
    static uint64_t translate_noc_address(uint64_t noc_address) {
#if defined(KERNEL_BUILD) || defined(FW_BUILD)
        const auto components = get_noc_address_components(noc_address);
        return safe_get_noc_addr(components.first.x, components.first.y, components.second, edm_to_local_chip_noc);
#else
        return noc_address;
#endif
    }
} __attribute__((aligned(16)));
// NOLINTEND(cppcoreguidelines-pro-type-member-init,hicpp-member-init)
#undef SATURN_HEADER_ASSERT

static_assert(std::is_standard_layout_v<SaturnPacketHeader>, "SaturnPacketHeader must be standard-layout");
static_assert(sizeof(SaturnPacketHeader) == 64, "SaturnPacketHeader must be 64B");
static_assert(alignof(SaturnPacketHeader) == 16, "SaturnPacketHeader must be 16B aligned");
static_assert(offsetof(SaturnPacketHeader, payload_size_bytes) == 40, "payload_size_bytes offset");
static_assert(offsetof(SaturnPacketHeader, noc_send_type) == 42, "noc_send_type offset");
static_assert(offsetof(SaturnPacketHeader, reserved0) == 43, "reserved0 offset");
static_assert(offsetof(SaturnPacketHeader, peer_mask) == 44, "peer_mask offset");
static_assert(offsetof(SaturnPacketHeader, src_l1_address) == 48, "src_l1_address offset");
static_assert(offsetof(SaturnPacketHeader, transaction_id) == 52, "transaction_id offset");
static_assert(offsetof(SaturnPacketHeader, src_noc_x) == 53, "src_noc_x offset");
static_assert(offsetof(SaturnPacketHeader, src_noc_y) == 54, "src_noc_y offset");

}  // namespace tt::tt_fabric

#pragma GCC diagnostic pop
// NOLINTEND(misc-unused-parameters)
