// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <type_traits>

#if defined(KERNEL_BUILD) || defined(FW_BUILD)
#include "api/debug/assert.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_utils.hpp"
#include "tt_metal/fabric/hw/inc/fabric_routing_mode.h"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#else
#include <tt_stl/assert.hpp>
#endif

// Include fabric_common.h for RoutingFieldsConstants and routing_encoding namespace
#include "hostdevcommon/fabric_common.h"

// These functions have different behavior on host or device.
// This causes problems trying to detect unused parameters.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-parameter"

// NOLINTBEGIN(misc-unused-parameters)
namespace tt::tt_fabric {

#if defined(KERNEL_BUILD) || defined(FW_BUILD)
// Re-targets a worker's NoC address onto the NoC the receiving router writes local-chip traffic on.
// Under the NoC ATT, addresses are flat and independent of the NoC, so they pass through unchanged;
// decoding them as legacy XY fields would corrupt the destination.
FORCE_INLINE uint64_t to_edm_local_chip_noc_addr(uint64_t noc_address) {
#if defined(NOC_ATT_ENABLED)
    return noc_address;
#else
    const auto components = get_noc_address_components(noc_address);
    return safe_get_noc_addr(components.first.x, components.first.y, components.second, edm_to_local_chip_noc);
#endif
}
#endif

// Helper for dependent static_assert that always evaluates to false
template <class>
inline constexpr bool always_false_v = false;

enum TerminationSignal : uint32_t {
    KEEP_RUNNING = 0,

    // Wait for messages to drain
    // Non functional. Use IMMEDIATELY_TERMINATE instead.
    GRACEFULLY_TERMINATE = 1,

    // Immediately terminate - don't wait for any outstanding messages to arrive or drain out
    IMMEDIATELY_TERMINATE = 2
};

enum EDMStatus : uint32_t {
    // EDM kernel has started running
    STARTED = 0xA0B0C0D0,

    // Handshake complete with remote
    REMOTE_HANDSHAKE_COMPLETE = 0xA1B1C1D1,

    // Ready to start listening for packets
    LOCAL_HANDSHAKE_COMPLETE = 0xA2B2C2D2,

    // Ready for traffic
    READY_FOR_TRAFFIC = 0xA3B3C3D3,

    // EDM exiting
    TERMINATED = 0xA4B4C4D4,

    // Fabric Initialization Postcodes
    // Initialization started
    INITIALIZATION_STARTED = 0xB0C0D0E0,

    // TXQ initialized
    TXQ_INITIALIZED = 0xB1C1D1E1,

    // Stream registers initialized
    STREAM_REG_INITIALIZED = 0xB2C2D2E2,

    // Started setting up downstream EDMs
    DOWNSTREAM_EDM_SETUP_STARTED = 0xB3C3D3E3,

    // EDM VC0 setup complete
    EDM_VCS_SETUP_COMPLETE = 0xB4C4D4E4,

    // Worker interfaces initialized
    WORKER_INTERFACES_INITIALIZED = 0xB6C6D6E6,

    // Ethernet handshake complete
    ETHERNET_HANDSHAKE_COMPLETE = 0xB7C7D7E7,

    // VCs opened
    VCS_OPENED = 0xB8C8D8E8,

    // Routing table initialized
    ROUTING_TABLE_INITIALIZED = 0xB9C9D9E9,

    // Initialization complete
    INITIALIZATION_COMPLETE = 0xBACADAEA
};

// 4 bits
enum NocSendType : uint8_t {
    NOC_UNICAST_WRITE = 0,
    NOC_UNICAST_INLINE_WRITE = 1,
    NOC_UNICAST_ATOMIC_INC = 2,
    NOC_FUSED_UNICAST_ATOMIC_INC = 3,
    NOC_UNICAST_SCATTER_WRITE = 4,
    NOC_MULTICAST_WRITE = 5,       // mcast has bug
    NOC_MULTICAST_ATOMIC_INC = 6,  // mcast has bug
    NOC_UNICAST_READ = 7,
    // Chip-multicast a single payload to non-contiguous colinear chips, writing a distinct
    // per-chip destination address (1D only). Unlike scatter (multiple addresses on one chip),
    // each address here belongs to a different chip along the sparse-multicast line.
    NOC_SPARSE_MCAST_WRITE = 8,
    // Highest defined send type. Bounds telemetry iteration and is_valid on LowLatency headers (the
    // only header type allowed to carry NOC_SPARSE_MCAST_WRITE). The dense standard local-write range
    // still ends at NOC_UNICAST_SCATTER_WRITE; the reachability guard and non-LowLatency validation
    // reference that directly, since the gap types (multicast/read) between it and sparse never reach
    // those paths.
    NOC_SEND_TYPE_LAST = NOC_SPARSE_MCAST_WRITE
};
// How to send the payload across the cluster
// 1 bit
enum ChipSendType : uint8_t { CHIP_UNICAST = 0, CHIP_MULTICAST = 1, CHIP_SEND_TYPE_LAST = CHIP_MULTICAST };

struct RoutingFields {
    static constexpr uint8_t START_DISTANCE_FIELD_BIT_WIDTH = 4;
    static constexpr uint8_t RANGE_HOPS_FIELD_BIT_WIDTH = 4;
    static constexpr uint8_t LAST_HOP_DISTANCE_VAL = 1;
    static constexpr uint8_t LAST_CHIP_IN_MCAST_VAL = 1 << tt::tt_fabric::RoutingFields::START_DISTANCE_FIELD_BIT_WIDTH;
    static constexpr uint8_t HOP_DISTANCE_MASK = (1 << tt::tt_fabric::RoutingFields::RANGE_HOPS_FIELD_BIT_WIDTH) - 1;
    static constexpr uint8_t RANGE_MASK = ((1 << tt::tt_fabric::RoutingFields::RANGE_HOPS_FIELD_BIT_WIDTH) - 1)
                                          << tt::tt_fabric::RoutingFields::START_DISTANCE_FIELD_BIT_WIDTH;
    static constexpr uint8_t LAST_MCAST_VAL = LAST_CHIP_IN_MCAST_VAL | LAST_HOP_DISTANCE_VAL;

    uint8_t value;
};
static_assert(sizeof(RoutingFields) == sizeof(uint8_t), "RoutingFields size is not 1 bytes");
static_assert(
    (RoutingFields::START_DISTANCE_FIELD_BIT_WIDTH + RoutingFields::RANGE_HOPS_FIELD_BIT_WIDTH) <=
        sizeof(RoutingFields) * 8,
    "START_DISTANCE_FIELD_BIT_WIDTH + RANGE_HOPS_FIELD_BIT_WIDTH must equal 8");

struct MulticastRoutingCommandHeader {
    uint8_t start_distance_in_hops;
    uint8_t range_hops;  // 0 implies unicast
};
static_assert(sizeof(MulticastRoutingCommandHeader) == 2, "MulticastRoutingCommandHeader size is not 2 bytes");

// Helper to extract maximum number of hops from LowLatencyPacketHeaderT
// The other helpers are defined further down in this file, after their respective template declarations
template <typename HEADER_TYPE>
struct get_max_num_hops {
    // Use std::is_same_v to ensure this static_assert is only evaluated after template instantiation
    static_assert(!std::is_same_v<HEADER_TYPE, HEADER_TYPE>, "Unsupported header type in get_max_num_hops");
};

template <typename HEADER_TYPE>
struct SparseMulticastRoutingCommandHeader {
    // Each bit represents a single hop in the target direction
    // The router will WRITE AND FORWARD at hops set to 1 and FORWARD ONLY at unset hops.
    // This continues until the last set bit, which will WRITE ONLY and not forward the packet any further.
    // For example, if we want to write from device 0 to devices 1 and 4 only:
    // 0 --> 1 --> 2 --> 3 --> 4 --- 5
    //      [X]               [X]
    // We would set a hop mask of 0b01001

    static constexpr uint32_t max_num_hops = get_max_num_hops<HEADER_TYPE>::value;

    using HopMaskType = std::conditional_t<
        max_num_hops <= 8,
        uint8_t,
        std::conditional_t<max_num_hops <= 16, uint16_t, std::conditional_t<max_num_hops <= 32, uint32_t, uint64_t>>>;

    HopMaskType hop_mask;
};

struct NocUnicastCommandHeader {
    uint64_t noc_address;
};

// 2 bits
enum NocScatterWriteChunkEncoding : uint8_t {
    CHUNK_ENCODING_NOP = 0,
    CHUNK_ENCODING_UNICAST_WRITE = 1,
    CHUNK_ENCODING_SEMINC_NO_FLUSH = 2,
    CHUNK_ENCODING_SEMINC_FLUSH = 3,
    CHUNK_ENCODING_LAST = CHUNK_ENCODING_SEMINC_FLUSH
};

// Width of one chunk's NocScatterWriteChunkEncoding. Chunk i sits at bit i * width.
static constexpr uint8_t NOC_SCATTER_CHUNK_ENCODING_BITS = 2;
static constexpr uint8_t NOC_SCATTER_CHUNK_ENCODING_MASK = (1u << NOC_SCATTER_CHUNK_ENCODING_BITS) - 1;

constexpr uint8_t expand_encoding_to_all_chunks(NocScatterWriteChunkEncoding encoding) {
    const uint8_t e = static_cast<uint8_t>(encoding);
    return e | (e << 2) | (e << 4) | (e << 6);
}

inline void set_chunk_encoding(uint8_t& chunk_encoding, NocScatterWriteChunkEncoding encoding, uint32_t chunk_index) {
    const uint8_t e = static_cast<uint8_t>(encoding);
    chunk_encoding |= (e << (chunk_index * NOC_SCATTER_CHUNK_ENCODING_BITS));
}

#define NOC_SCATTER_WRITE_MAX_CHUNKS 4
static constexpr uint8_t NOC_SCATTER_WRITE_MIN_CHUNKS = 2;
struct NocUnicastScatterCommandHeader {
    uint64_t noc_address[NOC_SCATTER_WRITE_MAX_CHUNKS];
    uint16_t chunk_size[NOC_SCATTER_WRITE_MAX_CHUNKS - 1];  // last chunk size is implicit
    uint8_t chunk_count;
    uint8_t chunk_encoding;

    NocUnicastScatterCommandHeader() = delete;
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init,hicpp-member-init)
    NocUnicastScatterCommandHeader(
        std::initializer_list<uint64_t> addresses, std::initializer_list<uint16_t> chunk_sizes = {}) {
        const size_t num_addresses = addresses.size();
        this->chunk_count = static_cast<uint8_t>(num_addresses);

        size_t idx = 0;
        for (auto addr : addresses) {
            this->noc_address[idx++] = addr;
        }
        while (idx < NOC_SCATTER_WRITE_MAX_CHUNKS) {
            this->noc_address[idx++] = 0;
        }

        idx = 0;
        for (auto size : chunk_sizes) {
            this->chunk_size[idx++] = size;
        }
        while (idx < NOC_SCATTER_WRITE_MAX_CHUNKS - 1) {
            this->chunk_size[idx++] = 0;
        }
    }

    // Requires: addresses[num_addresses], chunk_sizes[num_addresses - 1].
    // NOLINTNEXTLINE(cppcoreguidelines-pro-type-member-init,hicpp-member-init)
    NocUnicastScatterCommandHeader(
        const uint64_t* addresses, const uint16_t* chunk_sizes, const uint8_t num_addresses) :
        chunk_count(num_addresses) {
#if defined(KERNEL_BUILD) || defined(FW_BUILD)
        ASSERT(num_addresses > 0 && num_addresses <= NOC_SCATTER_WRITE_MAX_CHUNKS);
#endif

        uint8_t idx = 0;
        for (; idx < num_addresses; idx++) {
            this->noc_address[idx] = addresses[idx];
        }
        while (idx < NOC_SCATTER_WRITE_MAX_CHUNKS) {
            this->noc_address[idx++] = 0;
        }

        idx = 0;
        for (; idx < num_addresses - 1; idx++) {
            this->chunk_size[idx] = chunk_sizes[idx];
        }
        while (idx < NOC_SCATTER_WRITE_MAX_CHUNKS - 1) {
            this->chunk_size[idx++] = 0;
        }
    }
};
// Currently limited to 2 chunks followed by a semaphore increment
#define NOC_SCATTER_WRITE_ATOMIC_INC_FUSED_WRITE_CHUNKS 2
struct NocUnicastScatterAtomicIncFusedCommandHeader {
    uint64_t noc_address[NOC_SCATTER_WRITE_ATOMIC_INC_FUSED_WRITE_CHUNKS];
    uint64_t semaphore_noc_address;
    uint16_t chunk_size[NOC_SCATTER_WRITE_ATOMIC_INC_FUSED_WRITE_CHUNKS - 1];  // last chunk size is implicit
    uint16_t val;                                                              // Semaphore increment value
    bool flush;

    NocUnicastScatterAtomicIncFusedCommandHeader(
        std::initializer_list<uint64_t> noc_addresses,
        uint64_t semaphore_noc_address,
        std::initializer_list<uint16_t> chunk_sizes,
        uint16_t val,
        bool flush = true) :
        semaphore_noc_address(semaphore_noc_address), val(val), flush(flush) {
#if defined(KERNEL_BUILD) || defined(FW_BUILD)
        const size_t num_noc_addresses = noc_addresses.size();
        const size_t num_chunk_sizes = chunk_sizes.size();
        ASSERT(num_noc_addresses == NOC_SCATTER_WRITE_ATOMIC_INC_FUSED_WRITE_CHUNKS);
        ASSERT(num_chunk_sizes == num_noc_addresses - 1);
#endif
        size_t idx = 0;
        for (auto addr : noc_addresses) {
            this->noc_address[idx++] = addr;
        }

        idx = 0;
        for (auto chunk_size : chunk_sizes) {
            this->chunk_size[idx++] = chunk_size;
        }
    }
};
struct NocUnicastInlineWriteCommandHeader {
    uint64_t noc_address;
    uint32_t value;
};
struct NocUnicastAtomicIncCommandHeader {
    NocUnicastAtomicIncCommandHeader(uint64_t noc_address, uint32_t val, bool flush = true) :
        noc_address(noc_address), val(val), flush(flush) {}

    uint64_t noc_address;
    uint32_t val;
    bool flush;
};
struct NocUnicastAtomicIncFusedCommandHeader {
    NocUnicastAtomicIncFusedCommandHeader(
        uint64_t noc_address, uint64_t semaphore_noc_address, uint32_t val, bool flush = true) :
        noc_address(noc_address), semaphore_noc_address(semaphore_noc_address), val(val), flush(flush) {}

    uint64_t noc_address;
    uint64_t semaphore_noc_address;
    uint32_t val;
    bool flush;
};
struct NocMulticastCommandHeader {
    uint32_t address;
    uint8_t noc_x_start;
    uint8_t noc_y_start;
    uint8_t mcast_rect_size_x;
    uint8_t mcast_rect_size_y;
};
struct NocMulticastAtomicIncCommandHeader {
    uint32_t address;
    uint32_t val;
    uint8_t noc_x_start;
    uint8_t noc_y_start;
    uint8_t size_x;
    uint8_t size_y;
};
#define NOC_SPARSE_MCAST_WRITE_MAX_DESTS 4
struct NocSparseMulticastWriteCommandHeader {
    // Flat list of fully-resolved destination NOC addresses, one per page, grouped by writing chip in
    // ascending hop order: counts[c] consecutive addresses belong to the c-th writing chip. A single
    // payload is delivered to every address, so one chip can receive multiple pages. The router walks
    // chip_idx over the writing hops; at each it writes counts[chip_idx] pages starting at write_idx,
    // then advances write_idx by that count and chip_idx by one before forwarding the mutated header
    // downstream. num_dests is the total page count (== sum of counts, <= MAX_DESTS); num_chips is the
    // number of writing chips (== set bits in the hop mask).
    uint64_t noc_address[NOC_SPARSE_MCAST_WRITE_MAX_DESTS];
    uint8_t counts[NOC_SPARSE_MCAST_WRITE_MAX_DESTS];
    uint8_t num_dests;
    uint8_t num_chips;
    uint8_t write_idx;
    uint8_t chip_idx;
};
static_assert(sizeof(NocUnicastCommandHeader) == 8, "NocUnicastCommandHeader size is not 8 bytes");
static_assert(sizeof(NocMulticastCommandHeader) == 8, "NocMulticastCommandHeader size is not 8 bytes");
static_assert(
    sizeof(NocUnicastScatterAtomicIncFusedCommandHeader) == 32,
    "NocUnicastScatterAtomicIncFusedCommandHeader size is not 32 bytes");
static_assert(
    sizeof(NocUnicastInlineWriteCommandHeader) == 16, "NocUnicastInlineWriteCommandHeader size is not 16 bytes");
static_assert(sizeof(NocUnicastAtomicIncCommandHeader) == 16, "NocUnicastAtomicIncCommandHeader size is not 16 bytes");
static_assert(
    sizeof(NocUnicastAtomicIncFusedCommandHeader) == 24, "NocUnicastAtomicIncFusedCommandHeader size is not 24 bytes");
static_assert(
    sizeof(NocMulticastAtomicIncCommandHeader) == 12, "NocMulticastAtomicIncCommandHeader size is not 12 bytes");
static_assert(
    sizeof(NocSparseMulticastWriteCommandHeader) <= sizeof(NocUnicastScatterCommandHeader),
    "NocSparseMulticastWriteCommandHeader must fit within the NocCommandFields union");

// NOLINTBEGIN(cppcoreguidelines-pro-type-member-init,hicpp-member-init)
union NocCommandFields {
    NocUnicastCommandHeader unicast_write;
    NocUnicastCommandHeader unicast_read;
    NocUnicastInlineWriteCommandHeader unicast_inline_write;
    NocMulticastCommandHeader mcast_write;
    NocUnicastAtomicIncCommandHeader unicast_seminc;
    NocUnicastAtomicIncFusedCommandHeader unicast_seminc_fused;
    NocMulticastAtomicIncCommandHeader mcast_seminc;
    NocUnicastScatterCommandHeader unicast_scatter_write;
    NocSparseMulticastWriteCommandHeader sparse_mcast_write;
};
// NOLINTEND(cppcoreguidelines-pro-type-member-init,hicpp-member-init)
static_assert(sizeof(NocCommandFields) == 40, "CommandFields size is not 40 bytes");

struct UDMWriteControlHeader {
    uint8_t src_chip_id;
    uint16_t src_mesh_id;
    uint8_t src_noc_x;
    uint8_t src_noc_y;
    uint8_t risc_id;
    uint8_t transaction_id;
    uint8_t posted;
    uint8_t initial_direction;
} __attribute__((packed));

struct UDMReadControlHeader {
    uint8_t src_chip_id;
    uint16_t src_mesh_id;
    uint8_t src_noc_x;
    uint8_t src_noc_y;
    uint32_t src_l1_address;
    uint32_t size_bytes;
    uint8_t risc_id;
    uint8_t transaction_id;
    uint8_t initial_direction;
} __attribute__((packed));

static_assert(sizeof(UDMWriteControlHeader) == 9, "UDMWriteControlHeader size is not 9 bytes");
static_assert(sizeof(UDMReadControlHeader) == 16, "UDMReadControlHeader size is not 16 bytes");

union UDMControlFields {
    UDMWriteControlHeader write;
    UDMReadControlHeader read;
} __attribute__((packed));

static_assert(sizeof(UDMControlFields) == 16, "UDMControlFields size is not 16 bytes");

// TODO: wrap this in a debug version that holds type info so we can assert for field/command/
// NOLINTBEGIN(cppcoreguidelines-pro-type-member-init,hicpp-member-init)
template <typename Derived>
struct PacketHeaderBase {
private:
    PacketHeaderBase() = default;
    friend Derived;

public:
    NocCommandFields command_fields;  // size = 40B due to scatter metadata
    uint16_t payload_size_bytes;
    // TODO: trim this down noc_send_type 2 bits (4 values):
    //   -> unicast_write, mcast_write, unicast_seminc, mcast_seminc
    // For now, kept it separate so I could do reads which would be handled differently
    // but for our purposes we shouldn't need read so we should be able to omit the support
    NocSendType noc_send_type;
    // Used only by the EDM sender and receiver channels. Populated by EDM sender channel to
    // indicate to the receiver channel what channel was the source of this packet. Reserved
    // otherwise.
    uint8_t src_ch_id;

    // Packed representation of the 4 bytes at offset 40: payload_size_bytes(2B) + noc_send_type(1B) + src_ch_id(1B).
    // A single 4B aligned load avoids two separate uncached L1 reads.
    struct PackedPayloadAndSendType {
        uint16_t payload_size_bytes;
        NocSendType noc_send_type;

        static PackedPayloadAndSendType load(const volatile Derived* hdr) {
            static_assert(
                offsetof(PacketHeaderBase, payload_size_bytes) % 4 == 0,
                "payload_size_bytes must be 4B-aligned for packed load to function properly");
            // offset 40 from header start is 4B-aligned (sizeof(NocCommandFields)==40)
            auto raw = *reinterpret_cast<const volatile uint32_t*>(
                reinterpret_cast<uintptr_t>(hdr) + offsetof(PacketHeaderBase, payload_size_bytes));
            PackedPayloadAndSendType result;
            result.payload_size_bytes = static_cast<uint16_t>(raw & 0xFFFF);
            result.noc_send_type = static_cast<NocSendType>((raw >> 16) & 0xFF);
            return result;
        }

        // The same 4 bytes as one word, for a reader that loads them early and takes the fields later (unpack): one
        // register to hold instead of three.
        static uint32_t load_word(const volatile Derived* hdr) {
            return *reinterpret_cast<const volatile uint32_t*>(
                reinterpret_cast<uintptr_t>(hdr) + offsetof(PacketHeaderBase, payload_size_bytes));
        }

        // The fields of a word from load_word, the source channel included.
        struct Unpacked {
            uint16_t payload_size_bytes;
            NocSendType noc_send_type;
            uint8_t src_ch_id;
        };
        static Unpacked unpack(uint32_t raw) {
            constexpr size_t word_offset = offsetof(PacketHeaderBase, payload_size_bytes);
            static_assert(offsetof(PacketHeaderBase, noc_send_type) == word_offset + 2);
            static_assert(offsetof(PacketHeaderBase, src_ch_id) == word_offset + 3);
            Unpacked result;
            result.payload_size_bytes = static_cast<uint16_t>(raw & 0xFFFF);
            result.noc_send_type = static_cast<NocSendType>((raw >> 16) & 0xFF);
            result.src_ch_id = static_cast<uint8_t>(raw >> 24);
            return result;
        }
    };

    // Returns size of payload in bytes - TODO: convert to words (4B)
    size_t get_payload_size_excluding_header() volatile const { return this->payload_size_bytes; }

    size_t get_payload_size_including_header() volatile const {
        return get_payload_size_excluding_header() + sizeof(Derived);
    }

    const volatile NocCommandFields& get_command_fields() volatile const { return this->command_fields; }
    NocSendType get_noc_send_type() volatile const { return this->noc_send_type; }

    // Setters for noc_send_type, routing_fields, and command_fields
    void set_noc_send_type(NocSendType& type) { this->noc_send_type = type; }
    void set_command_fields(NocCommandFields& fields) { this->command_fields = fields; }

    Derived& to_chip_unicast(uint8_t distance_in_hops) {
        static_cast<Derived*>(this)->to_chip_unicast_impl(distance_in_hops);
        return *static_cast<Derived*>(this);
    }

    Derived& to_chip_multicast(const MulticastRoutingCommandHeader& mcast_routing_command_header) {
        static_cast<Derived*>(this)->to_chip_multicast_impl(mcast_routing_command_header);
        return *static_cast<Derived*>(this);
    }

    // NOTE: Currently only defined for 1D LowLatency packet headers
    Derived& to_chip_sparse_multicast(
        const SparseMulticastRoutingCommandHeader<Derived>& sparse_mcast_routing_command_header) {
        static_cast<Derived*>(this)->to_chip_sparse_multicast_impl(sparse_mcast_routing_command_header);
        return *static_cast<Derived*>(this);
    }

    Derived& to_noc_unicast_write(
        const NocUnicastCommandHeader& noc_unicast_command_header, size_t payload_size_bytes) {
#if defined(KERNEL_BUILD) || defined(FW_BUILD)
        this->noc_send_type = NOC_UNICAST_WRITE;
        auto noc_addr = to_edm_local_chip_noc_addr(noc_unicast_command_header.noc_address);
        NocUnicastCommandHeader modified_command_header = noc_unicast_command_header;
        modified_command_header.noc_address = noc_addr;

        this->command_fields.unicast_write = modified_command_header;
        this->payload_size_bytes = payload_size_bytes;
#else
        TT_THROW("Calling to_noc_unicast_write from host is unsupported");
#endif
        return *static_cast<Derived*>(this);
    }

    Derived& to_noc_unicast_read(const NocUnicastCommandHeader& noc_unicast_command_header, size_t payload_size_bytes) {
#if defined(KERNEL_BUILD) || defined(FW_BUILD)
#ifndef UDM_MODE
        static_assert(always_false_v<Derived>, "to_noc_unicast_read requires UDM mode / relay extension to be enabled");
#endif
        this->noc_send_type = NOC_UNICAST_READ;
        auto noc_addr = to_edm_local_chip_noc_addr(noc_unicast_command_header.noc_address);
        NocUnicastCommandHeader modified_command_header = noc_unicast_command_header;
        modified_command_header.noc_address = noc_addr;

        this->command_fields.unicast_read = modified_command_header;
        this->payload_size_bytes = payload_size_bytes;
#else
        TT_THROW("Calling to_noc_unicast_read from host is unsupported");
#endif
        return *static_cast<Derived*>(this);
    }

    Derived& to_noc_unicast_inline_write(const NocUnicastInlineWriteCommandHeader& noc_unicast_command_header) {
#if defined(KERNEL_BUILD) || defined(FW_BUILD)
        this->noc_send_type = NOC_UNICAST_INLINE_WRITE;
        auto noc_addr = to_edm_local_chip_noc_addr(noc_unicast_command_header.noc_address);
        NocUnicastInlineWriteCommandHeader modified_command_header = noc_unicast_command_header;
        modified_command_header.noc_address = noc_addr;

        this->command_fields.unicast_inline_write = modified_command_header;
        this->payload_size_bytes = 0;
#else
        TT_THROW("Calling to_noc_unicast_inline_write from host is unsupported");
#endif
        return *static_cast<Derived*>(this);
    }

    Derived& to_noc_multicast(
        const NocMulticastCommandHeader& noc_multicast_command_header, size_t payload_size_bytes) {
        this->noc_send_type = NOC_MULTICAST_WRITE;
        this->command_fields.mcast_write = noc_multicast_command_header;
        this->payload_size_bytes = payload_size_bytes;
        return *static_cast<Derived*>(this);
    }

    Derived& to_noc_unicast_atomic_inc(const NocUnicastAtomicIncCommandHeader& noc_unicast_atomic_inc_command_header) {
#if defined(KERNEL_BUILD) || defined(FW_BUILD)
        this->noc_send_type = NOC_UNICAST_ATOMIC_INC;
        auto noc_addr = to_edm_local_chip_noc_addr(noc_unicast_atomic_inc_command_header.noc_address);
        NocUnicastAtomicIncCommandHeader modified_command_header = noc_unicast_atomic_inc_command_header;
        modified_command_header.noc_address = noc_addr;

        this->command_fields.unicast_seminc = modified_command_header;
        this->payload_size_bytes = 0;
#else
        TT_THROW("Calling to_noc_unicast_atomic_inc from host is unsupported");
#endif
        return *static_cast<Derived*>(this);
    }

    Derived& to_noc_multicast_atomic_inc(
        const NocMulticastAtomicIncCommandHeader& noc_multicast_atomic_inc_command_header, size_t payload_size_bytes) {
        this->noc_send_type = NOC_MULTICAST_ATOMIC_INC;
        this->command_fields.mcast_seminc = noc_multicast_atomic_inc_command_header;
        this->payload_size_bytes = payload_size_bytes;
        return *static_cast<Derived*>(this);
    }

    volatile Derived* to_chip_unicast(uint8_t distance_in_hops) volatile {
        static_cast<volatile Derived*>(this)->to_chip_unicast_impl(distance_in_hops);
        return static_cast<volatile Derived*>(this);
    }

    volatile Derived* to_chip_multicast(const MulticastRoutingCommandHeader& mcast_routing_command_header) volatile {
        static_cast<volatile Derived*>(this)->to_chip_multicast_impl(mcast_routing_command_header);
        return static_cast<volatile Derived*>(this);
    }

    // NOTE: Currently only defined for 1D LowLatency packet headers
    // To use this function, use SparseMulticastRoutingCommandHeader<PACKET_HEADER_TYPE> as the parameter type for the
    // header PACKET_HEADER_TYPE is defined at the end of this file automatically, depending on the selected routing and
    // topology
    volatile Derived* to_chip_sparse_multicast(
        const SparseMulticastRoutingCommandHeader<Derived>& sparse_mcast_routing_command_header) volatile {
        static_cast<volatile Derived*>(this)->to_chip_sparse_multicast_impl(sparse_mcast_routing_command_header);
        return static_cast<volatile Derived*>(this);
    }

    volatile Derived* to_noc_unicast_write(
        const NocUnicastCommandHeader& noc_unicast_command_header, size_t payload_size_bytes) volatile {
#if defined(KERNEL_BUILD) || defined(FW_BUILD)
        this->noc_send_type = NOC_UNICAST_WRITE;
        auto noc_addr = to_edm_local_chip_noc_addr(noc_unicast_command_header.noc_address);

        this->command_fields.unicast_write.noc_address = noc_addr;
        this->payload_size_bytes = payload_size_bytes;
#else
        TT_THROW("Calling to_noc_unicast_write from host is unsupported");
#endif
        return static_cast<volatile Derived*>(this);
    }

    volatile Derived* to_noc_unicast_read(
        const NocUnicastCommandHeader& noc_unicast_command_header, size_t payload_size_bytes) volatile {
#if defined(KERNEL_BUILD) || defined(FW_BUILD)
#ifndef UDM_MODE
        static_assert(always_false_v<Derived>, "to_noc_unicast_read requires UDM mode / relay extension to be enabled");
#endif
        this->noc_send_type = NOC_UNICAST_READ;
        auto noc_addr = to_edm_local_chip_noc_addr(noc_unicast_command_header.noc_address);

        this->command_fields.unicast_read.noc_address = noc_addr;
        this->payload_size_bytes = payload_size_bytes;
#else
        TT_THROW("Calling to_noc_unicast_read from host is unsupported");
#endif
        return static_cast<volatile Derived*>(this);
    }

    volatile Derived* to_noc_unicast_scatter_write(
        const NocUnicastScatterCommandHeader& noc_unicast_scatter_command_header, size_t payload_size_bytes) volatile {
#if defined(KERNEL_BUILD) || defined(FW_BUILD)
        this->noc_send_type = NOC_UNICAST_SCATTER_WRITE;
        const uint8_t chunk_count = noc_unicast_scatter_command_header.chunk_count;
        ASSERT(chunk_count >= NOC_SCATTER_WRITE_MIN_CHUNKS && chunk_count <= NOC_SCATTER_WRITE_MAX_CHUNKS);

        this->command_fields.unicast_scatter_write.chunk_count = chunk_count;

        // Set the chunk encoding in this packet to all unicast writes
        this->command_fields.unicast_scatter_write.chunk_encoding =
            expand_encoding_to_all_chunks(NocScatterWriteChunkEncoding::CHUNK_ENCODING_UNICAST_WRITE);

        for (uint8_t i = 0; i < chunk_count; i++) {
            auto noc_addr = to_edm_local_chip_noc_addr(noc_unicast_scatter_command_header.noc_address[i]);
            this->command_fields.unicast_scatter_write.noc_address[i] = noc_addr;
        }
        for (uint8_t i = chunk_count; i < NOC_SCATTER_WRITE_MAX_CHUNKS; i++) {
            this->command_fields.unicast_scatter_write.noc_address[i] = 0;
        }

        const uint8_t chunk_size_count = chunk_count - 1;
        size_t accumulated_chunk_bytes = 0;
        for (uint8_t i = 0; i < chunk_size_count; i++) {
            uint16_t chunk_bytes = noc_unicast_scatter_command_header.chunk_size[i];
            ASSERT(chunk_bytes > 0);
            accumulated_chunk_bytes += chunk_bytes;
            this->command_fields.unicast_scatter_write.chunk_size[i] = chunk_bytes;
        }
        for (uint8_t i = chunk_size_count; i < NOC_SCATTER_WRITE_MAX_CHUNKS - 1; i++) {
            this->command_fields.unicast_scatter_write.chunk_size[i] = 0;
        }

        ASSERT(accumulated_chunk_bytes < payload_size_bytes);
        this->payload_size_bytes = static_cast<uint16_t>(payload_size_bytes);
#else
        TT_THROW("Calling to_noc_unicast_write from host is unsupported");
#endif
        return static_cast<volatile Derived*>(this);
    }

    // Pairs with to_chip_sparse_multicast: carries a flat, hop-ordered list of destination addresses
    // grouped per writing chip by counts[]. Addresses must be listed nearest writing chip first, with a
    // chip's pages contiguous, so the router's write_idx/chip_idx advance selects each chip's own pages.
    volatile Derived* to_noc_sparse_mcast_write(
        const NocSparseMulticastWriteCommandHeader& sparse_mcast_command_header, size_t payload_size_bytes) volatile {
#if defined(KERNEL_BUILD) || defined(FW_BUILD)
        this->noc_send_type = NOC_SPARSE_MCAST_WRITE;
        const uint8_t num_dests = sparse_mcast_command_header.num_dests;
        ASSERT(num_dests > 0 && num_dests <= NOC_SPARSE_MCAST_WRITE_MAX_DESTS);
        for (uint8_t i = 0; i < num_dests; i++) {
            this->command_fields.sparse_mcast_write.noc_address[i] =
                to_edm_local_chip_noc_addr(sparse_mcast_command_header.noc_address[i]);
        }
        const uint8_t num_chips = sparse_mcast_command_header.num_chips;
        ASSERT(num_chips > 0 && num_chips <= num_dests);
        for (uint8_t i = 0; i < num_chips; i++) {
            this->command_fields.sparse_mcast_write.counts[i] = sparse_mcast_command_header.counts[i];
        }
        this->command_fields.sparse_mcast_write.num_dests = num_dests;
        this->command_fields.sparse_mcast_write.num_chips = num_chips;
        this->command_fields.sparse_mcast_write.write_idx = 0;
        this->command_fields.sparse_mcast_write.chip_idx = 0;
        this->payload_size_bytes = static_cast<uint16_t>(payload_size_bytes);
#else
        TT_THROW("Calling to_noc_sparse_mcast_write from host is unsupported");
#endif
        return static_cast<volatile Derived*>(this);
    }

    // The fused scatter write + atomic inc is a special case where one or more chunks in the packet are used to send
    // semaphore increment instructions. The packet still uses the standard scatter write packet header.
    volatile Derived* to_noc_fused_unicast_scatter_write_atomic_inc(
        const NocUnicastScatterAtomicIncFusedCommandHeader& noc_unicast_scatter_atomic_inc_fused_command_header,
        size_t payload_size_bytes) volatile {
#if defined(KERNEL_BUILD) || defined(FW_BUILD)
        this->noc_send_type = NOC_UNICAST_SCATTER_WRITE;

        // Currently we only support maximum of 2 unicast writes followed by a semaphore increment
        // This is converted into a scatter write packet, where chunk 0 and 1 are unicast writes, and chunk 2 is a
        // semaphore increment.
        constexpr uint8_t unicast_write_chunk_count = NOC_SCATTER_WRITE_ATOMIC_INC_FUSED_WRITE_CHUNKS;
        constexpr uint8_t chunk_count = unicast_write_chunk_count + 1;  // +1 for the semaphore increment chunk
        static_assert(
            chunk_count <= NOC_SCATTER_WRITE_MAX_CHUNKS,
            "Fused scatter write + atomic inc command header chunk count is too large");

        this->command_fields.unicast_scatter_write.chunk_count = chunk_count;

        // Set destination addresses and chunk encodings for the unicast write chunks
        uint8_t chunk_encodings = 0;
        for (uint8_t i = 0; i < unicast_write_chunk_count; i++) {
            // NoC Address
            const auto noc_addr =
                to_edm_local_chip_noc_addr(noc_unicast_scatter_atomic_inc_fused_command_header.noc_address[i]);
            this->command_fields.unicast_scatter_write.noc_address[i] = noc_addr;
            // Chunk Encoding
            set_chunk_encoding(chunk_encodings, NocScatterWriteChunkEncoding::CHUNK_ENCODING_UNICAST_WRITE, i);
        }

        // Set the semaphore increment chunk destination address and chunk encoding
        // NoC Address
        const auto semaphore_noc_addr =
            to_edm_local_chip_noc_addr(noc_unicast_scatter_atomic_inc_fused_command_header.semaphore_noc_address);
        this->command_fields.unicast_scatter_write.noc_address[chunk_count - 1] = semaphore_noc_addr;
        // Chunk Encoding
        static_assert(
            NocScatterWriteChunkEncoding::CHUNK_ENCODING_SEMINC_FLUSH ==
                NocScatterWriteChunkEncoding::CHUNK_ENCODING_SEMINC_NO_FLUSH + 1,
            "Fused unicast scatter write header assumes that CHUNK_ENCODING_SEMINC_FLUSH = "
            "CHUNK_ENCODING_SEMINC_NO_FLUSH + 1");
        const NocScatterWriteChunkEncoding seminc_chunk_encoding = static_cast<NocScatterWriteChunkEncoding>(
            NocScatterWriteChunkEncoding::CHUNK_ENCODING_SEMINC_NO_FLUSH +
            noc_unicast_scatter_atomic_inc_fused_command_header.flush);
        set_chunk_encoding(chunk_encodings, seminc_chunk_encoding, chunk_count - 1);

        this->command_fields.unicast_scatter_write.chunk_encoding = chunk_encodings;

        // Set the chunk sizes for the unicast write chunks and semaphore
        // There will always be at least 2 unicast write chunks, and the last chunk's chunk size is implicit based on
        // payload size. (payload size does not include semaphore increment)
        constexpr uint8_t unicast_write_chunk_size_count = unicast_write_chunk_count - 1;
        size_t accumulated_chunk_bytes = 0;
        for (uint8_t i = 0; i < unicast_write_chunk_size_count; i++) {
            const uint16_t unicast_write_chunk_bytes =
                noc_unicast_scatter_atomic_inc_fused_command_header.chunk_size[i];
            ASSERT(unicast_write_chunk_bytes > 0);
            accumulated_chunk_bytes += unicast_write_chunk_bytes;
            this->command_fields.unicast_scatter_write.chunk_size[i] = unicast_write_chunk_bytes;
        }
        // Set the chunk size for the last unicast write chunk
        const uint16_t last_unicast_write_chunk_bytes = payload_size_bytes - accumulated_chunk_bytes;
        ASSERT(last_unicast_write_chunk_bytes > 0);
        this->command_fields.unicast_scatter_write.chunk_size[unicast_write_chunk_size_count] =
            last_unicast_write_chunk_bytes;
        // Place the semaphore increment chunk size in the last chunk
        this->command_fields.unicast_scatter_write.chunk_size[chunk_count - 1] =
            noc_unicast_scatter_atomic_inc_fused_command_header.val;

        // Set unused NoC addresses and chunk sizes to 0
        for (uint8_t i = chunk_count; i < NOC_SCATTER_WRITE_MAX_CHUNKS; i++) {
            this->command_fields.unicast_scatter_write.noc_address[i] = 0;
            if (i < (NOC_SCATTER_WRITE_MAX_CHUNKS - 1)) {
                this->command_fields.unicast_scatter_write.chunk_size[i] = 0;
            }
        }

        this->payload_size_bytes = static_cast<uint16_t>(payload_size_bytes);
#else
        TT_THROW("Calling to_noc_fused_unicast_scatter_write_atomic_inc from host is unsupported");
#endif
        return static_cast<volatile Derived*>(this);
    }

    volatile Derived* to_noc_unicast_inline_write(
        const NocUnicastInlineWriteCommandHeader& noc_unicast_command_header) volatile {
#if defined(KERNEL_BUILD) || defined(FW_BUILD)
        this->noc_send_type = NOC_UNICAST_INLINE_WRITE;
        auto noc_addr = to_edm_local_chip_noc_addr(noc_unicast_command_header.noc_address);

        this->command_fields.unicast_inline_write.noc_address = noc_addr;
        this->command_fields.unicast_inline_write.value = noc_unicast_command_header.value;
        this->payload_size_bytes = 0;
#else
        TT_THROW("Calling to_noc_unicast_inline_write from host is unsupported");
#endif
        return static_cast<volatile Derived*>(this);
    }

    volatile Derived* to_noc_multicast(
        const NocMulticastCommandHeader& noc_multicast_command_header, size_t payload_size_bytes) volatile {
        this->noc_send_type = NOC_MULTICAST_WRITE;
        this->command_fields.mcast_write.mcast_rect_size_x = noc_multicast_command_header.mcast_rect_size_x;
        this->command_fields.mcast_write.mcast_rect_size_y = noc_multicast_command_header.mcast_rect_size_y;
        this->command_fields.mcast_write.noc_x_start = noc_multicast_command_header.noc_x_start;
        this->command_fields.mcast_write.noc_y_start = noc_multicast_command_header.noc_y_start;
        this->payload_size_bytes = payload_size_bytes;
        this->command_fields.mcast_write.address = noc_multicast_command_header.address;
        return static_cast<volatile Derived*>(this);
    }

    volatile Derived* to_noc_fused_unicast_write_atomic_inc(
        const NocUnicastAtomicIncFusedCommandHeader& noc_fused_unicast_write_atomic_inc_command_header,
        size_t payload_size_bytes) volatile {
#if defined(KERNEL_BUILD) || defined(FW_BUILD)
        this->noc_send_type = NOC_FUSED_UNICAST_ATOMIC_INC;
        auto noc_addr = to_edm_local_chip_noc_addr(noc_fused_unicast_write_atomic_inc_command_header.noc_address);

        auto semaphore_noc_addr =
            to_edm_local_chip_noc_addr(noc_fused_unicast_write_atomic_inc_command_header.semaphore_noc_address);

        this->command_fields.unicast_seminc_fused.noc_address = noc_addr;
        this->command_fields.unicast_seminc_fused.semaphore_noc_address = semaphore_noc_addr;
        this->command_fields.unicast_seminc_fused.val = noc_fused_unicast_write_atomic_inc_command_header.val;
        this->command_fields.unicast_seminc_fused.flush = noc_fused_unicast_write_atomic_inc_command_header.flush;

        this->payload_size_bytes = payload_size_bytes;
#else
        TT_THROW("Calling to_noc_unicast_atomic_inc from host is unsupported");
#endif
        return static_cast<volatile Derived*>(this);
    }

    volatile Derived* to_noc_unicast_atomic_inc(
        const NocUnicastAtomicIncCommandHeader& noc_unicast_atomic_inc_command_header) volatile {
#if defined(KERNEL_BUILD) || defined(FW_BUILD)
        this->noc_send_type = NOC_UNICAST_ATOMIC_INC;
        auto noc_addr = to_edm_local_chip_noc_addr(noc_unicast_atomic_inc_command_header.noc_address);

        this->command_fields.unicast_seminc.noc_address = noc_addr;
        this->command_fields.unicast_seminc.val = noc_unicast_atomic_inc_command_header.val;
        this->command_fields.unicast_seminc.flush = noc_unicast_atomic_inc_command_header.flush;
        this->payload_size_bytes = 0;
#else
        TT_THROW("Calling to_noc_unicast_atomic_inc from host is unsupported");
#endif
        return static_cast<volatile Derived*>(this);
    }

    volatile Derived* to_noc_multicast_atomic_inc(
        const NocMulticastAtomicIncCommandHeader& noc_multicast_atomic_inc_command_header,
        size_t payload_size_bytes) volatile {
        this->noc_send_type = NOC_MULTICAST_ATOMIC_INC;
        this->command_fields.mcast_seminc.address = noc_multicast_atomic_inc_command_header.address;
        this->command_fields.mcast_seminc.noc_x_start = noc_multicast_atomic_inc_command_header.noc_x_start;
        this->command_fields.mcast_seminc.noc_y_start = noc_multicast_atomic_inc_command_header.noc_y_start;
        this->command_fields.mcast_seminc.size_x = noc_multicast_atomic_inc_command_header.size_x;
        this->command_fields.mcast_seminc.size_y = noc_multicast_atomic_inc_command_header.size_y;
        this->command_fields.mcast_seminc.val = noc_multicast_atomic_inc_command_header.val;
        this->payload_size_bytes = payload_size_bytes;
        return static_cast<volatile Derived*>(this);
    }

    void set_payload_size_bytes(uint16_t payload_size_bytes) volatile { this->payload_size_bytes = payload_size_bytes; }

    void set_fused_unicast_write_atomic_inc_write_noc_address(uint64_t noc_address) volatile {
        this->command_fields.unicast_seminc_fused.noc_address = noc_address;
    }

    void set_fused_unicast_write_atomic_inc_value(uint32_t val) volatile {
        this->command_fields.unicast_seminc_fused.val = val;
    }

    void set_src_ch_id(uint8_t ch_id) volatile { this->src_ch_id = ch_id; }
};

struct PacketHeader : public PacketHeaderBase<PacketHeader> {
    ChipSendType chip_send_type;
    RoutingFields routing_fields;
    // Sort of hack to work-around DRAM read alignment issues that must be 32B aligned
    // To simplify worker kernel code, we for now decide to pad up the packet header
    // to 32B so the user can simplify shift into their CB chunk by sizeof(tt::tt_fabric::PacketHeader)
    // and automatically work around the DRAM read alignment bug.
    //
    // Future changes will remove this padding and require the worker kernel to be aware of this bug
    // and pad their own CBs conditionally when reading from DRAM. It'll be up to the users to
    // manage this complexity.
    uint8_t padding0[18];

    // Type alias for Sparse Multicast Routing Command Header
    // NOTE: Sparse multicast is not currently supported for Dynamic 1D Packet Headers, tracked in issue #36581
    using SPARSE_MCAST_ROUTING_CMD_HDR_TYPE = SparseMulticastRoutingCommandHeader<PacketHeader>;

    static uint32_t calculate_chip_unicast_routing_fields_value(uint8_t distance_in_hops) {
        return RoutingFields::LAST_CHIP_IN_MCAST_VAL | distance_in_hops;
    }
    static uint32_t calculate_chip_multicast_routing_fields_value(
        const MulticastRoutingCommandHeader& chip_multicast_command_header) {
        return ((static_cast<uint8_t>(chip_multicast_command_header.range_hops)
                 << RoutingFields::START_DISTANCE_FIELD_BIT_WIDTH)) |
               static_cast<uint8_t>(chip_multicast_command_header.start_distance_in_hops);
    }

public:
    // Setters for PacketHeader-specific fields
    void set_chip_send_type(ChipSendType& type) { this->chip_send_type = type; }

    void set_routing_fields(RoutingFields& fields) { this->routing_fields = fields; }

    void to_chip_unicast_impl(uint8_t distance_in_hops) {
        this->chip_send_type = CHIP_UNICAST;
        this->routing_fields.value = PacketHeader::calculate_chip_unicast_routing_fields_value(distance_in_hops);
    }
    void to_chip_multicast_impl(const MulticastRoutingCommandHeader& chip_multicast_command_header) {
        this->chip_send_type = CHIP_MULTICAST;
        this->routing_fields.value =
            PacketHeader::calculate_chip_multicast_routing_fields_value(chip_multicast_command_header);
    }
    void to_chip_sparse_multicast_impl(const SPARSE_MCAST_ROUTING_CMD_HDR_TYPE& chip_sparse_multicast_command_header) {
#if defined(KERNEL_BUILD) || defined(FW_BUILD)
        // Sparse multicast is not supported for Dynamic 1D Packet Headers, tracked in issue #36581
        ASSERT(false);
#else
        TT_THROW("Calling to_chip_sparse_multicast from host is unsupported");
#endif
    }

    void to_chip_unicast_impl(uint8_t distance_in_hops) volatile {
        this->chip_send_type = CHIP_UNICAST;
        this->routing_fields.value = PacketHeader::calculate_chip_unicast_routing_fields_value(distance_in_hops);
    }
    void to_chip_multicast_impl(const MulticastRoutingCommandHeader& chip_multicast_command_header) volatile {
        this->chip_send_type = CHIP_MULTICAST;
        this->routing_fields.value =
            PacketHeader::calculate_chip_multicast_routing_fields_value(chip_multicast_command_header);
    }
    void to_chip_sparse_multicast_impl(
        const SPARSE_MCAST_ROUTING_CMD_HDR_TYPE& chip_sparse_multicast_command_header) volatile {
#if defined(KERNEL_BUILD) || defined(FW_BUILD)
        // Sparse multicast is not supported for Dynamic 1D Packet Headers, tracked in issue #36581
        ASSERT(false);
#else
        TT_THROW("Calling to_chip_sparse_multicast from host is unsupported");
#endif
    }
};

// Used to get the maximum number of hops that this packet header can support
template <>
struct get_max_num_hops<PacketHeader> {
    static constexpr uint32_t value = ((1 << RoutingFields::START_DISTANCE_FIELD_BIT_WIDTH) - 1) +
                                      ((1 << RoutingFields::RANGE_HOPS_FIELD_BIT_WIDTH) - 1);
};

// Primary template for 1D routing fields with route buffer (ExtensionWords >= 1)
template <uint32_t ExtensionWords = 1>
struct LowLatencyRoutingFieldsT {
    // Type alias to reference centralized constants
    using LowLatencyFields = RoutingFieldsConstants::LowLatency;

    // Template-specific constants
    static constexpr uint32_t MAX_NUM_ENCODINGS = LowLatencyFields::BASE_HOPS * (1 + ExtensionWords);

    // Block >64 hops until memory map is updated
    static_assert(
        ExtensionWords <= 3,
        "ERROR: 1D routing with >64 hops (ExtensionWords > 3) requires memory map updates.\n"
        "Current L1 allocation (ROUTING_PATH_SIZE_1D = 1024 bytes) supports max 64 hops.");

    uint32_t value;                         // Active routing field (always read by router)
    uint32_t route_buffer[ExtensionWords];  // Extension storage

    /**
     * Copy routing fields to volatile destination (packet header).
     * Needed because router updates a cached copy then writes back to packet.
     */
    void copy_to(volatile LowLatencyRoutingFieldsT<ExtensionWords>* dest) const {
        dest->value = this->value;
        if constexpr (ExtensionWords > 0) {
            for (uint32_t i = 0; i < ExtensionWords; i++) {
                dest->route_buffer[i] = this->route_buffer[i];
            }
        }
    }

    /**
     * Initialize from buffer (used when unpacking encoder output).
     * Buffer layout: [value, route_buffer[0], route_buffer[1], ...]
     */
    static LowLatencyRoutingFieldsT<ExtensionWords> from_buffer(const uint32_t* buffer) {
        LowLatencyRoutingFieldsT<ExtensionWords> result;
        result.value = buffer[0];
        if constexpr (ExtensionWords > 0) {
            for (uint32_t i = 0; i < ExtensionWords; i++) {
                result.route_buffer[i] = buffer[i + 1];
            }
        }
        return result;
    }

} __attribute__((packed));

// Partial specialization for 16-hop mode
template <>
struct LowLatencyRoutingFieldsT<0> {
    // Type alias to reference centralized constants
    using LowLatencyFields = RoutingFieldsConstants::LowLatency;

    static constexpr uint32_t MAX_NUM_ENCODINGS = LowLatencyFields::BASE_HOPS;  // 16 hops max

    uint32_t value;  // Only field - no route_buffer member

    /**
     * Copy to packet header (value only in 16-hop mode)
     */
    void copy_to(volatile LowLatencyRoutingFieldsT<0>* dest) const { dest->value = this->value; }

    /**
     * Initialize from buffer (ExtensionWords=0 specialization)
     */
    static LowLatencyRoutingFieldsT<0> from_buffer(const uint32_t* buffer) {
        LowLatencyRoutingFieldsT<0> result;
        result.value = buffer[0];
        return result;
    }
} __attribute__((packed));

// Temporary template function used to restrict sparse multicast to 1D LowLatency Packet headers with ExtensionWords = 0
// Sparse multicast has not yet been implemented for ExtensionWords > 0
template <uint32_t ExtensionWords>
struct is_sparse_multicast_supported {
    static constexpr bool value = false;
};

template <>
struct is_sparse_multicast_supported<0> {
    static constexpr bool value = true;
};

// Template for 1D packet headers with variable routing field sizes
template <uint32_t ExtensionWords = 0>
struct LowLatencyPacketHeaderT : public PacketHeaderBase<LowLatencyPacketHeaderT<ExtensionWords>> {
    LowLatencyRoutingFieldsT<ExtensionWords> routing_fields;

    // Constexpr helpers for size calculation
private:
    static constexpr size_t base_size() {
        // PacketHeaderBase: NocCommandFields(40) + payload_size_bytes(2) + noc_send_type(1) + src_ch_id(1)
        return sizeof(NocCommandFields) + sizeof(uint16_t) + sizeof(NocSendType) + sizeof(uint8_t);
    }

    static constexpr size_t routing_fields_size() { return sizeof(LowLatencyRoutingFieldsT<ExtensionWords>); }

    static constexpr size_t unpadded_size() { return base_size() + routing_fields_size(); }

    static constexpr size_t target_size() {
        // 48B for 16-hop (ExtensionWords=0), 64B for 32-hop and above
        return (ExtensionWords == 0) ? 48 : 64;
    }

    static constexpr size_t padding_size() { return target_size() - unpadded_size(); }

    // Type alias for Sparse Multicast Routing Command Header
    // To use the Sparse Multicast Functions (eg. to_chip_sparse_multicast), use
    // SparseMulticastRoutingCommandHeader<PACKET_HEADER_TYPE> as the parameter type PACKET_HEADER_TYPE is defined at
    // the end of this file automatically
    using SPARSE_MCAST_ROUTING_CMD_HDR_TYPE =
        SparseMulticastRoutingCommandHeader<LowLatencyPacketHeaderT<ExtensionWords>>;

public:
    // Explicit padding to reach target size
    // ExtensionWords=0: 48B total → 0B padding (44 base + 4 routing = 48)
    // ExtensionWords=1: 64B total → 12B padding (44 base + 8 routing + 12 padding = 64)
    // ExtensionWords=2: 64B total → 8B padding (44 base + 12 routing + 8 padding = 64)
    // ExtensionWords=3: 64B total → 4B padding (44 base + 16 routing + 4 padding = 64)
    uint8_t padding0[padding_size()];

    // Helper to calculate routing fields for unicast
    // Delegates to routing_encoding::encode_1d_unicast() - see fabric_common.h for encoding details
    static LowLatencyRoutingFieldsT<ExtensionWords> calculate_chip_unicast_routing_fields(uint8_t distance_in_hops) {
        // Use canonical encoder
        constexpr uint32_t num_words = 1 + ExtensionWords;
        uint32_t buffer[num_words];
        routing_encoding::encode_1d_unicast(distance_in_hops, buffer, num_words);

        // Unpack using helper
        return LowLatencyRoutingFieldsT<ExtensionWords>::from_buffer(buffer);
    }

    // Helper to calculate routing fields for multicast
    // Delegates to routing_encoding::encode_1d_multicast() - see fabric_common.h for encoding details
    static LowLatencyRoutingFieldsT<ExtensionWords> calculate_chip_multicast_routing_fields(
        const MulticastRoutingCommandHeader& chip_multicast_command_header) {
        const uint32_t start_hop = chip_multicast_command_header.start_distance_in_hops;
        const uint32_t range_hops = chip_multicast_command_header.range_hops;

        // Delegate to canonical encoder
        uint32_t buffer[1 + ExtensionWords];
        routing_encoding::encode_1d_multicast(start_hop, range_hops, buffer, 1 + ExtensionWords);

        // Unpack using helper
        return LowLatencyRoutingFieldsT<ExtensionWords>::from_buffer(buffer);
    }

    // Helper to calculate routing fields for sparse multicast
    static LowLatencyRoutingFieldsT<ExtensionWords> calculate_chip_sparse_multicast_routing_fields(
        const SPARSE_MCAST_ROUTING_CMD_HDR_TYPE& chip_sparse_multicast_command_header) {
        // Sparse multicast currently only supports a base packet header, not extension words.
#if defined(KERNEL_BUILD) || defined(FW_BUILD)
        ASSERT(is_sparse_multicast_supported<ExtensionWords>::value);
#endif
        uint32_t buffer;
        // Delegate to canonical encoder
        routing_encoding::encode_1d_sparse_multicast(chip_sparse_multicast_command_header.hop_mask, buffer);
        // Unpack using helper
        return LowLatencyRoutingFieldsT<ExtensionWords>::from_buffer(&buffer);
    }

    // Specialized implementations for LowLatencyPacketHeader
    void set_routing_fields(LowLatencyRoutingFieldsT<ExtensionWords>& fields) { this->routing_fields = fields; }

    void to_chip_unicast_impl(uint8_t distance_in_hops) {
        this->routing_fields = calculate_chip_unicast_routing_fields(distance_in_hops);
    }
    void to_chip_multicast_impl(const MulticastRoutingCommandHeader& chip_multicast_command_header) {
        this->routing_fields = calculate_chip_multicast_routing_fields(chip_multicast_command_header);
    }
    void to_chip_sparse_multicast_impl(const SPARSE_MCAST_ROUTING_CMD_HDR_TYPE& chip_sparse_multicast_command_header) {
        this->routing_fields = calculate_chip_sparse_multicast_routing_fields(chip_sparse_multicast_command_header);
    }

    void to_chip_unicast_impl(uint8_t distance_in_hops) volatile {
        auto routing = calculate_chip_unicast_routing_fields(distance_in_hops);
        routing.copy_to(&this->routing_fields);
    }
    void to_chip_multicast_impl(const MulticastRoutingCommandHeader& chip_multicast_command_header) volatile {
        auto routing = calculate_chip_multicast_routing_fields(chip_multicast_command_header);
        routing.copy_to(&this->routing_fields);
    }
    void to_chip_sparse_multicast_impl(
        const SPARSE_MCAST_ROUTING_CMD_HDR_TYPE& chip_sparse_multicast_command_header) volatile {
        auto routing = calculate_chip_sparse_multicast_routing_fields(chip_sparse_multicast_command_header);
        routing.copy_to(&this->routing_fields);
    }
};

// Validate expected sizes with detailed checks
static_assert(sizeof(LowLatencyPacketHeaderT<0>) == 48, "16-hop total must be 48B");
static_assert(sizeof(LowLatencyPacketHeaderT<1>) == 64, "32-hop total must be 64B");
static_assert(sizeof(LowLatencyPacketHeaderT<2>) == 64, "48-hop total must be 64B");  // NEW for 4×64
static_assert(sizeof(LowLatencyPacketHeaderT<3>) == 64, "64-hop total must be 64B");  // NEW for 4×64

// Used to get the maximum number of hops that this packet header can support
template <uint32_t ExtensionWords>
struct get_max_num_hops<LowLatencyPacketHeaderT<ExtensionWords>> {
    static constexpr uint32_t value = LowLatencyRoutingFieldsT<ExtensionWords>::MAX_NUM_ENCODINGS;
};

// Conditional type selection based on injected define
#ifndef FABRIC_1D_PKT_HDR_EXTENSION_WORDS
// Default: backward compatibility (host-side compilation or no define set)
using LowLatencyPacketHeader = LowLatencyPacketHeaderT<1>;  // 64B, 32-hop
using LowLatencyRoutingFields = LowLatencyRoutingFieldsT<1>;
#else
// Device-side: use injected define to select appropriate template instantiation
using LowLatencyPacketHeader = LowLatencyPacketHeaderT<FABRIC_1D_PKT_HDR_EXTENSION_WORDS>;
using LowLatencyRoutingFields = LowLatencyRoutingFieldsT<FABRIC_1D_PKT_HDR_EXTENSION_WORDS>;
#endif

// Reserved 2D routing word. Indexed action-map routing consumes route_buffer instead; this type remains only to
// preserve the packet layout and the shared ROUTING_FIELDS_TYPE plumbing.
struct LowLatencyMeshRoutingFields {
    uint32_t value;
};
static_assert(sizeof(LowLatencyMeshRoutingFields) == sizeof(uint32_t));

// The domain exit a packet into another domain leaves by, as its sender chose it: the exit chip and the direction bit
// of its inter-domain link there (0: not such a packet). Its domain's meshes route it to that chip, since its
// destination numbers a chip of the other domain.
struct InterDomainExit {
    uint16_t mesh_id;
    uint8_t chip_id;
    uint8_t action;
} __attribute__((packed));
static_assert(sizeof(InterDomainExit) == sizeof(uint32_t));

// Primary template for 2D routing headers with variable route buffer size
template <int RouteBufferSize = FabricHeaderConfig::MESH_ROUTE_BUFFER_SIZE>
struct HybridMeshPacketHeaderT : PacketHeaderBase<HybridMeshPacketHeaderT<RouteBufferSize>> {
    union {
        LowLatencyMeshRoutingFields routing_fields;  // reserved in 2D, 0
        InterDomainExit inter_domain_exit;
    };
    uint8_t route_buffer[RouteBufferSize];
    union {
        struct {
            uint16_t dst_start_chip_id;
            uint16_t dst_start_mesh_id;
        };
        uint32_t dst_start_node_id;  // Used for efficiently writing the dst info
    };
    union {
        uint16_t mcast_params[4];  // Array representing the hops in each direction
        uint64_t mcast_params_64;  // Used for efficiently writing to the mcast_params array
    };

    // Type alias for Sparse Multicast Routing Command Header
    // NOTE: Sparse multicast is not currently supported for 2D routing, tracked in issue #35604
    using SPARSE_MCAST_ROUTING_CMD_HDR_TYPE =
        SparseMulticastRoutingCommandHeader<HybridMeshPacketHeaderT<RouteBufferSize>>;

    void to_chip_unicast_impl(uint8_t distance_in_hops) {}
    void to_chip_multicast_impl(const MulticastRoutingCommandHeader& chip_multicast_command_header) {}
    void to_chip_sparse_multicast_impl(const SPARSE_MCAST_ROUTING_CMD_HDR_TYPE& chip_sparse_multicast_command_header) {
#if defined(KERNEL_BUILD) || defined(FW_BUILD)
        // Sparse multicast is not supported for 2D routing, tracked in issue #35604
        ASSERT(false);
#else
        TT_THROW("Calling to_chip_sparse_multicast from host is unsupported");
#endif
    }

    void to_chip_unicast_impl(uint8_t distance_in_hops) volatile {}
    void to_chip_multicast_impl(const MulticastRoutingCommandHeader& chip_multicast_command_header) volatile {}
    void to_chip_sparse_multicast_impl(
        const SPARSE_MCAST_ROUTING_CMD_HDR_TYPE& chip_sparse_multicast_command_header) volatile {
#if defined(KERNEL_BUILD) || defined(FW_BUILD)
        // Sparse multicast is not supported for 2D routing, tracked in issue #35604
        ASSERT(false);
#else
        TT_THROW("Calling to_chip_sparse_multicast from host is unsupported");
#endif
    }

} __attribute__((packed, aligned(16)));

// Validate expected sizes for max-capacity tiers only (one per header size)
// Base size = 60 B (command_fields:40 + payload_size:2 + noc_send_type:1 + src_ch_id:1 +
//              routing_fields:4 + dst_start:4 + mcast_params:8)
//
// routing_fields is a reserved 4 B compatibility word. Reclaim it once the shared 1D/2D type plumbing is split.
// The 60 B base plus the maximum 68 B action map fills a 128 B header exactly.
static_assert(sizeof(HybridMeshPacketHeaderT<20>) == 80, "20B buffer must result in 80B header (max capacity)");
static_assert(sizeof(HybridMeshPacketHeaderT<36>) == 96, "36B buffer must result in 96B header (max capacity)");
static_assert(sizeof(HybridMeshPacketHeaderT<52>) == 112, "52B buffer must result in 112B header (max capacity)");
static_assert(sizeof(HybridMeshPacketHeaderT<68>) == 128, "68B buffer must fill the 128B header");

// Used to get the maximum number of hops that this packet header can support
template <int RouteBufferSize>
struct get_max_num_hops<HybridMeshPacketHeaderT<RouteBufferSize>> {
    // Retains the legacy trait name; 2D route-buffer entries are action-map bytes.
    static constexpr uint32_t value = static_cast<uint32_t>(RouteBufferSize);
};

using HybridMeshPacketHeader = HybridMeshPacketHeaderT<>;
static_assert(sizeof(HybridMeshPacketHeader) <= 128, "Configured 2D packet header exceeds the 128B allocation");

struct UDMHybridMeshPacketHeader : public HybridMeshPacketHeader {
    UDMControlFields udm_control;

    // Override to return correct size for UDMHybridMeshPacketHeader
    size_t get_payload_size_including_header() volatile const {
        return get_payload_size_excluding_header() + sizeof(UDMHybridMeshPacketHeader);
    }
} __attribute__((packed, aligned(16)));
static_assert(
    sizeof(UDMHybridMeshPacketHeader) == sizeof(HybridMeshPacketHeader) + sizeof(UDMControlFields),
    "UDMHybridMeshPacketHeader size must equal base + UDMControlFields");
// NOLINTEND(cppcoreguidelines-pro-type-member-init,hicpp-member-init)

// TODO: When we remove the 32B padding requirement, reduce to 16B size check
static_assert(sizeof(PacketHeader) == 64, "sizeof(PacketHeader) is not equal to 64B");

// Used to get the maximum number of hops that this packet header can support
template <>
struct get_max_num_hops<UDMHybridMeshPacketHeader> {
    static constexpr uint32_t value = get_max_num_hops<HybridMeshPacketHeader>::value;
};

// All-to-all packet header for topologies where every device is reachable in one NoC hop
// (e.g., Horizon AXI crossbar). There are no routers and no routing buffers; every send
// goes directly over the NoC. This header stores only the state needed by the stateful APIs:
//   - linear API: num_hops (always 1; kept for API symmetry, not consumed by any router)
//   - mesh API:   dst_start_chip_id / dst_start_mesh_id (destination device for a2a lookup)
// A kernel includes exactly one of the linear or mesh API headers, so the union members
// are mutually exclusive by construction.
// NOLINTBEGIN(cppcoreguidelines-pro-type-member-init,hicpp-member-init)
struct AllToAllPacketHeader : public PacketHeaderBase<AllToAllPacketHeader> {
    union {
        uint32_t num_hops;  // linear API set_state
        struct {
            uint16_t dst_start_chip_id;  // mesh API set_state: destination device id
            uint16_t dst_start_mesh_id;  // mesh API set_state: destination mesh id
        };
        uint32_t dst_start_node_id;  // efficient 32-bit write of chip+mesh ids
    };

    using SPARSE_MCAST_ROUTING_CMD_HDR_TYPE = SparseMulticastRoutingCommandHeader<AllToAllPacketHeader>;

    void to_chip_unicast_impl(uint8_t distance_in_hops) { num_hops = distance_in_hops; }
    void to_chip_unicast_impl(uint8_t distance_in_hops) volatile { num_hops = distance_in_hops; }
    void to_chip_multicast_impl(const MulticastRoutingCommandHeader& chip_multicast_command_header) {}
    void to_chip_multicast_impl(const MulticastRoutingCommandHeader& chip_multicast_command_header) volatile {}
    void to_chip_sparse_multicast_impl(const SPARSE_MCAST_ROUTING_CMD_HDR_TYPE& chip_sparse_multicast_command_header) {
#if defined(KERNEL_BUILD) || defined(FW_BUILD)
        ASSERT(false);
#else
        TT_THROW("Calling to_chip_sparse_multicast from host is unsupported");
#endif
    }
    void to_chip_sparse_multicast_impl(
        const SPARSE_MCAST_ROUTING_CMD_HDR_TYPE& chip_sparse_multicast_command_header) volatile {
#if defined(KERNEL_BUILD) || defined(FW_BUILD)
        ASSERT(false);
#else
        TT_THROW("Calling to_chip_sparse_multicast from host is unsupported");
#endif
    }
} __attribute__((packed, aligned(16)));
// NOLINTEND(cppcoreguidelines-pro-type-member-init,hicpp-member-init)

template <>
struct get_max_num_hops<AllToAllPacketHeader> {
    static constexpr uint32_t value = 1;
};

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

#define STRINGIFY(x) #x
#define TOSTRING(x) STRINGIFY(x)

#if (defined(KERNEL_BUILD) || defined(FW_BUILD)) && defined(ARCH_QUASAR) && defined(IP_VARIANT_SATURN)
// Quasar Saturn: a worker publishes the header-only 64 B SaturnPacketHeader to the fabric router on its module's DE
// core. Nothing forwards (AllToAll), so there are no routing fields and ROUTING_MODE does not apply.
#define PACKET_HEADER_TYPE tt::tt_fabric::SaturnPacketHeader
#elif !defined(ROUTING_MODE)
#define PACKET_HEADER_TYPE tt::tt_fabric::LowLatencyPacketHeader
#define ROUTING_FIELDS_TYPE tt::tt_fabric::LowLatencyRoutingFields
#else

// Check if UDM_MODE is defined
#ifdef UDM_MODE

#if (                                                                \
    ((ROUTING_MODE & (ROUTING_MODE_1D | ROUTING_MODE_LINE)) != 0) || \
    ((ROUTING_MODE & (ROUTING_MODE_1D | ROUTING_MODE_RING)) != 0) || \
    ((ROUTING_MODE & (ROUTING_MODE_1D | ROUTING_MODE_NEIGHBOR_EXCHANGE)) != 0))
// 1D routing with UDM is not supported
static_assert(false, "UDM mode does not support 1D routing - use 2D routing instead");

#elif (                                                              \
    ((ROUTING_MODE & (ROUTING_MODE_2D | ROUTING_MODE_MESH)) != 0) || \
    ((ROUTING_MODE & (ROUTING_MODE_2D | ROUTING_MODE_TORUS)) != 0))
// 2D routing with UDM
#if defined(FABRIC_EXPRESS_ENABLED)
// Express routing (on either axis) with UDM is not supported.
//
// UDM records the source's first-hop direction in the packet (udm_control.initial_direction) and uses
// it to pick a downstream mux. The mux fabric is cardinal-only by construction --
// NUM_DOWNSTREAM_MUX_CONNECTIONS is 3 ("all directions except self"), and the tensix builder skips Z
// outright ("Skip Z direction - it's for 3D routing") -- so there is no Z mux to hand a packet to.
// On an express mesh a first hop is often a chord, which would land in the zero-filled Z column of
// direction_to_mux_index_map and be forwarded to mux 0: the wrong mux, silently.
//
// Supporting it means allocating a Z mux and widening NUM_DOWNSTREAM_MUX_CONNECTIONS to 4, which is a
// tensix/mux builder change. Until then the combination is refused here rather than misrouting.
static_assert(false, "UDM mode does not support express routing - the mux fabric is cardinal-only");
#endif
#if (ROUTING_MODE & ROUTING_MODE_LOW_LATENCY) != 0
#define PACKET_HEADER_TYPE tt::tt_fabric::UDMHybridMeshPacketHeader
#define ROUTING_FIELDS_TYPE tt::tt_fabric::LowLatencyMeshRoutingFields
#else
static_assert(false, "UDM mode requires LOW_LATENCY routing for 2D fabric");
#endif

#else
static_assert(false, "non supported ROUTING_MODE with UDM: " TOSTRING(ROUTING_MODE));
#endif

#else  // UDM_MODE not defined - use default non-UDM headers

#if ((ROUTING_MODE & (ROUTING_MODE_1D | ROUTING_MODE_ALL_TO_ALL)) != 0)
// All-to-all: every device is 1 hop away; no routing buffers needed.
// Use AllToAllPacketHeader which carries state for both stateful linear and mesh APIs.
#define PACKET_HEADER_TYPE tt::tt_fabric::AllToAllPacketHeader
#define ROUTING_FIELDS_TYPE tt::tt_fabric::LowLatencyRoutingFields
#elif (                                                              \
    ((ROUTING_MODE & (ROUTING_MODE_1D | ROUTING_MODE_LINE)) != 0) || \
    ((ROUTING_MODE & (ROUTING_MODE_1D | ROUTING_MODE_RING)) != 0))
#if ((ROUTING_MODE & ROUTING_MODE_LOW_LATENCY)) != 0
#define PACKET_HEADER_TYPE tt::tt_fabric::LowLatencyPacketHeader
#define ROUTING_FIELDS_TYPE tt::tt_fabric::LowLatencyRoutingFields

#else
#define PACKET_HEADER_TYPE tt::tt_fabric::PacketHeader
#define ROUTING_FIELDS_TYPE tt::tt_fabric::RoutingFields
#endif

#elif (                                                              \
    ((ROUTING_MODE & (ROUTING_MODE_2D | ROUTING_MODE_MESH)) != 0) || \
    ((ROUTING_MODE & (ROUTING_MODE_2D | ROUTING_MODE_TORUS)) != 0))
#if (ROUTING_MODE & ROUTING_MODE_LOW_LATENCY) != 0
#define PACKET_HEADER_TYPE tt::tt_fabric::HybridMeshPacketHeader
#define ROUTING_FIELDS_TYPE tt::tt_fabric::LowLatencyMeshRoutingFields
#else
#define PACKET_HEADER_TYPE packet_header_t
#endif
#else
static_assert(false, "non supported ROUTING_MODE: " TOSTRING(ROUTING_MODE));
#endif

#endif  // UDM_MODE

#endif  // ROUTING_MODE

}  // namespace tt::tt_fabric

#pragma GCC diagnostic pop
// NOLINTEND(misc-unused-parameters)
