// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <type_traits>

namespace tt::tt_fabric {

// The device's view of the 1D routing-path table (fabric_msgs.h: routing_path_table_1d_t, at ROUTING_PATH_BASE_1D).
// `dim` remains for existing call sites but is constrained to 1; 2D uses route_table_2d_t.
template <uint8_t dim, bool compressed>
struct __attribute__((packed)) intra_mesh_routing_path_t {
    static_assert(dim == 1, "intra_mesh_routing_path_t is 1D only; 2D uses route_table_2d_t");

    // Compressed 1D needs no table at all: the hop count the caller passes *is* the compressed form,
    // and the routing word is generated arithmetically (decode_route_to_buffer_by_hops).
    static const uint16_t COMPRESSED_ROUTE_SIZE_1D = 0;

    static constexpr uint16_t MAX_CHIPS_LOWLAT = MAX_CHIPS_LOWLAT_1D;
    static constexpr uint16_t COMPRESSED_ROUTE_SIZE = COMPRESSED_ROUTE_SIZE_1D;
    static constexpr uint16_t UNCOMPRESSED_ROUTE_SIZE = SINGLE_ROUTE_SIZE_1D;
    static constexpr uint16_t SINGLE_ROUTE_SIZE = compressed ? COMPRESSED_ROUTE_SIZE : UNCOMPRESSED_ROUTE_SIZE;

    std::conditional_t<
        !compressed,
        std::uint8_t[MAX_CHIPS_LOWLAT * SINGLE_ROUTE_SIZE],  // raw table
        std::uint8_t[0]>                                     // compressed: no table
        paths;

    inline bool decode_route_to_buffer(
        uint16_t dst_chip_id, volatile uint8_t* out_route_buffer, bool prepend_one_hop = false) const;
};

static_assert(
    sizeof(intra_mesh_routing_path_t<1, false>) == sizeof(routing_path_table_1d_t),
    "1D uncompressed routing path must be the schema's 1024-byte table (64 entries x 16 bytes per route)");
static_assert(sizeof(intra_mesh_routing_path_t<1, true>) == 0, "1D compressed routing path must be 0 bytes");

// Device-side decoder function for 1D routing (packed paths)
template <>
inline bool intra_mesh_routing_path_t<1, false>::decode_route_to_buffer(
    uint16_t dst_chip_id, volatile uint8_t* out_route_buffer, bool prepend_one_hop) const {
    // Determine number of words based on compile-time define
    constexpr uint32_t words_per_entry = FabricHeaderConfig::LOW_LATENCY_NUM_WORDS;

    // Bounds check
    if (dst_chip_id >= MAX_CHIPS_LOWLAT) {
        // Out of bounds - zero output
        volatile uint32_t* out = reinterpret_cast<volatile uint32_t*>(out_route_buffer);
        for (uint32_t i = 0; i < words_per_entry; i++) {
            out[i] = 0;
        }
        ASSERT(false && "dst_chip_id out of bounds");
        return false;
    }

    // Read from table with correct stride
    // Host populated this with the same stride (see compressed_routing_path.cpp)
    const uint32_t* table = reinterpret_cast<const uint32_t*>(&this->paths);
    volatile uint32_t* out = reinterpret_cast<volatile uint32_t*>(out_route_buffer);

    // Copy entry (words_per_entry words)
    const uint32_t* entry = &table[dst_chip_id * words_per_entry];
    for (uint32_t i = 0; i < words_per_entry; i++) {
        out[i] = entry[i];
    }

    return true;
}

// Device-side compressed decoder function for 1D routing
template <>
inline bool intra_mesh_routing_path_t<1, true>::decode_route_to_buffer(
    uint16_t hops, volatile uint8_t* out_route_buffer, bool prepend_one_hop) const {
    return true;
}

/**
 * Device-side on-the-fly generator for 1D routing (compressed=true path - DEFAULT)
 * Generates routing pattern directly without reading from a table.
 */
inline bool decode_route_to_buffer_by_hops(uint16_t hops, volatile uint8_t* out_route_buffer) {
    // Determine number of words based on compile-time define
    constexpr uint32_t num_words = FabricHeaderConfig::LOW_LATENCY_NUM_WORDS;
    constexpr uint32_t max_hops = num_words * RoutingFieldsConstants::LowLatency::BASE_HOPS;

    // Bounds check
    if (hops >= max_hops) {
        // Zero output
        volatile uint32_t* out = reinterpret_cast<volatile uint32_t*>(out_route_buffer);
        for (uint32_t i = 0; i < num_words; i++) {
            out[i] = 0;
        }
        ASSERT(false && "Hops exceeds max supported");
        return false;
    }

    // Generate routing pattern on-the-fly using canonical encoder
    uint32_t temp_buffer[num_words];
    routing_encoding::encode_1d_unicast(hops, temp_buffer, num_words);

    // Copy to volatile output
    volatile uint32_t* out = reinterpret_cast<volatile uint32_t*>(out_route_buffer);
    for (uint32_t i = 0; i < num_words; i++) {
        out[i] = temp_buffer[i];
    }

    return true;
}

// Device-side compressed decoder function for 1D routing
inline bool decode_route_to_buffer_by_dev(uint16_t dst_chip_id, volatile uint8_t* out_route_buffer) {
    tt_l1_ptr routing_l1_info_t* routing_table = reinterpret_cast<tt_l1_ptr routing_l1_info_t*>(ROUTING_TABLE_BASE);
    uint16_t my_device_id = routing_table->my_device_id;
    uint16_t hops = my_device_id > dst_chip_id ? my_device_id - dst_chip_id : dst_chip_id - my_device_id;

    return decode_route_to_buffer_by_hops(hops, out_route_buffer);
}

}  // namespace tt::tt_fabric
