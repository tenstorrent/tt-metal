// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

#include "api/debug/assert.h"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "hostdevcommon/fabric_common.h"
#include "internal/risc_attribs.h"

namespace tt::tt_fabric {

namespace route_2d_detail {

// Device route tables place both reverse-tree regions on at least a halfword boundary. memcpy keeps
// the raw byte storage alias-safe and gives the device compiler an opportunity to fold the copy into
// one little-endian halfword load when it proves that alignment through the inlined call chain.
struct AlignedMcastTreeEdgeReader {
    static FORCE_INLINE std::uint16_t get(const std::uint8_t* region, std::uint32_t index) {
        const std::uint8_t* edge_bytes = region + index * Routing2DCodec::MCAST_TREE_EDGE_BYTES;
        std::uint16_t edge;
        __builtin_memcpy(&edge, edge_bytes, sizeof(edge));
        return edge;
    }
};

// The shared multicast encoder updates a mutable byte map, while the device commits that completed
// map to L1 in words. Word backing provides aligned source loads; only a partial final word needs
// initialization because the encoder overwrites every active byte.
template <std::size_t CapacityBytes>
class Route2DMapStaging {
public:
    static constexpr std::size_t WORD_COUNT = (CapacityBytes + sizeof(std::uint32_t) - 1) / sizeof(std::uint32_t);

    explicit FORCE_INLINE Route2DMapStaging(std::uint32_t map_bytes) {
        const std::uint32_t tail_bytes = map_bytes % sizeof(std::uint32_t);
        if (tail_bytes != 0) {
            // The chunked copy reads the tail as a full word before storing only its valid low bytes.
            words[map_bytes / sizeof(std::uint32_t)] = 0;
        }
    }

    FORCE_INLINE std::uint8_t* bytes() { return reinterpret_cast<std::uint8_t*>(words); }
    FORCE_INLINE const std::uint32_t* word_data() const { return words; }

private:
    std::uint32_t words[WORD_COUNT];
};

// Stores the low `bytes` bytes (0-3) of `value` at `out` as a halfword and then a byte, so nothing past them changes.
FORCE_INLINE void store_last_bytes(volatile tt_l1_ptr std::uint8_t* out, std::uint32_t value, std::uint32_t bytes) {
    if (bytes >= sizeof(std::uint16_t)) {
        *reinterpret_cast<volatile tt_l1_ptr std::uint16_t*>(out) = static_cast<std::uint16_t>(value);
        out += sizeof(std::uint16_t);
        value >>= sizeof(std::uint16_t) * 8;
    }
    if (bytes & 1u) {
        *out = static_cast<std::uint8_t>(value);
    }
}

// Copies the contiguous [Y | X] action map to the packet after encoding is complete. Full words use
// the naturally aligned route_buffer base; exact halfword/byte tails avoid touching following fields.
FORCE_INLINE void copy_2d_map_to_l1(
    volatile tt_l1_ptr std::uint8_t* output, const std::uint32_t* input_words, std::uint32_t map_bytes) {
    ASSERT(reinterpret_cast<std::uintptr_t>(output) % sizeof(std::uint32_t) == 0);
    auto* output_words = reinterpret_cast<volatile tt_l1_ptr std::uint32_t*>(output);
    const std::uint32_t full_words = map_bytes / sizeof(std::uint32_t);
    for (std::uint32_t i = 0; i < full_words; ++i) {
        output_words[i] = input_words[i];
    }

    const std::uint32_t tail_bytes = map_bytes % sizeof(std::uint32_t);
    if (tail_bytes != 0) {  // only then does input_words hold a last, partial word
        store_last_bytes(output + full_words * sizeof(std::uint32_t), input_words[full_words], tail_bytes);
    }
}

// The action word of X table byte i, with LOCAL_DELIVER (`deliver`, already shifted to its byte) added when byte i
// holds the destination's code.
FORCE_INLINE std::uint32_t x_actions_word(
    const std::uint8_t* x_row, std::uint32_t i, std::uint32_t dst_x_byte, std::uint32_t deliver) {
    const std::uint32_t actions = Fabric2DRoutingConfig::widen_packed_byte(Fabric2DAxis::X, x_row[i]);
    return i == dst_x_byte ? actions | deliver : actions;
}

}  // namespace route_2d_detail

// Writes destination dst_dev_id's action maps into the packet: its Y row becomes route_buffer[0..Y) and its X row
// route_buffer[Y..Y+X), with LOCAL_DELIVER in the destination's X byte. A zero Y action hands decode to X. Shared by
// worker unicast setup and the intermesh landing.
//
// Each full table byte becomes one word of four action bytes, stored whole into the word-aligned route_buffer. The X
// map can start inside the last Y word, and only the map's last 1-3 bytes use narrower stores, so the bytes after the
// map are untouched.
inline void widen_2d_route_to_chip(
    volatile tt_l1_ptr HybridMeshPacketHeader* packet_header,
    const std::uint8_t* route_table,
    uint16_t dst_dev_id,
    uint8_t mesh_y_size,
    uint8_t mesh_x_size) {
    ASSERT(dst_dev_id < (uint32_t)mesh_y_size * mesh_x_size);
    ASSERT((uint32_t)mesh_y_size + mesh_x_size <= sizeof(packet_header->route_buffer));
    ASSERT(reinterpret_cast<std::uintptr_t>(packet_header->route_buffer) % sizeof(std::uint32_t) == 0);
    using route_2d_detail::x_actions_word;

    const std::uint32_t y_size = mesh_y_size;
    const std::uint32_t x_size = mesh_x_size;
    const std::uint32_t dst_y = dst_dev_id / x_size;
    const std::uint32_t dst_x = dst_dev_id % x_size;
    const std::uint8_t* y_row = Routing2DCodec::y_row(route_table, y_size, dst_y);
    const std::uint8_t* x_row = Routing2DCodec::x_row(route_table, y_size, x_size, dst_x);
    auto* out = reinterpret_cast<volatile tt_l1_ptr std::uint32_t*>(packet_header->route_buffer);

    // Four Y coordinates occupy one packed table byte and one output word.
    const std::uint32_t y_words = y_size / Routing2DCodec::ACTIONS_PER_BYTE;
    for (std::uint32_t i = 0; i < y_words; ++i) {
        *out++ = Fabric2DRoutingConfig::widen_packed_byte(Fabric2DAxis::Y, y_row[i]);
    }

    // Throughout the X loop, pending holds exactly y_size % 4 valid low bytes.
    // The next X word fills the remaining bytes and leaves the same number pending.
    const std::uint32_t shift = (y_size % Routing2DCodec::ACTIONS_PER_BYTE) * 8;
    std::uint32_t pending = 0;
    if (shift != 0) {
        const auto actions = Fabric2DRoutingConfig::widen_packed_byte(Fabric2DAxis::Y, y_row[y_words]);
        pending = actions & ((1u << shift) - 1u);  // the Y map's last bytes; the rest of the word is padding
    }

    // Add LOCAL_DELIVER to the destination byte as we expand its word.
    const std::uint32_t dst_x_byte = dst_x / Routing2DCodec::ACTIONS_PER_BYTE;
    const std::uint32_t deliver = std::uint32_t{Routing2DCodec::ACTION_LOCAL_DELIVER}
                                  << ((dst_x % Routing2DCodec::ACTIONS_PER_BYTE) * 8);
    const std::uint32_t x_words = x_size / Routing2DCodec::ACTIONS_PER_BYTE;
    if (shift == 0) {  // X words line up with stored words (and `actions >> (32 - shift)` below needs shift != 0)
        for (std::uint32_t i = 0; i < x_words; ++i) {
            *out++ = x_actions_word(x_row, i, dst_x_byte, deliver);
        }
    } else {
        for (std::uint32_t i = 0; i < x_words; ++i) {
            const std::uint32_t actions = x_actions_word(x_row, i, dst_x_byte, deliver);
            *out++ = pending | (actions << shift);
            pending = actions >> (32 - shift);
        }
    }

    // Up to three pending bytes and three final X bytes can produce at most one full word.
    // store_last_bytes ignores any padding from the last packed X byte.
    std::uint32_t pending_bytes = shift / 8;
    const std::uint32_t x_tail_bytes = x_size % Routing2DCodec::ACTIONS_PER_BYTE;
    if (x_tail_bytes != 0) {
        const std::uint32_t actions = x_actions_word(x_row, x_words, dst_x_byte, deliver);
        pending |= actions << shift;
        pending_bytes += x_tail_bytes;
        if (pending_bytes >= sizeof(std::uint32_t)) {  // only when the Y map left bytes pending, so shift is 8..24
            *out++ = pending;
            pending = actions >> (32 - shift);
            pending_bytes -= sizeof(std::uint32_t);
        }
    }

    route_2d_detail::store_last_bytes(reinterpret_cast<volatile tt_l1_ptr std::uint8_t*>(out), pending, pending_bytes);
}

}  // namespace tt::tt_fabric
