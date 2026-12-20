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

// Copies the contiguous [Y | X] action map to the packet after encoding is complete. Full words use
// the naturally aligned route_buffer base; exact halfword/byte tails avoid touching following fields.
FORCE_INLINE void copy_2d_map_to_l1(
    volatile tt_l1_ptr std::uint8_t* output, const std::uint32_t* input_words, std::uint32_t map_bytes) {
    auto* output_words = reinterpret_cast<volatile tt_l1_ptr std::uint32_t*>(output);
    const std::uint32_t full_words = map_bytes / sizeof(std::uint32_t);
    for (std::uint32_t i = 0; i < full_words; ++i) {
        output_words[i] = input_words[i];
    }

    const std::uint32_t tail_bytes = map_bytes % sizeof(std::uint32_t);
    if (tail_bytes != 0) {
        std::uint32_t tail = input_words[full_words];
        volatile tt_l1_ptr std::uint8_t* output_tail = output + full_words * sizeof(std::uint32_t);
        if (tail_bytes >= sizeof(std::uint16_t)) {
            *reinterpret_cast<volatile tt_l1_ptr std::uint16_t*>(output_tail) = static_cast<std::uint16_t>(tail);
            output_tail += sizeof(std::uint16_t);
            tail >>= sizeof(std::uint16_t) * 8;
        }
        if (tail_bytes & 1u) {
            *output_tail = static_cast<std::uint8_t>(tail);
        }
    }
}

// A packed route-table byte holds four 2-bit next-hop codes, entry 0 in the low bits. The two helpers below turn
// one into the entries' four one-hot action bytes, as one little-endian word (byte lane i = entry i), with a fixed
// handful of ALU operations: no per-code branch or table lookup.

// Spreads the four codes to the low two bits of the four byte lanes.
constexpr FORCE_INLINE std::uint32_t spread_packed_codes(std::uint32_t packed) {
    return (packed | (packed << 6) | (packed << 12) | (packed << 18)) & 0x03030303u;
}

// Fabric2DRoutingConfig::widen on all four lanes of spread codes at once: Z only on the axis that carries chords
// in this build. The static_assert below checks every packed byte against widen itself.
template <Fabric2DAxis Axis>
constexpr FORCE_INLINE std::uint32_t widen_codes(std::uint32_t codes) {
    constexpr std::uint32_t LANE_BIT0 = 0x01010101u;
    // Lanes holding CODE_Z (both bits set), as the lane's bit 0.
    const std::uint32_t z = codes & (codes >> 1) & LANE_BIT0;
    // With those lanes cleared, every lane holds STOP (0), DECREASING (1) or INCREASING (2).
    const std::uint32_t cardinal = codes ^ (z | (z << 1));
    // Y: DECREASING -> NORTH (bit 2), INCREASING -> SOUTH (bit 3): the code moves up two bits.
    // X: DECREASING -> WEST (bit 1), INCREASING -> EAST (bit 0): the code's two bits swap.
    std::uint32_t widened =
        Axis == Fabric2DAxis::Y ? cardinal << 2 : ((cardinal << 1) | (cardinal >> 1)) & (LANE_BIT0 * 3);
    if constexpr (Fabric2DRoutingConfig::express_on(Axis)) {
        widened |= z << 4;  // ACTION_Z
    }
    return widened;
}

template <Fabric2DAxis Axis>
constexpr bool widen_codes_matches_widen() {
    for (std::uint32_t packed = 0; packed < 256; ++packed) {
        const std::uint32_t widened = widen_codes<Axis>(spread_packed_codes(packed));
        for (std::uint32_t lane = 0; lane < Routing2DCodec::ACTIONS_PER_BYTE; ++lane) {
            const auto code = static_cast<std::uint8_t>((packed >> (lane * Routing2DCodec::BITS_PER_ACTION)) & 0x3u);
            if (((widened >> (lane * 8)) & 0xFFu) != Fabric2DRoutingConfig::widen(Axis, code)) {
                return false;
            }
        }
    }
    return true;
}
static_assert(
    widen_codes_matches_widen<Fabric2DAxis::Y>() && widen_codes_matches_widen<Fabric2DAxis::X>(),
    "widen_codes must widen every packed byte as Fabric2DRoutingConfig::widen does");

// Packed X byte `index` of a destination's row, widened, with LOCAL_DELIVER (`deliver`, already in its lane) added
// when it is the destination's byte.
FORCE_INLINE std::uint32_t widen_x_word(
    const std::uint8_t* x_vec, std::uint32_t index, std::uint32_t deliver_index, std::uint32_t deliver) {
    const std::uint32_t widened = widen_codes<Fabric2DAxis::X>(spread_packed_codes(x_vec[index]));
    return index == deliver_index ? widened | deliver : widened;
}

}  // namespace route_2d_detail

// Installs destination dst_dev_id's action maps from the given route table. The destination's packed
// Y row becomes route_buffer[0..Y); its packed X row becomes route_buffer[Y..Y+X). A zero Y action
// transitions decode to X, whose destination slot carries LOCAL_DELIVER. Shared by worker unicast
// setup and intermesh landing.
//
// The map goes out in word stores from the naturally aligned route_buffer base: the Y map's whole words, then the
// X map's, each joined by the 0-3 bytes before it (the Y map's tail first). The last 1-3 bytes use narrow stores,
// so the route_buffer bytes past the map keep their values.
inline void widen_2d_route_to_chip(
    volatile tt_l1_ptr HybridMeshPacketHeader* packet_header,
    const std::uint8_t* route_table,
    uint16_t dst_dev_id,
    uint8_t mesh_y_size,
    uint8_t mesh_x_size) {
    ASSERT(dst_dev_id < (uint32_t)mesh_y_size * mesh_x_size);
    ASSERT((uint32_t)mesh_y_size + mesh_x_size <= sizeof(packet_header->route_buffer));
    using route_2d_detail::spread_packed_codes;
    using route_2d_detail::widen_codes;
    using route_2d_detail::widen_x_word;
    constexpr std::uint32_t LANES = Routing2DCodec::ACTIONS_PER_BYTE;

    const std::uint32_t y_size = mesh_y_size;
    const std::uint32_t x_size = mesh_x_size;
    const std::uint32_t dst_y = dst_dev_id / x_size;
    const std::uint32_t dst_x = dst_dev_id % x_size;
    const std::uint8_t* y_vec = Routing2DCodec::y_row(route_table, y_size, dst_y);
    const std::uint8_t* x_vec = Routing2DCodec::x_row(route_table, y_size, x_size, dst_x);
    auto* out = reinterpret_cast<volatile tt_l1_ptr std::uint32_t*>(packet_header->route_buffer);

    const std::uint32_t y_words = y_size / LANES;
    for (std::uint32_t i = 0; i < y_words; ++i) {
        *out++ = widen_codes<Fabric2DAxis::Y>(spread_packed_codes(y_vec[i]));
    }
    // The bytes waiting for the next word store, carry_shift / 8 of them; the Y tail's unused lanes masked off.
    const std::uint32_t carry_shift = (y_size % LANES) * 8;
    std::uint32_t carry = 0;
    if (carry_shift != 0) {
        carry = widen_codes<Fabric2DAxis::Y>(spread_packed_codes(y_vec[y_words])) & ((1u << carry_shift) - 1u);
    }

    const std::uint32_t deliver_index = dst_x / LANES;
    const std::uint32_t deliver = std::uint32_t{Routing2DCodec::ACTION_LOCAL_DELIVER} << ((dst_x % LANES) * 8);
    const std::uint32_t x_words = x_size / LANES;
    if (carry_shift == 0) {
        for (std::uint32_t i = 0; i < x_words; ++i) {
            *out++ = widen_x_word(x_vec, i, deliver_index, deliver);
        }
    } else {
        for (std::uint32_t i = 0; i < x_words; ++i) {
            const std::uint32_t widened = widen_x_word(x_vec, i, deliver_index, deliver);
            *out++ = carry | (widened << carry_shift);
            carry = widened >> (32 - carry_shift);
        }
    }

    // The X tail's lanes join the carried bytes; lanes past the map's end are never stored.
    std::uint32_t tail_bytes = carry_shift / 8;
    const std::uint32_t x_tail = x_size % LANES;
    if (x_tail != 0) {
        const std::uint32_t widened = widen_x_word(x_vec, x_words, deliver_index, deliver);
        carry |= widened << carry_shift;
        tail_bytes += x_tail;
        if (tail_bytes >= LANES) {
            // a whole word: only when bytes were carried, so carry_shift is 8..24 here
            *out++ = carry;
            carry = widened >> (32 - carry_shift);
            tail_bytes -= LANES;
        }
    }
    auto* tail = reinterpret_cast<volatile tt_l1_ptr std::uint8_t*>(out);
    if (tail_bytes >= 2) {
        *reinterpret_cast<volatile tt_l1_ptr std::uint16_t*>(tail) = static_cast<std::uint16_t>(carry);
        tail += 2;
        carry >>= 16;
    }
    if (tail_bytes & 1u) {
        *tail = static_cast<std::uint8_t>(carry);
    }
}

}  // namespace tt::tt_fabric
