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

// Where in the packet's map of `map_bytes` (at least 2) bytes the last store that writes it starts, for
// copy_2d_map_to_l1 and L1WordWriter alike: the last whole word, or the last store of store_last_bytes. Always even.
constexpr std::uint32_t last_map_store_offset(std::uint32_t map_bytes) {
    return map_bytes % sizeof(std::uint32_t) == 0 ? map_bytes - sizeof(std::uint32_t) : (map_bytes - 1) & ~1u;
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

// Writes a byte sequence to word-aligned L1, from its start. Every store is a whole aligned word except for the
// sequence's last 1-3 bytes, which take a halfword and/or byte store, so the bytes after the sequence keep their
// values.
//
// Bytes are appended four at a time, as a word with the earliest byte in the low bits. While the bytes stored so far
// fill whole words, each appended word is stored as it is. Otherwise the 1-3 bytes still pending from earlier appends
// fill the low end of the next stored word, the appended word fills the rest, and its top bytes become the pending
// ones. With two bytes pending (words drawn high byte first):
//
//     pending  . . b a                        stored   d c b a    pending | word << 16
//     word     f e d c       ->               pending  . . f e    word >> 16
class L1WordWriter {
public:
    explicit FORCE_INLINE L1WordWriter(volatile tt_l1_ptr std::uint8_t* start) :
        next_(reinterpret_cast<volatile tt_l1_ptr std::uint32_t*>(start)) {
        ASSERT(reinterpret_cast<std::uintptr_t>(start) % BYTES_PER_WORD == 0);
    }

    // Appends `count` bytes, given four at a time: words(i) holds bytes 4i..4i+3. When `count` is not a multiple of
    // four, the last word's bytes past `count` are dropped. More bytes follow: append_last ends the sequence.
    template <typename Words>
    FORCE_INLINE void append(std::uint32_t count, const Words& words) {
        append_whole_words(count / BYTES_PER_WORD, words);
        const std::uint32_t tail_bytes = count % BYTES_PER_WORD;
        if (tail_bytes != 0) {
            append_partial_word(low_bytes(words(count / BYTES_PER_WORD), tail_bytes), tail_bytes);
        }
    }

    // Appends the sequence's last `count` bytes as append does, then stores the bytes still pending.
    template <typename Words>
    FORCE_INLINE void append_last(std::uint32_t count, const Words& words) {
        append_whole_words(count / BYTES_PER_WORD, words);
        const std::uint32_t tail_bytes = count % BYTES_PER_WORD;
        if (tail_bytes != 0) {
            // The dropped bytes need no clearing: no bytes follow them, and the final store leaves them out.
            append_partial_word(words(count / BYTES_PER_WORD), tail_bytes);
        }
        store_last_bytes(reinterpret_cast<volatile tt_l1_ptr std::uint8_t*>(next_), pending_, pending_bytes_);
    }

private:
    static constexpr std::uint32_t BYTES_PER_WORD = sizeof(std::uint32_t);
    static constexpr std::uint32_t BITS_PER_BYTE = 8;
    static constexpr std::uint32_t BITS_PER_WORD = BYTES_PER_WORD * BITS_PER_BYTE;

    // `word` with all but its low `count` (1-3) bytes cleared.
    static FORCE_INLINE std::uint32_t low_bytes(std::uint32_t word, std::uint32_t count) {
        return word & ((1u << (count * BITS_PER_BYTE)) - 1u);
    }

    // Appends the 4 * count bytes of words(0) to words(count - 1).
    template <typename Words>
    FORCE_INLINE void append_whole_words(std::uint32_t count, const Words& words) {
        if (pending_bytes_ == 0) {
            for (std::uint32_t i = 0; i < count; ++i) {
                *next_++ = words(i);
            }
        } else {
            const std::uint32_t shift = pending_bytes_ * BITS_PER_BYTE;  // 8..24, so both shifts below are in range
            for (std::uint32_t i = 0; i < count; ++i) {
                const std::uint32_t word = words(i);
                *next_++ = pending_ | word << shift;
                pending_ = word >> (BITS_PER_WORD - shift);
            }
        }
    }

    // Appends the low `count` (1-3) bytes of `word`. Unless no bytes follow, its other bytes must be zero.
    FORCE_INLINE void append_partial_word(std::uint32_t word, std::uint32_t count) {
        const std::uint32_t shift = pending_bytes_ * BITS_PER_BYTE;
        pending_ |= word << shift;
        pending_bytes_ += count;
        if (pending_bytes_ >= BYTES_PER_WORD) {  // only with bytes pending before, so shift is 8..24
            *next_++ = pending_;
            pending_ = word >> (BITS_PER_WORD - shift);
            pending_bytes_ -= BYTES_PER_WORD;
        }
    }

    volatile tt_l1_ptr std::uint32_t* next_;  // the next L1 word to store
    std::uint32_t pending_ = 0;               // appended bytes not yet stored, earliest in the low byte
    std::uint32_t pending_bytes_ = 0;         // how many bytes are pending: 0-3
};

}  // namespace route_2d_detail

// Writes destination dst_dev_id's route into the packet: the actions of its Y row in route_buffer[0, Y) and of its X
// row in route_buffer[Y, Y+X), one byte per coordinate, with LOCAL_DELIVER added at the destination's X coordinate. A
// zero Y action hands decode to X. Bytes from Y+X on are not written. Shared by worker unicast setup and the intermesh
// landing.
inline void widen_2d_route_to_chip(
    volatile tt_l1_ptr HybridMeshPacketHeader* packet_header,
    const std::uint8_t* route_table,
    uint16_t dst_dev_id,
    uint8_t mesh_y_size,
    uint8_t mesh_x_size) {
    ASSERT(dst_dev_id < (uint32_t)mesh_y_size * mesh_x_size);
    ASSERT((uint32_t)mesh_y_size + mesh_x_size <= sizeof(packet_header->route_buffer));
    static_assert(Routing2DCodec::ACTIONS_PER_BYTE == sizeof(std::uint32_t), "a packed row byte widens to one word");

    const std::uint32_t y_size = mesh_y_size;
    const std::uint32_t x_size = mesh_x_size;
    const std::uint32_t dst_y = dst_dev_id / x_size;
    const std::uint32_t dst_x = dst_dev_id % x_size;
    const std::uint8_t* y_row = Routing2DCodec::y_row(route_table, y_size, dst_y);
    const std::uint8_t* x_row = Routing2DCodec::x_row(route_table, y_size, x_size, dst_x);
    // Read before any store below: this L1 load then overlaps the Y row's instead of waiting behind the Y map's stores.
    const std::uint8_t x_first = x_row[0];

    // What the map holds, four actions at a time: packed row byte i holds the codes of coordinates 4i..4i+3 and widens
    // to their four action bytes, coordinate 4i in the low byte. So dst_x's action, which also gets LOCAL_DELIVER, is
    // byte dst_x % 4 of X word dst_x / 4.
    const auto y_actions = [y_row](std::uint32_t i) __attribute__((always_inline)) {
        return Fabric2DRoutingConfig::widen_packed_byte(Fabric2DAxis::Y, y_row[i]);
    };
    const std::uint32_t deliver_word = dst_x / Routing2DCodec::ACTIONS_PER_BYTE;
    const std::uint32_t deliver = std::uint32_t{Routing2DCodec::ACTION_LOCAL_DELIVER}
                                  << (8 * (dst_x % Routing2DCodec::ACTIONS_PER_BYTE));
    const auto x_actions = [x_row, x_first, deliver_word, deliver](std::uint32_t i) __attribute__((always_inline)) {
        const std::uint32_t actions =
            Fabric2DRoutingConfig::widen_packed_byte(Fabric2DAxis::X, i == 0 ? x_first : x_row[i]);
        return i == deliver_word ? actions | deliver : actions;
    };

    // How it is stored: Y's actions, then X's, in whole words from the start of the word-aligned route_buffer.
    route_2d_detail::L1WordWriter route_buffer(packet_header->route_buffer);
    route_buffer.append(y_size, y_actions);
    route_buffer.append_last(x_size, x_actions);
}

}  // namespace tt::tt_fabric
