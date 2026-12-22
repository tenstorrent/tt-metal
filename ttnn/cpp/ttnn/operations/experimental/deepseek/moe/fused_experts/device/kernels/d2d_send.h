// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/routing_plane_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/mesh/api.h"

// Sends to the receivers of a D2D socket, which share one core and, allocated in lockstep, one FIFO and
// bytes_sent address: over routes the host derived (d2d_routes) -- one multicast, or a unicast per
// receiver -- all leaving through one fabric connection. A route's runtime args are its destination
// chip and mesh, then its hops E, W, N, S (all zero: a unicast), then the direction a unicast to a chip
// of the sender's column is steered along it (kD2DNoSteer: the routing table's way).

constexpr uint32_t kD2DRouteArgs = 7;
constexpr uint32_t kD2DNoSteer = 0xFF;

struct D2DRoute {
    uint8_t dst_chip;
    uint16_t dst_mesh;
    tt::tt_fabric::mesh::experimental::MeshMcastRange range;
    bool multicast;
    uint8_t steer;
    uint8_t conn;  // the route's own connection + 1 (the steering word's bits 8-15), or 0: the caller's
};

// Rewrites a unicast header's row map so that every row but the destination's forwards it in the route's
// steering direction; at the destination's row the column map delivers it, as the table had it.
//
// kD2DSpineTeeth in the steering byte (its low bits the spine's direction): a spine that lands only at its end. The
// rows it crosses forward it without delivering, and the destination's row delivers it at the destination and over
// the route's E and W hops either side of it (each chip of that run forwarding it on outward), through the column
// map, which only that row reads (the routers facing E or W read nothing else; those facing N or S read it when the
// row's byte is zero).
constexpr uint8_t kD2DSpineTeeth = 0x10;
// kD2DColTeeth (its low bits the spine's N or S direction): down the sender's column to the destination's row,
// delivering nowhere on the way; each chip the spine reaches sends a tooth along its row (E or W, toward the
// destination's column), which only that column delivers. A router reads its row's byte, or its column's when that is
// zero; the routers facing E or W read only the column's. So the spine's rows hold the spine step and the tooth (the
// sender's row the spine step alone), and the column map forwards the teeth across and delivers at the destination's
// column; only the spine's and the teeth's chips ever see either.
constexpr uint8_t kD2DColTeeth = 0x40;
inline void steer_d2d_unicast(volatile tt_l1_ptr PACKET_HEADER_TYPE* header, const D2DRoute& route) {
    const auto* routing_table = reinterpret_cast<tt_l1_ptr routing_l1_info_t*>(ROUTING_TABLE_BASE);
    const uint32_t rows = routing_table->mesh_y_size;
    const uint32_t cols = routing_table->mesh_x_size;
    const uint32_t dst_row = route.dst_chip / cols;
    const uint8_t dir = route.steer & 0x0Fu;
    if ((route.steer & kD2DColTeeth) != 0u) {
        constexpr uint8_t kEast = 1u << 0;
        constexpr uint8_t kWest = 1u << 1;
        constexpr uint8_t kLocal = 1u << 5;
        const uint32_t my_row = routing_table->my_mesh_coord_y;
        const uint32_t my_col = routing_table->my_mesh_coord_x;
        const uint32_t c0 = route.dst_chip % cols;
        const uint8_t spine = static_cast<uint8_t>(1u << dir);
        const uint8_t tooth = c0 > my_col ? kEast : kWest;
        const bool north = dir == 2u;  // eth_chan_directions::NORTH
        for (uint32_t r = 0; r < rows; ++r) {
            uint8_t action = 0;
            if (r == my_row) {
                action = spine;
            } else if (north && r >= dst_row && r < my_row) {
                action = static_cast<uint8_t>((r > dst_row ? spine : 0u) | tooth);
            } else if (!north && r > my_row && r <= dst_row) {
                action = static_cast<uint8_t>((r < dst_row ? spine : 0u) | tooth);
            }
            header->route_buffer[r] = action;
        }
        for (uint32_t x = 0; x < cols; ++x) {
            uint8_t action = 0;
            if (x == c0) {
                action = kLocal;
            } else if ((x > my_col && x < c0) || (x < my_col && x > c0)) {
                action = tooth;
            }
            header->route_buffer[rows + x] = action;
        }
        return;
    }
    for (uint32_t r = 0; r < rows; ++r) {
        header->route_buffer[r] = r == dst_row ? 0 : static_cast<uint8_t>(1u << dir);
    }
    if ((route.steer & kD2DSpineTeeth) != 0u) {
        constexpr uint8_t kEast = 1u << 0;
        constexpr uint8_t kWest = 1u << 1;
        constexpr uint8_t kLocal = 1u << 5;
        const uint32_t c0 = route.dst_chip % cols;
        const uint32_t e = route.range.e;
        const uint32_t w = route.range.w;
        for (uint32_t x = 0; x < cols; ++x) {
            uint8_t action = 0;
            if (x == c0) {
                action = kLocal | (e > 0u ? kEast : 0u) | (w > 0u ? kWest : 0u);
            } else if (x > c0 && x <= c0 + e) {
                action = kLocal | (x < c0 + e ? kEast : 0u);
            } else if (x < c0 && x + w >= c0) {
                action = kLocal | (x + w > c0 ? kWest : 0u);
            }
            header->route_buffer[rows + x] = action;
        }
    }
}

inline D2DRoute read_d2d_route(size_t& arg_idx) {
    D2DRoute route;
    route.dst_chip = get_arg_val<uint32_t>(arg_idx++);
    route.dst_mesh = get_arg_val<uint32_t>(arg_idx++);
    const uint8_t e = get_arg_val<uint32_t>(arg_idx++);
    const uint8_t w = get_arg_val<uint32_t>(arg_idx++);
    const uint8_t n = get_arg_val<uint32_t>(arg_idx++);
    const uint8_t s = get_arg_val<uint32_t>(arg_idx++);
    route.range = tt::tt_fabric::mesh::experimental::MeshMcastRange{e, w, n, s};
    const uint32_t steer_word = get_arg_val<uint32_t>(arg_idx++);
    route.steer = steer_word & 0xFFu;
    route.conn = (steer_word >> 8) & 0xFFu;
    // A spine-teeth route's hops are its teeth: it goes out as a steered unicast.
    route.multicast = (e | w | n | s) != 0 && route.steer == kD2DNoSteer;
    return route;
}

// `size` bytes from `src` to `dst` on core (x, y) of the route's chips, in packets of at most
// max_payload bytes.
template <uint32_t max_payload, typename Sender>
void d2d_send(
    Sender* sender,
    volatile tt_l1_ptr PACKET_HEADER_TYPE* header,
    const D2DRoute& route,
    uint32_t src,
    uint32_t size,
    uint32_t x,
    uint32_t y,
    uint32_t dst) {
    namespace fabric_api = tt::tt_fabric::mesh::experimental;
    using tt::tt_fabric::common::experimental::UnicastWriteUpdateMask;
    for (uint32_t left = size; left > 0;) {
        const uint32_t chunk = left > max_payload ? max_payload : left;
        const tt::tt_fabric::NocUnicastCommandHeader cmd{safe_get_noc_addr(x, y, dst, 0)};
        if (route.multicast) {
            fabric_api::fabric_multicast_noc_unicast_write_set_state<UnicastWriteUpdateMask::All>(
                header, route.dst_chip, route.dst_mesh, route.range, cmd, chunk);
        } else {
            fabric_api::fabric_unicast_noc_unicast_write_set_state<UnicastWriteUpdateMask::All>(
                header, route.dst_chip, route.dst_mesh, cmd, chunk);
            if (route.steer != kD2DNoSteer) {
                steer_d2d_unicast(header, route);
            }
        }
        // Order header L1 stores and the EDM slot's L1 writes before the EDM stream-register credit on
        // write_at_cmd_buf.
        asm volatile("fence" ::: "memory");
        sender->wait_for_empty_write_slot();
        sender->send_payload_without_header_non_blocking_from_address(src, chunk);
        sender->send_payload_blocking_from_address(reinterpret_cast<uint32_t>(header), sizeof(PACKET_HEADER_TYPE));
        src += chunk;
        dst += chunk;
        left -= chunk;
    }
}

// The word `value` to `addr` on core (x, y) of the route's chips.
template <typename Sender>
void d2d_send_word(
    Sender* sender,
    volatile tt_l1_ptr PACKET_HEADER_TYPE* header,
    const D2DRoute& route,
    uint32_t x,
    uint32_t y,
    uint32_t addr,
    uint32_t value) {
    namespace fabric_api = tt::tt_fabric::mesh::experimental;
    using tt::tt_fabric::common::experimental::UnicastInlineWriteUpdateMask;
    const tt::tt_fabric::NocUnicastInlineWriteCommandHeader cmd{safe_get_noc_addr(x, y, addr, 0), value};
    if (route.multicast) {
        fabric_api::fabric_multicast_noc_unicast_inline_write_set_state<UnicastInlineWriteUpdateMask::All>(
            header, route.dst_chip, route.dst_mesh, route.range, cmd);
    } else {
        fabric_api::fabric_unicast_noc_unicast_inline_write_set_state<UnicastInlineWriteUpdateMask::All>(
            header, route.dst_chip, route.dst_mesh, cmd);
        if (route.steer != kD2DNoSteer) {
            steer_d2d_unicast(header, route);
        }
    }
    asm volatile("fence" ::: "memory");
    sender->wait_for_empty_write_slot();
    sender->send_payload_blocking_from_address(reinterpret_cast<uint32_t>(header), sizeof(PACKET_HEADER_TYPE));
}

// A ring of packet headers, so a burst of packets does not wait for each one to leave L1 before building the
// next: a header is rewritten only after the ring wraps, behind one flush for the whole ring.
template <uint32_t N>
struct D2DHeaderRing {
    volatile tt_l1_ptr PACKET_HEADER_TYPE* headers[N];
    uint32_t next = 0;

    void init() {
        for (uint32_t i = 0; i < N; ++i) {
            headers[i] = PacketHeaderPool::allocate_header();
        }
    }
    // Before a burst: every header of the previous one has left.
    void reset() {
        noc_async_writes_flushed();
        next = 0;
    }
    volatile tt_l1_ptr PACKET_HEADER_TYPE* take() {
        if (next == N) {
            noc_async_writes_flushed();
            next = 0;
        }
        return headers[next++];
    }
};

// `size` bytes from `src` to `dst` on core (x, y) of the route's chips, then +`inc` on `flag` there: the last
// chunk carries the increment as one fused packet, issued after its write by the destination router, so the
// flag counts only once every byte has landed (the route's packets, and a packet's write and increment, arrive
// in order). Each packet takes its own
// header from `ring`, so the burst's packets are issued back to back.
template <uint32_t max_payload, uint32_t N, typename Sender>
void d2d_send_flagged(
    Sender* sender,
    D2DHeaderRing<N>& ring,
    const D2DRoute& route,
    uint32_t src,
    uint32_t size,
    uint32_t x,
    uint32_t y,
    uint32_t dst,
    uint32_t flag,
    uint32_t inc = 1) {
    namespace fabric_api = tt::tt_fabric::mesh::experimental;
    using tt::tt_fabric::common::experimental::UnicastFusedAtomicIncUpdateMask;
    using tt::tt_fabric::common::experimental::UnicastWriteUpdateMask;
    for (uint32_t left = size; left > 0;) {
        const uint32_t chunk = left > max_payload ? max_payload : left;
        auto* header = ring.take();
        if (chunk == left) {
            // Flush at the destination router: local writes and atomics leave the router on separate command
            // buffers, so without a flush the increment can overtake this packet's (or an earlier chunk's) write.
            const tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader cmd{
                safe_get_noc_addr(x, y, dst, 0), safe_get_noc_addr(x, y, flag, 0), inc, true /*flush*/};
            if (route.multicast) {
                fabric_api::fabric_multicast_noc_fused_unicast_with_atomic_inc_set_state<
                    UnicastFusedAtomicIncUpdateMask::All>(
                    header, route.dst_chip, route.dst_mesh, route.range, cmd, chunk);
            } else {
                fabric_api::fabric_unicast_noc_fused_unicast_with_atomic_inc_set_state<
                    UnicastFusedAtomicIncUpdateMask::All>(header, route.dst_chip, route.dst_mesh, cmd, chunk);
                if (route.steer != kD2DNoSteer) {
                    steer_d2d_unicast(header, route);
                }
            }
        } else {
            const tt::tt_fabric::NocUnicastCommandHeader cmd{safe_get_noc_addr(x, y, dst, 0)};
            if (route.multicast) {
                fabric_api::fabric_multicast_noc_unicast_write_set_state<UnicastWriteUpdateMask::All>(
                    header, route.dst_chip, route.dst_mesh, route.range, cmd, chunk);
            } else {
                fabric_api::fabric_unicast_noc_unicast_write_set_state<UnicastWriteUpdateMask::All>(
                    header, route.dst_chip, route.dst_mesh, cmd, chunk);
                if (route.steer != kD2DNoSteer) {
                    steer_d2d_unicast(header, route);
                }
            }
        }
        // Order header L1 stores and the EDM slot's L1 writes before the EDM stream-register credit on
        // write_at_cmd_buf.
        asm volatile("fence" ::: "memory");
        sender->wait_for_empty_write_slot();
        sender->send_payload_without_header_non_blocking_from_address(src, chunk);
        sender->send_payload_blocking_from_address(reinterpret_cast<uint32_t>(header), sizeof(PACKET_HEADER_TYPE));
        src += chunk;
        dst += chunk;
        left -= chunk;
    }
}
