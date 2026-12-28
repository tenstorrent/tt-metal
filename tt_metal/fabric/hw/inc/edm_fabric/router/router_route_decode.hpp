// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Routing: what a receiver channel does with a packet, decided from its header. The answer is a Route: deliver it to
// this chip or not, and which downstreams to forward it to (one bit per downstream, named as router_downstream.hpp
// names them: by direction in 2D, 0 in 1D). 1D and 2D differ only here.
//
// `read` reads a packet's route word from its header, once per packet; the receiver may keep it with the header word
// until it handles the packet. A Route answers each question with a mask of that word, so a test costs what testing
// the header would (packing the answers into a word of their own costs instructions per packet).
//   - 2D: one action byte per mesh row (Y) and column (X). An E/W-facing router reads its column's byte; any other
//     router its row's, and its column's when the row's is 0 (Y first). Bit d forwards to direction d; one more bit
//     delivers here. The route word is the action byte.
//   - 1D: the routing word; its low field says write here, forward, or both (the next hops' fields are above it).
// Multi-mesh fabrics (2D) add two steps inside `read`:
//   - landing (an intermesh ingress channel): before the decode, the route buffer is rebuilt for this mesh
//     (fabric_set_2d_intermesh_landing_route, out of line, every packet); the decode is then Y first in any direction;
//   - exit (a router at its mesh's edge): a packet to deliver here whose destination mesh is another leaves here toward
//     that mesh (the routing table's intermesh directions, out of line), with no local delivery.

#include "ckernel.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_edm_packet_transmission.hpp"
#if defined(FABRIC_2D)
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#endif

#include "router_common.hpp"
#include "router_downstream.hpp"

namespace fabric_router {

// This chip's place in the fabric, as routing uses it (2D): the routing table's my_mesh_coord_y / _x and my_mesh_id.
struct ChipCoordinates {
    uint8_t y;
    uint8_t x;
    uint16_t mesh_id;
};

#if defined(FABRIC_2D)
static_assert(Routing2DCodec::action_bit(eth_chan_directions::EAST) == 1u << eth_chan_directions::EAST);
static_assert(Routing2DCodec::action_bit(eth_chan_directions::Z) == 1u << eth_chan_directions::Z);

// The action of a packet leaving its mesh here toward mesh `dst_mesh`: the direction bit of that mesh's exit from the
// routing table. A direction this router cannot forward to (its own, or one without a downstream entry) means a bad
// routing table: an assert, and the packet is dropped (no forward, no delivery). Out of line: exits are rare.
template <size_t VC>
__attribute__((noinline)) uint32_t exit_action(uint32_t dst_mesh) {
    const auto& routing_table = l1_routing_table();
    const auto direction = static_cast<eth_chan_directions>(
        routing_table.inter_mesh_direction_table.get_original_direction(static_cast<uint16_t>(dst_mesh)));
    const bool addressable = direction < eth_chan_directions::COUNT &&
                             direction != static_cast<eth_chan_directions>(my_direction) &&
                             downstream_compact_index(direction) < DownstreamTraits<VC>::count;
    ASSERT(addressable);
    return addressable ? (1u << direction) : 0u;
}

// Routing on the downstreams of VC, for a receiver channel that is intermesh ingress (its packets come from another
// mesh; INTERMESH_INGRESS) or not.
template <size_t VC, bool INTERMESH_INGRESS>
struct Routing2D {
    // VC2 routes over the domain's mesh and never leaves it
    static constexpr bool over_domain = VC == 2 && vc2_domain;
    static constexpr bool intermesh_exits = is_intramesh_router_on_edge && !over_domain;

    // An inter-domain router's VC2 landing that set_landing_route refuses: its decoded action is 0, so
    // the packet is dropped (no forward, no delivery; its slot retired and credited as any other).
    static FORCE_INLINE void drop_landing(tt_l1_ptr PACKET_HEADER_TYPE* header) {
        volatile uint8_t* const route_buffer = header->route_buffer;
        route_buffer[VC2_DOMAIN_Y] = 0;
        route_buffer[VC2_DOMAIN_Y_SIZE + VC2_DOMAIN_X] = 0;
    }

    // Whether a VC2 landing's chip (the domain's) and multicast extents lie inside the domain's grid. A unicast
    // landing (all extents 0) reads the extents as one word.
    static FORCE_INLINE bool lands_in_domain(const volatile tt_l1_ptr PACKET_HEADER_TYPE* header, uint32_t chip) {
        if (chip >= VC2_DOMAIN_Y_SIZE * VC2_DOMAIN_X_SIZE) {
            return false;
        }
        if (header->mcast_params_64 == 0) {
            return true;
        }
        return header->mcast_params[eth_chan_directions::NORTH] < VC2_DOMAIN_Y_SIZE &&
               header->mcast_params[eth_chan_directions::SOUTH] < VC2_DOMAIN_Y_SIZE &&
               header->mcast_params[eth_chan_directions::EAST] < VC2_DOMAIN_X_SIZE &&
               header->mcast_params[eth_chan_directions::WEST] < VC2_DOMAIN_X_SIZE;
    }

    // The landing rewrite (out of line: one call per packet on an ingress channel). On an inter-domain router the
    // peer's destination indexes the exit and route tables, so it is checked first. Where the domain translates, a
    // multicast, a mesh the domain does not have or a chip past its mesh's chips drops the packet; where it does not, a
    // mesh that is not this one or a multicast extent as long as its axis; in both, a (translated) chip past the
    // domain's grid.
    static __attribute__((noinline)) void set_landing_route(tt_l1_ptr PACKET_HEADER_TYPE* header) {
        const auto& routing_table = l1_routing_table();
        if constexpr (over_domain) {
            if constexpr (VC2_DOMAIN_TRANSLATES) {
                // the workload's (mesh, chip) as the domain's chip: exit_node_table holds the map here. The route is
                // built from it and the header keeps the workload's: a packet held for a full downstream lands again.
                volatile tt_l1_ptr PACKET_HEADER_TYPE* const volatile_header = header;
                const uint32_t workload = volatile_header->dst_start_node_id;
                const uint32_t workload_mesh = workload >> 16;
                const uint32_t workload_chip = workload & 0xFFFF;
                const auto& map = routing_table.exit_node_table;
                if constexpr (is_inter_domain_router) {
                    // a multicast's extents are in the workload's mesh, not the domain's grid the route is built on.
                    // Mesh m's chips are entries map[m] to map[m + 1]; the chips' entries start at map[0]
                    if (volatile_header->mcast_params_64 != 0 || workload_mesh + 1 >= map[0] ||
                        workload_chip >= uint32_t{map[workload_mesh + 1]} - map[workload_mesh]) {
                        drop_landing(header);
                        return;
                    }
                } else {
                    ASSERT(volatile_header->mcast_params_64 == 0);
                }
                const uint32_t base = map[workload_mesh];
                const uint32_t domain_chip = map[base + workload_chip];
                if constexpr (is_inter_domain_router) {
                    if (domain_chip >= VC2_DOMAIN_Y_SIZE * VC2_DOMAIN_X_SIZE) {
                        drop_landing(header);
                        return;
                    }
                }
                volatile_header->dst_start_node_id = (uint32_t{routing_table.my_mesh_id} << 16) | domain_chip;
                fabric_set_2d_intermesh_landing_route(header, routing_table, VC2_DOMAIN_Y_SIZE, VC2_DOMAIN_X_SIZE);
                volatile_header->dst_start_node_id = workload;
            } else {
                if constexpr (is_inter_domain_router) {
                    const volatile tt_l1_ptr PACKET_HEADER_TYPE* const volatile_header = header;
                    const uint32_t destination = volatile_header->dst_start_node_id;
                    if ((destination >> 16) != routing_table.my_mesh_id ||
                        !lands_in_domain(volatile_header, destination & 0xFFFF)) {
                        drop_landing(header);
                        return;
                    }
                }
                fabric_set_2d_intermesh_landing_route(header, routing_table, VC2_DOMAIN_Y_SIZE, VC2_DOMAIN_X_SIZE);
            }
        } else if constexpr (vc2_domain) {
            // into another domain: landed as if bound for its exit chip (the header keeps the destination, as the
            // translation above does), then out its inter-domain link there
            volatile tt_l1_ptr PACKET_HEADER_TYPE* const volatile_header = header;
            const InterDomainExit exit = domain_exit(header);
            const uint32_t destination = volatile_header->dst_start_node_id;
            if (exit.action != 0) {
                volatile_header->dst_start_node_id = (uint32_t{exit.mesh_id} << 16) | exit.chip_id;
            }
            fabric_set_2d_intermesh_landing_route(header, routing_table, MESH_Y_SIZE, MESH_X_SIZE);
            volatile_header->dst_start_node_id = destination;
            if (exit.action != 0 && exit.mesh_id == routing_table.my_mesh_id) {
                header->route_buffer[MESH_Y_SIZE + exit.chip_id % MESH_X_SIZE] = exit.action;
            }
        } else {
            fabric_set_2d_intermesh_landing_route(header, routing_table, MESH_Y_SIZE, MESH_X_SIZE);
        }
    }
    // A packet into another domain: the exit its sender chose (action 0: not such a packet).
    static FORCE_INLINE InterDomainExit domain_exit(tt_l1_ptr PACKET_HEADER_TYPE* header) {
        const volatile tt_l1_ptr PACKET_HEADER_TYPE* const volatile_header = header;
        const uint32_t word = volatile_header->routing_fields.value;
        return InterDomainExit{
            .mesh_id = static_cast<uint16_t>(word),
            .chip_id = static_cast<uint8_t>(word >> 16),
            .action = static_cast<uint8_t>(word >> 24)};
    }
    // A forward of the packet can be issued on return: the NoC reads the slot, and a store to L1 and one to the NoC's
    // registers can be processed out of order, so the store is fenced and read back first.
    static FORCE_INLINE void set_source_domain(tt_l1_ptr PACKET_HEADER_TYPE* header, uint32_t domain) {
        auto* const word = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(&header->routing_fields);
        *word = domain;
        invalidate_l1_cache();
        ckernel::load_blocking(word);
    }
    static FORCE_INLINE uint32_t source_domain(const tt_l1_ptr PACKET_HEADER_TYPE* header) {
        return static_cast<const volatile tt_l1_ptr PACKET_HEADER_TYPE*>(header)->source_domain_id;
    }
    // The action byte, by the codec's decode for this build (Fabric2DRoutingConfig over Routing2DCodec; Y first after a
    // landing). The link's DMA writes the header, so its bytes are read through the codec's volatile API.
    // owns the decode.
    static FORCE_INLINE uint8_t action(tt_l1_ptr PACKET_HEADER_TYPE* header, const ChipCoordinates& my_chip) {
        const volatile uint8_t* const route_buffer = header->route_buffer;
        if constexpr (over_domain) {
            constexpr uint8_t directions = 0xF;
            const uint8_t domain_action =
                INTERMESH_INGRESS
                    ? Routing2DCodec::decode_action_y_first(route_buffer, VC2_DOMAIN_Y, VC2_DOMAIN_X, VC2_DOMAIN_Y_SIZE)
                    : Routing2DCodec::decode_action<VC2_DOMAIN_FACING, Fabric2DAxis::Y>(
                          route_buffer, VC2_DOMAIN_Y, VC2_DOMAIN_X, VC2_DOMAIN_Y_SIZE);
            return (domain_action & ~directions) | vc2_domain_routers[domain_action & directions];
        } else if constexpr (INTERMESH_INGRESS) {
            return Routing2DCodec::decode_action_y_first(route_buffer, my_chip.y, my_chip.x, MESH_Y_SIZE);
        } else {
            return Fabric2DRoutingConfig::decode_action<static_cast<eth_chan_directions>(my_direction)>(
                route_buffer, my_chip.y, my_chip.x, MESH_Y_SIZE);
        }
    }

    // The packet's route word: its action byte, landed first on an ingress channel; on an edge router, the exit's
    // direction bit for a packet that leaves the mesh here (its destination mesh, a header field, read volatile as the
    // action bytes are).
    static FORCE_INLINE uint32_t read(tt_l1_ptr PACKET_HEADER_TYPE* header, const ChipCoordinates& my_chip) {
        if constexpr (INTERMESH_INGRESS) {
            set_landing_route(header);
        }
        if constexpr (intermesh_exits) {
            const volatile PACKET_HEADER_TYPE* const volatile_header = header;
            uint32_t dst_mesh = volatile_header->dst_start_mesh_id;
            if constexpr (vc2_domain) {
                // into another domain: the destination numbers the other domain's chip, so leave toward the exit's mesh
                const InterDomainExit exit = domain_exit(header);
                if (exit.action != 0) {
                    dst_mesh = exit.mesh_id;
                }
            }
            const uint32_t route_action = action(header, my_chip);
            return Routing2DCodec::action_is_intermesh_exit(route_action, dst_mesh, my_chip.mesh_id)
                       ? exit_action<VC>(dst_mesh)
                       : route_action;
        } else {
            return action(header, my_chip);
        }
    }

    // A packet's route: its route word.
    class Route {
    public:
        FORCE_INLINE explicit Route(uint32_t route_word) : action_(route_word) {}
        // The downstreams to forward to: the action's direction bits, live ones only (never this router's own).
        FORCE_INLINE uint32_t forward_to() const { return action_ & Downstreams<VC>::live; }
        FORCE_INLINE bool forwards() const { return forward_to() != 0; }
        FORCE_INLINE bool delivers() const { return (action_ & Routing2DCodec::ACTION_LOCAL_DELIVER) != 0; }

    private:
        uint32_t action_;
    };

    // Nothing in a 2D header changes on the way.
    static FORCE_INLINE void update_for_next_hop(tt_l1_ptr PACKET_HEADER_TYPE*, uint32_t) {}
};
#else
using LowLatencyFields = tt::tt_fabric::RoutingFieldsConstants::LowLatency;
static_assert(LowLatencyFields::WRITE_AND_FORWARD == (LowLatencyFields::WRITE_ONLY | LowLatencyFields::FORWARD_ONLY));

struct Routing1D {
    // The packet's route word: the routing word, whose low FIELD_WIDTH bits are this hop's field. One word, as 2D's
    // action: the extension words of packets past 16 hops are read only when the next-hop update needs them
    // (update_for_next_hop).
    static FORCE_INLINE uint32_t read(tt_l1_ptr PACKET_HEADER_TYPE* header, const ChipCoordinates&) {
        return header->routing_fields.value;
    }

    // A packet's route: this hop's field of its route word.
    class Route {
    public:
        FORCE_INLINE explicit Route(uint32_t route_word) : field_(route_word & LowLatencyFields::FIELD_MASK) {
            ASSERT(field_ != LowLatencyFields::NOOP);
        }
        // The one downstream (entry 0), by name, when the packet goes on.
        FORCE_INLINE uint32_t forward_to() const { return forwards() ? 1u << downstream_name(0) : 0u; }
        FORCE_INLINE bool forwards() const { return (field_ & LowLatencyFields::FORWARD_ONLY) != 0; }
        FORCE_INLINE bool delivers() const { return (field_ & LowLatencyFields::WRITE_ONLY) != 0; }

    private:
        uint32_t field_;
    };

    // The downstream router reads the next hop's field: this hop's is shifted out. When that empties the word (a packet
    // past 16 hops), the first extension word refills it and the rest move down, as update_packet_header_for_next_hop
    // does. Volatile: the forward's NoC read of the slot must see the update.
    static FORCE_INLINE void update_for_next_hop(tt_l1_ptr PACKET_HEADER_TYPE* header, uint32_t route_word) {
        volatile tt_l1_ptr PACKET_HEADER_TYPE* const volatile_header = header;
        uint32_t next = route_word >> LowLatencyFields::FIELD_WIDTH;
#if defined(FABRIC_1D_PKT_HDR_EXTENSION_WORDS) && (FABRIC_1D_PKT_HDR_EXTENSION_WORDS > 0)
        constexpr uint32_t extension_words = FABRIC_1D_PKT_HDR_EXTENSION_WORDS;
        if (next == 0) {
            next = volatile_header->routing_fields.route_buffer[0];
            for (uint32_t i = 0; i + 1 < extension_words; i++) {
                volatile_header->routing_fields.route_buffer[i] = volatile_header->routing_fields.route_buffer[i + 1];
            }
            volatile_header->routing_fields.route_buffer[extension_words - 1] = 0;
        }
#endif
        volatile_header->routing_fields.value = next;
    }
};
#endif

}  // namespace fabric_router
