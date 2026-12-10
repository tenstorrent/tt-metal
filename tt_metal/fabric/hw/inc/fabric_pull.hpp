// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#if defined(ARCH_QUASAR) && !defined(COMPILE_FOR_TRISC)

#include <cstdint>
#include <array>
#include <limits>
#include <type_traits>

#include "api/dataflow/fabric_dataflow_buffer.h"
#include "api/dataflow/noc.h"
#include "api/debug/assert.h"
#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#include "hostdev/saturn_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/saturn/router_types.hpp"
#if defined(SATURN_FABRIC_WORKER)
#include "tt_metal/fabric/hw/inc/saturn/saturn_worker_sender.hpp"
#endif

// The link a worker publishes through. Saturn (AllToAll on the Quasar DE router) builds define SATURN_FABRIC_WORKER and
// publish to a dedicated per-DM router queue (owner decision R14); every other build keeps the EDM sender.
#if defined(SATURN_FABRIC_WORKER)
using FabricPullSender = tt::tt_fabric::saturn::SaturnWorkerSender;
inline constexpr bool kFabricPullSaturnWorker = true;
#else
using FabricPullSender = tt::tt_fabric::WorkerToFabricEdmSender;
inline constexpr bool kFabricPullSaturnWorker = false;
#endif

namespace fabric_api = tt::tt_fabric::linear::experimental;

// Routes. A multicast cannot fork -- the router walks a positional per-hop
// stream with no branch offsets -- so covering every peer takes one route, and
// one packet header, per direction.

// fabric_max_routes and FabricPullRequestSet live in fabric_edm_types.hpp: the
// host needs both, to size the request scratchpad and the sender's runtime args.

#if defined(FABRIC_2D)
using FabricRange = tt::tt_fabric::mesh::experimental::MeshMcastRange;
inline FabricRange make_fabric_range(uint8_t e, uint8_t w, uint8_t n, uint8_t s) { return FabricRange{e, w, n, s}; }
inline constexpr bool kFabricIs2D = true;
#else
// 1D carries a single hop count; exactly one slot is ever nonzero.
using FabricRange = uint8_t;
inline FabricRange make_fabric_range(uint8_t e, uint8_t w, uint8_t n, uint8_t s) {
    return static_cast<uint8_t>(e + w + n + s);
}
inline constexpr bool kFabricIs2D = false;
#endif

// Three route shapes. Which one a topology needs follows from how it delivers:
// a line walks hops, a mesh walks a rectangle, and a star walks nothing.
struct LineRoute {
    FabricRange range;
    // eth_chan_directions. Selects the outgoing link: with no connection to
    // pick, this is how the worker names the port.
    uint8_t direction;
};

struct RectRoute {
    FabricRange range;
    // Anchor the E/W/N/S extents are measured from -- becomes
    // packet_header->dst_start_node_id, i.e. the chip this route's first hop
    // lands on, not any final destination.
    uint16_t dst_dev_id;
    uint16_t dst_mesh_id;
    uint8_t direction;
};

struct PeerRoute {
    // Bit i selects fabric node i, not target queue i -- the DE translates. No
    // range or direction: nothing forwards, so every peer is one hop.
    uint32_t peer_mask;
    // This worker's own fabric node id (host-supplied). The router skips the
    // local bit, so it is stripped from the published mask and from the count.
    uint8_t self_node;
};

// How many peers a mask names. This is the source-read count where nothing
// forwards, since each named peer pulls the page from our L1 itself. Called
// once per set-state, not per send.
constexpr uint8_t peers_count(uint32_t peer_mask) { return static_cast<uint8_t>(__builtin_popcount(peer_mask)); }

template <tt::tt_fabric::Topology topology>
using McastRoute = std::conditional_t<
    !tt::tt_fabric::is_forwarding_topology(topology),
    PeerRoute,
    std::conditional_t<tt::tt_fabric::is_2D_topology(topology), RectRoute, LineRoute>>;

template <tt::tt_fabric::Topology topology>
struct FabricMcastRouteArgs {
    static_assert(
        tt::tt_fabric::is_2D_topology(topology) == kFabricIs2D,
        "topology template argument must agree with the FABRIC_2D build define");

    std::array<McastRoute<topology>, tt::tt_fabric::fabric_max_routes<topology>> routes = {};
    uint8_t num_routes = 0;

    // Chip multicast excludes the sender in every direction. An all-gather
    // wants its own chunk in its own replica; a broadcast whose source keeps
    // nothing does not. Served by a plain local NoC write, generating no SWQ.
    bool include_self = false;
};

// AllToAll requests carry the 64B Saturn header; the forwarding topologies keep
// the routed PACKET_HEADER_TYPE.
template <tt::tt_fabric::Topology topology>
using FabricPacketHeader = std::
    conditional_t<topology == tt::tt_fabric::Topology::AllToAll, tt::tt_fabric::SaturnPacketHeader, PACKET_HEADER_TYPE>;

// A pointer to the caller's request set, sized for this topology. The set lives
// in the worker's scratchpad, so the worker owns the storage and its lifetime.
template <tt::tt_fabric::Topology topology>
using FabricRequestRef = volatile tt::tt_fabric::
    FabricPullRequestSet<FabricPacketHeader<topology>, tt::tt_fabric::fabric_max_routes<topology>>*;

// A header-only request makes the local DE copy one payload page out of worker
// L1 and forward the normal header+payload packet. Nothing is opened: link
// parameters come from the connection table at
// MEM_TENSIX_FABRIC_CONNECTIONS_BASE, indexed by the route's direction.
//
// Ordering (AllToAll / Saturn router): ordering is guaranteed per request
// queue, and every sender DM has its own request queue, so it is guaranteed
// per sender DM. The requests one DM publishes reach each destination in the
// order it issued them (an atomic stays behind that DM's earlier writes). Each
// DM is a separate core and there is no ordering between DMs: requests from
// different DMs, even DMs of the same Tensix, may reach a destination in
// either order.
class Fabric {
public:
    Fabric() = default;
    Fabric(const Fabric&) = delete;
    Fabric& operator=(const Fabric&) = delete;
    Fabric(Fabric&&) = delete;
    Fabric& operator=(Fabric&&) = delete;

    // ---- multicast write ----

    // Fills one slot per route with its own range and anchor. The slot count is
    // M: the router issues one packet per direction and the chain
    // store-and-forwards it, so the sender's L1 is read once per direction
    // whatever the hop counts.
    template <tt::tt_fabric::Topology topology>
    void set_async_write_multicast_state(
        FabricRequestRef<topology> request, const FabricMcastRouteArgs<topology>& route) {
        set_multicast_state<topology>(request, route, tt::tt_fabric::NOC_UNICAST_WRITE, source_read_completions(route));
    }

    // size_bytes is the caller's: a partially filled entry sends only what it
    // holds. with_state patches PayloadSize on every call, so a short send
    // costs nothing extra.
    template <typename PacketHeader, uint32_t MaxRoutes>
    void async_write_multicast_with_state(
        volatile tt::tt_fabric::FabricPullRequestSet<PacketHeader, MaxRoutes>* request,
        FabricDataflowBuffer& payload,
        uint64_t remote_noc_address,
        uint32_t size_bytes) {
        static_assert(
            !kIsSaturnHeader<PacketHeader> || kFabricPullSaturnWorker, "Saturn requests need SATURN_FABRIC_WORKER");
        // Only the Saturn router pulls: a forwarding-topology (PACKET_HEADER_TYPE) write would resolve to the push
        // fabric write, which sends the payload itself and never completes the transaction id.
        static_assert(kIsSaturnHeader<PacketHeader>, "pull writes are implemented for AllToAll (Saturn) requests only");
        ASSERT(request->used > 0);

        // One transaction covering every route: the DFB read pointer advances
        // once, so the whole multicast costs one entry, not one per direction.
        auto transaction = prepare_transaction(payload, request->source_read_completions);

        // Chip multicast excludes the source chip, so the sender's own replica
        // needs an explicit local write. Same size as the packet, or a short
        // send would leave a garbage tail. Not counted in M: it generates no
        // SWQ, so no transaction-counter decrement is owed for it.
        if (request->include_self) {
            noc_async_write<NOC_MAX_BURST_SIZE + 1, true, false>(
                transaction.source_l1_address, remote_noc_address, size_bytes, noc_id_, NOC_UNICAST_WRITE_VC + 1);
        }

        for (uint8_t r = 0; r < request->used; ++r) {
            auto& sender = sender_for(request->direction[r]);
            validate_payload_fits(sender, payload, size_bytes);
            auto* packet_header = &request->routes[r];
            packet_header->to_noc_unicast_write(
                tt::tt_fabric::NocUnicastCommandHeader{remote_noc_address}, static_cast<uint16_t>(size_bytes));
            // The router completes the entry's transaction id once per source read it makes of the entry.
            publish(sender, packet_header, transaction.source_l1_address, transaction.transaction_id);
        }
        // Flushes the header publishes and the include_self local write alike:
        // it waits per-NoC, not per-VC, so the local copy has finished reading
        // the entry before commit_transaction() advances past it.
        finish_header_publication();

        payload.commit_transaction();
        payload.try_complete_front_transaction();
    }

    // ---- multicast atomic inc ----

    // Header-only, so it claims no transaction id. Publishing it behind the
    // data requests is what orders it: the DE drains its queue in order.
    template <tt::tt_fabric::Topology topology>
    void set_atomic_inc_multicast_state(
        FabricRequestRef<topology> request, const FabricMcastRouteArgs<topology>& route) {
        // Header-only: size_bytes stays 0, which is what tells the router there is nothing to fetch.
        set_multicast_state<topology>(request, route, tt::tt_fabric::NOC_UNICAST_ATOMIC_INC, /*completions=*/0);
    }

    // `flush` makes each destination drain its preceding NoC writes before the
    // increment lands. Exposed, not assumed: it costs the receiver that drain.
    // The target must be 16 B aligned: NoC atomics only hit word 0 of a 16 B block.
    template <typename PacketHeader, uint32_t MaxRoutes>
    void atomic_inc_multicast_with_state(
        volatile tt::tt_fabric::FabricPullRequestSet<PacketHeader, MaxRoutes>* request,
        uint64_t remote_noc_address,
        uint32_t value,
        bool flush) {
        static_assert(
            !kIsSaturnHeader<PacketHeader> || kFabricPullSaturnWorker, "Saturn requests need SATURN_FABRIC_WORKER");
        ASSERT(request->used > 0);
        ASSERT(is_atomic_aligned(remote_noc_address));

        // Chip multicast excludes the source, so our own semaphore is bumped
        // here. The payload path's include_self is a local copy of the entry;
        // the analogue for a header-only atomic is a local increment.
        if (request->include_self) {
            noc_semaphore_inc(remote_noc_address, value, noc_id_);
        }

        for (uint8_t r = 0; r < request->used; ++r) {
            auto& sender = sender_for(request->direction[r]);
            if constexpr (kIsSaturnHeader<PacketHeader>) {
                auto* packet_header = &request->routes[r];
                packet_header->to_noc_unicast_atomic_inc(
                    tt::tt_fabric::NocUnicastAtomicIncCommandHeader{remote_noc_address, value, flush});
                publish_header_only(sender, packet_header);
            } else {
                fabric_api::fabric_multicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::All>(
                    &sender,
                    &request->routes[r],
                    tt::tt_fabric::NocUnicastAtomicIncCommandHeader{remote_noc_address, value, flush});
            }
        }
        finish_header_publication();
    }

    // ---- multicast inline write (AllToAll) ----

    // Header-only: the 32-bit value rides in the header, so no transaction id and no payload pull.
    template <tt::tt_fabric::Topology topology>
    void set_inline_write_multicast_state(
        FabricRequestRef<topology> request, const FabricMcastRouteArgs<topology>& route) {
        static_assert(topology == tt::tt_fabric::Topology::AllToAll, "inline write is a pull-fabric (AllToAll) op");
        set_multicast_state<topology>(request, route, tt::tt_fabric::NOC_UNICAST_INLINE_WRITE, /*completions=*/0);
    }

    template <uint32_t MaxRoutes>
    void inline_write_multicast_with_state(
        volatile tt::tt_fabric::FabricPullRequestSet<tt::tt_fabric::SaturnPacketHeader, MaxRoutes>* request,
        uint64_t remote_noc_address,
        uint32_t value) {
        ASSERT(request->used > 0);
        if (request->include_self) {
            noc_inline_dw_write(remote_noc_address, value, 0xF, noc_id_);
        }
        for (uint8_t r = 0; r < request->used; ++r) {
            auto& sender = sender_for(request->direction[r]);
            auto* packet_header = &request->routes[r];
            packet_header->to_noc_unicast_inline_write(
                tt::tt_fabric::NocUnicastInlineWriteCommandHeader{remote_noc_address, value});
            publish_header_only(sender, packet_header);
        }
        finish_header_publication();
    }

    // ---- multicast fused write + atomic inc (AllToAll) ----

    // Counted like a write: one transaction id, one source read per remote peer. Each destination gets the data,
    // then (after the data lands) the semaphore increment; the semaphore must be 16 B aligned.
    template <tt::tt_fabric::Topology topology>
    void set_fused_write_atomic_multicast_state(
        FabricRequestRef<topology> request, const FabricMcastRouteArgs<topology>& route) {
        static_assert(
            topology == tt::tt_fabric::Topology::AllToAll, "fused write+atomic is a pull-fabric (AllToAll) op");
        set_multicast_state<topology>(
            request, route, tt::tt_fabric::NOC_FUSED_UNICAST_ATOMIC_INC, source_read_completions(route));
    }

    template <uint32_t MaxRoutes>
    void fused_write_atomic_multicast_with_state(
        volatile tt::tt_fabric::FabricPullRequestSet<tt::tt_fabric::SaturnPacketHeader, MaxRoutes>* request,
        FabricDataflowBuffer& payload,
        uint64_t data_noc_address,
        uint32_t size_bytes,
        uint64_t sem_noc_address,
        uint32_t inc) {
        ASSERT(request->used > 0);
        ASSERT(is_atomic_aligned(sem_noc_address));
        auto transaction = prepare_transaction(payload, request->source_read_completions);

        if (request->include_self) {
            // Local replica: data first, then the increment, so a local waiter never sees the count before the data.
            noc_async_write<NOC_MAX_BURST_SIZE + 1, true, false>(
                transaction.source_l1_address, data_noc_address, size_bytes, noc_id_, NOC_UNICAST_WRITE_VC + 1);
            noc_async_write_barrier(noc_id_);
            noc_semaphore_inc(sem_noc_address, inc, noc_id_);
        }

        for (uint8_t r = 0; r < request->used; ++r) {
            auto& sender = sender_for(request->direction[r]);
            validate_payload_fits(sender, payload, size_bytes);
            auto* packet_header = &request->routes[r];
            packet_header->to_noc_fused_unicast_write_atomic_inc(
                tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                    data_noc_address, sem_noc_address, inc, /*flush=*/true},
                static_cast<uint16_t>(size_bytes));
            publish(sender, packet_header, transaction.source_l1_address, transaction.transaction_id);
        }
        finish_header_publication();

        payload.commit_transaction();
        payload.try_complete_front_transaction();
    }

    // ---- multicast scatter write (AllToAll) ----

    static constexpr uint8_t kMaxScatterChunks = tt::tt_fabric::saturn::kMaxScatterChunks;
    static_assert(kMaxScatterChunks == NOC_SCATTER_WRITE_MAX_CHUNKS, "scatter chunk limit must match the header");

    // Counted like a write: one transaction id. The entry's first total_bytes are split into num_chunks contiguous
    // chunks; chunk i (i < num_chunks - 1) is sizes[i] bytes to dst[i], and the last chunk takes the remainder.
    template <tt::tt_fabric::Topology topology>
    void set_scatter_write_multicast_state(
        FabricRequestRef<topology> request, const FabricMcastRouteArgs<topology>& route) {
        static_assert(topology == tt::tt_fabric::Topology::AllToAll, "scatter write is a pull-fabric (AllToAll) op");
        set_multicast_state<topology>(
            request, route, tt::tt_fabric::NOC_UNICAST_SCATTER_WRITE, source_read_completions(route));
    }

    template <uint32_t MaxRoutes>
    void scatter_write_multicast_with_state(
        volatile tt::tt_fabric::FabricPullRequestSet<tt::tt_fabric::SaturnPacketHeader, MaxRoutes>* request,
        FabricDataflowBuffer& payload,
        const uint64_t (&dst)[kMaxScatterChunks],
        const uint16_t (&sizes)[kMaxScatterChunks - 1],
        uint8_t num_chunks,
        uint32_t total_bytes) {
        ASSERT(request->used > 0);
        ASSERT(num_chunks >= NOC_SCATTER_WRITE_MIN_CHUNKS && num_chunks <= kMaxScatterChunks);
        auto transaction = prepare_transaction(payload, request->source_read_completions);

        if (request->include_self) {
            uint32_t offset = 0;
            for (uint8_t i = 0; i < num_chunks; ++i) {
                const uint32_t len = (i + 1 < num_chunks) ? sizes[i] : total_bytes - offset;
                noc_async_write<NOC_MAX_BURST_SIZE + 1, true, false>(
                    transaction.source_l1_address + offset, dst[i], len, noc_id_, NOC_UNICAST_WRITE_VC + 1);
                offset += len;
            }
        }

        for (uint8_t r = 0; r < request->used; ++r) {
            auto& sender = sender_for(request->direction[r]);
            validate_payload_fits(sender, payload, total_bytes);
            auto* packet_header = &request->routes[r];
            uint64_t addresses[kMaxScatterChunks] = {};
            uint16_t chunk_sizes[kMaxScatterChunks - 1] = {};
            for (uint8_t i = 0; i < num_chunks; ++i) {
                addresses[i] = dst[i];
            }
            uint32_t used = 0;
            for (uint8_t i = 0; i + 1 < num_chunks; ++i) {
                chunk_sizes[i] = sizes[i];
                used += sizes[i];
            }
            ASSERT(used < total_bytes);  // the last chunk is non-empty
            packet_header->to_noc_unicast_scatter_write(
                tt::tt_fabric::NocUnicastScatterCommandHeader(addresses, chunk_sizes, num_chunks),
                static_cast<uint16_t>(total_bytes));
            publish(sender, packet_header, transaction.source_l1_address, transaction.transaction_id);
        }
        finish_header_publication();

        payload.commit_transaction();
        payload.try_complete_front_transaction();
    }

private:
    template <typename PacketHeader>
    static constexpr bool kIsSaturnHeader =
        std::is_same_v<std::remove_cv_t<PacketHeader>, tt::tt_fabric::SaturnPacketHeader>;

    // One slot per route: range/mask, op type and direction. `completions` is the source-read count a payload op
    // owes per transaction (0 for header-only ops).
    template <tt::tt_fabric::Topology topology>
    void set_multicast_state(
        FabricRequestRef<topology> request,
        const FabricMcastRouteArgs<topology>& route,
        tt::tt_fabric::NocSendType type,
        uint8_t completions) {
        static_assert(
            topology != tt::tt_fabric::Topology::AllToAll || kFabricPullSaturnWorker,
            "AllToAll requests go to the Saturn router: build the kernel with saturn_worker_defines() "
            "(SATURN_FABRIC_WORKER), or they are published to an EDM sender and hang");
        static_assert(
            !tt::tt_fabric::is_forwarding_topology(topology) || !kIsSaturnHeader<FabricPacketHeader<topology>>,
            "Linear / Ring / Mesh / Torus requests need a routed packet header: on Saturn builds PACKET_HEADER_TYPE is "
            "SaturnPacketHeader, which only serves AllToAll");
        ASSERT(route.num_routes > 0 && route.num_routes <= tt::tt_fabric::fabric_max_routes<topology>);

        request->used = route.num_routes;
        request->source_read_completions = completions;
        request->include_self = route.include_self ? 1u : 0u;
        for (uint8_t r = 0; r < route.num_routes; ++r) {
            auto* packet_header = &request->routes[r];
            set_mcast_range<topology>(packet_header, route.routes[r]);
            packet_header->noc_send_type = type;
            request->direction[r] = route_direction<topology>(route.routes[r]);
        }
    }

    struct PreparedTransaction {
        uint32_t source_l1_address;
        uint32_t transaction_id;
    };

    // Reads this send will owe. A chain amortises -- one read per route serves
    // every peer behind it -- but without one, every named peer reads our L1.
    template <tt::tt_fabric::Topology topology>
    static uint8_t source_read_completions(const FabricMcastRouteArgs<topology>& route) {
        if constexpr (tt::tt_fabric::is_forwarding_topology(topology)) {
            return route.num_routes;
        } else {
            // The router never decrements for the local node, so it is excluded here or the worker would wait forever.
            ASSERT(route.routes[0].self_node < tt::tt_fabric::saturn::kMaxFabricNodes);
            return peers_count(
                tt::tt_fabric::saturn::remote_node_mask(route.routes[0].peer_mask, route.routes[0].self_node));
        }
    }

    static constexpr uint8_t kMaxDirections = 4;  // eth_chan_directions E/W/N/S
    static constexpr uint8_t kNoChannel = 0xff;

    // A peer route names no direction (nothing forwards); its requests all go to one link.
    template <tt::tt_fabric::Topology topology>
    static uint8_t route_direction(const McastRoute<topology>& route) {
        if constexpr (tt::tt_fabric::is_forwarding_topology(topology)) {
            return route.direction;
        } else {
            return 0;
        }
    }

    template <tt::tt_fabric::Topology topology>
    static void set_mcast_range(
        volatile FabricPacketHeader<topology>* packet_header, const McastRoute<topology>& route) {
        if constexpr (tt::tt_fabric::is_2D_topology(topology)) {
            fabric_set_mcast_route(
                packet_header,
                route.dst_dev_id,
                route.dst_mesh_id,
                route.range.e,
                route.range.w,
                route.range.n,
                route.range.s);
        } else if constexpr (tt::tt_fabric::is_forwarding_topology(topology)) {
            // Both directions start at distance 1, so start_distance is always
            // 1 and each route carries its own terminator.
            packet_header->to_chip_multicast(
                tt::tt_fabric::MulticastRoutingCommandHeader{/*start_distance=*/1, route.range});
        } else {
            // Nothing forwards, so there are no hops to encode and the routing
            // dword is free to carry the mask itself. The DE turns each set bit
            // into one SWQ on that peer's target queue.
            ASSERT(route.self_node < tt::tt_fabric::saturn::kMaxFabricNodes);
            packet_header->to_chip_peer_multicast(
                tt::tt_fabric::saturn::remote_node_mask(route.peer_mask, route.self_node));
        }
    }

    // The link in `direction`, built once and cached. Nothing is opened, so
    // there is no handshake state to keep and no close.
    FabricPullSender& sender_for(uint8_t direction) {
        ASSERT(direction < kMaxDirections);
#if defined(SATURN_FABRIC_WORKER)
        direction = 0;  // one dedicated queue per DM, whatever the route says
#endif
        if (!sender_valid_[direction]) {
            build_sender(direction);
            sender_valid_[direction] = true;
        }
        return senders_[direction];
    }

    void build_sender(uint8_t direction) {
#if defined(SATURN_FABRIC_WORKER)
        // AllToAll has no directions: every route goes to this DM's dedicated router queue.
        (void)direction;
        senders_[direction].init_from_connection_record();
#else
        auto* connection_info =
            reinterpret_cast<tt_l1_ptr tensix_fabric_connections_l1_info_t*>(MEM_TENSIX_FABRIC_CONNECTIONS_BASE);

        // Indexed by eth channel, so find the valid one facing this direction.
        // Production takes the channel from a runtime arg; with no connection to
        // choose, the route names the direction and the channel follows.
        uint8_t eth_channel = kNoChannel;
        for (uint8_t ch = 0; ch < tensix_fabric_connections_l1_info_t::MAX_FABRIC_ENDPOINTS; ++ch) {
            if (((connection_info->valid_connections_mask >> ch) & 0x1u) == 0) {
                continue;
            }
            if (connection_info->read_only[ch].edm_direction == direction) {
                eth_channel = ch;
                break;
            }
        }
        ASSERT(eth_channel != kNoChannel);

        const auto* conn = &connection_info->read_only[eth_channel];
        auto* aligned_conn = &connection_info->read_write[eth_channel];

        // The handshake addresses are only touched by open/close, which the
        // Fabric ops never call, so they reuse the flow-control word rather
        // than worker semaphores the caller would otherwise have to allocate.
        auto* flow_control_sem = reinterpret_cast<volatile uint32_t*>(
            reinterpret_cast<uintptr_t>(&aligned_conn->worker_flow_control_semaphore));

        senders_[direction].init<ProgrammableCoreType::TENSIX>(
            /*connected_to_persistent_fabric=*/true,
            conn->edm_noc_x,
            conn->edm_noc_y,
            conn->edm_buffer_base_addr,
            conn->num_buffers_per_channel,
            conn->edm_connection_handshake_addr,
            conn->edm_worker_location_info_addr,
            conn->buffer_size_bytes,
            conn->buffer_index_semaphore_id,
            flow_control_sem,
            /*worker_teardown_addr=*/flow_control_sem,
            /*local_buffer_index_addr=*/conn->buffer_index_semaphore_id,
            static_cast<uint32_t>(conn->worker_free_slots_stream_id),
            StreamId{std::numeric_limits<uint32_t>::max()});
#endif
    }

    PreparedTransaction prepare_transaction(FabricDataflowBuffer& payload, uint32_t source_read_completion_count) {
        payload.wait_for_transaction_id();
        payload.wait_for_next_issue();

        const uint32_t source_l1_address = payload.get_next_issue_read_ptr();
        // One terminal source-read completion per route: each route generates
        // exactly one SWQ, whatever its hop count. That identity holds only
        // while a route is one packet -- scatter and multi-packet chunks would
        // break it, which is why this is a count and not the route count.
        const uint32_t transaction_id = payload.prepare_transaction(source_read_completion_count);
        return {
            .source_l1_address = source_l1_address,
            .transaction_id = transaction_id,
        };
    }

    template <typename Sender>
    static void validate_payload_fits(const Sender& sender, const FabricDataflowBuffer& payload, uint32_t size_bytes) {
        // A short send is fine; sending more than the entry holds is not.
        ASSERT(size_bytes > 0 && size_bytes <= payload.get_entry_size());
        // The header's payload_size_bytes is 16-bit: a larger send would be silently truncated.
        ASSERT(size_bytes <= std::numeric_limits<uint16_t>::max());
#if defined(SATURN_FABRIC_WORKER)
        // Header-only publish: the router pulls the payload, so only the header occupies the slot.
        ASSERT(sizeof(tt::tt_fabric::SaturnPacketHeader) <= sender.buffer_size_bytes);
#else
        ASSERT(size_bytes + sizeof(PACKET_HEADER_TYPE) <= sender.buffer_size_bytes);
#endif
    }

    // NoC atomics only hit word 0 of a 16 B block, so atomic and semaphore targets must be 16 B aligned (the L1
    // address sits in the low bits of the NoC address).
    static bool is_atomic_aligned(uint64_t noc_address) { return (noc_address & 0xF) == 0; }

    // Every request goes to the router through SaturnWorkerSender::publish(), under its transaction-id rule: a payload
    // request carries the FabricDataflowBuffer transaction id of its entry; a header-only request carries no caller
    // transaction, so it carries the sender's own id and owes nothing. The peer mask is the route's (remote peers
    // only).
    template <typename Sender, typename Header>
    void publish(Sender& sender, Header* packet_header, uint32_t source_l1_address, uint32_t transaction_id) const {
        sender.publish(
            packet_header, packet_header->peer_mask, source_l1_address, static_cast<uint8_t>(transaction_id), noc_id_);
    }

    template <typename Sender, typename Header>
    void publish_header_only(Sender& sender, Header* packet_header) const {
        packet_header->payload_size_bytes = 0;
        publish(sender, packet_header, /*source_l1_address=*/0, Sender::kOwnTransactionId);
    }

    void finish_header_publication() const {
        // Every stateful call reuses its request slots. Wait until the NoC has
        // copied them into the DE channel before modifying them again.
        noc_async_writes_flushed(noc_id_);
    }

    uint8_t noc_id_ = tt::tt_fabric::get_fabric_worker_noc();

    FabricPullSender senders_[kMaxDirections] = {};
    bool sender_valid_[kMaxDirections] = {};
};

#endif  // ARCH_QUASAR && !COMPILE_FOR_TRISC
