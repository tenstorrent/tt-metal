// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"

#ifdef FABRIC_2D
#include "tt_metal/fabric/hw/inc/mesh/api.h"
namespace fabric_api = tt::tt_fabric::mesh::experimental;
using FabricRange = tt::tt_fabric::mesh::experimental::MeshMcastRange;
inline FabricRange make_fabric_range(uint8_t e, uint8_t w, uint8_t n, uint8_t s) { return FabricRange{e, w, n, s}; }
#else
#include "tt_metal/fabric/hw/inc/linear/api.h"
namespace fabric_api = tt::tt_fabric::linear::experimental;
using FabricRange = uint8_t;  // under 1D each connection carries a single hop count
// 1D has a single active direction, so exactly one slot is nonzero
inline FabricRange make_fabric_range(uint8_t e, uint8_t w, uint8_t n, uint8_t s) { return e + w + n + s; }
#endif

// Completion route for a load-balanced ring (load_balance_across_alt_routes). The data sends alternate between two
// routes per packet: on an 8-device ring the forward kernel between 4 and 3 hops, the backward one between 3 and 4, so
// the device at distance 4 (the antipode, a routing tie) gets each sender's data over BOTH arcs.
//
// Ordering guarantee this relies on: the fabric keeps the packets of one sender connection in order along one route
// (same connection and same hops = same path and VC, no adaptive routing), and a completion with Flush set makes the
// receiving router drain its earlier NOC writes from the same receive channel before the increment
// (flush_write_to_noc_pipeline(rx_channel_id)). It orders nothing that arrived over the other arc, which comes in
// through the router facing the other direction. A completion over one arc can therefore pass while the other arc's
// last data packet is still in flight (a stale output tile, e.g. in a traced replay with no host gaps).
//
// When the host sets antipode_both_arcs (one value for every device, see the factory), each kernel sends its
// completion over the longer of its two routes, the one that reaches the antipode, after all its data on that
// connection. Every receiver then gets exactly one extra increment (one per arc from the sender it is the antipode
// of) and waits for exactly one more. 8-device ring, receiver at forward distance d from the sender:
//   d       data from                          completion from          increments
//   1..3    fwd kernel (4- and 3-hop packets)  fwd kernel (4 hops)      1
//   4       fwd 4-hop + bwd 4-hop packets      fwd (4) + bwd (alt 4)    2
//   5..7    bwd kernel (3- and 4-hop packets)  bwd kernel (alt 4)       1
// Per receiver: 7 senders + 1 = barrier_wait_value + 1. Returns the route id to send the completion with.
inline uint8_t make_completion_route(
    tt::tt_fabric::RoutingPlaneConnectionManager& fabric_connection,
    uint32_t num_connections,
    uint8_t sem_route_id,
    FabricRange* ranges_alt,
    bool antipode_both_arcs,
    uint8_t axis_hops,
    uint8_t axis_hops_alt) {
    const bool alt_route_reaches_antipode = axis_hops_alt > axis_hops;
    if (!antipode_both_arcs || !alt_route_reaches_antipode) {
        return sem_route_id;  // the primary route already reaches the antipode (or no tie)
    }
    const uint8_t route_id = PacketHeaderPool::allocate_header_n(num_connections);
    uint8_t starts[1] = {1};
    fabric_api::fabric_multicast_noc_unicast_atomic_inc_set_state<
        UnicastAtomicIncUpdateMask::Val | UnicastAtomicIncUpdateMask::Flush>(
        fabric_connection,
        route_id,
#ifndef FABRIC_2D
        starts,
#endif
        ranges_alt,
        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{0u, 1u});
    return route_id;
}

// Helper class to send pages to remote device.
// Deals with how to packetize pages and interact with Fabric APIs.
template <uint32_t page_size, uint32_t packet_size, bool alternate_routes>
class FabricWriter {
public:
    FabricWriter(
        const Noc& noc,
        tt::tt_fabric::RoutingPlaneConnectionManager& manager,
        uint32_t num_connections,
        FabricRange* ranges,
        FabricRange* ranges_alt = nullptr) :
        noc{noc},
        fabric_connection{manager},
        // PacketHeaderPool::allocate_header_n (vs allocate_header) allows sending the same packet along multiple
        // paths in a single API invocation.
        scatter_route_id_1{PacketHeaderPool::allocate_header_n(num_connections)},
        scatter_route_id_2{
            alternate_routes ? PacketHeaderPool::allocate_header_n(num_connections) : scatter_route_id_1},
        unicast_route_id_1{PacketHeaderPool::allocate_header_n(num_connections)},
        unicast_route_id_2{
            alternate_routes ? PacketHeaderPool::allocate_header_n(num_connections) : unicast_route_id_1},
        use_route_1{true},
        scatter_header({}, {}),
        chunk_count{0} {
        std::array<uint64_t, max_pages_per_packet> dummy_addrs{};  // init to 0s
        std::array<uint16_t, max_pages_per_packet - 1> chunk_sizes{};
        chunk_sizes.fill(page_size);
        uint8_t starts[1] = {1};

        fabric_api::fabric_multicast_noc_scatter_write_set_state<UnicastScatterWriteUpdateMask::ChunkSizes>(
            fabric_connection,
            scatter_route_id_1,
#ifndef FABRIC_2D
            starts,
#endif
            ranges,
            NocUnicastScatterCommandHeader(dummy_addrs.data(), chunk_sizes.data(), pages_per_packet));

        fabric_api::fabric_multicast_noc_unicast_write_set_state<UnicastWriteUpdateMask::None>(
            fabric_connection,
            unicast_route_id_1,
#ifndef FABRIC_2D
            starts,
#endif
            ranges);

        // Ring topology: create a second route to alternate with for load balancing.
        // Example for 8 device ring:
        //    forward worker alternates between 4 hops and 3 hops (in that order).
        //    backward worker alternates between 3 hops and 4 hops (in that order).
        if constexpr (alternate_routes) {
            fabric_api::fabric_multicast_noc_scatter_write_set_state<UnicastScatterWriteUpdateMask::ChunkSizes>(
                fabric_connection,
                scatter_route_id_2,
#ifndef FABRIC_2D
                starts,
#endif
                ranges_alt,
                NocUnicastScatterCommandHeader(dummy_addrs.data(), chunk_sizes.data(), pages_per_packet));

            fabric_api::fabric_multicast_noc_unicast_write_set_state<UnicastWriteUpdateMask::None>(
                fabric_connection,
                unicast_route_id_2,
#ifndef FABRIC_2D
                starts,
#endif
                ranges_alt);
        }
    }

    ~FabricWriter() {
        ASSERT(chunk_count == 0);  // outstanding chunks! flush() not called correctly
    }

    // Send a single page
    void async_write(uint32_t l1_addr, uint64_t remote_noc_addr) {
        if constexpr (use_scatter_write) {
            // Queue up multiple pages to send in a single packet.
            // Assumption: pages are contiguous in local memory (L1).
            // Note: currently, scatter_write necessitates chunk_count >= 2.
            if (chunk_count == 0) {
                start_l1_addr = l1_addr;
            }
            scatter_header.noc_address[chunk_count++] = remote_noc_addr;

            if (chunk_count == pages_per_packet) {
                noc.async_writes_flushed();
                scatter_header.chunk_count = chunk_count;
                fabric_api::fabric_multicast_noc_scatter_write_with_state<
                    UnicastScatterWriteUpdateMask::DstAddrs | UnicastScatterWriteUpdateMask::PayloadSize>(
                    fabric_connection,
                    use_route_1 ? scatter_route_id_1 : scatter_route_id_2,
                    start_l1_addr,
                    scatter_header,
                    payload_size);

                chunk_count = 0;
                if constexpr (alternate_routes) {
                    use_route_1 = !use_route_1;  // alternate between routes for load balancing
                }
            }
        } else {
            // Send a single page using multiple packets.
            for (uint32_t packet = 0; packet < packets_per_page; ++packet) {
                noc.async_writes_flushed();
                fabric_api::fabric_multicast_noc_unicast_write_with_state<
                    UnicastWriteUpdateMask::DstAddr | UnicastWriteUpdateMask::PayloadSize>(
                    fabric_connection,
                    use_route_1 ? unicast_route_id_1 : unicast_route_id_2,
                    l1_addr,
                    tt::tt_fabric::NocUnicastCommandHeader{remote_noc_addr},
                    (packet < packets_per_page - 1) ? payload_size : last_payload_size);
                l1_addr += payload_size;
                remote_noc_addr += payload_size;
                if constexpr (alternate_routes) {
                    use_route_1 = !use_route_1;  // alternate between routes for load balancing
                }
            }
        }
    }

    // Call this before popping CB entry
    void async_writes_flushed() {
        if constexpr (use_scatter_write) {
            // Send any outstanding pages. This can happen when total number of tensor pages doesn't evenly
            // divide by pages per packet.
            static_assert(min_pages_per_packet == 2, "hardcoded to assume scatter_write min_pages_per_packet == 2");
            if (chunk_count > 0) {
                noc.async_writes_flushed();
                if (chunk_count == 1) {
                    // Note: currently, scatter_write necessitates chunk_count >= 2, so we use unicast_write
                    // for chunk_count == 1.
                    // Note: this is hardcoded assuming NOC_SCATTER_WRITE_MIN_CHUNKS == 2. Else need to put
                    // the below unicast_write in a loop.
                    fabric_api::fabric_multicast_noc_unicast_write_with_state<
                        UnicastWriteUpdateMask::DstAddr | UnicastWriteUpdateMask::PayloadSize>(
                        fabric_connection,
                        use_route_1 ? unicast_route_id_1 : unicast_route_id_2,
                        start_l1_addr,
                        tt::tt_fabric::NocUnicastCommandHeader{scatter_header.noc_address[0]},
                        page_size);
                } else {
                    scatter_header.chunk_count = chunk_count;
                    fabric_api::fabric_multicast_noc_scatter_write_with_state<
                        UnicastScatterWriteUpdateMask::DstAddrs | UnicastScatterWriteUpdateMask::PayloadSize>(
                        fabric_connection,
                        use_route_1 ? scatter_route_id_1 : scatter_route_id_2,
                        start_l1_addr,
                        scatter_header,
                        chunk_count * page_size);
                }
                chunk_count = 0;
                if constexpr (alternate_routes) {
                    use_route_1 = !use_route_1;  // alternate between routes for load balancing
                }
            }
        } else {
            // no remaining data to send here
        }
        // Wait for Fabric writes to be sent out before popping CB entry
        noc.async_writes_flushed();
    }

private:
    // Fabric limits
    static constexpr uint32_t max_pages_per_packet = NOC_SCATTER_WRITE_MAX_CHUNKS;
    static constexpr uint32_t min_pages_per_packet = NOC_SCATTER_WRITE_MIN_CHUNKS;
    // When page_size < packet_size
    static constexpr uint32_t pages_per_packet = std::min(packet_size / page_size, max_pages_per_packet);  // div_down
    // When page_size > packet_size
    static constexpr uint32_t packets_per_page = (page_size + packet_size - 1) / packet_size;  // div_up
    // Use scatter_write or unicast_write (currently scatter_write imposes a min chunk_count)
    static constexpr bool use_scatter_write = pages_per_packet >= min_pages_per_packet;
    // Steady-state payload size. Note (pages_per_packet * page_size) may not equal packet_size.
    static constexpr uint32_t payload_size = use_scatter_write ? (pages_per_packet * page_size) : packet_size;
    // Last payload for the page_size >= packet_size case (a page sent as multiple packets).
    static constexpr uint32_t last_payload_size = page_size - ((packets_per_page - 1) * packet_size);

    const Noc& noc;
    tt::tt_fabric::RoutingPlaneConnectionManager& fabric_connection;
    uint8_t scatter_route_id_1;
    uint8_t scatter_route_id_2;
    uint8_t unicast_route_id_1;
    uint8_t unicast_route_id_2;
    bool use_route_1;  // toggle to alternate between route_1 and route_2
    NocUnicastScatterCommandHeader scatter_header;
    uint8_t chunk_count;     // accumulated chunks not yet sent in a packet
    uint32_t start_l1_addr;  // start address of the accumulated contiguous chunks
};
