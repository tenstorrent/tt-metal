// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/global_semaphore.h"
#include "experimental/kernel_args.h"
#include "api/tensor/noc_traits.h"
#include "api/core_local_mem.h"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "tt_metal/fabric/hw/inc/linear/addrgen_api.h"  // tt_fabric::addrgen_detail::get_noc_address
#include "tt_metal/fabric/hw/inc/edm_fabric/routing_plane_connection_manager.hpp"

#include <cstdint>
#include <algorithm>
#include <type_traits>

namespace fabric_api = tt::tt_fabric::linear::experimental;

using address_t = uint32_t;

template <bool arrivals_in_cb, typename TensorAccessorT>
uint64_t get_staging_shard_noc_addr(const TensorAccessorT& staging_acc, const uint32_t staging_shard_id) {
    // if constexpr so the shard API is not instantiated when staging is interleaved.
    if constexpr (arrivals_in_cb) {
        return ShardView(staging_acc).get_noc_addr(staging_shard_id, 0, 0);
    } else {
        return 0u;
    }
}
// Direct (one-shot) reduce-scatter writer: owns the fabric, sends this core's tile range of local input
// slice j to device j for every remote j, then writes the locally reduced output slice.
//
void kernel_main() {
    constexpr uint32_t tile_bytes = get_arg(args::tile_bytes);
    constexpr uint32_t tile_granularity = get_arg(args::tile_granularity);
    constexpr uint32_t chunks_per_slice = get_arg(args::chunks_per_slice);
    constexpr uint32_t num_devices = get_arg(args::num_devices);
    constexpr uint32_t interm_tiles_per_packet = get_arg(args::interm_tiles_per_packet);
    // Send straight into the destination's reduce DFB (its staging is an L1 shard the DFB borrows) --
    // see the factory's DFB comment. Off this path we write the interleaved staging tensor via its accessor.
    constexpr bool arrivals_in_cb = get_arg(args::arrivals_in_cb) != 0;
    constexpr uint32_t half_stride_tiles = get_arg(args::half_stride_tiles);  // tiles in one parity half
    constexpr bool needs_init_sync = get_arg(args::needs_init_sync) != 0;

    constexpr uint32_t num_dests = num_devices - 1;

    const uint32_t device_idx = get_arg(args::device_idx);
    const uint32_t chunk_start = get_arg(args::chunk_start);
    const uint32_t chunk_count = get_arg(args::chunk_count);
    const uint32_t tile_start = get_arg(args::tile_start);
    const uint32_t tile_count = get_arg(args::tile_count);
    GlobalSemaphore gen(global_sem::writer_gen);  // private invocation counter
    // Arrival counters of even and odd invocations, same addresses on every peer.
    const address_t arrival_sems[2] = {
        GlobalSemaphore(global_sem::arrival_even).address(), GlobalSemaphore(global_sem::arrival_odd).address()};
    const uint8_t peer_core_x = get_arg(args::peer_core_x);  // mirror core (deterministic placement)
    const uint8_t peer_core_y = get_arg(args::peer_core_y);
    const uint32_t staging_shard_id = get_arg(args::staging_shard_id);  // the mirror core's shard (aliased path)
    GlobalSemaphore init_sem(global_sem::init_sync);
    const uint8_t fwd_mcast_range = static_cast<uint8_t>(get_arg(args::fwd_mcast_range));
    const uint8_t bwd_mcast_range = static_cast<uint8_t>(get_arg(args::bwd_mcast_range));
    // Per-destination route, in send order (shared order with the reader's send DFB production).
    const auto dest_conn = get_arg(args::dest_conn);
    const auto dest_hops = get_arg(args::dest_hops);
    const auto dest_block = get_arg(args::dest_block);  // our block index inside that destination's reduce group
    // Destination chip/mesh per destination -- only read on a 2D fabric, which routes by destination
    // node rather than by hop count. See set_route_2d below.
    const auto dest_chip = get_arg(args::dest_chip);
    const auto dest_mesh = get_arg(args::dest_mesh);

    auto output_acc = TensorAccessor(tensor::output);    // tiled (page = tile_bytes)
    auto staging_acc = TensorAccessor(tensor::staging);  // chunk-paged, or one shard per core

    Noc noc;
    DataflowBuffer send_dfb(dfb::send);
    DataflowBuffer out_dfb(dfb::out);

    const uint32_t invocation = gen.value();
    // Same parity the peers' readers (and reducers) will use for this invocation -- see the reader's
    // parity note. Every peer runs the identical chunk partition, so our local chunk index k is also the
    // destination's, and the only per-destination term is which block of its group we own.
    const uint32_t staging_half = (invocation & 1u) * (num_devices * chunks_per_slice);
    const uint32_t dst_page_base = staging_half + device_idx * chunks_per_slice + chunk_start;
    const uint32_t half_off_bytes = (invocation & 1u) * half_stride_tiles * tile_bytes;
    constexpr uint32_t chunk_bytes = tile_granularity * tile_bytes;  // one block of one chunk

    // Connection 0 = forward neighbour, 1 = backward (host order); 1D routing takes the distance from the
    // packet header's hop count, so a header can be reused across both directions. Only START the open
    // here: open_finish carries a barrier, so it is deferred until just before the first send, leaving the
    // handshake to overlap the header setup below (and the reader's first input read).
    auto fabric_connection = tt::tt_fabric::RoutingPlaneConnectionManager::build_from_binding<
        tt::tt_fabric::RoutingPlaneConnectionManager::BUILD_AND_OPEN_CONNECTION_START_ONLY>(fabric::routes);

    auto data_pkt = PacketHeaderPool::allocate_header(1);
    auto fused_pkt = PacketHeaderPool::allocate_header(1);

    const uint64_t arrival_noc_addr = safe_get_noc_addr(peer_core_x, peer_core_y, arrival_sems[invocation & 1u], 0);
    // Aliased path: the mirror core's staging shard, the destination's reduce CB.
    const uint64_t staging_shard_noc_addr = get_staging_shard_noc_addr<arrivals_in_cb>(staging_acc, staging_shard_id);

    // 1D routing takes the distance straight from the packet header's hop count, so a header is ready to
    // send once set_state has stamped num_hops on it. A 2D fabric instead routes by DESTINATION NODE:
    // set_state leaves the route empty (it only fills it in the RoutingPlaneConnectionManager overloads),
    // so the route has to be programmed onto each header for each destination.
    auto set_route_2d = [&](volatile PACKET_HEADER_TYPE* hdr, uint32_t dst) {
        if constexpr (std::is_base_of_v<tt::tt_fabric::HybridMeshPacketHeader, PACKET_HEADER_TYPE>) {
            fabric_set_unicast_route(
                reinterpret_cast<volatile tt::tt_fabric::HybridMeshPacketHeader*>(hdr),
                static_cast<uint16_t>(dest_chip[dst]),
                static_cast<uint16_t>(dest_mesh[dst]));
        }
    };

    fabric_connection.open_finish();

    if constexpr (needs_init_sync) {
        auto init_pkt = PacketHeaderPool::allocate_header(1);
        const uint64_t init_noc_addr = safe_get_noc_addr(peer_core_x, peer_core_y, init_sem.address(), 0);
        if constexpr (std::is_base_of_v<tt::tt_fabric::HybridMeshPacketHeader, PACKET_HEADER_TYPE>) {
            // 2D: a multicast would need fabric_set_mcast_route (a mcast START node plus per-direction hop
            // counts), and on a torus it is not obvious the wrap is even expressible. The barrier is one
            // atomic inc per peer, once per invocation, and only on the non-persistent path -- so just
            // reuse the per-destination unicast routes the data path already programs correctly. Same
            // set_state -> set route -> with_state idiom as the payload loop below.
            for (uint32_t dst = 0; dst < num_dests; ++dst) {
                auto* sender = &fabric_connection.get(dest_conn[dst]).sender;
                fabric_api::fabric_unicast_noc_unicast_atomic_inc_set_state<
                    UnicastAtomicIncUpdateMask::DstAddr | UnicastAtomicIncUpdateMask::Val |
                    UnicastAtomicIncUpdateMask::Flush>(
                    init_pkt,
                    static_cast<uint8_t>(dest_hops[dst]),
                    tt::tt_fabric::NocUnicastAtomicIncCommandHeader{init_noc_addr, 1u});
                set_route_2d(init_pkt, dst);
                fabric_api::fabric_unicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::None>(
                    sender, init_pkt);
                noc.async_writes_flushed();  // on the wire before the header is re-patched for the next dst
            }
        } else {
            // Connection 0 = forward, 1 = backward; a range is 0 only when that connection is not open.
            if (fwd_mcast_range > 0) {
                fabric_api::fabric_multicast_noc_unicast_atomic_inc(
                    &fabric_connection.get(0).sender,
                    init_pkt,
                    tt::tt_fabric::NocUnicastAtomicIncCommandHeader{init_noc_addr, 1u},
                    /*start_distance=*/1,
                    fwd_mcast_range);
                noc.async_writes_flushed();  // on the wire before the header is re-patched below
            }
            if (bwd_mcast_range > 0) {
                fabric_api::fabric_multicast_noc_unicast_atomic_inc(
                    &fabric_connection.get(1).sender,
                    init_pkt,
                    tt::tt_fabric::NocUnicastAtomicIncCommandHeader{init_noc_addr, 1u},
                    /*start_distance=*/1,
                    bwd_mcast_range);
                noc.async_writes_flushed();
            }
        }
        init_sem.wait_min((invocation + 1) * num_dests);
    }

    for (uint32_t dst = 0; dst < num_dests; ++dst) {
        const uint8_t hops = static_cast<uint8_t>(dest_hops[dst]);
        auto* sender = &fabric_connection.get(dest_conn[dst]).sender;
        // Aliased path: our slot in the destination's reduce CB, as an offset into the staging shard.
        const uint32_t block_offset = arrivals_in_cb ? half_off_bytes + dest_block[dst] * chunk_bytes : 0u;

        fabric_api::fabric_unicast_noc_unicast_write_set_state<UnicastWriteUpdateMask::None>(data_pkt, hops);
        fabric_api::fabric_unicast_noc_fused_unicast_with_atomic_inc_set_state<
            UnicastFusedAtomicIncUpdateMask::Val | UnicastFusedAtomicIncUpdateMask::Flush>(
            fused_pkt,
            hops,
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{
                0u,   // write dst (patched per packet)
                0u,   // semaphore dst (patched per packet)
                1u},  // increment 1 (flush defaults true: payload lands before the inc is applied)
            /*packet_size_bytes=*/0);
        set_route_2d(data_pkt, dst);
        set_route_2d(fused_pkt, dst);

        uint32_t tiles_done = 0;
        for (uint32_t k = 0; k < chunk_count; ++k) {
            const uint32_t tiles_in_chunk = std::min(tile_granularity, tile_count - tiles_done);
            send_dfb.wait_front(tile_granularity);
            const uint32_t rd = send_dfb.get_read_ptr();

            for (uint32_t t = 0; t < tiles_in_chunk; t += interm_tiles_per_packet) {
                const uint32_t tiles_in_pkt = std::min(tiles_in_chunk - t, interm_tiles_per_packet);
                const uint16_t payload = tiles_in_pkt * tile_bytes;
                uint64_t dst_noc;
                if constexpr (arrivals_in_cb) {
                    // Chunk-major within the half: the destination's CB read pointer advances one
                    // num_devices-block group per chunk, so consecutive chunks are a group apart.
                    dst_noc = staging_shard_noc_addr + block_offset + k * num_devices * chunk_bytes + t * tile_bytes;
                } else {
                    dst_noc =
                        tt::tt_fabric::addrgen_detail::get_noc_address(staging_acc, dst_page_base + k, t * tile_bytes);
                }
                const bool last_packet = (k == chunk_count - 1) && (t + interm_tiles_per_packet >= tiles_in_chunk);
                if (last_packet) {
                    fabric_api::fabric_unicast_noc_fused_unicast_with_atomic_inc_with_state<
                        UnicastFusedAtomicIncUpdateMask::WriteDstAddr | UnicastFusedAtomicIncUpdateMask::SemaphoreAddr |
                        UnicastFusedAtomicIncUpdateMask::PayloadSize>(
                        sender,
                        fused_pkt,
                        rd + t * tile_bytes,
                        tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader{dst_noc, arrival_noc_addr, 1u},
                        payload);
                } else {
                    fabric_api::fabric_unicast_noc_unicast_write_with_state<
                        UnicastWriteUpdateMask::DstAddr | UnicastWriteUpdateMask::PayloadSize>(
                        sender,
                        data_pkt,
                        rd + t * tile_bytes,
                        tt::tt_fabric::NocUnicastCommandHeader{dst_noc},
                        payload);
                }
                noc.async_writes_flushed();
            }

            send_dfb.pop_front(tile_granularity);
            tiles_done += tiles_in_chunk;
        }
    }

    // Reduced output slice -> tiled local output, per tile (contiguous page order).
    {
        uint32_t out_tile = tile_start;
        uint32_t tiles_done = 0;
        for (uint32_t k = 0; k < chunk_count; ++k) {
            const uint32_t tiles_in_chunk = std::min(tile_granularity, tile_count - tiles_done);
            out_dfb.wait_front(tile_granularity);
            const uint32_t rd = out_dfb.get_read_ptr();
            for (uint32_t t = 0; t < tiles_in_chunk; ++t) {
                noc.async_write(
                    CoreLocalMem<uint32_t>(rd + t * tile_bytes), output_acc, tile_bytes, {}, {.page_id = out_tile}, {});
                ++out_tile;
            }
            noc.async_writes_flushed();
            out_dfb.pop_front(tile_granularity);
            tiles_done += tiles_in_chunk;
        }
    }
    gen.set(invocation + 1);

    fabric_connection.close_start();

    // Via the Noc object so an explicitly-constructed `noc` cannot leave these on the default NoC.
    noc.async_write_barrier();
    noc.async_atomic_barrier();

    fabric_connection.close_finish();
}
