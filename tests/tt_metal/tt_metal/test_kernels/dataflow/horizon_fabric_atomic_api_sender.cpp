// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Horizon fabric atomic API sender. Issues `count` operations of one atomic op family through one API flavour:
//
//   op:   0 = atomic increment
//         1 = fused unicast write + atomic increment
//         2 = fused scatter write (two chunks) + atomic increment
//   cast: 0 = fabric unicast to dst_dev_id
//         1 = fabric multicast over the E/W extents (mcast_e, mcast_w) around the anchor device dst_dev_id
//   with_state: 0 = stateless API, 1 = set_state once, then with_state for every operation (mesh API only)
//
// Every increment adds `value` to the word at sem_l1_addr. Writes copy total_size bytes from src_l1_addr to
// dst_l1_addr_a (the scatter splits them at chunk_size_a and sends the rest to dst_l1_addr_b).
//
// Built with HORIZON_ATOMIC_USE_A2A, the kernel calls the all-to-all (a2a) API directly; a multicast then goes to
// the device list {a2a_mcast_dev_id}. Built with HORIZON_ATOMIC_USE_CM, it goes through the mesh API's
// RoutingPlaneConnectionManager overloads; otherwise through the mesh API's raw sender/packet-header overloads.

#include "api/dataflow/dataflow_api.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/mesh/api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "hostdev/fabric_edm_packet_header.hpp"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#ifdef HORIZON_ATOMIC_USE_CM
#include "tt_metal/fabric/hw/inc/edm_fabric/routing_plane_connection_manager.hpp"
#endif

namespace {
constexpr uint32_t OP_ATOMIC_INC = 0;
constexpr uint32_t OP_FUSED_UNICAST = 1;
constexpr uint32_t OP_FUSED_SCATTER = 2;
constexpr uint32_t CAST_UNICAST = 0;
constexpr uint32_t CAST_MULTICAST = 1;
}  // namespace

void kernel_main() {
    const uint32_t src_l1_addr = get_arg(args::src_l1_addr);
    const uint32_t dst_noc_x = get_arg(args::dst_noc_x);
    const uint32_t dst_noc_y = get_arg(args::dst_noc_y);
    const uint32_t dst_dev_id = get_arg(args::dst_dev_id);
    const uint32_t dst_l1_addr_a = get_arg(args::dst_l1_addr_a);
    const uint32_t dst_l1_addr_b = get_arg(args::dst_l1_addr_b);
    const uint32_t sem_l1_addr = get_arg(args::sem_l1_addr);
    const uint32_t chunk_size_a = get_arg(args::chunk_size_a);
    const uint32_t total_size = get_arg(args::total_size);
    const uint32_t count = get_arg(args::count);
    const uint32_t value = get_arg(args::value);
    const uint32_t op = get_arg(args::op);
    const uint32_t cast = get_arg(args::cast);
    const uint32_t with_state = get_arg(args::with_state);
    const uint32_t mcast_e = get_arg(args::mcast_e);
    const uint32_t mcast_w = get_arg(args::mcast_w);
    [[maybe_unused]] const uint32_t a2a_mcast_dev_id = get_arg(args::a2a_mcast_dev_id);

    using namespace tt::tt_fabric;
    using namespace tt::tt_fabric::mesh::experimental;

    const uint8_t x = static_cast<uint8_t>(dst_noc_x);
    const uint8_t y = static_cast<uint8_t>(dst_noc_y);
    const uint64_t noc_addr_a = get_noc_addr(x, y, dst_l1_addr_a);
    const uint64_t noc_addr_b = get_noc_addr(x, y, dst_l1_addr_b);
    const uint64_t sem_noc_addr = get_noc_addr(x, y, sem_l1_addr);
    [[maybe_unused]] const uint8_t dev = static_cast<uint8_t>(dst_dev_id);
    [[maybe_unused]] constexpr uint16_t mesh = 0;
    const uint16_t size16 = static_cast<uint16_t>(total_size);
    const MeshMcastRange ranges{static_cast<uint8_t>(mcast_e), static_cast<uint8_t>(mcast_w), 0, 0};

    const NocUnicastAtomicIncCommandHeader inc_hdr{sem_noc_addr, value};
    const NocUnicastAtomicIncFusedCommandHeader fused_hdr{noc_addr_a, sem_noc_addr, value};
    const NocUnicastScatterAtomicIncFusedCommandHeader scatter_hdr(
        {noc_addr_a, noc_addr_b}, sem_noc_addr, {static_cast<uint16_t>(chunk_size_a)}, static_cast<uint16_t>(value));

#ifdef HORIZON_ATOMIC_USE_A2A
    {
        namespace a2a = tt::tt_fabric::a2a::experimental;
        const uint8_t mcast_devs[1] = {static_cast<uint8_t>(a2a_mcast_dev_id)};
        for (uint32_t i = 0; i < count; ++i) {
            if (op == OP_ATOMIC_INC) {
                if (cast == CAST_UNICAST) {
                    a2a::fabric_unicast_noc_unicast_atomic_inc(dev, mesh, inc_hdr);
                } else {
                    a2a::fabric_multicast_noc_unicast_atomic_inc(mcast_devs, 1, mesh, inc_hdr);
                }
            } else if (op == OP_FUSED_UNICAST) {
                if (cast == CAST_UNICAST) {
                    a2a::fabric_unicast_noc_fused_unicast_with_atomic_inc(dev, mesh, src_l1_addr, total_size, fused_hdr);
                } else {
                    a2a::fabric_multicast_noc_fused_unicast_with_atomic_inc(
                        mcast_devs, 1, mesh, src_l1_addr, total_size, fused_hdr);
                }
            } else if (op == OP_FUSED_SCATTER) {
                if (cast == CAST_UNICAST) {
                    a2a::fabric_unicast_noc_fused_scatter_write_atomic_inc(
                        dev, mesh, src_l1_addr, total_size, scatter_hdr);
                } else {
                    a2a::fabric_multicast_noc_fused_scatter_write_atomic_inc(
                        mcast_devs, 1, mesh, src_l1_addr, total_size, scatter_hdr);
                }
            }
        }
        noc_async_write_barrier();
        noc_async_atomic_barrier();
        return;
    }
#endif

#ifdef HORIZON_ATOMIC_USE_CM
    auto cm = RoutingPlaneConnectionManager::build_from_binding(fabric::conn);
    PacketHeaderPool::allocate_header_n(1);
    constexpr uint8_t route = 0;
#define HORIZON_DST cm, route
#define HORIZON_STATE_DST cm, route
#define HORIZON_RANGES &ranges
#else
    volatile tt_l1_ptr PACKET_HEADER_TYPE* ph = PacketHeaderPool::allocate_header();
    auto* ci = (tt_l1_ptr WorkerToFabricEdmSender*)nullptr;
#define HORIZON_DST ci, ph, dev, mesh
#define HORIZON_STATE_DST ph, dev, mesh
#define HORIZON_RANGES ranges
#endif

    for (uint32_t i = 0; i < count; ++i) {
        const bool first = i == 0;
        if (op == OP_ATOMIC_INC) {
            if (cast == CAST_UNICAST) {
                if (with_state) {
                    if (first) {
                        fabric_unicast_noc_unicast_atomic_inc_set_state<UnicastAtomicIncUpdateMask::All>(
                            HORIZON_STATE_DST, inc_hdr);
                    }
#ifdef HORIZON_ATOMIC_USE_CM
                    fabric_unicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::None>(cm, route);
#else
                    fabric_unicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::None>(ci, ph);
#endif
                } else {
#ifdef HORIZON_ATOMIC_USE_CM
                    fabric_unicast_noc_unicast_atomic_inc(cm, route, inc_hdr);
#else
                    fabric_unicast_noc_unicast_atomic_inc(ci, ph, dev, mesh, inc_hdr);
#endif
                }
            } else if (cast == CAST_MULTICAST) {
                if (with_state) {
                    if (first) {
                        fabric_multicast_noc_unicast_atomic_inc_set_state<UnicastAtomicIncUpdateMask::All>(
                            HORIZON_STATE_DST, HORIZON_RANGES, inc_hdr);
                    }
#ifdef HORIZON_ATOMIC_USE_CM
                    fabric_multicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::None>(cm, route);
#else
                    fabric_multicast_noc_unicast_atomic_inc_with_state<UnicastAtomicIncUpdateMask::None>(ci, ph);
#endif
                } else {
                    fabric_multicast_noc_unicast_atomic_inc(HORIZON_DST, HORIZON_RANGES, inc_hdr);
                }
            }
        } else if (op == OP_FUSED_UNICAST) {
            if (cast == CAST_UNICAST) {
                if (with_state) {
                    if (first) {
                        fabric_unicast_noc_fused_unicast_with_atomic_inc_set_state<
                            UnicastFusedAtomicIncUpdateMask::All>(HORIZON_STATE_DST, fused_hdr, size16);
                    }
#ifdef HORIZON_ATOMIC_USE_CM
                    fabric_unicast_noc_fused_unicast_with_atomic_inc_with_state<UnicastFusedAtomicIncUpdateMask::None>(
                        cm, route, src_l1_addr);
#else
                    fabric_unicast_noc_fused_unicast_with_atomic_inc_with_state<UnicastFusedAtomicIncUpdateMask::None>(
                        ci, ph, src_l1_addr);
#endif
                } else {
#ifdef HORIZON_ATOMIC_USE_CM
                    fabric_unicast_noc_fused_unicast_with_atomic_inc<false>(cm, route, src_l1_addr, total_size, fused_hdr);
#else
                    fabric_unicast_noc_fused_unicast_with_atomic_inc<WorkerToFabricEdmSender, false>(
                        ci, ph, dev, mesh, src_l1_addr, total_size, fused_hdr);
#endif
                }
            } else if (cast == CAST_MULTICAST) {
                if (with_state) {
                    if (first) {
                        fabric_multicast_noc_fused_unicast_with_atomic_inc_set_state<
                            UnicastFusedAtomicIncUpdateMask::All>(HORIZON_STATE_DST, HORIZON_RANGES, fused_hdr, size16);
                    }
#ifdef HORIZON_ATOMIC_USE_CM
                    fabric_multicast_noc_fused_unicast_with_atomic_inc_with_state<
                        UnicastFusedAtomicIncUpdateMask::None>(cm, route, src_l1_addr);
#else
                    fabric_multicast_noc_fused_unicast_with_atomic_inc_with_state<
                        UnicastFusedAtomicIncUpdateMask::None>(ci, ph, src_l1_addr);
#endif
                } else {
#ifdef HORIZON_ATOMIC_USE_CM
                    fabric_multicast_noc_fused_unicast_with_atomic_inc(
                        cm, route, &ranges, src_l1_addr, total_size, fused_hdr);
#else
                    fabric_multicast_noc_fused_unicast_with_atomic_inc<WorkerToFabricEdmSender, false>(
                        ci, ph, dev, mesh, ranges, src_l1_addr, total_size, fused_hdr);
#endif
                }
            }
        } else if (op == OP_FUSED_SCATTER) {
            if (cast == CAST_UNICAST) {
                if (with_state) {
                    if (first) {
                        fabric_unicast_noc_fused_scatter_write_atomic_inc_set_state<
                            UnicastFusedScatterWriteAtomicIncUpdateMask::All>(HORIZON_STATE_DST, scatter_hdr, size16);
                    }
#ifdef HORIZON_ATOMIC_USE_CM
                    fabric_unicast_noc_fused_scatter_write_atomic_inc_with_state<
                        UnicastFusedScatterWriteAtomicIncUpdateMask::None>(cm, route, src_l1_addr);
#else
                    fabric_unicast_noc_fused_scatter_write_atomic_inc_with_state<
                        UnicastFusedScatterWriteAtomicIncUpdateMask::None>(ci, ph, src_l1_addr);
#endif
                } else {
#ifdef HORIZON_ATOMIC_USE_CM
                    fabric_unicast_noc_fused_scatter_write_atomic_inc<false>(
                        cm, route, src_l1_addr, total_size, scatter_hdr);
#else
                    fabric_unicast_noc_fused_scatter_write_atomic_inc<WorkerToFabricEdmSender, false>(
                        ci, ph, dev, mesh, src_l1_addr, total_size, scatter_hdr);
#endif
                }
            } else if (cast == CAST_MULTICAST) {
                if (with_state) {
                    if (first) {
                        fabric_multicast_noc_fused_scatter_write_atomic_inc_set_state<
                            UnicastFusedScatterWriteAtomicIncUpdateMask::All>(
                            HORIZON_STATE_DST, HORIZON_RANGES, scatter_hdr, size16);
                    }
#ifdef HORIZON_ATOMIC_USE_CM
                    fabric_multicast_noc_fused_scatter_write_atomic_inc_with_state<
                        UnicastFusedScatterWriteAtomicIncUpdateMask::None>(cm, route, src_l1_addr);
#else
                    fabric_multicast_noc_fused_scatter_write_atomic_inc_with_state<
                        UnicastFusedScatterWriteAtomicIncUpdateMask::None>(ci, ph, src_l1_addr);
#endif
                } else {
#ifdef HORIZON_ATOMIC_USE_CM
                    fabric_multicast_noc_fused_scatter_write_atomic_inc(
                        cm, route, &ranges, src_l1_addr, total_size, scatter_hdr);
#else
                    fabric_multicast_noc_fused_scatter_write_atomic_inc<WorkerToFabricEdmSender, false>(
                        ci, ph, dev, mesh, ranges, src_l1_addr, total_size, scatter_hdr);
#endif
                }
            }
        }
    }

    noc_async_write_barrier();
    noc_async_atomic_barrier();
}
