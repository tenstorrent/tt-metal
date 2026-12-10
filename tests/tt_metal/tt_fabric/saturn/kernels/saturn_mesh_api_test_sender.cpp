// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Drives every mesh (2D) fabric API entry point (tt_metal/fabric/hw/inc/mesh/api.h) on Saturn for one op, then sets
// its local done word to 1. Built with FABRIC_2D (the connection-manager calls take their destinations from the
// connections). Each call writes its own slot (saturn_api_test_common.hpp); the host checks every slot on every module.
//
// Compile args: op (kOp*), family (kFamilyUnicast / kFamilyMulticast / kFamilyAddrgen).
// Runtime args: dst_x, dst_y, dst_base, src_base, done_l1, uni_dev, wrong_dev, r1 (e|w<<8|n<<16|s<<24), r2, r3, then a
//   2-connection RoutingPlaneConnectionManager as build_from_args reads it (connection i: tag, eth channel, two L1
//   words; then my_chip_id, my_mesh_id; then connection i's dst_dev_id, dst_mesh_id).
//
// Unicast family (D = uni_dev, C0 / C1 = the connections' destinations):
//   0  client op to D                     1  CM op to C0 and C1
//   2  set_state(D) + with_state          3  the same header, with_state updating the destination (and value) to 3
//   4  CM set_state + CM with_state       5  CM with_state updated to slot 5
//   6  (write, scatter, fused, fused scatter) client op with SetRoute = false and dst wrong_dev: the header's route (D)
// Multicast family (R1..R3 MeshMcastRange from the sender):
//   0  client op on R1                    1  CM op, connection i on R(i + 2)
//   2  set_state(R1) + with_state         3  updated to slot 3
//   4  CM set_state(R2, R3) + with_state  5  updated to slot 5
//   6  (write, fused, fused scatter) client op with SetRoute = false: the header's route (R1)
//   7  (write, atomic inc, fused, fused scatter) source-inject multicast on branch R2
// Addrgen family (op ignored; 256 B pages, page i of slot k at slot k + i * 256; D / R1):
//   0  unicast write              1  unicast write set_state + with_state
//   2  unicast fused write + inc  3  unicast fused set_state + with_state
//   4  unicast scatter (2 pages)  5  unicast scatter set_state + with_state
//   6  mcast write                7  mcast write set_state + with_state
//   8  mcast scatter              9  mcast scatter set_state + with_state
//   10 mcast fused                11 mcast fused set_state + with_state

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/linear/addrgen_api.h"
#include "saturn_api_test_common.hpp"

// A test address generator: page p at base + p * page_size on one core. Declared before mesh/api.h so the
// implementation's qualified addrgen_detail::get_page_size calls see its overload.
struct SlotPageGen {
    uint32_t x;
    uint32_t y;
    uint32_t base;
    uint32_t page_size;
    uint64_t get_noc_addr(uint32_t id, uint32_t offset = 0, uint8_t noc = noc_index) const {
        return ::get_noc_addr(x, y, base + id * page_size + offset, noc);
    }
};
namespace tt::tt_fabric::linear::addrgen_detail {
inline uint32_t get_page_size(const SlotPageGen& gen) { return gen.page_size; }
}  // namespace tt::tt_fabric::linear::addrgen_detail

#include "tt_metal/fabric/hw/inc/mesh/api.h"
#include "tt_metal/fabric/hw/inc/saturn/saturn_worker_sender.hpp"

namespace m2d = tt::tt_fabric::mesh::experimental;
using namespace saturn_api_test;
using m2d::MeshMcastRange;
using tt::tt_fabric::RoutingPlaneConnectionManager;
using tt::tt_fabric::saturn::SaturnWorkerSender;
using namespace tt::tt_fabric::common::experimental;

constexpr uint32_t op = get_arg(args::op);
constexpr uint32_t family = get_arg(args::family);

constexpr uint32_t kFamilyUnicast = 0;
constexpr uint32_t kFamilyMulticast = 1;
constexpr uint32_t kFamilyAddrgen = 3;
constexpr uint32_t kFamilyAddrgenLarge = 4;
constexpr uint32_t kNumFixedArgs = 10;
constexpr uint16_t kMesh = 0;

using Header = volatile PACKET_HEADER_TYPE;

MeshMcastRange unpack_range(uint32_t v) {
    return MeshMcastRange{
        static_cast<uint8_t>(v & 0xFF),
        static_cast<uint8_t>((v >> 8) & 0xFF),
        static_cast<uint8_t>((v >> 16) & 0xFF),
        static_cast<uint8_t>((v >> 24) & 0xFF)};
}

// Unicast: dst = a device. Multicast: the range (the device argument is the anchor, which only names the mesh).
template <bool mcast>
struct Calls {
    const SlotCommands& c;
    uint8_t dev;
    MeshMcastRange range;

    template <bool SetRoute = true>
    void client(SaturnWorkerSender* s, Header* h, uint32_t k, uint8_t d) const {
        if constexpr (!mcast) {
            if constexpr (op == kOpWrite) {
                m2d::fabric_unicast_noc_unicast_write<SaturnWorkerSender, SetRoute>(
                    s, h, d, kMesh, c.src(k), kPayloadBytes, c.write(k));
            } else if constexpr (op == kOpAtomicInc) {
                m2d::fabric_unicast_noc_unicast_atomic_inc(s, h, d, kMesh, c.atomic_inc(k));
            } else if constexpr (op == kOpInlineWrite) {
                m2d::fabric_unicast_noc_unicast_inline_write(s, h, d, kMesh, c.inline_write(k));
            } else if constexpr (op == kOpScatter) {
                m2d::fabric_unicast_noc_scatter_write<SaturnWorkerSender, SetRoute>(
                    s, h, d, kMesh, c.src(k), kPayloadBytes, c.scatter(k));
            } else if constexpr (op == kOpFused) {
                m2d::fabric_unicast_noc_fused_unicast_with_atomic_inc<SaturnWorkerSender, SetRoute>(
                    s, h, d, kMesh, c.src(k), kPayloadBytes, c.fused(k));
            } else {
                m2d::fabric_unicast_noc_fused_scatter_write_atomic_inc<SaturnWorkerSender, SetRoute>(
                    s, h, d, kMesh, c.src(k), kPayloadBytes, c.fused_scatter(k));
            }
        } else {
            if constexpr (op == kOpWrite) {
                m2d::fabric_multicast_noc_unicast_write<SaturnWorkerSender, SetRoute>(
                    s, h, d, kMesh, range, c.src(k), kPayloadBytes, c.write(k));
            } else if constexpr (op == kOpAtomicInc) {
                m2d::fabric_multicast_noc_unicast_atomic_inc(s, h, d, kMesh, range, c.atomic_inc(k));
            } else if constexpr (op == kOpInlineWrite) {
                m2d::fabric_multicast_noc_unicast_inline_write(s, h, d, kMesh, range, c.inline_write(k));
            } else if constexpr (op == kOpScatter) {
                m2d::fabric_multicast_noc_scatter_write(s, h, d, kMesh, range, c.src(k), kPayloadBytes, c.scatter(k));
            } else if constexpr (op == kOpFused) {
                m2d::fabric_multicast_noc_fused_unicast_with_atomic_inc<SaturnWorkerSender, SetRoute>(
                    s, h, d, kMesh, range, c.src(k), kPayloadBytes, c.fused(k));
            } else {
                m2d::fabric_multicast_noc_fused_scatter_write_atomic_inc<SaturnWorkerSender, SetRoute>(
                    s, h, d, kMesh, range, c.src(k), kPayloadBytes, c.fused_scatter(k));
            }
        }
    }

    void manager(RoutingPlaneConnectionManager& cm, uint8_t route_id, uint32_t k, const MeshMcastRange* ranges) const {
        if constexpr (!mcast) {
            if constexpr (op == kOpWrite) {
                m2d::fabric_unicast_noc_unicast_write(cm, route_id, c.src(k), kPayloadBytes, c.write(k));
            } else if constexpr (op == kOpAtomicInc) {
                m2d::fabric_unicast_noc_unicast_atomic_inc(cm, route_id, c.atomic_inc(k));
            } else if constexpr (op == kOpInlineWrite) {
                m2d::fabric_unicast_noc_unicast_inline_write(cm, route_id, c.inline_write(k));
            } else if constexpr (op == kOpScatter) {
                m2d::fabric_unicast_noc_scatter_write(cm, route_id, c.src(k), kPayloadBytes, c.scatter(k));
            } else if constexpr (op == kOpFused) {
                m2d::fabric_unicast_noc_fused_unicast_with_atomic_inc(
                    cm, route_id, c.src(k), kPayloadBytes, c.fused(k));
            } else {
                m2d::fabric_unicast_noc_fused_scatter_write_atomic_inc(
                    cm, route_id, c.src(k), kPayloadBytes, c.fused_scatter(k));
            }
        } else {
            if constexpr (op == kOpWrite) {
                m2d::fabric_multicast_noc_unicast_write(cm, route_id, ranges, c.src(k), kPayloadBytes, c.write(k));
            } else if constexpr (op == kOpAtomicInc) {
                m2d::fabric_multicast_noc_unicast_atomic_inc(cm, route_id, ranges, c.atomic_inc(k));
            } else if constexpr (op == kOpInlineWrite) {
                m2d::fabric_multicast_noc_unicast_inline_write(cm, route_id, ranges, c.inline_write(k));
            } else if constexpr (op == kOpScatter) {
                m2d::fabric_multicast_noc_scatter_write(cm, route_id, ranges, c.src(k), kPayloadBytes, c.scatter(k));
            } else if constexpr (op == kOpFused) {
                m2d::fabric_multicast_noc_fused_unicast_with_atomic_inc(
                    cm, route_id, ranges, c.src(k), kPayloadBytes, c.fused(k));
            } else {
                m2d::fabric_multicast_noc_fused_scatter_write_atomic_inc(
                    cm, route_id, ranges, c.src(k), kPayloadBytes, c.fused_scatter(k));
            }
        }
    }

    void set_state(Header* h, uint32_t k) const {
        if constexpr (!mcast) {
            if constexpr (op == kOpWrite) {
                m2d::fabric_unicast_noc_unicast_write_set_state<UnicastWriteUpdateMask::All>(
                    h, dev, kMesh, c.write(k), kPayloadBytes);
            } else if constexpr (op == kOpAtomicInc) {
                m2d::fabric_unicast_noc_unicast_atomic_inc_set_state<UnicastAtomicIncUpdateMask::All>(
                    h, dev, kMesh, c.atomic_inc(k));
            } else if constexpr (op == kOpInlineWrite) {
                m2d::fabric_unicast_noc_unicast_inline_write_set_state<UnicastInlineWriteUpdateMask::All>(
                    h, dev, kMesh, c.inline_write(k));
            } else if constexpr (op == kOpScatter) {
                m2d::fabric_unicast_noc_scatter_write_set_state<UnicastScatterWriteUpdateMask::All>(
                    h, dev, kMesh, c.scatter(k), kPayloadBytes);
            } else if constexpr (op == kOpFused) {
                m2d::fabric_unicast_noc_fused_unicast_with_atomic_inc_set_state<UnicastFusedAtomicIncUpdateMask::All>(
                    h, dev, kMesh, c.fused(k), kPayloadBytes);
            } else {
                m2d::fabric_unicast_noc_fused_scatter_write_atomic_inc_set_state<
                    UnicastFusedScatterWriteAtomicIncUpdateMask::All>(h, dev, kMesh, c.fused_scatter(k), kPayloadBytes);
            }
        } else {
            if constexpr (op == kOpWrite) {
                m2d::fabric_multicast_noc_unicast_write_set_state<UnicastWriteUpdateMask::All>(
                    h, dev, kMesh, range, c.write(k), kPayloadBytes);
            } else if constexpr (op == kOpAtomicInc) {
                m2d::fabric_multicast_noc_unicast_atomic_inc_set_state<UnicastAtomicIncUpdateMask::All>(
                    h, dev, kMesh, range, c.atomic_inc(k));
            } else if constexpr (op == kOpInlineWrite) {
                m2d::fabric_multicast_noc_unicast_inline_write_set_state<UnicastInlineWriteUpdateMask::All>(
                    h, dev, kMesh, range, c.inline_write(k));
            } else if constexpr (op == kOpScatter) {
                m2d::fabric_multicast_noc_scatter_write_set_state<UnicastScatterWriteUpdateMask::All>(
                    h, dev, kMesh, range, c.scatter(k), kPayloadBytes);
            } else if constexpr (op == kOpFused) {
                m2d::fabric_multicast_noc_fused_unicast_with_atomic_inc_set_state<UnicastFusedAtomicIncUpdateMask::All>(
                    h, dev, kMesh, range, c.fused(k), kPayloadBytes);
            } else {
                m2d::fabric_multicast_noc_fused_scatter_write_atomic_inc_set_state<
                    UnicastFusedScatterWriteAtomicIncUpdateMask::All>(
                    h, dev, kMesh, range, c.fused_scatter(k), kPayloadBytes);
            }
        }
    }

    void manager_set_state(
        RoutingPlaneConnectionManager& cm, uint8_t route_id, uint32_t k, const MeshMcastRange* ranges) const {
        if constexpr (!mcast) {
            if constexpr (op == kOpWrite) {
                m2d::fabric_unicast_noc_unicast_write_set_state<UnicastWriteUpdateMask::All>(
                    cm, route_id, c.write(k), kPayloadBytes);
            } else if constexpr (op == kOpAtomicInc) {
                m2d::fabric_unicast_noc_unicast_atomic_inc_set_state<UnicastAtomicIncUpdateMask::All>(
                    cm, route_id, c.atomic_inc(k));
            } else if constexpr (op == kOpInlineWrite) {
                m2d::fabric_unicast_noc_unicast_inline_write_set_state<UnicastInlineWriteUpdateMask::All>(
                    cm, route_id, c.inline_write(k));
            } else if constexpr (op == kOpScatter) {
                m2d::fabric_unicast_noc_scatter_write_set_state<UnicastScatterWriteUpdateMask::All>(
                    cm, route_id, c.scatter(k), kPayloadBytes);
            } else if constexpr (op == kOpFused) {
                m2d::fabric_unicast_noc_fused_unicast_with_atomic_inc_set_state<UnicastFusedAtomicIncUpdateMask::All>(
                    cm, route_id, c.fused(k), kPayloadBytes);
            } else {
                m2d::fabric_unicast_noc_fused_scatter_write_atomic_inc_set_state<
                    UnicastFusedScatterWriteAtomicIncUpdateMask::All>(cm, route_id, c.fused_scatter(k), kPayloadBytes);
            }
        } else {
            if constexpr (op == kOpWrite) {
                m2d::fabric_multicast_noc_unicast_write_set_state<UnicastWriteUpdateMask::All>(
                    cm, route_id, ranges, c.write(k), kPayloadBytes);
            } else if constexpr (op == kOpAtomicInc) {
                m2d::fabric_multicast_noc_unicast_atomic_inc_set_state<UnicastAtomicIncUpdateMask::All>(
                    cm, route_id, ranges, c.atomic_inc(k));
            } else if constexpr (op == kOpInlineWrite) {
                m2d::fabric_multicast_noc_unicast_inline_write_set_state<UnicastInlineWriteUpdateMask::All>(
                    cm, route_id, ranges, c.inline_write(k));
            } else if constexpr (op == kOpScatter) {
                m2d::fabric_multicast_noc_scatter_write_set_state<UnicastScatterWriteUpdateMask::All>(
                    cm, route_id, ranges, c.scatter(k), kPayloadBytes);
            } else if constexpr (op == kOpFused) {
                m2d::fabric_multicast_noc_fused_unicast_with_atomic_inc_set_state<UnicastFusedAtomicIncUpdateMask::All>(
                    cm, route_id, ranges, c.fused(k), kPayloadBytes);
            } else {
                m2d::fabric_multicast_noc_fused_scatter_write_atomic_inc_set_state<
                    UnicastFusedScatterWriteAtomicIncUpdateMask::All>(
                    cm, route_id, ranges, c.fused_scatter(k), kPayloadBytes);
            }
        }
    }

    // with_state<update>: as in the linear test kernel.
    template <bool update>
    void with_state(SaturnWorkerSender* s, Header* h, uint32_t k) const {
        if constexpr (op == kOpWrite) {
            if constexpr (mcast) {
                if constexpr (update) {
                    m2d::fabric_multicast_noc_unicast_write_with_state<UnicastWriteUpdateMask::DstAddr>(
                        s, h, c.src(k), c.write(k));
                } else {
                    m2d::fabric_multicast_noc_unicast_write_with_state(s, h, c.src(k));
                }
            } else {
                if constexpr (update) {
                    m2d::fabric_unicast_noc_unicast_write_with_state<UnicastWriteUpdateMask::DstAddr>(
                        s, h, c.src(k), c.write(k));
                } else {
                    m2d::fabric_unicast_noc_unicast_write_with_state(s, h, c.src(k));
                }
            }
        } else if constexpr (op == kOpAtomicInc) {
            constexpr auto kMask = UnicastAtomicIncUpdateMask::DstAddr | UnicastAtomicIncUpdateMask::Val;
            if constexpr (mcast) {
                if constexpr (update) {
                    m2d::fabric_multicast_noc_unicast_atomic_inc_with_state<kMask>(s, h, c.atomic_inc(k));
                } else {
                    m2d::fabric_multicast_noc_unicast_atomic_inc_with_state(s, h);
                }
            } else {
                if constexpr (update) {
                    m2d::fabric_unicast_noc_unicast_atomic_inc_with_state<kMask>(s, h, c.atomic_inc(k));
                } else {
                    m2d::fabric_unicast_noc_unicast_atomic_inc_with_state(s, h);
                }
            }
        } else if constexpr (op == kOpInlineWrite) {
            if constexpr (mcast) {
                if constexpr (update) {
                    m2d::fabric_multicast_noc_unicast_inline_write_with_state<UnicastInlineWriteUpdateMask::All>(
                        s, h, c.inline_write(k));
                } else {
                    m2d::fabric_multicast_noc_unicast_inline_write_with_state(s, h);
                }
            } else {
                if constexpr (update) {
                    m2d::fabric_unicast_noc_unicast_inline_write_with_state<UnicastInlineWriteUpdateMask::All>(
                        s, h, c.inline_write(k));
                } else {
                    m2d::fabric_unicast_noc_unicast_inline_write_with_state(s, h);
                }
            }
        } else if constexpr (op == kOpScatter) {
            if constexpr (mcast) {
                if constexpr (update) {
                    m2d::fabric_multicast_noc_scatter_write_with_state<UnicastScatterWriteUpdateMask::DstAddrs>(
                        s, h, c.src(k), c.scatter(k));
                } else {
                    m2d::fabric_multicast_noc_scatter_write_with_state(s, h, c.src(k));
                }
            } else {
                if constexpr (update) {
                    m2d::fabric_unicast_noc_scatter_write_with_state<UnicastScatterWriteUpdateMask::DstAddrs>(
                        s, h, c.src(k), c.scatter(k));
                } else {
                    m2d::fabric_unicast_noc_scatter_write_with_state(s, h, c.src(k));
                }
            }
        } else if constexpr (op == kOpFused) {
            constexpr auto kMask = UnicastFusedAtomicIncUpdateMask::WriteDstAddr |
                                   UnicastFusedAtomicIncUpdateMask::SemaphoreAddr |
                                   UnicastFusedAtomicIncUpdateMask::Val;
            if constexpr (mcast) {
                if constexpr (update) {
                    m2d::fabric_multicast_noc_fused_unicast_with_atomic_inc_with_state<kMask>(
                        s, h, c.src(k), c.fused(k));
                } else {
                    m2d::fabric_multicast_noc_fused_unicast_with_atomic_inc_with_state(s, h, c.src(k));
                }
            } else {
                if constexpr (update) {
                    m2d::fabric_unicast_noc_fused_unicast_with_atomic_inc_with_state<kMask>(s, h, c.src(k), c.fused(k));
                } else {
                    m2d::fabric_unicast_noc_fused_unicast_with_atomic_inc_with_state(s, h, c.src(k));
                }
            }
        } else {
            constexpr auto kMask = UnicastFusedScatterWriteAtomicIncUpdateMask::WriteDstAddrs |
                                   UnicastFusedScatterWriteAtomicIncUpdateMask::SemaphoreDstAddr |
                                   UnicastFusedScatterWriteAtomicIncUpdateMask::Val;
            if constexpr (mcast) {
                if constexpr (update) {
                    m2d::fabric_multicast_noc_fused_scatter_write_atomic_inc_with_state<kMask>(
                        s, h, c.src(k), c.fused_scatter(k));
                } else {
                    m2d::fabric_multicast_noc_fused_scatter_write_atomic_inc_with_state(s, h, c.src(k));
                }
            } else {
                if constexpr (update) {
                    m2d::fabric_unicast_noc_fused_scatter_write_atomic_inc_with_state<kMask>(
                        s, h, c.src(k), c.fused_scatter(k));
                } else {
                    m2d::fabric_unicast_noc_fused_scatter_write_atomic_inc_with_state(s, h, c.src(k));
                }
            }
        }
    }

    template <bool update>
    void manager_with_state(RoutingPlaneConnectionManager& cm, uint8_t route_id, uint32_t k) const {
        if constexpr (op == kOpWrite) {
            if constexpr (mcast) {
                if constexpr (update) {
                    m2d::fabric_multicast_noc_unicast_write_with_state<UnicastWriteUpdateMask::DstAddr>(
                        cm, route_id, c.src(k), c.write(k));
                } else {
                    m2d::fabric_multicast_noc_unicast_write_with_state(cm, route_id, c.src(k));
                }
            } else {
                if constexpr (update) {
                    m2d::fabric_unicast_noc_unicast_write_with_state<UnicastWriteUpdateMask::DstAddr>(
                        cm, route_id, c.src(k), c.write(k));
                } else {
                    m2d::fabric_unicast_noc_unicast_write_with_state(cm, route_id, c.src(k));
                }
            }
        } else if constexpr (op == kOpAtomicInc) {
            constexpr auto kMask = UnicastAtomicIncUpdateMask::DstAddr | UnicastAtomicIncUpdateMask::Val;
            if constexpr (mcast) {
                if constexpr (update) {
                    m2d::fabric_multicast_noc_unicast_atomic_inc_with_state<kMask>(cm, route_id, c.atomic_inc(k));
                } else {
                    m2d::fabric_multicast_noc_unicast_atomic_inc_with_state(cm, route_id);
                }
            } else {
                if constexpr (update) {
                    m2d::fabric_unicast_noc_unicast_atomic_inc_with_state<kMask>(cm, route_id, c.atomic_inc(k));
                } else {
                    m2d::fabric_unicast_noc_unicast_atomic_inc_with_state(cm, route_id);
                }
            }
        } else if constexpr (op == kOpInlineWrite) {
            if constexpr (mcast) {
                if constexpr (update) {
                    m2d::fabric_multicast_noc_unicast_inline_write_with_state<UnicastInlineWriteUpdateMask::All>(
                        cm, route_id, c.inline_write(k));
                } else {
                    m2d::fabric_multicast_noc_unicast_inline_write_with_state(cm, route_id);
                }
            } else {
                if constexpr (update) {
                    m2d::fabric_unicast_noc_unicast_inline_write_with_state<UnicastInlineWriteUpdateMask::All>(
                        cm, route_id, c.inline_write(k));
                } else {
                    m2d::fabric_unicast_noc_unicast_inline_write_with_state(cm, route_id);
                }
            }
        } else if constexpr (op == kOpScatter) {
            if constexpr (mcast) {
                if constexpr (update) {
                    m2d::fabric_multicast_noc_scatter_write_with_state<UnicastScatterWriteUpdateMask::DstAddrs>(
                        cm, route_id, c.src(k), c.scatter(k));
                } else {
                    m2d::fabric_multicast_noc_scatter_write_with_state(cm, route_id, c.src(k));
                }
            } else {
                if constexpr (update) {
                    m2d::fabric_unicast_noc_scatter_write_with_state<UnicastScatterWriteUpdateMask::DstAddrs>(
                        cm, route_id, c.src(k), c.scatter(k));
                } else {
                    m2d::fabric_unicast_noc_scatter_write_with_state(cm, route_id, c.src(k));
                }
            }
        } else if constexpr (op == kOpFused) {
            constexpr auto kMask = UnicastFusedAtomicIncUpdateMask::WriteDstAddr |
                                   UnicastFusedAtomicIncUpdateMask::SemaphoreAddr |
                                   UnicastFusedAtomicIncUpdateMask::Val;
            if constexpr (mcast) {
                if constexpr (update) {
                    m2d::fabric_multicast_noc_fused_unicast_with_atomic_inc_with_state<kMask>(
                        cm, route_id, c.src(k), c.fused(k));
                } else {
                    m2d::fabric_multicast_noc_fused_unicast_with_atomic_inc_with_state(cm, route_id, c.src(k));
                }
            } else {
                if constexpr (update) {
                    m2d::fabric_unicast_noc_fused_unicast_with_atomic_inc_with_state<kMask>(
                        cm, route_id, c.src(k), c.fused(k));
                } else {
                    m2d::fabric_unicast_noc_fused_unicast_with_atomic_inc_with_state(cm, route_id, c.src(k));
                }
            }
        } else {
            constexpr auto kMask = UnicastFusedScatterWriteAtomicIncUpdateMask::WriteDstAddrs |
                                   UnicastFusedScatterWriteAtomicIncUpdateMask::SemaphoreDstAddr |
                                   UnicastFusedScatterWriteAtomicIncUpdateMask::Val;
            if constexpr (mcast) {
                if constexpr (update) {
                    m2d::fabric_multicast_noc_fused_scatter_write_atomic_inc_with_state<kMask>(
                        cm, route_id, c.src(k), c.fused_scatter(k));
                } else {
                    m2d::fabric_multicast_noc_fused_scatter_write_atomic_inc_with_state(cm, route_id, c.src(k));
                }
            } else {
                if constexpr (update) {
                    m2d::fabric_unicast_noc_fused_scatter_write_atomic_inc_with_state<kMask>(
                        cm, route_id, c.src(k), c.fused_scatter(k));
                } else {
                    m2d::fabric_unicast_noc_fused_scatter_write_atomic_inc_with_state(cm, route_id, c.src(k));
                }
            }
        }
    }

    void source_inject(RoutingPlaneConnectionManager& cm, uint8_t route_id, uint32_t k, const MeshMcastRange& b) const {
        if constexpr (op == kOpWrite) {
            m2d::fabric_multicast_source_inject_noc_unicast_write(cm, route_id, b, c.src(k), kPayloadBytes, c.write(k));
        } else if constexpr (op == kOpAtomicInc) {
            m2d::fabric_multicast_source_inject_noc_unicast_atomic_inc(cm, route_id, b, c.atomic_inc(k));
        } else if constexpr (op == kOpFused) {
            m2d::fabric_multicast_source_inject_noc_fused_unicast_with_atomic_inc(
                cm, route_id, b, c.src(k), kPayloadBytes, c.fused(k));
        } else if constexpr (op == kOpFusedScatter) {
            m2d::fabric_multicast_source_inject_noc_fused_scatter_write_atomic_inc(
                cm, route_id, b, c.src(k), kPayloadBytes, c.fused_scatter(k));
        }
    }
};

void run_addrgen(SaturnWorkerSender* s, Header* h, const SlotCommands& c, uint8_t dev, const MeshMcastRange& range) {
    auto gen = [&](uint32_t k) { return SlotPageGen{c.x, c.y, c.dst_base + k * kSlotBytes, kPayloadBytes}; };
    auto sem = [&](uint32_t k) { return c.dst(k, kSemOffset); };
    const uint16_t inc = 1;
    // k + 1 increments make each slot's semaphore distinct: slot k is incremented by k + 1 in total.
    m2d::fabric_unicast_noc_unicast_write(s, h, dev, kMesh, c.src(0), gen(0), 0);
    m2d::fabric_unicast_noc_unicast_write_set_state(h, dev, kMesh, gen(1), 0);
    m2d::fabric_unicast_noc_unicast_write_with_state(s, h, dev, kMesh, c.src(1), gen(1), 0);
    m2d::fabric_unicast_noc_fused_unicast_with_atomic_inc(s, h, dev, kMesh, c.src(2), gen(2), 0, sem(2), 3 * inc);
    m2d::fabric_unicast_noc_fused_unicast_with_atomic_inc_set_state(h, dev, kMesh, gen(3), 0, sem(3), 4 * inc);
    m2d::fabric_unicast_noc_fused_unicast_with_atomic_inc_with_state(
        s, h, dev, kMesh, c.src(3), gen(3), 0, sem(3), 4 * inc);
    m2d::fabric_unicast_noc_scatter_write(s, h, dev, kMesh, c.src(4), gen(4), 0, 1);
    m2d::fabric_unicast_noc_scatter_write_set_state(h, dev, kMesh, gen(5), 0, 1);
    m2d::fabric_unicast_noc_scatter_write_with_state(s, h, dev, kMesh, c.src(5), gen(5), 0, 1);
    m2d::fabric_multicast_noc_unicast_write(s, h, 0, kMesh, range, c.src(6), gen(6), 0);
    m2d::fabric_multicast_noc_unicast_write_set_state(h, 0, kMesh, range, gen(7), 0);
    m2d::fabric_multicast_noc_unicast_write_with_state(s, h, 0, kMesh, range, c.src(7), gen(7), 0);
    m2d::fabric_multicast_noc_scatter_write(s, h, 0, kMesh, range, c.src(8), gen(8), 0, 1);
    m2d::fabric_multicast_noc_scatter_write_set_state(h, 0, kMesh, range, gen(9), 0, 1);
    m2d::fabric_multicast_noc_scatter_write_with_state(s, h, 0, kMesh, range, c.src(9), gen(9), 0, 1);
    m2d::fabric_multicast_noc_fused_unicast_with_atomic_inc(
        s, h, 0, kMesh, range, c.src(10), gen(10), 0, sem(10), 11 * inc);
    // The mcast fused set_state defaults to UpdateMask None: route and op only; with_state fills the rest.
    m2d::fabric_multicast_noc_fused_unicast_with_atomic_inc_set_state<UnicastFusedAtomicIncUpdateMask::All>(
        h, 0, kMesh, range, gen(11), 0, sem(11), 12 * inc);
    m2d::fabric_multicast_noc_fused_unicast_with_atomic_inc_with_state<
        UnicastFusedAtomicIncUpdateMask::WriteDstAddr | UnicastFusedAtomicIncUpdateMask::SemaphoreAddr |
        UnicastFusedAtomicIncUpdateMask::Val | UnicastFusedAtomicIncUpdateMask::PayloadSize>(
        s, h, c.src(11), gen(11), 0, sem(11), 12 * inc);
}

// 40 KiB pages, page p at dst_base + p * kLargePage from src_base + p * kLargePage; semaphore after the 6 pages.
//   0 unicast write set_state + with_state (pieces)      1 unicast fused set_state + with_state (pieces, then fused)
//   2, 3 unicast scatter set_state + with_state (two writes past 64 KiB, in pieces)
//   4 unicast write, non-stateful (the a2a layer splits) 5 multicast write set_state + with_state on R1 (pieces)
void run_addrgen_large(
    SaturnWorkerSender* s, Header* h, const SlotCommands& c, uint8_t dev, const MeshMcastRange& range) {
    constexpr uint32_t kLargePage = 40 * 1024;
    const SlotPageGen gen{c.x, c.y, c.dst_base, kLargePage};
    const uint64_t sem = ::get_noc_addr(c.x, c.y, c.dst_base + 6 * kLargePage);
    auto src = [&](uint32_t p) { return c.src_base + p * kLargePage; };
    m2d::fabric_unicast_noc_unicast_write_set_state(h, dev, kMesh, gen, 0);
    m2d::fabric_unicast_noc_unicast_write_with_state(s, h, dev, kMesh, src(0), gen, 0);
    m2d::fabric_unicast_noc_fused_unicast_with_atomic_inc_set_state(h, dev, kMesh, gen, 1, sem, 1);
    m2d::fabric_unicast_noc_fused_unicast_with_atomic_inc_with_state(s, h, dev, kMesh, src(1), gen, 1, sem, 1);
    m2d::fabric_unicast_noc_scatter_write_set_state(h, dev, kMesh, gen, 2, 3);
    m2d::fabric_unicast_noc_scatter_write_with_state(s, h, dev, kMesh, src(2), gen, 2, 3);
    m2d::fabric_unicast_noc_unicast_write(s, h, dev, kMesh, src(4), gen, 4);
    m2d::fabric_multicast_noc_unicast_write_set_state(h, 0, kMesh, range, gen, 5);
    m2d::fabric_multicast_noc_unicast_write_with_state(s, h, 0, kMesh, range, src(5), gen, 5);
}

void kernel_main() {
    uint32_t i = 0;
    const SlotCommands cmds{get_vararg(i++), get_vararg(i++), get_vararg(i++), get_vararg(i++)};
    const uint32_t done_l1 = get_vararg(i++);
    const uint8_t uni_dev = static_cast<uint8_t>(get_vararg(i++));
    const uint8_t wrong_dev = static_cast<uint8_t>(get_vararg(i++));
    const MeshMcastRange r1 = unpack_range(get_vararg(i++));
    const MeshMcastRange r2 = unpack_range(get_vararg(i++));
    const MeshMcastRange r3 = unpack_range(get_vararg(i++));

    std::size_t arg_idx = kNumFixedArgs;
    auto cm = RoutingPlaneConnectionManager::build_from_args<
        RoutingPlaneConnectionManager::BUILD_ONLY,
        tt::tt_fabric::get_fabric_worker_noc(),
        /*sem_args_are_l1_addresses=*/true>(arg_idx, 2);

    SaturnWorkerSender sender;
    sender.init_from_connection_record();

    PacketHeaderPool::reset();
    Header* header = PacketHeaderPool::allocate_header();
    Header* header2 = PacketHeaderPool::allocate_header();
    const uint8_t route_id = PacketHeaderPool::allocate_header_n(2);
    const MeshMcastRange cm_ranges[2] = {r2, r3};

    if constexpr (family == kFamilyUnicast || family == kFamilyMulticast) {
        constexpr bool mcast = family == kFamilyMulticast;
        const Calls<mcast> calls{cmds, uni_dev, r1};
        calls.client(&sender, header, 0, uni_dev);
        calls.manager(cm, route_id, 1, cm_ranges);
        calls.set_state(header, 2);
        calls.template with_state<false>(&sender, header, 2);
        calls.template with_state<true>(&sender, header, 3);
        calls.manager_set_state(cm, route_id, 4, cm_ranges);
        calls.template manager_with_state<false>(cm, route_id, 4);
        calls.template manager_with_state<true>(cm, route_id, 5);
        // SetRoute = false: the route from a set_state on header2 (D / R1), whatever the call's own destination.
        constexpr bool has_set_route = mcast ? (op == kOpWrite || op == kOpFused || op == kOpFusedScatter)
                                             : (op != kOpAtomicInc && op != kOpInlineWrite);
        if constexpr (has_set_route) {
            calls.set_state(header2, 6);
            calls.template client<false>(&sender, header2, 6, wrong_dev);
        }
        if constexpr (mcast && op != kOpInlineWrite && op != kOpScatter) {
            calls.source_inject(cm, route_id, 7, r2);
        }
    } else if constexpr (family == kFamilyAddrgen) {
        run_addrgen(&sender, header, cmds, uni_dev, r1);
    } else {
        run_addrgen_large(&sender, header, cmds, uni_dev, r1);
    }

    signal_done(done_l1);
}
