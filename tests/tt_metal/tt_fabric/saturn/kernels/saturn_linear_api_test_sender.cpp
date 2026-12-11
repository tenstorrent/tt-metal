// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Drives every linear (1D) fabric API entry point (tt_metal/fabric/hw/inc/linear/api.h) on Saturn for one op, then
// sets its local done word to 1. Each call writes its own slot (saturn_api_test_common.hpp) on the destinations its
// route names; the host checks every slot on every module.
//
// Compile args: op (kOp*), family (kFamilyUnicast / kFamilyMulticast / kFamilySparse).
// Runtime args: dst_x, dst_y, dst_base, src_base, done_l1, e_hops, w_hops, m_start, m_range, w_range, sparse_hops,
//   cm_e_hops, cm_w_hops, then a 2-connection RoutingPlaneConnectionManager (EAST, WEST) as build_from_args reads it.
//
// Slots, unicast family (E = the client_interface whose direction is EAST, W = WEST, CM = the connection manager):
//   0  E, num_hops e_hops                         1  W, num_hops w_hops
//   2  CM {E: cm_e_hops, W: cm_w_hops}            3  set_state(e_hops) + with_state on E
//   4  the same header, with_state updating the destination (and value) to slot 4
//   5  CM set_state {cm_e_hops, cm_w_hops} + CM with_state      6  CM with_state updated to slot 6
// Multicast family: as unicast with E = (m_start, m_range), W = (1, w_range), CM = {E: (m_start, m_range),
//   W: (1, w_range)}.
// Sparse family (op ignored): 0 sparse write on E (sparse_hops), 1 sparse write CM {E: sparse_hops, W: 0b1},
//   2 sparse scatter on E: the two chips of sparse_hops get 1 and 2 pages of kSparsePageBytes at slot 2 + i *
//   kSparsePagePitch (i = the page's index in the flat list). Also calls the 1D route helpers (no-ops in 1D).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "tt_metal/fabric/hw/inc/saturn/saturn_worker_sender.hpp"
#include "saturn_api_test_common.hpp"

namespace lin = tt::tt_fabric::linear::experimental;
using namespace saturn_api_test;
using tt::tt_fabric::RoutingPlaneConnectionManager;
using tt::tt_fabric::saturn::SaturnWorkerSender;

constexpr uint32_t op = get_arg(args::op);
constexpr uint32_t family = get_arg(args::family);

constexpr uint32_t kFamilyUnicast = 0;
constexpr uint32_t kFamilyMulticast = 1;
constexpr uint32_t kFamilySparse = 2;
constexpr uint32_t kNumFixedArgs = 13;

using Header = volatile PACKET_HEADER_TYPE;

// ---- One op, every entry point. `route` is num_hops (unicast) or {start, range} (multicast). ----

struct LineRoute {
    uint8_t start;
    uint8_t range;
};

template <bool mcast>
struct Calls {
    const SlotCommands& c;

    // Non-stateful, on a client_interface.
    void client(SaturnWorkerSender* s, Header* h, uint32_t k, LineRoute r) const {
        if constexpr (!mcast) {
            if constexpr (op == kOpWrite) {
                lin::fabric_unicast_noc_unicast_write(s, h, c.src(k), kPayloadBytes, c.write(k), r.start);
            } else if constexpr (op == kOpAtomicInc) {
                lin::fabric_unicast_noc_unicast_atomic_inc(s, h, c.atomic_inc(k), r.start);
            } else if constexpr (op == kOpInlineWrite) {
                lin::fabric_unicast_noc_unicast_inline_write(s, h, c.inline_write(k), r.start);
            } else if constexpr (op == kOpScatter) {
                lin::fabric_unicast_noc_scatter_write(s, h, c.src(k), kPayloadBytes, c.scatter(k), r.start);
            } else if constexpr (op == kOpFused) {
                lin::fabric_unicast_noc_fused_unicast_with_atomic_inc(
                    s, h, c.src(k), kPayloadBytes, c.fused(k), r.start);
            } else {
                lin::fabric_unicast_noc_fused_scatter_write_atomic_inc(
                    s, h, c.src(k), kPayloadBytes, c.fused_scatter(k), r.start);
            }
        } else {
            if constexpr (op == kOpWrite) {
                lin::fabric_multicast_noc_unicast_write(s, h, c.src(k), kPayloadBytes, c.write(k), r.start, r.range);
            } else if constexpr (op == kOpAtomicInc) {
                lin::fabric_multicast_noc_unicast_atomic_inc(s, h, c.atomic_inc(k), r.start, r.range);
            } else if constexpr (op == kOpInlineWrite) {
                lin::fabric_multicast_noc_unicast_inline_write(s, h, c.inline_write(k), r.start, r.range);
            } else if constexpr (op == kOpScatter) {
                lin::fabric_multicast_noc_scatter_write(s, h, c.src(k), kPayloadBytes, c.scatter(k), r.start, r.range);
            } else if constexpr (op == kOpFused) {
                lin::fabric_multicast_noc_fused_unicast_with_atomic_inc(
                    s, h, c.src(k), kPayloadBytes, c.fused(k), r.start, r.range);
            } else {
                lin::fabric_multicast_noc_fused_scatter_write_atomic_inc(
                    s, h, c.src(k), kPayloadBytes, c.fused_scatter(k), r.start, r.range);
            }
        }
    }

    // Non-stateful, on a connection manager (one route per connection).
    void manager(
        RoutingPlaneConnectionManager& cm, uint8_t route_id, uint32_t k, uint8_t* start, uint8_t* range) const {
        if constexpr (!mcast) {
            if constexpr (op == kOpWrite) {
                lin::fabric_unicast_noc_unicast_write(cm, route_id, c.src(k), kPayloadBytes, c.write(k), start);
            } else if constexpr (op == kOpAtomicInc) {
                lin::fabric_unicast_noc_unicast_atomic_inc(cm, route_id, c.atomic_inc(k), start);
            } else if constexpr (op == kOpInlineWrite) {
                lin::fabric_unicast_noc_unicast_inline_write(cm, route_id, c.inline_write(k), start);
            } else if constexpr (op == kOpScatter) {
                lin::fabric_unicast_noc_scatter_write(cm, route_id, c.src(k), kPayloadBytes, c.scatter(k), start);
            } else if constexpr (op == kOpFused) {
                lin::fabric_unicast_noc_fused_unicast_with_atomic_inc(
                    cm, route_id, c.src(k), kPayloadBytes, c.fused(k), start);
            } else {
                lin::fabric_unicast_noc_fused_scatter_write_atomic_inc(
                    cm, route_id, c.src(k), kPayloadBytes, c.fused_scatter(k), start);
            }
        } else {
            if constexpr (op == kOpWrite) {
                lin::fabric_multicast_noc_unicast_write(
                    cm, route_id, c.src(k), kPayloadBytes, c.write(k), start, range);
            } else if constexpr (op == kOpAtomicInc) {
                lin::fabric_multicast_noc_unicast_atomic_inc(cm, route_id, c.atomic_inc(k), start, range);
            } else if constexpr (op == kOpInlineWrite) {
                lin::fabric_multicast_noc_unicast_inline_write(cm, route_id, c.inline_write(k), start, range);
            } else if constexpr (op == kOpScatter) {
                lin::fabric_multicast_noc_scatter_write(
                    cm, route_id, c.src(k), kPayloadBytes, c.scatter(k), start, range);
            } else if constexpr (op == kOpFused) {
                lin::fabric_multicast_noc_fused_unicast_with_atomic_inc(
                    cm, route_id, c.src(k), kPayloadBytes, c.fused(k), start, range);
            } else {
                lin::fabric_multicast_noc_fused_scatter_write_atomic_inc(
                    cm, route_id, c.src(k), kPayloadBytes, c.fused_scatter(k), start, range);
            }
        }
    }

    // _set_state for slot k on a client header: every field.
    void set_state(Header* h, uint32_t k, LineRoute r) const {
        using namespace tt::tt_fabric::common::experimental;
        if constexpr (!mcast) {
            if constexpr (op == kOpWrite) {
                lin::fabric_unicast_noc_unicast_write_set_state<UnicastWriteUpdateMask::All>(
                    h, r.start, c.write(k), kPayloadBytes);
            } else if constexpr (op == kOpAtomicInc) {
                lin::fabric_unicast_noc_unicast_atomic_inc_set_state<UnicastAtomicIncUpdateMask::All>(
                    h, r.start, c.atomic_inc(k));
            } else if constexpr (op == kOpInlineWrite) {
                lin::fabric_unicast_noc_unicast_inline_write_set_state<UnicastInlineWriteUpdateMask::All>(
                    h, r.start, c.inline_write(k));
            } else if constexpr (op == kOpScatter) {
                lin::fabric_unicast_noc_scatter_write_set_state<UnicastScatterWriteUpdateMask::All>(
                    h, r.start, c.scatter(k), kPayloadBytes);
            } else if constexpr (op == kOpFused) {
                lin::fabric_unicast_noc_fused_unicast_with_atomic_inc_set_state<UnicastFusedAtomicIncUpdateMask::All>(
                    h, r.start, c.fused(k), kPayloadBytes);
            } else {
                lin::fabric_unicast_noc_fused_scatter_write_atomic_inc_set_state<
                    UnicastFusedScatterWriteAtomicIncUpdateMask::All>(h, r.start, c.fused_scatter(k), kPayloadBytes);
            }
        } else {
            if constexpr (op == kOpWrite) {
                lin::fabric_multicast_noc_unicast_write_set_state<UnicastWriteUpdateMask::All>(
                    h, r.start, r.range, c.write(k), kPayloadBytes);
            } else if constexpr (op == kOpAtomicInc) {
                lin::fabric_multicast_noc_unicast_atomic_inc_set_state<UnicastAtomicIncUpdateMask::All>(
                    h, r.start, r.range, c.atomic_inc(k));
            } else if constexpr (op == kOpInlineWrite) {
                lin::fabric_multicast_noc_unicast_inline_write_set_state<UnicastInlineWriteUpdateMask::All>(
                    h, r.start, r.range, c.inline_write(k));
            } else if constexpr (op == kOpScatter) {
                lin::fabric_multicast_noc_scatter_write_set_state<UnicastScatterWriteUpdateMask::All>(
                    h, r.start, r.range, c.scatter(k), kPayloadBytes);
            } else if constexpr (op == kOpFused) {
                lin::fabric_multicast_noc_fused_unicast_with_atomic_inc_set_state<UnicastFusedAtomicIncUpdateMask::All>(
                    h, r.start, r.range, c.fused(k), kPayloadBytes);
            } else {
                lin::fabric_multicast_noc_fused_scatter_write_atomic_inc_set_state<
                    UnicastFusedScatterWriteAtomicIncUpdateMask::All>(
                    h, r.start, r.range, c.fused_scatter(k), kPayloadBytes);
            }
        }
    }

    void manager_set_state(
        RoutingPlaneConnectionManager& cm, uint8_t route_id, uint32_t k, uint8_t* start, uint8_t* range) const {
        using namespace tt::tt_fabric::common::experimental;
        if constexpr (!mcast) {
            if constexpr (op == kOpWrite) {
                lin::fabric_unicast_noc_unicast_write_set_state<UnicastWriteUpdateMask::All>(
                    cm, route_id, start, c.write(k), kPayloadBytes);
            } else if constexpr (op == kOpAtomicInc) {
                lin::fabric_unicast_noc_unicast_atomic_inc_set_state<UnicastAtomicIncUpdateMask::All>(
                    cm, route_id, start, c.atomic_inc(k));
            } else if constexpr (op == kOpInlineWrite) {
                lin::fabric_unicast_noc_unicast_inline_write_set_state<UnicastInlineWriteUpdateMask::All>(
                    cm, route_id, start, c.inline_write(k));
            } else if constexpr (op == kOpScatter) {
                lin::fabric_unicast_noc_scatter_write_set_state<UnicastScatterWriteUpdateMask::All>(
                    cm, route_id, start, c.scatter(k), kPayloadBytes);
            } else if constexpr (op == kOpFused) {
                lin::fabric_unicast_noc_fused_unicast_with_atomic_inc_set_state<UnicastFusedAtomicIncUpdateMask::All>(
                    cm, route_id, start, c.fused(k), kPayloadBytes);
            } else {
                lin::fabric_unicast_noc_fused_scatter_write_atomic_inc_set_state<
                    UnicastFusedScatterWriteAtomicIncUpdateMask::All>(
                    cm, route_id, start, c.fused_scatter(k), kPayloadBytes);
            }
        } else {
            if constexpr (op == kOpWrite) {
                lin::fabric_multicast_noc_unicast_write_set_state<UnicastWriteUpdateMask::All>(
                    cm, route_id, start, range, c.write(k), kPayloadBytes);
            } else if constexpr (op == kOpAtomicInc) {
                lin::fabric_multicast_noc_unicast_atomic_inc_set_state<UnicastAtomicIncUpdateMask::All>(
                    cm, route_id, start, range, c.atomic_inc(k));
            } else if constexpr (op == kOpInlineWrite) {
                lin::fabric_multicast_noc_unicast_inline_write_set_state<UnicastInlineWriteUpdateMask::All>(
                    cm, route_id, start, range, c.inline_write(k));
            } else if constexpr (op == kOpScatter) {
                lin::fabric_multicast_noc_scatter_write_set_state<UnicastScatterWriteUpdateMask::All>(
                    cm, route_id, start, range, c.scatter(k), kPayloadBytes);
            } else if constexpr (op == kOpFused) {
                lin::fabric_multicast_noc_fused_unicast_with_atomic_inc_set_state<UnicastFusedAtomicIncUpdateMask::All>(
                    cm, route_id, start, range, c.fused(k), kPayloadBytes);
            } else {
                lin::fabric_multicast_noc_fused_scatter_write_atomic_inc_set_state<
                    UnicastFusedScatterWriteAtomicIncUpdateMask::All>(
                    cm, route_id, start, range, c.fused_scatter(k), kPayloadBytes);
            }
        }
    }

    // _with_state on a client header. `k_state` is the slot the header was set up for; with `update` the call moves the
    // destination (and the increment / inline value) to slot k.
    template <bool update>
    void with_state(SaturnWorkerSender* s, Header* h, uint32_t k) const {
        using namespace tt::tt_fabric::common::experimental;
        if constexpr (!mcast) {
            if constexpr (op == kOpWrite) {
                if constexpr (update) {
                    lin::fabric_unicast_noc_unicast_write_with_state<UnicastWriteUpdateMask::DstAddr>(
                        s, h, c.src(k), c.write(k));
                } else {
                    lin::fabric_unicast_noc_unicast_write_with_state(s, h, c.src(k));
                }
            } else if constexpr (op == kOpAtomicInc) {
                if constexpr (update) {
                    lin::fabric_unicast_noc_unicast_atomic_inc_with_state<
                        UnicastAtomicIncUpdateMask::DstAddr | UnicastAtomicIncUpdateMask::Val>(s, h, c.atomic_inc(k));
                } else {
                    lin::fabric_unicast_noc_unicast_atomic_inc_with_state(s, h);
                }
            } else if constexpr (op == kOpInlineWrite) {
                if constexpr (update) {
                    lin::fabric_unicast_noc_unicast_inline_write_with_state<UnicastInlineWriteUpdateMask::All>(
                        s, h, c.inline_write(k));
                } else {
                    lin::fabric_unicast_noc_unicast_inline_write_with_state(s, h);
                }
            } else if constexpr (op == kOpScatter) {
                if constexpr (update) {
                    lin::fabric_unicast_noc_scatter_write_with_state<UnicastScatterWriteUpdateMask::DstAddrs>(
                        s, h, c.src(k), c.scatter(k));
                } else {
                    lin::fabric_unicast_noc_scatter_write_with_state(s, h, c.src(k));
                }
            } else if constexpr (op == kOpFused) {
                if constexpr (update) {
                    lin::fabric_unicast_noc_fused_unicast_with_atomic_inc_with_state<
                        UnicastFusedAtomicIncUpdateMask::WriteDstAddr | UnicastFusedAtomicIncUpdateMask::SemaphoreAddr |
                        UnicastFusedAtomicIncUpdateMask::Val>(s, h, c.src(k), c.fused(k));
                } else {
                    lin::fabric_unicast_noc_fused_unicast_with_atomic_inc_with_state(s, h, c.src(k));
                }
            } else {
                if constexpr (update) {
                    lin::fabric_unicast_noc_fused_scatter_write_atomic_inc_with_state<
                        UnicastFusedScatterWriteAtomicIncUpdateMask::WriteDstAddrs |
                        UnicastFusedScatterWriteAtomicIncUpdateMask::SemaphoreDstAddr |
                        UnicastFusedScatterWriteAtomicIncUpdateMask::Val>(s, h, c.src(k), c.fused_scatter(k));
                } else {
                    lin::fabric_unicast_noc_fused_scatter_write_atomic_inc_with_state(s, h, c.src(k));
                }
            }
        } else {
            if constexpr (op == kOpWrite) {
                if constexpr (update) {
                    lin::fabric_multicast_noc_unicast_write_with_state<UnicastWriteUpdateMask::DstAddr>(
                        s, h, c.src(k), c.write(k));
                } else {
                    lin::fabric_multicast_noc_unicast_write_with_state(s, h, c.src(k));
                }
            } else if constexpr (op == kOpAtomicInc) {
                if constexpr (update) {
                    lin::fabric_multicast_noc_unicast_atomic_inc_with_state<
                        UnicastAtomicIncUpdateMask::DstAddr | UnicastAtomicIncUpdateMask::Val>(s, h, c.atomic_inc(k));
                } else {
                    lin::fabric_multicast_noc_unicast_atomic_inc_with_state(s, h);
                }
            } else if constexpr (op == kOpInlineWrite) {
                if constexpr (update) {
                    lin::fabric_multicast_noc_unicast_inline_write_with_state<UnicastInlineWriteUpdateMask::All>(
                        s, h, c.inline_write(k));
                } else {
                    lin::fabric_multicast_noc_unicast_inline_write_with_state(s, h);
                }
            } else if constexpr (op == kOpScatter) {
                if constexpr (update) {
                    lin::fabric_multicast_noc_scatter_write_with_state<UnicastScatterWriteUpdateMask::DstAddrs>(
                        s, h, c.src(k), c.scatter(k));
                } else {
                    lin::fabric_multicast_noc_scatter_write_with_state(s, h, c.src(k));
                }
            } else if constexpr (op == kOpFused) {
                if constexpr (update) {
                    lin::fabric_multicast_noc_fused_unicast_with_atomic_inc_with_state<
                        UnicastFusedAtomicIncUpdateMask::WriteDstAddr | UnicastFusedAtomicIncUpdateMask::SemaphoreAddr |
                        UnicastFusedAtomicIncUpdateMask::Val>(s, h, c.src(k), c.fused(k));
                } else {
                    lin::fabric_multicast_noc_fused_unicast_with_atomic_inc_with_state(s, h, c.src(k));
                }
            } else {
                if constexpr (update) {
                    lin::fabric_multicast_noc_fused_scatter_write_atomic_inc_with_state<
                        UnicastFusedScatterWriteAtomicIncUpdateMask::WriteDstAddrs |
                        UnicastFusedScatterWriteAtomicIncUpdateMask::SemaphoreDstAddr |
                        UnicastFusedScatterWriteAtomicIncUpdateMask::Val>(s, h, c.src(k), c.fused_scatter(k));
                } else {
                    lin::fabric_multicast_noc_fused_scatter_write_atomic_inc_with_state(s, h, c.src(k));
                }
            }
        }
    }

    template <bool update>
    void manager_with_state(RoutingPlaneConnectionManager& cm, uint8_t route_id, uint32_t k) const {
        using namespace tt::tt_fabric::common::experimental;
        if constexpr (!mcast) {
            if constexpr (op == kOpWrite) {
                if constexpr (update) {
                    lin::fabric_unicast_noc_unicast_write_with_state<UnicastWriteUpdateMask::DstAddr>(
                        cm, route_id, c.src(k), c.write(k));
                } else {
                    lin::fabric_unicast_noc_unicast_write_with_state(cm, route_id, c.src(k));
                }
            } else if constexpr (op == kOpAtomicInc) {
                if constexpr (update) {
                    lin::fabric_unicast_noc_unicast_atomic_inc_with_state<
                        UnicastAtomicIncUpdateMask::DstAddr | UnicastAtomicIncUpdateMask::Val>(
                        cm, route_id, c.atomic_inc(k));
                } else {
                    lin::fabric_unicast_noc_unicast_atomic_inc_with_state(cm, route_id);
                }
            } else if constexpr (op == kOpInlineWrite) {
                if constexpr (update) {
                    lin::fabric_unicast_noc_unicast_inline_write_with_state<UnicastInlineWriteUpdateMask::All>(
                        cm, route_id, c.inline_write(k));
                } else {
                    lin::fabric_unicast_noc_unicast_inline_write_with_state(cm, route_id);
                }
            } else if constexpr (op == kOpScatter) {
                if constexpr (update) {
                    lin::fabric_unicast_noc_scatter_write_with_state<UnicastScatterWriteUpdateMask::DstAddrs>(
                        cm, route_id, c.src(k), c.scatter(k));
                } else {
                    lin::fabric_unicast_noc_scatter_write_with_state(cm, route_id, c.src(k));
                }
            } else if constexpr (op == kOpFused) {
                if constexpr (update) {
                    lin::fabric_unicast_noc_fused_unicast_with_atomic_inc_with_state<
                        UnicastFusedAtomicIncUpdateMask::WriteDstAddr | UnicastFusedAtomicIncUpdateMask::SemaphoreAddr |
                        UnicastFusedAtomicIncUpdateMask::Val>(cm, route_id, c.src(k), c.fused(k));
                } else {
                    lin::fabric_unicast_noc_fused_unicast_with_atomic_inc_with_state(cm, route_id, c.src(k));
                }
            } else {
                if constexpr (update) {
                    lin::fabric_unicast_noc_fused_scatter_write_atomic_inc_with_state<
                        UnicastFusedScatterWriteAtomicIncUpdateMask::WriteDstAddrs |
                        UnicastFusedScatterWriteAtomicIncUpdateMask::SemaphoreDstAddr |
                        UnicastFusedScatterWriteAtomicIncUpdateMask::Val>(cm, route_id, c.src(k), c.fused_scatter(k));
                } else {
                    lin::fabric_unicast_noc_fused_scatter_write_atomic_inc_with_state(cm, route_id, c.src(k));
                }
            }
        } else {
            if constexpr (op == kOpWrite) {
                if constexpr (update) {
                    lin::fabric_multicast_noc_unicast_write_with_state<UnicastWriteUpdateMask::DstAddr>(
                        cm, route_id, c.src(k), c.write(k));
                } else {
                    lin::fabric_multicast_noc_unicast_write_with_state(cm, route_id, c.src(k));
                }
            } else if constexpr (op == kOpAtomicInc) {
                if constexpr (update) {
                    lin::fabric_multicast_noc_unicast_atomic_inc_with_state<
                        UnicastAtomicIncUpdateMask::DstAddr | UnicastAtomicIncUpdateMask::Val>(
                        cm, route_id, c.atomic_inc(k));
                } else {
                    lin::fabric_multicast_noc_unicast_atomic_inc_with_state(cm, route_id);
                }
            } else if constexpr (op == kOpInlineWrite) {
                if constexpr (update) {
                    lin::fabric_multicast_noc_unicast_inline_write_with_state<UnicastInlineWriteUpdateMask::All>(
                        cm, route_id, c.inline_write(k));
                } else {
                    lin::fabric_multicast_noc_unicast_inline_write_with_state(cm, route_id);
                }
            } else if constexpr (op == kOpScatter) {
                if constexpr (update) {
                    lin::fabric_multicast_noc_scatter_write_with_state<UnicastScatterWriteUpdateMask::DstAddrs>(
                        cm, route_id, c.src(k), c.scatter(k));
                } else {
                    lin::fabric_multicast_noc_scatter_write_with_state(cm, route_id, c.src(k));
                }
            } else if constexpr (op == kOpFused) {
                if constexpr (update) {
                    lin::fabric_multicast_noc_fused_unicast_with_atomic_inc_with_state<
                        UnicastFusedAtomicIncUpdateMask::WriteDstAddr | UnicastFusedAtomicIncUpdateMask::SemaphoreAddr |
                        UnicastFusedAtomicIncUpdateMask::Val>(cm, route_id, c.src(k), c.fused(k));
                } else {
                    lin::fabric_multicast_noc_fused_unicast_with_atomic_inc_with_state(cm, route_id, c.src(k));
                }
            } else {
                if constexpr (update) {
                    lin::fabric_multicast_noc_fused_scatter_write_atomic_inc_with_state<
                        UnicastFusedScatterWriteAtomicIncUpdateMask::WriteDstAddrs |
                        UnicastFusedScatterWriteAtomicIncUpdateMask::SemaphoreDstAddr |
                        UnicastFusedScatterWriteAtomicIncUpdateMask::Val>(cm, route_id, c.src(k), c.fused_scatter(k));
                } else {
                    lin::fabric_multicast_noc_fused_scatter_write_atomic_inc_with_state(cm, route_id, c.src(k));
                }
            }
        }
    }
};

void kernel_main() {
    uint32_t i = 0;
    const SlotCommands cmds{get_vararg(i++), get_vararg(i++), get_vararg(i++), get_vararg(i++)};
    const uint32_t done_l1 = get_vararg(i++);
    const uint8_t e_hops = static_cast<uint8_t>(get_vararg(i++));
    const uint8_t w_hops = static_cast<uint8_t>(get_vararg(i++));
    const uint8_t m_start = static_cast<uint8_t>(get_vararg(i++));
    const uint8_t m_range = static_cast<uint8_t>(get_vararg(i++));
    const uint8_t w_range = static_cast<uint8_t>(get_vararg(i++));
    const uint16_t sparse_hops = static_cast<uint16_t>(get_vararg(i++));
    const uint8_t cm_e_hops = static_cast<uint8_t>(get_vararg(i++));
    const uint8_t cm_w_hops = static_cast<uint8_t>(get_vararg(i++));

    // Two connections, EAST then WEST. Built only: nothing is opened (the slot senders are not used on Saturn).
    std::size_t arg_idx = kNumFixedArgs;
    auto cm = RoutingPlaneConnectionManager::build_from_args<
        RoutingPlaneConnectionManager::BUILD_ONLY,
        tt::tt_fabric::get_fabric_worker_noc(),
        /*sem_args_are_l1_addresses=*/true>(arg_idx, 2);

    SaturnWorkerSender east;
    east.init_from_connection_record(eth_chan_directions::EAST);
    SaturnWorkerSender west;
    west.init_from_connection_record(eth_chan_directions::WEST);

    PacketHeaderPool::reset();
    Header* header = PacketHeaderPool::allocate_header();
    const uint8_t route_id = PacketHeaderPool::allocate_header_n(2);

    if constexpr (family == kFamilyUnicast || family == kFamilyMulticast) {
        constexpr bool mcast = family == kFamilyMulticast;
        const Calls<mcast> calls{cmds};
        const LineRoute e_route = mcast ? LineRoute{m_start, m_range} : LineRoute{e_hops, 1};
        const LineRoute w_route = mcast ? LineRoute{1, w_range} : LineRoute{w_hops, 1};
        uint8_t cm_start[2] = {mcast ? m_start : cm_e_hops, mcast ? uint8_t(1) : cm_w_hops};
        uint8_t cm_range[2] = {mcast ? m_range : uint8_t(1), mcast ? w_range : uint8_t(1)};

        calls.client(&east, header, 0, e_route);
        calls.client(&west, header, 1, w_route);
        calls.manager(cm, route_id, 2, cm_start, cm_range);
        calls.set_state(header, 3, e_route);
        calls.template with_state<false>(&east, header, 3);
        calls.template with_state<true>(&east, header, 4);
        calls.manager_set_state(cm, route_id, 5, cm_start, cm_range);
        calls.template manager_with_state<false>(cm, route_id, 5);
        calls.template manager_with_state<true>(cm, route_id, 6);
    } else {
        // The 1D route helpers set nothing on a 1D build (the stateful calls carry their own hop counts).
        uint8_t helper_range[2] = {1, 1};
        lin::fabric_set_unicast_route(cm, header, 0);
        lin::fabric_set_mcast_route(cm, header, helper_range, 0);

        lin::fabric_sparse_multicast_noc_unicast_write(
            &east, header, cmds.src(0), kPayloadBytes, cmds.write(0), sparse_hops);
        uint16_t cm_hops[2] = {sparse_hops, 0b1};
        lin::fabric_sparse_multicast_noc_unicast_write(
            cm, route_id, cmds.src(1), kPayloadBytes, cmds.write(1), cm_hops);

        tt::tt_fabric::NocSparseMulticastWriteCommandHeader sparse{};
        for (uint32_t d = 0; d < 3; d++) {
            sparse.noc_address[d] = cmds.dst(2, d * kSparsePagePitch);
        }
        sparse.counts[0] = 1;
        sparse.counts[1] = 2;
        sparse.num_dests = 3;
        sparse.num_chips = 2;
        lin::fabric_sparse_multicast_noc_scatter_write(
            &east, header, cmds.src(2), kSparsePageBytes, sparse, sparse_hops);
    }

    signal_done(done_l1);
}
