// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// TODO(saturn-mock): temporary TT-sim-only kludge (test_tt_fabric saturn_mock mode, see
// tt_fabric_test_saturn_mock.hpp).
//
// Sender of a saturn_mock sender core: sends the core's traffic configs (tt_fabric_saturn_mock_common.hpp)
// round-robin, one packet per config per turn, to the module's Saturn router. Payloads come from the producer's DFB
// entries, in the same order. Compile arg use_a2a picks which API surface the kernel calls (all of them publish
// through SaturnWorkerSender::publish(), the one Saturn publish path; they differ only in who owns the transaction id):
//   1  the config's route (kCfgRouteKind): AllToAll configs through the header-less a2a API
//      (tt_metal/fabric/hw/inc/a2a/api.h), each packet one fabric_multicast_noc_* call to the config's peers; 1D
//      configs through the linear API (hops along a direction, from a SaturnWorkerSender whose direction is the
//      route's); 2D configs through the mesh API (a chip id, or one multicast per branch). A payload call returns
//      once the router has read the entry, which is then popped.
//   0  the Fabric worker API (fabric_pull.hpp, AllToAll peer masks) on FabricDataflowBuffer entries: each request
//      carries its entry's transaction id, and the kernel waits for the router's credits for every source read
//      (FabricDataflowBuffer::finish).
// Then it sets its local done word; the host polls the done words and only then raises the router teardown (workers
// never tear the router down).
//
// With flow control the sender waits for receiver credits before it reuses a ring slot, and finishes only once every
// receiver has returned a credit for every packet.
//
// The host may set the abort word (done_l1 + kAbortOffset) to end the credit waits; the sender then sends the rest
// without credits and reports done = 2.
//
// Runtime args: table_l1, done_l1.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/fabric_dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/a2a/api.h"
#include "tt_metal/fabric/hw/inc/fabric_pull.hpp"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "tt_metal/fabric/hw/inc/mesh/api.h"
#include "tt_metal/fabric/hw/inc/saturn/saturn_worker_sender.hpp"
#include "tt_fabric_saturn_mock_common.hpp"

using namespace tt::tt_fabric::fabric_tests;
using namespace tt::tt_fabric::fabric_tests::saturn_mock;

constexpr uint32_t kMaxConfigs = get_arg(args::max_configs);
constexpr bool kUseA2a = get_arg(args::use_a2a) != 0;
constexpr auto kTopology = tt::tt_fabric::Topology::AllToAll;

namespace {
volatile uint32_t* uncached(uint32_t l1_addr) {
    return reinterpret_cast<volatile uint32_t*>(static_cast<uintptr_t>(l1_addr) + MEM_L1_UNCACHED_BASE);
}

// Fewest credits any receiver of the config has returned (flow control).
uint32_t min_returned_credits(volatile uint32_t* cfg) {
    const uint32_t base = cfg[kCfgCreditBase];
    uint32_t least = 0xFFFFFFFFu;
    for (uint32_t i = 0; i < cfg[kCfgNumReceivers]; i++) {
        const uint32_t returned = *uncached(base + i * kCreditStride);
        least = returned < least ? returned : least;
    }
    return least;
}

// Sends the core's configs round-robin, one packet per config per turn: send(cfg, seed, slot, sem, bytes) sends one.
template <typename SendFn>
void send_round_robin(
    volatile uint32_t* cfgs, uint32_t num_configs, volatile uint32_t* abort, bool& aborted, SendFn&& send) {
    uint32_t sent[kMaxConfigs];
    uint32_t seed[kMaxConfigs];
    for (uint32_t c = 0; c < num_configs; c++) {
        sent[c] = 0;
        seed[c] = cfgs[c * kCfgWords + kCfgSeed];
    }
    bool more = true;
    while (more) {
        more = false;
        for (uint32_t c = 0; c < num_configs; c++) {
            volatile uint32_t* cfg = cfgs + c * kCfgWords;
            const uint32_t p = sent[c];
            if (p == cfg[kCfgNumPackets]) {
                continue;
            }
            more = true;

            // Flow control: packet p reuses the ring slot of packet p - ring_slots, so it waits until every
            // receiver has returned enough credits. Waits in place (no skipping to the next config): the producer
            // fills the payload DFB in this round-robin order.
            if (cfg[kCfgCreditBase] != 0) {
                while (!aborted && p >= cfg[kCfgInitialCredits] + min_returned_credits(cfg)) {
                    aborted = *abort != 0;
                }
            }

            const uint32_t dst_x = cfg[kCfgDstNocX];
            const uint32_t dst_y = cfg[kCfgDstNocY];
            const uint64_t slot =
                get_noc_addr(dst_x, dst_y, cfg[kCfgRingBase] + (p % cfg[kCfgRingSlots]) * cfg[kCfgSlotStride]);
            const uint64_t sem = get_noc_addr(dst_x, dst_y, cfg[kCfgSemAddr]);
            send(cfg, seed[c], slot, sem, cfg[kCfgPayloadBytes]);
            seed[c] = prng_next(seed[c]);
            sent[c] = p + 1;
        }
    }
}

// The scatter command of a config's packet whose ring slot is at `slot`.
tt::tt_fabric::NocUnicastScatterCommandHeader scatter_command(volatile uint32_t* cfg, uint64_t slot) {
    const uint32_t chunks = cfg[kCfgChunkCount];
    uint64_t dst[kMaxScatterChunks] = {};
    uint16_t sizes[kMaxScatterChunks - 1] = {};
    for (uint32_t i = 0; i < chunks; i++) {
        dst[i] = slot + cfg[kCfgChunkOffset + i];
        if (i + 1 < chunks) {
            sizes[i] = static_cast<uint16_t>(cfg[kCfgChunkSize + i]);
        }
    }
    return tt::tt_fabric::NocUnicastScatterCommandHeader(dst, sizes, static_cast<uint8_t>(chunks));
}

// One packet through the a2a API to the config's peers (never this core's own node: the configs' peer masks exclude it,
// as they do for the Fabric API).
template <typename PayloadDfb>
void send_a2a(PayloadDfb& payload, volatile uint32_t* cfg, uint32_t seed, uint64_t slot, uint64_t sem, uint32_t bytes) {
    namespace a2a = tt::tt_fabric::a2a::experimental;
    constexpr uint16_t kMeshId = 0;
    const uint32_t peers = cfg[kCfgPeerMask] & ~(1u << cfg[kCfgSelfNode]);
    uint8_t ids[32];
    uint32_t num_ids = 0;
    for (uint32_t node = 0; node < 32; node++) {
        if ((peers >> node) & 1u) {
            ids[num_ids++] = static_cast<uint8_t>(node);
        }
    }
    const a2a::DstDevIds dsts(ids, num_ids);
    const uint32_t op = cfg[kCfgOp];
    uint32_t src = 0;
    if (op_has_payload(op)) {
        payload.wait_front(1);
        // The router reads the entry over NoC: the cached address, not get_read_ptr()'s uncached alias.
        src = payload.get_read_ptr() - MEM_L1_UNCACHED_BASE;
    }
    switch (op) {
        case kOpWrite: a2a::fabric_multicast_noc_unicast_write(kMeshId, src, bytes, {slot}, dsts); break;
        case kOpInline:
            a2a::fabric_multicast_noc_unicast_inline_write(
                kMeshId, tt::tt_fabric::NocUnicastInlineWriteCommandHeader{slot, seed}, dsts);
            break;
        case kOpAtomic:
            a2a::fabric_multicast_noc_unicast_atomic_inc(
                kMeshId, tt::tt_fabric::NocUnicastAtomicIncCommandHeader(sem, cfg[kCfgAtomicInc], true), dsts);
            break;
        case kOpFused:
            a2a::fabric_multicast_noc_fused_unicast_with_atomic_inc(
                kMeshId,
                src,
                bytes,
                tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader(slot, sem, cfg[kCfgAtomicInc], true),
                dsts);
            break;
        case kOpScatter:
            a2a::fabric_multicast_noc_scatter_write(kMeshId, src, bytes, scatter_command(cfg, slot), dsts);
            break;
        default: ASSERT(false);
    }
    if (op_has_payload(op)) {
        // The a2a call returned once the router had read the entry for every peer.
        payload.pop_front(1);
    }
}
// One packet through the linear (1D) or mesh (2D) fabric API, named by the config's route (kRouteLine / kRouteMesh).
template <typename PayloadDfb>
void send_routed(
    PayloadDfb& payload,
    volatile PACKET_HEADER_TYPE* header,
    volatile uint32_t* cfg,
    uint32_t seed,
    uint64_t slot,
    uint64_t sem,
    uint32_t bytes) {
    namespace lin = tt::tt_fabric::linear::experimental;
    namespace m2d = tt::tt_fabric::mesh::experimental;
    const uint32_t op = cfg[kCfgOp];
    uint32_t src = 0;
    if (op_has_payload(op)) {
        payload.wait_front(1);
        src = payload.get_read_ptr() - MEM_L1_UNCACHED_BASE;
    }
    // Named command headers, not braced lists: a braced {slot} would also match the mesh API's addrgen overloads.
    const tt::tt_fabric::NocUnicastCommandHeader write_cmd{slot};
    const tt::tt_fabric::NocUnicastInlineWriteCommandHeader inline_cmd{slot, seed};
    const tt::tt_fabric::NocUnicastAtomicIncCommandHeader atomic_cmd(sem, cfg[kCfgAtomicInc], true);
    const tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader fused_cmd(slot, sem, cfg[kCfgAtomicInc], true);
    const bool unicast = cfg[kCfgRouteUnicast] != 0;
    tt::tt_fabric::saturn::SaturnWorkerSender sender;
    sender.init_from_connection_record(static_cast<uint8_t>(cfg[kCfgRouteDir]));
    if (cfg[kCfgRouteKind] == kRouteLine) {
        const uint8_t start = static_cast<uint8_t>(cfg[kCfgRouteStart]);
        const uint8_t range = static_cast<uint8_t>(cfg[kCfgRouteRange]);
        switch (op) {
            case kOpWrite:
                unicast ? lin::fabric_unicast_noc_unicast_write(&sender, header, src, bytes, write_cmd, start)
                        : lin::fabric_multicast_noc_unicast_write(&sender, header, src, bytes, write_cmd, start, range);
                break;
            case kOpInline:
                unicast ? lin::fabric_unicast_noc_unicast_inline_write(&sender, header, inline_cmd, start)
                        : lin::fabric_multicast_noc_unicast_inline_write(&sender, header, inline_cmd, start, range);
                break;
            case kOpAtomic:
                unicast ? lin::fabric_unicast_noc_unicast_atomic_inc(&sender, header, atomic_cmd, start)
                        : lin::fabric_multicast_noc_unicast_atomic_inc(&sender, header, atomic_cmd, start, range);
                break;
            case kOpFused:
                unicast ? lin::fabric_unicast_noc_fused_unicast_with_atomic_inc(
                              &sender, header, src, bytes, fused_cmd, start)
                        : lin::fabric_multicast_noc_fused_unicast_with_atomic_inc(
                              &sender, header, src, bytes, fused_cmd, start, range);
                break;
            case kOpScatter:
                unicast ? lin::fabric_unicast_noc_scatter_write(
                              &sender, header, src, bytes, scatter_command(cfg, slot), start)
                        : lin::fabric_multicast_noc_scatter_write(
                              &sender, header, src, bytes, scatter_command(cfg, slot), start, range);
                break;
            default: ASSERT(false);
        }
    } else {
        constexpr uint16_t kMeshId = 0;
        const uint32_t num_branches = unicast ? 1 : cfg[kCfgRouteNumBranches];
        for (uint32_t b = 0; b < num_branches; b++) {
            const uint32_t packed = cfg[kCfgRouteBranch + b];
            const m2d::MeshMcastRange range{
                static_cast<uint8_t>(packed & 0xFF),
                static_cast<uint8_t>((packed >> 8) & 0xFF),
                static_cast<uint8_t>((packed >> 16) & 0xFF),
                static_cast<uint8_t>((packed >> 24) & 0xFF)};
            const uint8_t dev = static_cast<uint8_t>(cfg[kCfgRouteDstDev]);
            switch (op) {
                case kOpWrite:
                    unicast
                        ? m2d::fabric_unicast_noc_unicast_write(&sender, header, dev, kMeshId, src, bytes, write_cmd)
                        : m2d::fabric_multicast_noc_unicast_write(
                              &sender, header, 0, kMeshId, range, src, bytes, write_cmd);
                    break;
                case kOpInline:
                    unicast ? m2d::fabric_unicast_noc_unicast_inline_write(&sender, header, dev, kMeshId, inline_cmd)
                            : m2d::fabric_multicast_noc_unicast_inline_write(
                                  &sender, header, 0, kMeshId, range, inline_cmd);
                    break;
                case kOpAtomic:
                    unicast
                        ? m2d::fabric_unicast_noc_unicast_atomic_inc(&sender, header, dev, kMeshId, atomic_cmd)
                        : m2d::fabric_multicast_noc_unicast_atomic_inc(&sender, header, 0, kMeshId, range, atomic_cmd);
                    break;
                case kOpFused:
                    unicast ? m2d::fabric_unicast_noc_fused_unicast_with_atomic_inc(
                                  &sender, header, dev, kMeshId, src, bytes, fused_cmd)
                            : m2d::fabric_multicast_noc_fused_unicast_with_atomic_inc(
                                  &sender, header, 0, kMeshId, range, src, bytes, fused_cmd);
                    break;
                case kOpScatter:
                    unicast ? m2d::fabric_unicast_noc_scatter_write(
                                  &sender, header, dev, kMeshId, src, bytes, scatter_command(cfg, slot))
                            : m2d::fabric_multicast_noc_scatter_write(
                                  &sender, header, 0, kMeshId, range, src, bytes, scatter_command(cfg, slot));
                    break;
                default: ASSERT(false);
            }
        }
    }
    if (op_has_payload(op)) {
        // Every call returned once the router had read the entry for each of its destinations.
        payload.pop_front(1);
    }
}
}  // namespace

void kernel_main() {
    const uint32_t table_l1 = get_vararg(0);
    const uint32_t done_l1 = get_vararg(1);
    // Host-written: stop waiting for flow-control credits (the run has timed out).
    volatile uint32_t* abort = uncached(done_l1 + kAbortOffset);
    bool aborted = false;
    volatile uint32_t* table = uncached(table_l1);
    const uint32_t num_configs = table[kHdrNumConfigs];
    volatile uint32_t* cfgs = table + kHdrWords;

    if constexpr (kUseA2a) {
        DataflowBuffer payload(dfb::payload);
        PacketHeaderPool::reset();
        volatile PACKET_HEADER_TYPE* header = PacketHeaderPool::allocate_header();
        send_round_robin(
            cfgs,
            num_configs,
            abort,
            aborted,
            [&](volatile uint32_t* cfg, uint32_t seed, uint64_t slot, uint64_t sem, uint32_t bytes) {
                if (cfg[kCfgRouteKind] == kRouteA2a) {
                    send_a2a(payload, cfg, seed, slot, sem, bytes);
                } else {
                    send_routed(payload, header, cfg, seed, slot, sem, bytes);
                }
            });
    } else {
        using RequestSet = tt::tt_fabric::
            FabricPullRequestSet<FabricPacketHeader<kTopology>, tt::tt_fabric::fabric_max_routes<kTopology>>;
        Scratchpad<volatile RequestSet> requests(scratch::fabric_requests);
        auto* request = &*requests.local_mem();
        FabricDataflowBuffer payload(dfb::payload);
        Fabric fabric;
        send_round_robin(
            cfgs,
            num_configs,
            abort,
            aborted,
            [&](volatile uint32_t* cfg, uint32_t seed, uint64_t slot, uint64_t sem, uint32_t bytes) {
                FabricMcastRouteArgs<kTopology> route{};
                route.routes[0].peer_mask = cfg[kCfgPeerMask];
                route.routes[0].self_node = static_cast<uint8_t>(cfg[kCfgSelfNode]);
                route.num_routes = 1;
                route.include_self = false;
                switch (cfg[kCfgOp]) {
                    case kOpWrite:
                        fabric.set_async_write_multicast_state<kTopology>(request, route);
                        fabric.async_write_multicast_with_state(request, payload, slot, bytes);
                        break;
                    case kOpInline:
                        fabric.set_inline_write_multicast_state<kTopology>(request, route);
                        fabric.inline_write_multicast_with_state(request, slot, seed);
                        break;
                    case kOpAtomic:
                        fabric.set_atomic_inc_multicast_state<kTopology>(request, route);
                        fabric.atomic_inc_multicast_with_state(request, sem, cfg[kCfgAtomicInc], /*flush=*/true);
                        break;
                    case kOpFused:
                        fabric.set_fused_write_atomic_multicast_state<kTopology>(request, route);
                        fabric.fused_write_atomic_multicast_with_state(
                            request, payload, slot, bytes, sem, cfg[kCfgAtomicInc]);
                        break;
                    case kOpScatter: {
                        const auto scatter = scatter_command(cfg, slot);
                        fabric.set_scatter_write_multicast_state<kTopology>(request, route);
                        fabric.scatter_write_multicast_with_state(
                            request, payload, scatter.noc_address, scatter.chunk_size, scatter.chunk_count, bytes);
                        break;
                    }
                    default: ASSERT(false);
                }
            });
        payload.finish();  // returns once the router has credited every peer's source read
    }

    // Flow control: every receiver has returned a credit for every packet (the infra sender's close condition).
    for (uint32_t c = 0; c < num_configs; c++) {
        volatile uint32_t* cfg = cfgs + c * kCfgWords;
        if (cfg[kCfgCreditBase] != 0) {
            while (!aborted && min_returned_credits(cfg) < cfg[kCfgNumPackets]) {
                aborted = *abort != 0;
            }
        }
    }

    // Every publish has reached the router before the host can see done (and so before it raises teardown); the
    // router drains what was published before exiting.
    noc_async_atomic_barrier();
    *uncached(done_l1) = aborted ? 2 : 1;
}
