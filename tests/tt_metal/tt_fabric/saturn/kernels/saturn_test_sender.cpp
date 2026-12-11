// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Drives the real pull-fabric worker API (Fabric over the Saturn dedicated-queue sender) toward the peer nodes in
// peer_mask, waits for the router's credits (FabricDataflowBuffer::finish), then sets its local done word to 1. The
// host polls the done word and only then raises router teardown; workers never tear the router down.
//
// Compile arg `mode`:
//   kModeWrites       num_writes writes of num_bytes, entry e -> dst_l1 + e * num_bytes.
//   kModeWritesAtomic as kModeWrites, each write followed by an atomic inc of 1 on the semaphore at
//                     dst_l1 + num_writes * num_bytes (16 B aligned; atomics only hit word 0 of a 16 B block).
//   kModeInlineFusedScatter (num_writes == 2), destination layout from dst_l1:
//                     [0, num_bytes)            fused data (entry 0)
//                     [num_bytes, +4*kChunkPitch) scatter chunk i at num_bytes + i * kChunkPitch (entry 1)
//                     sem   = num_bytes + 4 * kChunkPitch      (fused increment kFusedInc)
//                     value = sem + 16                         (inline write kInlineValue)
//   kModeTxnLog       as kModeWrites with num_writes == 1, then logs every value transaction counter 0 takes until
//                     it has read 0 for kQuietSamples polls: aux0 = local L1 log, word 0 = count, words 1.. = values.
//   kModeOrdering     aux1 iterations of { num_writes writes (entry it * num_writes + b -> dst_l1 + b * num_bytes),
//                     one atomic inc of 1 on dst_l1 + num_writes * num_bytes }; before the next iteration waits until
//                     the receiver has acknowledged (local 16 B aligned counter at aux0 >= it + 1).
//   kModeErrorGate    aux1 writes, then waits until the local word aux0 is non-zero (host: the router has failed),
//                     then the remaining num_writes - aux1 writes; afterwards sets the local word aux0 + 16 to 1. The
//                     final drain returns only once every transaction counter is zero (the host clears them).
//   kModeEveryApi     num_writes Fabric writes interleaved with a2a, linear and mesh writes of aux0 (see the mode),
//   then
//                     one atomic inc through each surface.
//
// Runtime args: peer_mask, self_node, dst_noc_x, dst_noc_y, dst_l1, done_l1 (local word, host-polled), aux0, aux1.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/fabric_dataflow_buffer.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/fabric_pull.hpp"
#include "tt_metal/fabric/hw/inc/a2a/api.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "tt_metal/fabric/hw/inc/mesh/api.h"
#include "tt_metal/fabric/hw/inc/saturn/saturn_worker_sender.hpp"

constexpr uint32_t num_bytes = get_arg(args::num_bytes);
constexpr uint32_t num_writes = get_arg(args::num_writes);
constexpr uint32_t mode = get_arg(args::mode);
constexpr auto kTopology = tt::tt_fabric::Topology::AllToAll;

constexpr uint32_t kModeWrites = 0;
constexpr uint32_t kModeWritesAtomic = 1;
constexpr uint32_t kModeInlineFusedScatter = 2;
constexpr uint32_t kModeTxnLog = 3;
constexpr uint32_t kModeOrdering = 4;
constexpr uint32_t kModeErrorGate = 5;
constexpr uint32_t kModeEveryApi = 6;
// Must match test_saturn_router_sim.cpp.
constexpr uint32_t kChunkPitch = 2048;
constexpr uint16_t kScatterSizes[3] = {1024, 512, 1536};  // last chunk: num_bytes - 3072
constexpr uint32_t kFusedInc = 5;
constexpr uint32_t kInlineValue = 0xC0FFEE01u;
constexpr uint32_t kLogMax = 15;
constexpr uint32_t kQuietSamples = 4096;
static_assert(mode != kModeInlineFusedScatter || num_writes == 2, "entry 0 feeds the fused write, entry 1 the scatter");
static_assert(mode != kModeTxnLog || num_writes == 1, "the log follows transaction 0");

template <typename T>
volatile T* uncached(uint32_t l1_addr) {
    return reinterpret_cast<volatile T*>(static_cast<uintptr_t>(l1_addr) + MEM_L1_UNCACHED_BASE);
}

void kernel_main() {
    uint32_t i = 0;
    const uint32_t peer_mask = get_vararg(i++);
    const uint32_t self_node = get_vararg(i++);
    const uint32_t dst_x = get_vararg(i++);
    const uint32_t dst_y = get_vararg(i++);
    const uint32_t dst_l1 = get_vararg(i++);
    const uint32_t done_l1 = get_vararg(i++);
    const uint32_t aux0 = get_vararg(i++);
    const uint32_t aux1 = get_vararg(i++);

    using RequestSet =
        tt::tt_fabric::FabricPullRequestSet<FabricPacketHeader<kTopology>, tt::tt_fabric::fabric_max_routes<kTopology>>;
    Scratchpad<volatile RequestSet> requests(scratch::fabric_requests);
    auto* request = &*requests.local_mem();

    FabricMcastRouteArgs<kTopology> route{};
    route.routes[0].peer_mask = peer_mask;
    route.routes[0].self_node = static_cast<uint8_t>(self_node);
    route.num_routes = 1;
    route.include_self = false;

    {
        FabricDataflowBuffer payload(dfb::payload);
        Fabric fabric;
        auto write = [&](uint32_t offset) {
            fabric.set_async_write_multicast_state<kTopology>(request, route);
            fabric.async_write_multicast_with_state(
                request, payload, get_noc_addr(dst_x, dst_y, dst_l1 + offset), num_bytes);
        };
        if constexpr (mode == kModeInlineFusedScatter) {
            const uint64_t base = get_noc_addr(dst_x, dst_y, dst_l1);
            const uint32_t sem_off = num_bytes + 4 * kChunkPitch;

            fabric.set_inline_write_multicast_state<kTopology>(request, route);
            fabric.inline_write_multicast_with_state(request, base + sem_off + 16, kInlineValue);

            fabric.set_fused_write_atomic_multicast_state<kTopology>(request, route);
            fabric.fused_write_atomic_multicast_with_state(
                request, payload, base, num_bytes, base + sem_off, kFusedInc);

            uint64_t dst[4];
            for (uint32_t c = 0; c < 4; c++) {
                dst[c] = base + num_bytes + c * kChunkPitch;
            }
            fabric.set_scatter_write_multicast_state<kTopology>(request, route);
            fabric.scatter_write_multicast_with_state(request, payload, dst, kScatterSizes, 4, num_bytes);
        } else if constexpr (mode == kModeOrdering) {
            volatile uint32_t* ack = uncached<uint32_t>(aux0);
            const uint64_t sem = get_noc_addr(dst_x, dst_y, dst_l1 + num_writes * num_bytes);
            for (uint32_t it = 0; it < aux1; it++) {
                for (uint32_t b = 0; b < num_writes; b++) {
                    write(b * num_bytes);
                }
                // Published right behind the writes, without waiting for any completion: the router orders it.
                fabric.set_atomic_inc_multicast_state<kTopology>(request, route);
                fabric.atomic_inc_multicast_with_state(request, sem, 1, /*flush=*/true);
                while (*ack < it + 1) {
                }
            }
        } else if constexpr (mode == kModeEveryApi) {
            // Every Saturn API surface on this one DM, interleaved, to the same destination node: each Fabric write
            // leaves its FabricDataflowBuffer transaction in flight while an a2a, a linear and a mesh write (source:
            // aux0, num_bytes in this core's L1) go out under the sender's own transaction id. Write e of the Fabric
            // API lands in slot e; round e's a2a / linear / mesh writes in slots num_writes + 3e + {0, 1, 2}. Then
            // one atomic increment through each surface on the semaphore after the slots: the count must be 4.
            namespace ata = tt::tt_fabric::a2a::experimental;
            namespace lin = tt::tt_fabric::linear::experimental;
            namespace m2d = tt::tt_fabric::mesh::experimental;
            const uint32_t remote = peer_mask & ~(1u << self_node);
            const uint8_t dst_node = static_cast<uint8_t>(31 - __builtin_clz(remote));
            ASSERT(remote == (1u << dst_node) && dst_node > self_node);
            const uint8_t hops = static_cast<uint8_t>(dst_node - self_node);  // East along the 1 x N line
            tt::tt_fabric::saturn::SaturnWorkerSender sender;
            sender.init_from_connection_record(eth_chan_directions::EAST);
            volatile PACKET_HEADER_TYPE* header = PacketHeaderPool::allocate_header();
            auto slot = [&](uint32_t s) { return get_noc_addr(dst_x, dst_y, dst_l1 + s * num_bytes); };
            for (uint32_t e = 0; e < num_writes; e++) {
                write(e * num_bytes);
                const uint32_t s = num_writes + 3 * e;
                ata::fabric_unicast_noc_unicast_write(
                    dst_node, 0, aux0, num_bytes, tt::tt_fabric::NocUnicastCommandHeader{slot(s)});
                lin::fabric_unicast_noc_unicast_write(
                    &sender, header, aux0, num_bytes, tt::tt_fabric::NocUnicastCommandHeader{slot(s + 1)}, hops);
                m2d::fabric_unicast_noc_unicast_write(
                    &sender, header, dst_node, 0, aux0, num_bytes, tt::tt_fabric::NocUnicastCommandHeader{slot(s + 2)});
            }
            const uint64_t sem = slot(4 * num_writes);
            const tt::tt_fabric::NocUnicastAtomicIncCommandHeader inc{sem, 1, /*flush=*/true};
            ata::fabric_unicast_noc_unicast_atomic_inc(dst_node, 0, inc);
            lin::fabric_unicast_noc_unicast_atomic_inc(&sender, header, inc, hops);
            m2d::fabric_unicast_noc_unicast_atomic_inc(&sender, header, dst_node, 0, inc);
            fabric.set_atomic_inc_multicast_state<kTopology>(request, route);
            fabric.atomic_inc_multicast_with_state(request, sem, 1, /*flush=*/true);
        } else if constexpr (mode == kModeErrorGate) {
            for (uint32_t e = 0; e < aux1; e++) {
                write(e * num_bytes);
            }
            volatile uint32_t* gate = uncached<uint32_t>(aux0);
            while (*gate == 0) {
            }
            for (uint32_t e = aux1; e < num_writes; e++) {
                write(e * num_bytes);
            }
            noc_async_atomic_barrier();
            *uncached<uint32_t>(aux0 + 16) = 1;
        } else {
            for (uint32_t e = 0; e < num_writes; e++) {
                write(e * num_bytes);
                if constexpr (mode == kModeWritesAtomic) {
                    // Same queue, published behind the write: the router orders it after the data lands.
                    fabric.set_atomic_inc_multicast_state<kTopology>(request, route);
                    fabric.atomic_inc_multicast_with_state(
                        request, get_noc_addr(dst_x, dst_y, dst_l1 + num_writes * num_bytes), 1, /*flush=*/true);
                }
            }
            if constexpr (mode == kModeTxnLog) {
                // Transaction 0's counter: preset to the remote peer count, one decrement per destination.
                volatile uint32_t* counter = uncached<uint32_t>(MEM_FABRIC_TXN_COUNTERS_BASE(read_hartid()));
                volatile uint32_t* log = uncached<uint32_t>(aux0);
                uint32_t n = 0;
                uint32_t last = 0xFFFFFFFFu;
                uint32_t quiet = 0;
                while (quiet < kQuietSamples) {
                    const uint32_t v = *counter;
                    if (v != last) {
                        if (n < kLogMax) {
                            log[1 + n] = v;
                        }
                        n++;
                        last = v;
                    }
                    quiet = v == 0 ? quiet + 1 : 0;
                }
                log[0] = n;
            }
        }
        payload.finish();  // returns once the router has credited every peer's source read
    }

    // Every publish has reached the router before the host can see done (and so before it raises teardown); the
    // router drains what was published before exiting.
    noc_async_atomic_barrier();
    *uncached<uint32_t>(done_l1) = 1;
}
