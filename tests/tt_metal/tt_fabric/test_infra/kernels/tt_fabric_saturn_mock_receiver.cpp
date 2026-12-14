// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// TODO(saturn-mock): temporary TT-sim-only kludge (test_tt_fabric saturn_mock mode, see
// tt_fabric_test_saturn_mock.hpp).
//
// Receiver of a saturn_mock receiver core. Checks every packet of every traffic config that lands on the core
// (tt_fabric_saturn_mock_common.hpp), in packet order per config, with the infra receiver's semantics:
//   unicast_write        poll: the slot's last bytes hold the expected pattern; validate: every payload byte
//   unicast_scatter_write poll: every chunk's last bytes; validate: every chunk against its payload offset
//   inline_write         poll and validate: the slot's word holds the packet seed
//   atomic_inc           poll: semaphore >= inc * (packets so far); nothing else to validate
//   fused_atomic_inc     strict: poll only the semaphore, then validate the whole payload in one pass, so an increment
//                        that overtakes its write fails as a data mismatch instead of being waited out
// The host fills every slot with the bitwise inverse of what is expected there before the run, so a poll can never
// pass on stale or cleared memory. After a mismatch the receiver keeps consuming packets without failing again, so it
// still finishes. The host may set the abort word, which ends the wait with kStatusAborted.
//
// Flow control (the infra's enable_flow_control): the ring has fewer slots than packets and wraps. Once a packet is
// checked, the receiver overwrites the bytes its slot is polled on with the inverse of what the slot's next packet will
// put there (so a later poll cannot pass on the old lap's data), then counts a credit. Every credit_batch credits, and
// for the remainder once the config is done, it returns them to the sender's counter by fabric atomic inc, through the
// Saturn router like any other request, without waiting for any fabric completion first. Compile arg use_a2a picks
// the API the increment goes through: the header-less a2a API (fabric_unicast_noc_unicast_atomic_inc) or the
// Fabric worker API (fabric_pull.hpp). Both publish through SaturnWorkerSender::publish().
//
// Runtime args: table_l1, result_l1 (result words, then the abort word at result_l1 + kAbortOffset).

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/a2a/api.h"
#include "tt_metal/fabric/hw/inc/fabric_pull.hpp"
#include "tt_fabric_saturn_mock_common.hpp"

using namespace tt::tt_fabric::fabric_tests;
using namespace tt::tt_fabric::fabric_tests::saturn_mock;

constexpr uint32_t kMaxConfigs = get_arg(args::max_configs);
constexpr bool kUseA2a = get_arg(args::use_a2a) != 0;
constexpr uint32_t kNoWord = 0xFFFFFFFFu;
constexpr auto kTopology = tt::tt_fabric::Topology::AllToAll;

namespace {

volatile uint32_t* uncached(uint32_t l1_addr) {
    return reinterpret_cast<volatile uint32_t*>(static_cast<uintptr_t>(l1_addr) + MEM_L1_UNCACHED_BASE);
}

struct Mismatch {
    uint32_t word = kNoWord;  // kNoWord = none
    uint32_t got = 0;
    uint32_t want = 0;
};

// Whether the last bytes of `bytes` starting at l1 hold the pattern from `seed` (only the word that holds the last
// byte).
bool tail_landed(uint32_t l1, uint32_t bytes, uint32_t seed) {
    const uint32_t w = (bytes - 1) / 4;
    const uint32_t mask = low_bytes_mask(bytes - 4 * w);
    return (uncached(l1)[w] & mask) == (payload_word(seed, w) & mask);
}

// First word of [l1, l1 + bytes) that does not hold the pattern from `seed`; word indices count from `word_base`.
Mismatch check_range(uint32_t l1, uint32_t bytes, uint32_t seed, uint32_t word_base) {
    volatile uint32_t* p = uncached(l1);
    const uint32_t words = (bytes + 3) / 4;
    for (uint32_t i = 0; i < words; i++) {
        const uint32_t mask = low_bytes_mask(bytes - 4 * i);
        const uint32_t got = p[i] & mask;
        const uint32_t want = payload_word(seed, i) & mask;
        if (got != want) {
            return {word_base + i, got, want};
        }
    }
    return {};
}

// Makes the poll on [l1, l1 + bytes) fail until a packet with seed `next_seed` has landed: only the bytes the poll
// compares (the word holding the last byte) change, the rest of that word keeps its value.
void invalidate_tail(uint32_t l1, uint32_t bytes, uint32_t next_seed) {
    const uint32_t w = (bytes - 1) / 4;
    const uint32_t mask = low_bytes_mask(bytes - 4 * w);
    volatile uint32_t* word = uncached(l1) + w;
    *word = (*word & ~mask) | (~payload_word(next_seed, w) & mask);
}

}  // namespace

void kernel_main() {
    const uint32_t table_l1 = get_vararg(0);
    const uint32_t result_l1 = get_vararg(1);
    volatile uint32_t* table = uncached(table_l1);
    volatile uint32_t* result = uncached(result_l1);
    volatile uint32_t* abort = uncached(result_l1 + kAbortOffset);
    const uint32_t num_configs = table[kHdrNumConfigs];
    volatile uint32_t* cfgs = table + kHdrWords;

    using RequestSet =
        tt::tt_fabric::FabricPullRequestSet<FabricPacketHeader<kTopology>, tt::tt_fabric::fabric_max_routes<kTopology>>;
    Scratchpad<volatile RequestSet> requests(scratch::fabric_requests);
    auto* request = &*requests.local_mem();
    Fabric fabric;

    uint32_t done[kMaxConfigs];
    uint32_t seed[kMaxConfigs];
    uint32_t sem_want[kMaxConfigs];
    uint32_t unreturned[kMaxConfigs];  // credits counted but not yet returned (flow control)
    for (uint32_t c = 0; c < num_configs; c++) {
        done[c] = 0;
        unreturned[c] = 0;
        seed[c] = cfgs[c * kCfgWords + kCfgSeed];
        sem_want[c] = cfgs[c * kCfgWords + kCfgAtomicInc];
    }

    bool failed = false;
    bool aborted = false;
    uint32_t checked = 0;
    bool more = true;
    while (more) {
        more = false;
        if (*abort != 0) {
            aborted = true;
            break;
        }
        for (uint32_t c = 0; c < num_configs; c++) {
            volatile uint32_t* cfg = cfgs + c * kCfgWords;
            const uint32_t p = done[c];
            if (p == cfg[kCfgNumPackets]) {
                continue;
            }
            more = true;
            const uint32_t op = cfg[kCfgOp];
            const uint32_t slots = cfg[kCfgRingSlots];
            const uint32_t slot = cfg[kCfgRingBase] + (p % slots) * cfg[kCfgSlotStride];
            const uint32_t bytes = cfg[kCfgPayloadBytes];

            // poll
            bool landed = true;
            switch (op) {
                case kOpWrite: landed = tail_landed(slot, bytes, seed[c]); break;
                case kOpInline: landed = *uncached(slot) == seed[c]; break;
                case kOpAtomic:
                case kOpFused: landed = *uncached(cfg[kCfgSemAddr]) >= sem_want[c]; break;
                case kOpScatter: {
                    uint32_t src_off = 0;
                    for (uint32_t i = 0; i < cfg[kCfgChunkCount] && landed; i++) {
                        const uint32_t size = cfg[kCfgChunkSize + i];
                        landed = tail_landed(slot + cfg[kCfgChunkOffset + i], size, seed[c] + src_off / 4);
                        src_off += size;
                    }
                    break;
                }
                default: break;
            }
            if (!landed) {
                continue;
            }

            // validate
            Mismatch m{};
            if (op == kOpWrite || op == kOpFused) {
                m = check_range(slot, bytes, seed[c], 0);
            } else if (op == kOpScatter) {
                uint32_t src_off = 0;
                for (uint32_t i = 0; i < cfg[kCfgChunkCount] && m.word == kNoWord; i++) {
                    const uint32_t size = cfg[kCfgChunkSize + i];
                    const uint32_t off = cfg[kCfgChunkOffset + i];
                    m = check_range(slot + off, size, seed[c] + src_off / 4, off / 4);
                    src_off += size;
                }
            }
            if (m.word != kNoWord && !failed) {
                failed = true;
                result[kResFailConfig] = c;
                result[kResFailPacket] = p;
                result[kResFailWord] = m.word;
                result[kResFailGot] = m.got;
                result[kResFailWant] = m.want;
            }

            // Flow control: the slot is reused by packet p + slots; poison what its poll compares.
            const bool flow_control = cfg[kCfgCreditAddr] != 0;
            if (flow_control && p + slots < cfg[kCfgNumPackets] && op != kOpAtomic && op != kOpFused) {
                uint32_t next_seed = seed[c];
                for (uint32_t k = 0; k < slots; k++) {
                    next_seed = prng_next(next_seed);
                }
                if (op == kOpWrite) {
                    invalidate_tail(slot, bytes, next_seed);
                } else if (op == kOpInline) {
                    *uncached(slot) = ~next_seed;
                } else if (op == kOpScatter) {
                    uint32_t src_off = 0;
                    for (uint32_t i = 0; i < cfg[kCfgChunkCount]; i++) {
                        const uint32_t size = cfg[kCfgChunkSize + i];
                        invalidate_tail(slot + cfg[kCfgChunkOffset + i], size, next_seed + src_off / 4);
                        src_off += size;
                    }
                }
            }

            // advance
            seed[c] = prng_next(seed[c]);
            sem_want[c] += cfg[kCfgAtomicInc];
            done[c] = p + 1;
            checked++;

            // Return credits: every batch, and the remainder once the config is done.
            if (flow_control) {
                unreturned[c]++;
                if (unreturned[c] >= cfg[kCfgCreditBatch] || done[c] == cfg[kCfgNumPackets]) {
                    const uint64_t credit_addr =
                        get_noc_addr(cfg[kCfgCreditNocX], cfg[kCfgCreditNocY], cfg[kCfgCreditAddr]);
                    if constexpr (kUseA2a) {
                        tt::tt_fabric::a2a::experimental::fabric_unicast_noc_unicast_atomic_inc(
                            static_cast<uint8_t>(cfg[kCfgCreditNode]),
                            /*dst_mesh_id=*/0,
                            tt::tt_fabric::NocUnicastAtomicIncCommandHeader(
                                credit_addr, unreturned[c], /*flush=*/true));
                    } else {
                        FabricMcastRouteArgs<kTopology> route{};
                        route.routes[0].peer_mask = 1u << cfg[kCfgCreditNode];
                        route.routes[0].self_node = static_cast<uint8_t>(cfg[kCfgRecvNode]);
                        route.num_routes = 1;
                        route.include_self = false;
                        fabric.set_atomic_inc_multicast_state<kTopology>(request, route);
                        fabric.atomic_inc_multicast_with_state(request, credit_addr, unreturned[c], /*flush=*/true);
                    }
                    unreturned[c] = 0;
                }
            }
        }
    }

    // Every credit return has reached the router before the host can see this receiver done.
    noc_async_atomic_barrier();

    result[kResPackets] = checked;
    result[kResStatus] = aborted ? kStatusAborted : (failed ? kStatusDataMismatch : kStatusPass);
}
