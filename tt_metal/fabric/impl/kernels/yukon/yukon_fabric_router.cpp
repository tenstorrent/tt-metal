// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Yukon fabric router. Runs on one DM core of a (pretend) DE; the mock DMA engine (yukon_soft_dma.cpp) runs on
// another DM of the same core. A thin shell around RouterCore (router_core.hpp): this file supplies the device
// policies (inbound slots, worker credits, status block, NoC address decode) and the loop.
//
// Every CPU access to memory that another agent writes (worker NoC writes, the mock engine, the host) goes through
// the uncached L1 alias, so no data-cache maintenance is needed.
//
// Inbound protocol (owner decision R14): every sender DM w has a dedicated queue of slots_per_worker 64 B slots at
// inbound_base + (w * slots_per_worker + s) * 64, which it fills in order (YukonWorkerSender). After its header write
// has landed it NoC-atomic-increments published[w] (router L1). The router returns a slot by NoC-atomic-incrementing
// the sender's free-slot counter (WorkerRecord::free_slots_addr) and returns credits to the sender's own transaction
// counter bank (WorkerRecord::txn_counter_base = MEM_FABRIC_TXN_COUNTERS_BASE(sender risc id)).
//
// Runtime args (positional varargs):
//   0: RouterConfig L1 address
//   1: WorkerRecord[num_workers] L1 address
//   2: AddressTable L1 address
//   3: SoftDmaShared L1 address
//   4: ErrorStatusBlock L1 address
//   5: teardown flag L1 address (non-zero = exit once idle; see RouterCore::idle)
//   6: published counters L1 address (num_workers counters, kPublishCounterStride apart)
//   7: DescriptorPoolStorage L1 address
//   8: RouterCore storage L1 address (router-local; too large for kernel globals)
//   9: RouterCore storage size in bytes

#include <cstdint>
#include <new>

#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/yukon/router_core.hpp"
#include "tt_metal/fabric/hw/inc/yukon/soft_dma_interface.hpp"

using namespace tt::tt_fabric::yukon;
using tt::tt_fabric::YukonPacketHeader;

// The router's credit addressing (txn_counter_addr) and transaction-id validation must match the worker's counter
// bank layout in the device memory map.
static_assert(kTxnCounterBytes == MEM_FABRIC_TXN_COUNTER_BYTES, "router credit stride must match the counter bank");
static_assert(kMaxTransactionIds == MEM_FABRIC_MAX_TRANSACTION_IDS, "router txn id bound must match the counter bank");

namespace {

template <typename T>
T* uncached(uint32_t l1_addr) {
    return reinterpret_cast<T*>(static_cast<uintptr_t>(l1_addr) + MEM_L1_UNCACHED_BASE);
}

constexpr uint32_t kSlotBytes = 64;
// Most senders one router serves: a TT-sim module has at most 7 worker cores, each with up to 8 sender DMs.
constexpr uint32_t kMaxRouterWorkers = kMaxModules * 8;

// Quasar NoC address layout (NOC_XY_ADDR): [l1 : NOC_ADDR_LOCAL_BITS][x : 6][y : 6].
void decode_noc_addr(uint64_t noc_addr, uint8_t& x, uint8_t& y, uint32_t& l1) {
    constexpr uint64_t kNodeMask = (uint64_t(1) << NOC_ADDR_NODE_ID_BITS) - 1;
    l1 = static_cast<uint32_t>(noc_addr & ((uint64_t(1) << NOC_ADDR_LOCAL_BITS) - 1));
    x = static_cast<uint8_t>((noc_addr >> NOC_ADDR_LOCAL_BITS) & kNodeMask);
    y = static_cast<uint8_t>((noc_addr >> (NOC_ADDR_LOCAL_BITS + NOC_ADDR_NODE_ID_BITS)) & kNodeMask);
}

// Mock modules have one cluster each.
uint8_t single_cluster(uint8_t, uint8_t) { return 0; }

struct DeInbound {
    const RouterConfig* config;
    const WorkerRecord* workers;
    volatile uint32_t* published;
    uint32_t consumed[kMaxRouterWorkers] = {};

    bool peek(uint8_t worker, const volatile YukonPacketHeader*& hdr) {
        if (published[worker * (kPublishCounterStride / sizeof(uint32_t))] == consumed[worker]) {
            return false;
        }
        const uint32_t slot = worker * config->slots_per_worker + consumed[worker] % config->slots_per_worker;
        hdr = uncached<const volatile YukonPacketHeader>(config->inbound_base + slot * kSlotBytes);
        return true;
    }
    void release(uint8_t worker) {
        consumed[worker]++;
        const WorkerRecord& w = workers[worker];
        noc_semaphore_inc(get_noc_addr(w.noc_x, w.noc_y, w.free_slots_addr), 1);
    }
};

struct DeCredits {
    const WorkerRecord* workers;
    void decrement(uint8_t worker, uint8_t txn_id) {
        const WorkerRecord& w = workers[worker];
        noc_semaphore_inc(get_noc_addr(w.noc_x, w.noc_y, txn_counter_addr(w.txn_counter_base, txn_id)), static_cast<uint32_t>(-1));
    }
};

struct DeStatus {
    ErrorStatusBlock* block;
    void fail(RouterStatus s, uint8_t queue, uint8_t dest, uint8_t worker, uint8_t txn, uint32_t detail) {
        volatile ErrorStatusBlock* b = block;
        b->status = s;
        b->queue = queue;
        b->dest_module = dest;
        b->worker = worker;
        b->txn_id = txn;
        b->detail = detail;
        b->halted = 1;  // publish last
    }
};

using Core = RouterCore<SoftDmaBackend, DeInbound, DeCredits, DeStatus, kDeRouterMaxInboundSlots>;

}  // namespace

void kernel_main() {
    const auto* config = uncached<const RouterConfig>(get_arg_val<uint32_t>(0));
    const auto* workers = uncached<const WorkerRecord>(get_arg_val<uint32_t>(1));
    const auto* table = uncached<const AddressTable>(get_arg_val<uint32_t>(2));
    auto* shared = uncached<SoftDmaShared>(get_arg_val<uint32_t>(3));
    auto* status_block = uncached<ErrorStatusBlock>(get_arg_val<uint32_t>(4));
    const auto* teardown = uncached<const volatile uint32_t>(get_arg_val<uint32_t>(5));
    auto* published = uncached<volatile uint32_t>(get_arg_val<uint32_t>(6));
    auto* pool_storage = uncached<DescriptorPoolStorage>(get_arg_val<uint32_t>(7));
    const uint32_t core_storage_addr = get_arg_val<uint32_t>(8);
    const uint32_t core_storage_bytes = get_arg_val<uint32_t>(9);

    SoftDmaBackend backend(shared);
    DeInbound inbound{config, workers, published};
    DeCredits credits{workers};
    DeStatus status{status_block};

    if (config->num_workers > kMaxRouterWorkers) {
        status.fail(RouterStatus::BadConfig, kNoQueue, kNoQueue, kNoQueue, kNoQueue, config->num_workers);
        shared->router_exited = 1;
        return;
    }
    if (sizeof(Core) > core_storage_bytes) {
        status.fail(RouterStatus::BadConfig, kNoQueue, kNoQueue, kNoQueue, kNoQueue, sizeof(Core));
        shared->router_exited = 1;
        return;
    }

    auto* core = new (reinterpret_cast<void*>(static_cast<uintptr_t>(core_storage_addr))) Core(
        *config, *table, single_cluster, decode_noc_addr, backend, inbound, credits, status, *pool_storage);
    // Teardown drains: keep serving until everything published so far is done, so header-only ops (which owe the
    // worker no credit) are not dropped. A halted router (step() false) exits at once.
    while (core->step()) {
        if (*teardown != 0 && core->idle()) {
            break;
        }
    }
    shared->router_exited = 1;
}
