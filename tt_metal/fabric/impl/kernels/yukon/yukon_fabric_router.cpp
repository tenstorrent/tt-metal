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
// Inbound protocol: worker w owns slots_per_worker 64 B slots at inbound_base + (w * slots_per_worker + s) * 64 and
// fills them in order. After its header write has landed it increments published[w] (router L1). The router returns a
// slot by incrementing the worker's slot-free counter (worker L1, same address on every worker).
//
// Runtime args (positional varargs):
//   0: RouterConfig L1 address
//   1: WorkerRecord[num_workers] L1 address
//   2: AddressTable L1 address
//   3: SoftDmaShared L1 address
//   4: ErrorStatusBlock L1 address
//   5: teardown flag L1 address (non-zero = exit)
//   6: published counters L1 address (uint32_t[num_workers])
//   7: DescriptorPoolStorage L1 address
//   8: slot-free counter L1 address on the workers
//   9: RouterCore storage L1 address (router-local; too large for kernel globals)
//  10: RouterCore storage size in bytes

#include <cstdint>
#include <new>

#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/yukon/router_core.hpp"
#include "tt_metal/fabric/hw/inc/yukon/soft_dma_interface.hpp"

using namespace tt::tt_fabric::yukon;
using tt::tt_fabric::YukonPacketHeader;

namespace {

template <typename T>
T* uncached(uint32_t l1_addr) {
    return reinterpret_cast<T*>(static_cast<uintptr_t>(l1_addr) + MEM_L1_UNCACHED_BASE);
}

constexpr uint32_t kSlotBytes = 64;
// Most workers one router serves: 8 modules' worth of a TT-sim module (at most 7 workers each, rounded up).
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
    uint32_t slot_free_addr;
    uint32_t consumed[kMaxRouterWorkers] = {};

    bool peek(uint8_t worker, const volatile YukonPacketHeader*& hdr) {
        if (published[worker] == consumed[worker]) {
            return false;
        }
        const uint32_t slot = worker * config->slots_per_worker + consumed[worker] % config->slots_per_worker;
        hdr = uncached<const volatile YukonPacketHeader>(config->inbound_base + slot * kSlotBytes);
        return true;
    }
    void release(uint8_t worker) {
        consumed[worker]++;
        const WorkerRecord& w = workers[worker];
        noc_semaphore_inc(get_noc_addr(w.noc_x, w.noc_y, slot_free_addr), 1);
    }
};

struct DeCredits {
    const WorkerRecord* workers;
    void decrement(uint8_t worker, uint8_t txn_id) {
        const WorkerRecord& w = workers[worker];
        noc_semaphore_inc(get_noc_addr(w.noc_x, w.noc_y, w.txn_counter_base + txn_id * 4u), static_cast<uint32_t>(-1));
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

using Core = RouterCore<SoftDmaBackend, DeInbound, DeCredits, DeStatus>;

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
    const uint32_t slot_free_addr = get_arg_val<uint32_t>(8);
    const uint32_t core_storage_addr = get_arg_val<uint32_t>(9);
    const uint32_t core_storage_bytes = get_arg_val<uint32_t>(10);

    SoftDmaBackend backend(shared);
    DeInbound inbound{config, workers, published, slot_free_addr};
    DeCredits credits{workers};
    DeStatus status{status_block};

    if (config->num_workers > kMaxRouterWorkers) {
        status.fail(RouterStatus::BadConfig, kNoQueue, kNoQueue, kNoQueue, kNoQueue, config->num_workers);
        return;
    }
    if (sizeof(Core) > core_storage_bytes) {
        status.fail(RouterStatus::BadConfig, kNoQueue, kNoQueue, kNoQueue, kNoQueue, sizeof(Core));
        return;
    }

    auto* core = new (reinterpret_cast<void*>(static_cast<uintptr_t>(core_storage_addr))) Core(
        *config, *table, single_cluster, decode_noc_addr, backend, inbound, credits, status, *pool_storage);
    while (*teardown == 0 && core->step()) {
    }
}
