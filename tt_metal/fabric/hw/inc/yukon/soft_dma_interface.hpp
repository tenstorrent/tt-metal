// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Mock Yukon DMA engine interface. Real Yukon HW has a PCIe DMA engine fed through a CNOC interface with one in-order
// completion queue (SWQ) per DMA queue. The mock keeps the same shape in DE L1: the router writes 24 B descriptors
// into per-queue rings, a soft-DMA kernel on a second DM core executes them and posts in-order completions.
//
// Compiled for both the device kernels and host gtests, so this header includes only <cstdint>/<array>/sibling yukon
// headers and uses no heap, no std::optional and no device intrinsics. The router side touches only L1 memory.

#include <array>
#include <cstdint>

#include "address_patcher.hpp"
#include "router_types.hpp"

namespace tt::tt_fabric::yukon {

// Per-queue state. Indices are free-running counters (slot = index % kDmaQueueDepth).
//   wr / rd         : router bumps wr on submit; the mock bumps rd when it completes a descriptor.
//   cpl_wr / cpl_rd : the mock bumps cpl_wr on posting a completion; the router bumps cpl_rd when it consumes one.
// A submit is refused while (wr - cpl_rd) == kDmaQueueDepth, i.e. every slot is either unexecuted or holds an
// unconsumed completion, so neither the ring slot nor the cpl_error slot can be overwritten early.
struct alignas(8) SoftDmaQueue {
    volatile uint32_t wr;
    volatile uint32_t rd;
    FWWriteDMADescriptor ring[kDmaQueueDepth];
    volatile uint32_t cpl_wr;
    volatile uint32_t cpl_rd;
    volatile uint8_t cpl_error[kDmaQueueDepth];  // volatile: payload guarded by cpl_wr/cpl_rd, must not be reordered
};

struct alignas(8) SoftDmaShared {
    SoftDmaQueue q[kNumDmaQueues];
    // Test hook: report an error on the Nth completion overall (1-based, counted across all queues by the mock).
    // 0 = never.
    volatile uint32_t inject_error_on_seq;
};

static_assert(sizeof(SoftDmaQueue) % 8 == 0, "queues must stay 8-byte aligned in SoftDmaShared");
static_assert((kDmaQueueDepth & (kDmaQueueDepth - 1)) == 0, "free-running counters need a power-of-two depth");
static_assert(sizeof(FWWriteDMADescriptor) % sizeof(uint64_t) == 0, "descriptor copy assumes whole 8-byte words");
constexpr uint32_t kDescWords = sizeof(FWWriteDMADescriptor) / sizeof(uint64_t);

// Descriptors are copied as three 8-byte words: the struct is packed (u64 members at unaligned offsets), so
// field-wise access is avoided. Ring slots are 8-byte aligned (offset 8 + 24 * i within an 8-aligned queue).
inline void soft_dma_store_desc(FWWriteDMADescriptor& slot, const FWWriteDMADescriptor& desc) {
    uint64_t words[kDescWords];
    __builtin_memcpy(words, &desc, sizeof(desc));
    volatile uint64_t* dst = reinterpret_cast<volatile uint64_t*>(&slot);
    for (uint32_t i = 0; i < kDescWords; i++) {
        dst[i] = words[i];
    }
}

inline void soft_dma_load_desc(const FWWriteDMADescriptor& slot, FWWriteDMADescriptor& desc) {
    uint64_t words[kDescWords];
    const volatile uint64_t* src = reinterpret_cast<const volatile uint64_t*>(&slot);
    for (uint32_t i = 0; i < kDescWords; i++) {
        words[i] = src[i];
    }
    __builtin_memcpy(&desc, words, sizeof(desc));
}

// ---- Router side ----

inline bool soft_dma_submit(SoftDmaQueue& q, const FWWriteDMADescriptor& desc) {
    const uint32_t wr = q.wr;
    if (wr - q.cpl_rd >= kDmaQueueDepth) {
        return false;
    }
    soft_dma_store_desc(q.ring[wr % kDmaQueueDepth], desc);
    q.wr = wr + 1;  // publish after the slot is written
    return true;
}

inline bool soft_dma_poll(SoftDmaQueue& q, bool& error) {
    const uint32_t cpl_rd = q.cpl_rd;
    if (cpl_rd == q.cpl_wr) {
        return false;
    }
    error = q.cpl_error[cpl_rd % kDmaQueueDepth] != 0;
    q.cpl_rd = cpl_rd + 1;
    return true;
}

// ---- Mock engine side ----

// Copies the oldest unexecuted descriptor out; does not consume it (soft_dma_post_completion does).
inline bool soft_dma_pop(SoftDmaQueue& q, FWWriteDMADescriptor& desc) {
    const uint32_t rd = q.rd;
    if (rd == q.wr) {
        return false;
    }
    soft_dma_load_desc(q.ring[rd % kDmaQueueDepth], desc);
    return true;
}

// Retires the descriptor returned by the last soft_dma_pop and posts its completion (strictly in order).
inline void soft_dma_post_completion(SoftDmaQueue& q, bool error) {
    const uint32_t cpl_wr = q.cpl_wr;
    q.cpl_error[cpl_wr % kDmaQueueDepth] = error ? 1 : 0;
    q.rd = q.rd + 1;
    q.cpl_wr = cpl_wr + 1;  // publish after the error flag is written
}

// seq is the 1-based count of completions posted so far, including this one.
inline bool soft_dma_should_inject_error(const SoftDmaShared& shared, uint32_t seq) {
    const uint32_t target = shared.inject_error_on_seq;
    return target != 0 && target == seq;
}

// Router-side Backend policy (see RouterCore) over SoftDmaShared in DE L1.
class SoftDmaBackend {
public:
    explicit SoftDmaBackend(SoftDmaShared* shared) : shared_(shared) {}

    // Blocking, like the real engine: spins while the queue's ring is full.
    void submit(uint8_t queue, const FWWriteDMADescriptor& desc) {
        while (!soft_dma_submit(shared_->q[queue], desc)) {
        }
    }

    bool poll_completion(uint8_t queue, bool& error) { return soft_dma_poll(shared_->q[queue], error); }

private:
    SoftDmaShared* shared_;
};

// ---- Mock BAR decoding ----

// A module/cluster "window" spans every possible core: 256 x 256 core slots of kMockCoreWindowBytes each (2^38 B).
// The host layout must keep cluster bases at least this far apart and the atomics region (base + atomics_offset)
// disjoint from every normal window, otherwise decoding is ambiguous.
constexpr uint64_t kMockCoreWindowSpan = (uint64_t(256) * 256) * kMockCoreWindowBytes;

// Exact inverse of translate() + core_offset(). Searches valid modules in index order, clusters in index order, and
// tries the normal window before the atomics window (base + atomics_offset). Returns false if no valid window
// contains bar.
inline bool mock_decode_bar(
    const AddressTable& table,
    uint64_t bar,
    uint8_t& module,
    uint8_t& noc_x,
    uint8_t& noc_y,
    uint32_t& l1,
    bool& atomic) {
    for (const bool is_atomic : {false, true}) {
        const uint64_t shift = is_atomic ? table.atomics_offset : 0;
        for (uint32_t m = 0; m < kMaxModules; m++) {
            if (!((table.valid_module_mask >> m) & 1u)) {
                continue;
            }
            for (uint32_t c = 0; c < kMaxClustersPerModule; c++) {
                const uint64_t lo = table.base[m][c] + shift;
                if (bar < lo || bar - lo >= kMockCoreWindowSpan) {
                    continue;
                }
                const uint64_t offset = bar - lo;
                const uint64_t idx = offset / kMockCoreWindowBytes;
                module = static_cast<uint8_t>(m);
                noc_y = static_cast<uint8_t>(idx >> 8);
                noc_x = static_cast<uint8_t>(idx & 0xFF);
                l1 = static_cast<uint32_t>(offset % kMockCoreWindowBytes);
                atomic = is_atomic;
                return true;
            }
        }
    }
    return false;
}

}  // namespace tt::tt_fabric::yukon
