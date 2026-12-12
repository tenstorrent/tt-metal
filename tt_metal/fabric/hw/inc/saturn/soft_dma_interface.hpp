// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Mock Saturn DMA engine interface. Real Saturn HW has a PCIe DMA engine fed through a CNOC interface with one in-order
// completion queue (SWQ) per DMA queue. The mock keeps the same shape in DE L1: the router writes 24 B descriptors
// into per-queue rings (spilling to a 200-slot common queue when a ring is full), a soft-DMA kernel on a second DM
// core executes them and posts in-order completions. Completions are posted on SEND (after the source read, before
// the destination write). The per-step engine logic lives here, over a NoC-ops policy, so host tests can drive it.
//
// Compiled for both the device kernels and host gtests, so this header includes only <cstdint>/<array>/sibling saturn
// headers and uses no heap, no std::optional and no device intrinsics. The router side touches only L1 memory.

#include <array>
#include <cstdint>

#include "address_patcher.hpp"
#include "router_types.hpp"

namespace tt::tt_fabric::saturn {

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

// Common (spillover) queue entry: a descriptor plus its target DMA queue, in arrival order.
struct alignas(8) SoftDmaCommonEntry {
    FWWriteDMADescriptor desc;
    volatile uint32_t queue;
    uint32_t pad;
};

// Which mesh axis a module owns: every module is one tensix column (x) or one tensix row (y).
enum class MockModuleAxis : uint32_t { Column = 0, Row = 1 };

// Single-writer rule per word: router writes q[i].wr (direct submit only while no common entry for queue i is
// pending), common_wr, common_in[i]; the engine writes q[i].rd/cpl_wr, common_rd, common_out[i], and q[i].wr only for
// entries it moves out of the common queue (only while common_in[i] != common_out[i], when the router is not writing).
struct alignas(8) SoftDmaShared {
    SoftDmaQueue q[kNumDmaQueues];
    // Test hook: report an error on the Nth completion overall (1-based, counted across all queues by the mock).
    // 0 = never.
    volatile uint32_t inject_error_on_seq;
    // Common queue: free-running counters, slot = index % kCommonQueueDepth. Entries move to their target queue in
    // arrival order (head only), which preserves per-queue order.
    volatile uint32_t common_wr;
    volatile uint32_t common_rd;
    volatile uint32_t common_in[kNumDmaQueues];   // entries the router ever put in the common queue for queue i
    volatile uint32_t common_out[kNumDmaQueues];  // entries the engine ever moved to queue i
    // Wrong-module check: the destination core's x (Column) or y (Row) must equal module_index[module].
    MockModuleAxis module_axis;
    uint8_t module_index[kMaxModules];
    // Sticky fault word; 0 = none. First fault wins. See soft_dma_encode_fault.
    volatile uint32_t mock_fault;
    // Sim-only test knobs, written by the host before launch; all zero = off.
    // module_relative_cores != 0: a module's BAR window addresses that module's own cores, as on real Saturn where
    // every module has the same core layout and one multicast NoC address names the same core in each. The decoded
    // core's axis coordinate (x for Column, y for Row) must be some valid module's coordinate and is replaced by the
    // decoded module's; any other coordinate is a wrong-module fault. When 0, the coordinate must already be the
    // module's own.
    volatile uint32_t module_relative_cores;
    // delay_max_steps != 0: after running a descriptor, a queue sits out a pseudo-random 0..delay_max_steps engine
    // steps (xorshift32 seeded from delay_seed, deterministic per seed). Per-queue order is unchanged; it only skews
    // queues against each other and builds backpressure.
    volatile uint32_t delay_max_steps;
    volatile uint32_t delay_seed;
    // Written once by the router kernel as it exits (drained on teardown, or halted). The mock exits only after this
    // and with every queue empty, so no descriptor the router submitted is dropped.
    volatile uint32_t router_exited;
    SoftDmaCommonEntry common[kCommonQueueDepth];
};

static_assert(sizeof(SoftDmaQueue) % 8 == 0, "queues must stay 8-byte aligned in SoftDmaShared");
static_assert(sizeof(SoftDmaCommonEntry) % 8 == 0, "common entries must stay 8-byte aligned (3 x 8 B descriptor copy)");
static_assert(sizeof(SoftDmaShared) % 8 == 0, "SoftDmaShared must be a whole number of 8-byte words");
static_assert((kDmaQueueDepth & (kDmaQueueDepth - 1)) == 0, "free-running counters need a power-of-two depth");
static_assert(sizeof(FWWriteDMADescriptor) % sizeof(uint64_t) == 0, "descriptor copy assumes whole 8-byte words");
constexpr uint32_t kDescWords = sizeof(FWWriteDMADescriptor) / sizeof(uint64_t);

// Descriptors are copied as three 8-byte words: the struct is packed (u64 members at unaligned offsets), so
// field-wise access is avoided. Ring slots are 8-byte aligned (offset 8 + 24 * i within an 8-aligned queue); the
// casts go through uintptr_t because the packed type's own alignment (1) says nothing about where the slot sits.
inline void soft_dma_store_desc(FWWriteDMADescriptor& slot, const FWWriteDMADescriptor& desc) {
    uint64_t words[kDescWords];
    __builtin_memcpy(words, &desc, sizeof(desc));
    const uintptr_t slot_addr = reinterpret_cast<uintptr_t>(&slot);
    volatile uint64_t* dst = reinterpret_cast<volatile uint64_t*>(slot_addr);
    for (uint32_t i = 0; i < kDescWords; i++) {
        dst[i] = words[i];
    }
}

inline void soft_dma_load_desc(const FWWriteDMADescriptor& slot, FWWriteDMADescriptor& desc) {
    uint64_t words[kDescWords];
    const uintptr_t slot_addr = reinterpret_cast<uintptr_t>(&slot);
    const volatile uint64_t* src = reinterpret_cast<const volatile uint64_t*>(slot_addr);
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

// Submits to the target queue if it has room and no earlier entry for it waits in the common queue (that would
// overtake it); else to the common queue if it has room. Returns false only when the submission must stall.
inline bool soft_dma_submit_any(SoftDmaShared& shared, uint8_t queue, const FWWriteDMADescriptor& desc) {
    const bool common_pending = shared.common_in[queue] != shared.common_out[queue];
    if (!common_pending && soft_dma_submit(shared.q[queue], desc)) {
        return true;
    }
    const uint32_t wr = shared.common_wr;
    if (wr - shared.common_rd >= kCommonQueueDepth) {
        return false;
    }
    SoftDmaCommonEntry& e = shared.common[wr % kCommonQueueDepth];
    soft_dma_store_desc(e.desc, desc);
    e.queue = queue;
    shared.common_in[queue] = shared.common_in[queue] + 1;
    shared.common_wr = wr + 1;  // publish last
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

// Fault word: bit 31 set, queue in bits 8..15, descriptor cmd_idx in bits 0..7.
constexpr uint32_t kMockFaultSet = 0x80000000u;
inline uint32_t soft_dma_encode_fault(uint8_t queue, uint8_t cmd_idx) {
    return kMockFaultSet | (uint32_t(queue) << 8) | cmd_idx;
}

// True when the common queue and every DMA queue hold no unexecuted descriptor.
inline bool soft_dma_idle(const SoftDmaShared& shared) {
    if (shared.common_rd != shared.common_wr) {
        return false;
    }
    for (uint32_t q = 0; q < kNumDmaQueues; q++) {
        if (shared.q[q].rd != shared.q[q].wr) {
            return false;
        }
    }
    return true;
}

// Moves common-queue heads into their target queues in arrival order while the target has room.
inline bool soft_dma_move_common(SoftDmaShared& shared) {
    bool moved = false;
    while (shared.common_rd != shared.common_wr) {
        const uint32_t rd = shared.common_rd;
        SoftDmaCommonEntry& e = shared.common[rd % kCommonQueueDepth];
        const uint32_t queue = e.queue;
        SoftDmaQueue& q = shared.q[queue];
        const uint32_t wr = q.wr;
        if (wr - q.cpl_rd >= kDmaQueueDepth) {
            break;
        }
        FWWriteDMADescriptor desc;
        soft_dma_load_desc(e.desc, desc);
        soft_dma_store_desc(q.ring[wr % kDmaQueueDepth], desc);
        q.wr = wr + 1;
        shared.common_out[queue] = shared.common_out[queue] + 1;  // after q.wr: router may go direct again
        shared.common_rd = rd + 1;
        moved = true;
    }
    return moved;
}

// Mock engine over a plain SoftDmaShared and a NoC-ops policy (kernel: real NoC; host tests: a recording fake).
// NocOps must provide (each completes, i.e. includes its barrier, before returning):
//   void read_source(uint8_t x, uint8_t y, uint32_t l1, uint32_t size);   // source -> bounce buffer
//   void write_dest(uint8_t x, uint8_t y, uint32_t l1, uint32_t size);    // bounce buffer -> destination
//   void semaphore_inc(uint8_t x, uint8_t y, uint32_t l1, uint32_t value);
//   void inline_write(uint8_t x, uint8_t y, uint32_t l1, uint32_t value);
template <typename NocOps>
class SoftDmaEngine {
public:
    SoftDmaEngine(SoftDmaShared& shared, const AddressTable& table, NocOps& noc) :
        shared_(shared), table_(table), noc_(noc) {
        const uint32_t seed = shared_.delay_seed;
        rng_ = seed != 0 ? seed : 0x9E3779B9u;  // xorshift32 needs a non-zero state
    }

    // One sweep: move common entries, then run at most one descriptor per queue in queue index order (a queue that is
    // sitting out a seeded delay only counts it down). Returns true if anything was done or work is pending.
    bool step() {
        bool progress = soft_dma_move_common(shared_);
        const uint32_t max_delay = shared_.delay_max_steps;
        for (uint8_t q = 0; q < kNumDmaQueues; q++) {
            FWWriteDMADescriptor desc;
            if (!soft_dma_pop(shared_.q[q], desc)) {
                continue;
            }
            progress = true;
            if (delay_left_[q] != 0) {
                delay_left_[q]--;
                continue;
            }
            execute(q, desc);
            if (max_delay != 0) {
                delay_left_[q] = next_random() % (max_delay + 1);
            }
        }
        return progress;
    }

private:
    // Posts the completion (retiring the descriptor) and returns whether the operation may proceed.
    bool complete(uint8_t q, bool ok) {
        completions_++;
        if (soft_dma_should_inject_error(shared_, completions_)) {
            ok = false;
        }
        soft_dma_post_completion(shared_.q[q], !ok);
        return ok;
    }

    uint32_t next_random() {
        rng_ ^= rng_ << 13;
        rng_ ^= rng_ >> 17;
        rng_ ^= rng_ << 5;
        return rng_;
    }

    // Checks that the decoded core belongs to `module`; with module_relative_cores, first moves a core named by any
    // valid module's coordinate into `module`. Returns false on a wrong-module translation.
    bool place_in_module(uint8_t module, uint8_t& x, uint8_t& y) const {
        const bool column = shared_.module_axis == MockModuleAxis::Column;
        uint8_t& coord = column ? x : y;
        const uint8_t own = shared_.module_index[module];
        if (coord == own) {
            return true;
        }
        if (shared_.module_relative_cores == 0) {
            return false;
        }
        for (uint32_t m = 0; m < kMaxModules; m++) {
            if (((table_.valid_module_mask >> m) & 1u) && shared_.module_index[m] == coord) {
                coord = own;
                return true;
            }
        }
        return false;
    }

    void execute(uint8_t q, const FWWriteDMADescriptor& desc) {
        uint8_t dst_module, dst_x, dst_y;
        uint32_t dst_l1;
        bool dst_atomic;
        if (!mock_decode_bar(table_, desc.dest_addr, dst_module, dst_x, dst_y, dst_l1, dst_atomic)) {
            complete(q, false);
            return;
        }
        if (!place_in_module(dst_module, dst_x, dst_y)) {
            if (shared_.mock_fault == 0) {
                shared_.mock_fault = soft_dma_encode_fault(q, desc.cmd_idx);
            }
            complete(q, false);
            return;
        }
        if (desc.end_data_in_desc) {
            // Data is in the descriptor: complete after reading it, before the write / inc.
            const uint32_t value = static_cast<uint32_t>(desc.src_addr);
            if (complete(q, true)) {
                if (dst_atomic) {
                    noc_.semaphore_inc(dst_x, dst_y, dst_l1, value);
                } else {
                    noc_.inline_write(dst_x, dst_y, dst_l1, value);
                }
            }
            return;
        }
        uint8_t src_module, src_x, src_y;
        uint32_t src_l1;
        bool src_atomic;
        if (dst_atomic || desc.transfer_size > kMaxChunkBytes ||
            !mock_decode_bar(table_, desc.src_addr, src_module, src_x, src_y, src_l1, src_atomic) || src_atomic ||
            (shared_.module_relative_cores != 0 && !place_in_module(src_module, src_x, src_y))) {
            complete(q, false);
            return;
        }
        noc_.read_source(src_x, src_y, src_l1, desc.transfer_size);
        if (complete(q, true)) {  // completion on send: source is in the bounce buffer, dest write not yet issued
            noc_.write_dest(dst_x, dst_y, dst_l1, desc.transfer_size);
        }
    }

    SoftDmaShared& shared_;
    const AddressTable& table_;
    NocOps& noc_;
    uint32_t completions_ = 0;  // completions posted so far across all queues (for inject_error_on_seq)
    uint32_t rng_;
    std::array<uint32_t, kNumDmaQueues> delay_left_{};  // steps each queue still sits out
};

// Router-side Backend policy (see RouterCore) over SoftDmaShared in DE L1.
class SoftDmaBackend {
public:
    explicit SoftDmaBackend(SoftDmaShared* shared) : shared_(shared) {}

    // Optional per-spin hook (null on device). Host tests use it to run the engine between spins.
    using SpinHook = void (*)(void* ctx);
    void set_spin_hook(SpinHook hook, void* ctx) {
        spin_hook_ = hook;
        spin_ctx_ = ctx;
    }

    // Blocking, like the real engine: the target queue and the common queue are both full -> spin (stall). There is no
    // refusal path; the router's in-flight counters keep it from issuing a submission that would stall.
    void submit(uint8_t queue, const FWWriteDMADescriptor& desc) {
        while (!soft_dma_submit_any(*shared_, queue, desc)) {
            if (spin_hook_ != nullptr) {
                spin_hook_(spin_ctx_);
            }
        }
    }

    // Host-test variant: gives up after max_spins failed attempts (returns false = would stall). Spins are counted in
    // last_submit_spins().
    bool try_submit_for(uint8_t queue, const FWWriteDMADescriptor& desc, uint32_t max_spins) {
        last_spins_ = 0;
        while (!soft_dma_submit_any(*shared_, queue, desc)) {
            if (last_spins_ >= max_spins) {
                return false;
            }
            last_spins_++;
            if (spin_hook_ != nullptr) {
                spin_hook_(spin_ctx_);
            }
        }
        return true;
    }
    uint32_t last_submit_spins() const { return last_spins_; }

    bool poll_completion(uint8_t queue, bool& error) { return soft_dma_poll(shared_->q[queue], error); }

private:
    SoftDmaShared* shared_;
    SpinHook spin_hook_ = nullptr;
    void* spin_ctx_ = nullptr;
    uint32_t last_spins_ = 0;
};

}  // namespace tt::tt_fabric::saturn
