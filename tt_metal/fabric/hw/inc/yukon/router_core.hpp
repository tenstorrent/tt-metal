// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Device-agnostic core of the Yukon router main loop. Each step() polls DMA completions and returns worker credits,
// copies new request headers from the inbound slots into staging (freeing each slot at once), then expands staged
// requests into DMA descriptors and submits them to the destination node's queue, never beyond the in-flight capacity.
//
// Staging: one entry per inbound slot, indexed worker * slots_per_worker + slot. Workers fill their slots in order,
// so the router tracks each worker's next slot itself and reads it only once that slot's staging entry is free. A
// worker whose requests are parked therefore stops only its own intake, never another worker's. An entry is freed
// when every destination of its request has been sent.
//
// Destinations: each destination of a request is an independent stream. Descriptors for fabric node n go to DMA
// queue routes.queue_of_node[n]; a descriptor is submitted only if the in-flight tracker has room on that queue (its
// own depth, plus the shared common pool when enabled) and the descriptor pool has a free slot. Otherwise only that
// destination is parked for this step; the request's other destinations, and other requests, keep going. The DMA
// engine applies backpressure by stalling a submit, never by refusing it, so the router tracks its own in-flight
// descriptors and submits only when the engine has room; a correctly configured router therefore never stalls. A
// parked destination stores nothing: the expander rebuilds the same descriptor on the next attempt (peek_for /
// advance_for).
//
// Descriptors: the expander builds each descriptor; the router acquires a slot from the DescriptorPool (static fields
// pre-programmed at init), asserts the expander's static fields agree with it, writes only the dynamic fields into
// the slot and passes the slot to the backend, so pool slots are the only descriptor addresses the engine sees. The
// tracker stays the authority for capacity and ordering; the pool additionally gates on slot supply, and their
// per-queue occupancy is checked equal after every submit (mismatch fail-stops with BadConfig).
//
// Ordering: the descriptors of request R for destination queue q may submit only if no earlier-arrived staged
// request from the same request queue (inbound channel) still owes q a descriptor. Each request queue belongs to
// exactly one sender DM and is read in issue order, and each DMA queue is FIFO, so this keeps one DM's requests to a
// given node in issue order (and an atomic behind that DM's earlier writes) while requests from other request queues,
// or to other nodes, may overtake a parked one. Ordering is therefore guaranteed per request queue, i.e. per sender
// DM; each DM is a separate core and there is no ordering between DMs. The header's src_noc_x/y is not an ordering
// key; the router uses it only as the DMA source of the payload.
//
// Fail-stop: on any error the router reports once through Status, then never reads inbound slots or submits again,
// and step() returns false. A config with more inbound slots than MaxInboundSlots fails at construction (BadConfig).
//
// Policies are template parameters so the core runs on host with fakes:
//   Backend: void submit(uint8_t queue, const FWWriteDMADescriptor& slot)  (blocking: may stall until accepted)
//            bool poll_completion(uint8_t queue, bool& error)
//   Inbound: bool peek(uint8_t worker, const volatile YukonPacketHeader*& hdr); void release(uint8_t worker)
//            (peek exposes the worker's next slot in fill order; the router derives the slot index itself)
//   Credits: void decrement(uint8_t worker, uint8_t txn_id)
//   Status:  void fail(RouterStatus, uint8_t queue, uint8_t dest_module, uint8_t worker, uint8_t txn, uint32_t detail)
//            (queue / dest_module are kNoQueue when the error is not tied to one destination)
//
// Compiled for both the device kernel and host gtests: <cstdint>/<array> only, no heap, no device intrinsics.

#include <array>
#include <cstdint>

#include "fabric/fabric_edm_packet_header.hpp"
#include "fabric/hw/inc/yukon/router_types.hpp"
#include "fabric/hw/inc/yukon/address_patcher.hpp"
#include "fabric/hw/inc/yukon/request_expander.hpp"
#include "fabric/hw/inc/yukon/inflight_tracker.hpp"
#include "fabric/hw/inc/yukon/descriptor_pool.hpp"

namespace tt::tt_fabric::yukon {

// Reported as queue/dest when an error is not tied to one destination (e.g. header validation).
constexpr uint8_t kNoQueue = 0xFF;

// Default compile-time bound on num_workers * slots_per_worker (one staging entry per inbound slot).
constexpr uint32_t kDefaultMaxInboundSlots = 64;

static_assert(sizeof(YukonPacketHeader) == kInboundSlotBytes, "one inbound slot holds exactly one header");

// One staged request (one per inbound slot). At namespace scope so the host builder can size router storage by it.
struct RouterStagedEntry {
    // Raw storage for the copied header (it has no usable constructor); the expander points into it.
    alignas(16) unsigned char header_storage[sizeof(YukonPacketHeader)];
    RequestExpander expander;  // per-destination cursors and pending destinations
    uint8_t worker;
    bool counted;  // op consumes a transaction id (owes a credit per destination)

    const YukonPacketHeader& header() const { return *reinterpret_cast<const YukonPacketHeader*>(header_storage); }
};

template <class Backend, class Inbound, class Credits, class Status, uint32_t MaxInboundSlots = kDefaultMaxInboundSlots>
class RouterCore {
    static_assert(MaxInboundSlots > 0 && MaxInboundSlots <= 0xFFFF, "staging indices are uint16_t");

public:
    RouterCore(
        const RouterConfig& config,
        const AddressTable& table,
        ClusterOfNoc cluster_of_noc,
        NocAddrDecode decode,
        Backend& backend,
        Inbound& inbound,
        Credits& credits,
        Status& status,
        DescriptorPoolStorage& pool_storage) :
        config_(config),
        table_(table),
        cluster_of_noc_(cluster_of_noc),
        decode_(decode),
        backend_(backend),
        inbound_(inbound),
        credits_(credits),
        status_(status),
        tracker_(config.common_queue_enabled),
        pool_(pool_storage, config.common_queue_enabled),
        max_chunk_bytes_(config.max_chunk_bytes != 0 ? config.max_chunk_bytes : kMaxChunkBytes) {
        const uint32_t inbound_slots = static_cast<uint32_t>(config.num_workers) * config.slots_per_worker;
        if (inbound_slots > MaxInboundSlots || (config.num_workers != 0 && config.slots_per_worker == 0)) {
            fail(RouterStatus::BadConfig, kNoQueue, kNoQueue, kNoQueue, kNoQueue, inbound_slots);
        }
    }

    // Staging entries hold the expanders' header pointers, so the core must not move.
    RouterCore(const RouterCore&) = delete;
    RouterCore& operator=(const RouterCore&) = delete;

    // One main-loop iteration. Returns false once the router has halted on an error.
    bool step() {
        if (halted_) {
            return false;
        }
        if (!poll_completions()) {
            return false;
        }
        intake();
        return advance_staged();
    }

    // True when no published header is unread, nothing is staged and no descriptor is in flight: every request the
    // router has seen is fully done (data landed and credits returned). A teardown waits for this, because
    // header-only ops (atomics, inline writes) owe the worker no credit, so the worker cannot wait for them itself.
    bool idle() {
        if (num_staged_ != 0) {
            return false;
        }
        for (uint8_t q = 0; q < kNumDmaQueues; q++) {
            if (tracker_.outstanding(q) != 0) {
                return false;
            }
        }
        for (uint8_t w = 0; w < config_.num_workers; w++) {
            const volatile YukonPacketHeader* hdr = nullptr;
            if (inbound_.peek(w, hdr)) {
                return false;
            }
        }
        return true;
    }

    // Inspection (host tests): the destination queues the request staged from `worker`'s inbound slot `slot` may not
    // submit to yet, because an earlier request from the same request queue still owes them. 0 if none is staged.
    uint8_t held_queues_of(uint8_t worker, uint8_t slot) const {
        const uint32_t index = static_cast<uint32_t>(worker) * config_.slots_per_worker + slot;
        for (uint32_t i = 0; i < num_staged_; i++) {
            if (order_[i] == index) {
                return held_queues(i);
            }
        }
        return 0;
    }

private:
    using StagedEntry = RouterStagedEntry;

    void fail(RouterStatus s, uint8_t queue, uint8_t dest, uint8_t worker, uint8_t txn, uint32_t detail) {
        halted_ = true;
        status_.fail(s, queue, dest, worker, txn, detail);
    }

    // Destination module reached through DMA queue `queue` (valid nodes map 1:1 to queues), for error reports;
    // kNoQueue when no valid node uses the queue.
    uint8_t module_of_queue(uint8_t queue) const {
        for (uint32_t m = config_.routes.valid_node_mask; m != 0; m &= m - 1) {
            const uint32_t node = static_cast<uint32_t>(__builtin_ctz(m));
            if (config_.routes.queue_of_node[node] == queue) {
                return config_.routes.module_of_node[node];
            }
        }
        return kNoQueue;
    }

    // (1) Drain completions on every queue and return credits that became due. Idle queues are polled too: a
    // completion on a queue with nothing in flight fail-stops at once (SpuriousCompletion) instead of waiting for the
    // next submit and being matched to that descriptor, which would return its credit early.
    bool poll_completions() {
        for (uint8_t q = 0; q < kNumDmaQueues; q++) {
            bool error = false;
            while (backend_.poll_completion(q, error)) {
                InflightRecord popped{};
                bool credit_due = false;
                RouterStatus err = RouterStatus::Ok;
                if (!tracker_.on_completion(q, error, popped, credit_due, err)) {
                    fail(err, q, module_of_queue(q), kNoQueue, kNoQueue, 0);
                    return false;
                }
                pool_.release(q, pool_.oldest(q));
                if (error) {
                    fail(RouterStatus::SwqError, q, module_of_queue(q), popped.worker, popped.txn_id, 0);
                    return false;
                }
                if (credit_due) {
                    credits_.decrement(popped.worker, popped.txn_id);
                }
            }
        }
        return true;
    }

    // (2) Copy at most one header per worker into its slot's staging entry, round-robin, releasing the inbound slot
    // right after the copy. A worker whose next slot's staging entry is still occupied is skipped.
    void intake() {
        const uint8_t num_workers = config_.num_workers;
        const uint8_t slots_per_worker = config_.slots_per_worker;
        for (uint8_t i = 0; i < num_workers; i++) {
            const uint8_t worker = static_cast<uint8_t>((rr_next_ + i) % num_workers);
            const uint32_t index = static_cast<uint32_t>(worker) * slots_per_worker + next_slot_[worker];
            if (occupied_[index]) {
                continue;
            }
            const volatile YukonPacketHeader* hdr = nullptr;
            if (!inbound_.peek(worker, hdr)) {
                continue;
            }
            stage(static_cast<uint16_t>(index), worker, hdr);
            inbound_.release(worker);
            const uint8_t next = static_cast<uint8_t>(next_slot_[worker] + 1);
            next_slot_[worker] = next == slots_per_worker ? 0 : next;
        }
        if (num_workers != 0) {
            rr_next_ = static_cast<uint8_t>((rr_next_ + 1) % num_workers);
        }
    }

    void stage(uint16_t index, uint8_t worker, const volatile YukonPacketHeader* src) {
        StagedEntry& e = entries_[index];
        const volatile unsigned char* from = reinterpret_cast<const volatile unsigned char*>(src);
        for (uint32_t b = 0; b < sizeof(YukonPacketHeader); b++) {
            e.header_storage[b] = from[b];
        }
        const YukonPacketHeader& h = e.header();
        e.expander.reset(&h, config_.routes, max_chunk_bytes_);
        e.worker = worker;
        e.counted = consumes_transaction_id(h.noc_send_type);
        occupied_[index] = true;
        order_[num_staged_++] = index;
    }

    // Queues that `order_[order_index]` may not submit to yet: those an earlier-arrived staged request from the same
    // request queue (inbound channel, one sender DM) still owes.
    uint8_t held_queues(uint32_t order_index) const {
        const uint8_t worker = entries_[order_[order_index]].worker;
        uint8_t held = 0;
        for (uint32_t i = 0; i < order_index; i++) {
            const StagedEntry& earlier = entries_[order_[i]];
            if (earlier.worker == worker) {
                held = static_cast<uint8_t>(held | earlier.expander.pending_queues());
            }
        }
        return held;
    }

    // (3) Advance staged requests in arrival order; each destination that hits backpressure is parked for this step.
    bool advance_staged() {
        uint32_t i = 0;
        while (i < num_staged_) {
            StagedEntry& e = entries_[order_[i]];
            if (!advance(e, held_queues(i))) {
                return false;
            }
            if (e.expander.pending_nodes() == 0) {
                free_entry(i);
                continue;  // order_[i] now holds the next request
            }
            i++;
        }
        return true;
    }

    // Submits descriptors of each destination of `e` not in `held`, until that destination is finished or
    // backpressured. Returns false on a fail-stop.
    bool advance(StagedEntry& e, uint8_t held) {
        const YukonPacketHeader& h = e.header();
        if (e.expander.status() != RouterStatus::Ok) {
            fail(e.expander.status(), kNoQueue, kNoQueue, e.worker, h.transaction_id, h.peer_mask);
            return false;
        }
        for (uint32_t m = e.expander.pending_nodes(); m != 0; m &= m - 1) {
            const uint8_t node = static_cast<uint8_t>(__builtin_ctz(m));
            const uint8_t queue = config_.routes.queue_of_node[node];
            if ((held >> queue) & 1u) {
                continue;
            }
            bool last = false;
            while (!last && tracker_.can_push(queue) && pool_.can_acquire(queue)) {
                FWWriteDMADescriptor d{};
                uint8_t dest_queue = 0;
                RouterStatus err = RouterStatus::Ok;
                if (!e.expander.peek_for(node, table_, cluster_of_noc_, decode_, d, dest_queue, last, err)) {
                    fail(err, kNoQueue, kNoQueue, e.worker, h.transaction_id, h.peer_mask);
                    return false;
                }
                uint16_t slot = 0;
                if (dest_queue != queue || !DescriptorPool::static_fields_match(dest_queue, d) ||
                    !pool_.acquire(dest_queue, slot)) {
                    // Unreachable when configured correctly: the expander and pool must agree on static fields and
                    // the gate above guarantees a free slot.
                    fail(
                        RouterStatus::BadConfig,
                        queue,
                        config_.routes.module_of_node[node],
                        e.worker,
                        h.transaction_id,
                        0);
                    return false;
                }
                pool_.write_dynamic(
                    dest_queue, slot, d.src_addr, d.dest_addr, d.transfer_size, d.end_data_in_desc != 0);
                backend_.submit(dest_queue, pool_.slot_ref(dest_queue, slot));
                tracker_.push(dest_queue, {e.worker, h.transaction_id, last, e.counted, false});
                if (pool_.outstanding(dest_queue) != tracker_.outstanding(dest_queue)) {
                    fail(
                        RouterStatus::BadConfig,
                        queue,
                        config_.routes.module_of_node[node],
                        e.worker,
                        h.transaction_id,
                        1);
                    return false;
                }
                e.expander.advance_for(node);
            }
        }
        return true;
    }

    void free_entry(uint32_t order_index) {
        occupied_[order_[order_index]] = false;
        for (uint32_t j = order_index + 1; j < num_staged_; j++) {
            order_[j - 1] = order_[j];
        }
        num_staged_--;
    }

    RouterConfig config_;
    const AddressTable& table_;
    ClusterOfNoc cluster_of_noc_;
    NocAddrDecode decode_;
    Backend& backend_;
    Inbound& inbound_;
    Credits& credits_;
    Status& status_;
    InflightTracker tracker_;
    DescriptorPool pool_;
    uint32_t max_chunk_bytes_;

    std::array<StagedEntry, MaxInboundSlots> entries_{};  // indexed worker * slots_per_worker + slot
    std::array<bool, MaxInboundSlots> occupied_{};
    std::array<uint16_t, MaxInboundSlots> order_{};     // occupied entries in arrival order, first num_staged_ valid
    std::array<uint8_t, MaxInboundSlots> next_slot_{};  // per worker: next inbound slot to read (fill order)
    uint32_t num_staged_ = 0;
    uint8_t rr_next_ = 0;
    bool halted_ = false;
};

}  // namespace tt::tt_fabric::yukon
