// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Device-agnostic core of the Yukon router main loop. Each step() polls DMA completions and returns worker credits,
// copies new request headers from the inbound slots into staging (freeing each slot at once), then expands staged
// requests into DMA descriptors and submits them to the destination node's queue under backpressure.
//
// Routing and backpressure: descriptors for fabric node n go to DMA queue
// routes.queue_of_node[n]. A descriptor is submitted only if the in-flight tracker has room on that queue (its own
// depth, plus the shared common pool when enabled) and the backend accepts it. Otherwise the request is parked for this step and the router moves on to other staged requests
// (a reorder event). A refused descriptor is kept in the staging entry and retried first next time.
//
// Ordering: a staged request advances only if no earlier staged request from the same worker still has unsent
// descriptors for any destination queue it targets (one queue per destination node). Each queue is FIFO, so this
// keeps every worker's requests to a given node in issue order (and an atomic behind earlier writes) while letting
// requests to other nodes, or from other workers, overtake a parked one.
//
// Fail-stop: on any error the router reports once through Status, then never reads inbound slots or submits again,
// and step() returns false.
//
// Policies are template parameters so the core runs on host with fakes:
//   Backend: bool try_submit(uint8_t queue, const FWWriteDMADescriptor&);
//            bool poll_completion(uint8_t queue, bool& error)
//   Inbound: bool peek(uint8_t worker, const volatile YukonPacketHeader*& hdr); void release(uint8_t worker)
//   Credits: void decrement(uint8_t worker, uint8_t txn_id)
//   Status:  void fail(RouterStatus, uint8_t queue, uint8_t dest, uint8_t worker, uint8_t txn, uint32_t detail)
//
// Compiled for both the device kernel and host gtests: <cstdint>/<array> only, no heap, no device intrinsics.

#include <array>
#include <cstdint>

#include "fabric/fabric_edm_packet_header.hpp"
#include "fabric/hw/inc/yukon/router_types.hpp"
#include "fabric/hw/inc/yukon/address_patcher.hpp"
#include "fabric/hw/inc/yukon/request_expander.hpp"
#include "fabric/hw/inc/yukon/inflight_tracker.hpp"

namespace tt::tt_fabric::yukon {

// Reported as queue/dest when an error is not tied to one destination (e.g. header validation).
constexpr uint8_t kNoQueue = 0xFF;

template <class Backend, class Inbound, class Credits, class Status, uint32_t MaxStaged = 32>
class RouterCore {
    static_assert(MaxStaged > 0 && MaxStaged <= 255, "staging indices are uint8_t");

public:
    RouterCore(
        const RouterConfig& config,
        const AddressTable& table,
        ClusterOfNoc cluster_of_noc,
        NocAddrDecode decode,
        Backend& backend,
        Inbound& inbound,
        Credits& credits,
        Status& status) :
        config_(config),
        table_(table),
        cluster_of_noc_(cluster_of_noc),
        decode_(decode),
        backend_(backend),
        inbound_(inbound),
        credits_(credits),
        status_(status),
        tracker_(config.common_queue_enabled),
        max_chunk_bytes_(config.max_chunk_bytes != 0 ? config.max_chunk_bytes : kMaxChunkBytes) {}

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

private:
    struct StagedEntry {
        // Raw storage for the copied header (it has no usable constructor); the expander points into it.
        alignas(16) unsigned char header_storage[sizeof(YukonPacketHeader)];
        RequestExpander expander;
        uint8_t worker;
        uint32_t seq;         // arrival order
        uint8_t unsent_mask;  // DMA queues still owed at least one descriptor
        bool counted;         // op consumes a transaction id (owes a credit per destination)
        // A descriptor produced by the expander but refused by tracker or backend, retried before calling next().
        bool has_pending;
        FWWriteDMADescriptor pending;
        uint8_t pending_dest;
        bool pending_last;

        const YukonPacketHeader& header() const { return *reinterpret_cast<const YukonPacketHeader*>(header_storage); }
    };

    static bool consumes_txn_id(NocSendType type) {
        return type == NOC_UNICAST_WRITE || type == NOC_FUSED_UNICAST_ATOMIC_INC || type == NOC_UNICAST_SCATTER_WRITE;
    }

    void fail(RouterStatus s, uint8_t queue, uint8_t dest, uint8_t worker, uint8_t txn, uint32_t detail) {
        halted_ = true;
        status_.fail(s, queue, dest, worker, txn, detail);
    }

    // (1) Drain completions on every queue with work in flight and return credits that became due.
    bool poll_completions() {
        for (uint8_t q = 0; q < kNumDmaQueues; q++) {
            if (tracker_.outstanding(q) == 0) {
                continue;
            }
            bool error = false;
            while (backend_.poll_completion(q, error)) {
                InflightRecord popped{};
                bool credit_due = false;
                RouterStatus err = RouterStatus::Ok;
                if (!tracker_.on_completion(q, error, popped, credit_due, err)) {
                    fail(err, q, q, kNoQueue, kNoQueue, 0);
                    return false;
                }
                if (error) {
                    fail(RouterStatus::SwqError, q, q, popped.worker, popped.txn_id, 0);
                    return false;
                }
                if (credit_due) {
                    credits_.decrement(popped.worker, popped.txn_id);
                }
            }
        }
        return true;
    }

    // (2) Copy at most one header per worker into staging, round-robin, releasing each slot right after the copy.
    void intake() {
        const uint8_t num_workers = config_.num_workers;
        for (uint8_t i = 0; i < num_workers && num_staged_ < MaxStaged; i++) {
            const uint8_t worker = static_cast<uint8_t>((rr_next_ + i) % num_workers);
            const volatile YukonPacketHeader* hdr = nullptr;
            if (!inbound_.peek(worker, hdr)) {
                continue;
            }
            stage(worker, hdr);
            inbound_.release(worker);
        }
        if (num_workers != 0) {
            rr_next_ = static_cast<uint8_t>((rr_next_ + 1) % num_workers);
        }
    }

    void stage(uint8_t worker, const volatile YukonPacketHeader* src) {
        uint8_t slot = 0;
        while (in_use_[slot]) {
            slot++;
        }
        StagedEntry& e = entries_[slot];
        const volatile unsigned char* from = reinterpret_cast<const volatile unsigned char*>(src);
        for (uint32_t b = 0; b < sizeof(YukonPacketHeader); b++) {
            e.header_storage[b] = from[b];
        }
        const YukonPacketHeader& h = e.header();
        e.expander.reset(&h, config_.routes, max_chunk_bytes_);
        e.worker = worker;
        e.seq = next_seq_++;
        e.unsent_mask = e.expander.queue_mask();
        e.counted = consumes_txn_id(h.noc_send_type);
        e.has_pending = false;
        in_use_[slot] = true;
        order_[num_staged_++] = slot;
    }

    // True if an earlier staged request from the same worker still owes descriptors to a module `e` targets.
    bool blocked_by_earlier(const StagedEntry& e) const {
        for (uint32_t i = 0; i < num_staged_; i++) {
            const StagedEntry& other = entries_[order_[i]];
            // Wrap-safe "other arrived before e": at most MaxStaged sequence numbers are live at once.
            const bool earlier = static_cast<int32_t>(other.seq - e.seq) < 0;
            if (earlier && other.worker == e.worker && (other.unsent_mask & e.unsent_mask) != 0) {
                return true;
            }
        }
        return false;
    }

    // (3) Advance staged requests in arrival order; a request that hits backpressure is parked for this step.
    bool advance_staged() {
        uint32_t i = 0;
        while (i < num_staged_) {
            const uint8_t slot = order_[i];
            StagedEntry& e = entries_[slot];
            if (!blocked_by_earlier(e)) {
                bool exhausted = false;
                if (!advance(e, exhausted)) {
                    return false;
                }
                if (exhausted) {
                    free_entry(i);
                    continue;  // order_[i] now holds the next request
                }
            }
            i++;
        }
        return true;
    }

    // Submits descriptors of `e` until it is exhausted or backpressured. Returns false on a fail-stop.
    bool advance(StagedEntry& e, bool& exhausted) {
        const YukonPacketHeader& h = e.header();
        for (;;) {
            if (!e.has_pending) {
                RouterStatus err = RouterStatus::Ok;
                if (!e.expander.next(
                        table_, cluster_of_noc_, decode_, e.pending, e.pending_dest, e.pending_last, err)) {
                    if (err != RouterStatus::Ok) {
                        fail(err, kNoQueue, kNoQueue, e.worker, h.transaction_id, h.peer_mask);
                        return false;
                    }
                    exhausted = true;
                    return true;
                }
                e.has_pending = true;
            }
            const uint8_t queue = e.pending_dest;
            if (!tracker_.can_push(queue) || !backend_.try_submit(queue, e.pending)) {
                return true;  // parked: keep the pending descriptor for the next attempt
            }
            tracker_.push(queue, {e.worker, h.transaction_id, e.pending_last, e.counted});
            if (e.pending_last) {
                e.unsent_mask = static_cast<uint8_t>(e.unsent_mask & ~(1u << queue));
            }
            e.has_pending = false;
        }
    }

    void free_entry(uint32_t order_index) {
        in_use_[order_[order_index]] = false;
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
    uint32_t max_chunk_bytes_;

    std::array<StagedEntry, MaxStaged> entries_{};
    std::array<bool, MaxStaged> in_use_{};
    std::array<uint8_t, MaxStaged> order_{};  // staged slots in arrival order, first num_staged_ valid
    uint32_t num_staged_ = 0;
    uint32_t next_seq_ = 0;
    uint8_t rr_next_ = 0;
    bool halted_ = false;
};

}  // namespace tt::tt_fabric::yukon
