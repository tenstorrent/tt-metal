// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Expands one staged SaturnPacketHeader into one independent stream of DMA descriptors per remote destination fabric
// node (the local node is skipped): that destination's write chunks in order, then its fused atomic last. Streams
// advance independently, so a saturated destination never holds back the request's other destinations. Each stream's
// position is a small DestCursor inside the expander, which is a plain copyable value. peek_for() builds a stream's
// next descriptor without consuming it and advance_for() consumes it, so the router can retry a refused descriptor
// (it is rebuilt identically) without storing it. Compiled for both the device kernel and host gtests, so this header
// uses no std::optional, heap or device intrinsics.

#include <array>
#include <cstdint>

#include "hostdev/fabric_edm_packet_header.hpp"
#include "hostdev/saturn_packet_header.hpp"
#include "router_types.hpp"
#include "address_patcher.hpp"

namespace tt::tt_fabric::saturn {

// Decodes a 64-bit arch-encoded NoC address from a header into (x, y, l1). Supplied by the caller.
using NocAddrDecode = void (*)(uint64_t noc_addr, uint8_t& x, uint8_t& y, uint32_t& l1);

// Resumable position within one destination's stream. `chunk` indexes the destination's write chunks (after
// splitting); sub_op is 1 once the destination's fused atomic is next, otherwise 0.
struct DestCursor {
    uint8_t chunk;
    uint8_t sub_op;
};

// Ops that consume a transaction id (and owe the worker one credit per destination, on its last descriptor).
inline bool consumes_transaction_id(NocSendType type) {
    return type == NOC_UNICAST_WRITE || type == NOC_FUSED_UNICAST_ATOMIC_INC || type == NOC_UNICAST_SCATTER_WRITE;
}

// Pending destinations are tracked per DMA queue as a uint8_t mask.
static_assert(kNumDmaQueues <= 8, "pending_queues() is a uint8_t mask");

class RequestExpander {
public:
    // Snapshots nothing but the header pointer; the header must stay staged until every stream is exhausted.
    // Validation errors (mask, route table, opcode, payload shape, transaction id) are reported by status() and by
    // every peek_for()/next_for(); an invalid request has no pending destinations.
    void reset(
        const volatile SaturnPacketHeader* header,
        const NodeRouteTable& routes,
        uint32_t max_chunk_bytes = kMaxChunkBytes) {
        header_ = header;
        routes_ = &routes;
        max_chunk_bytes_ = max_chunk_bytes;
        status_ = validate();
        cursors_ = {};
        pending_nodes_ = 0;
        pending_queues_ = 0;
        if (status_ == RouterStatus::Ok && header->noc_send_type == NOC_FUSED_UNICAST_ATOMIC_INC &&
            write_chunk_count() == 0) {
            // A 0-byte fused write+atomic has no data: every destination starts at its atomic.
            for (auto& c : cursors_) {
                c.sub_op = 1;
            }
        }
        if (status_ == RouterStatus::Ok) {
            pending_nodes_ = remote_mask();
            for (uint32_t m = pending_nodes_; m != 0; m &= m - 1) {
                pending_queues_ = static_cast<uint8_t>(pending_queues_ | (1u << queue_of(__builtin_ctz(m))));
            }
        }
    }

    RouterStatus status() const { return status_; }

    // Remote destination nodes whose stream still has descriptors.
    uint32_t pending_nodes() const { return pending_nodes_; }

    // DMA queues of pending_nodes(). Valid nodes have distinct queues (enforced by validation), so a queue bit is
    // owed exactly until that node's last descriptor is consumed.
    uint8_t pending_queues() const { return pending_queues_; }

    // Builds the next descriptor of `node`'s stream without consuming it. Returns false when that stream is exhausted
    // or was never targeted (err == Ok), or on an error (err != Ok; translation errors also latch status()).
    bool peek_for(
        uint8_t node,
        const AddressTable& table,
        ClusterOfNoc cluster_of_noc,
        NocAddrDecode decode,
        FWWriteDMADescriptor& out,
        uint8_t& dest_queue,
        bool& last_for_dest,
        RouterStatus& err) {
        err = status_;
        if (status_ != RouterStatus::Ok || node >= kMaxFabricNodes || !((pending_nodes_ >> node) & 1u)) {
            return false;
        }
        const DestCursor& cursor = cursors_[queue_of(node)];
        const uint8_t dest = queue_of(node);
        const uint8_t dest_module = routes_->module_of_node[node];
        const uint8_t local_module = routes_->module_of_node[routes_->local_node];
        const NocSendType type = header_->noc_send_type;
        const uint32_t num_writes = write_chunk_count();
        const bool fused = type == NOC_FUSED_UNICAST_ATOMIC_INC;

        FWWriteDMADescriptor d{};
        d.dma_types = kDmaTypesValue;
        d.completion_sw = kCompletionSwRouter;
        d.target = dest;
        bool ok = true;
        bool last = false;
        uint64_t noc_addr;
        uint8_t x, y;
        uint32_t l1;
        // Translated into locals: the descriptor is packed, so its fields cannot bind to translate's reference.
        uint64_t dest_bar = 0;
        if (cursor.sub_op == 1) {
            // Fused atomic: the destination's final descriptor.
            noc_addr = header_->command_fields.unicast_seminc_fused.semaphore_noc_address;
            fill_data_in_desc(d, header_->command_fields.unicast_seminc_fused.val);
            decode(noc_addr, x, y, l1);
            ok = translate(table, cluster_of_noc, dest_module, x, y, l1, true, dest_bar);
            last = true;
        } else if (type == NOC_UNICAST_ATOMIC_INC) {
            noc_addr = header_->command_fields.unicast_seminc.noc_address;
            fill_data_in_desc(d, header_->command_fields.unicast_seminc.val);
            decode(noc_addr, x, y, l1);
            ok = translate(table, cluster_of_noc, dest_module, x, y, l1, true, dest_bar);
            last = true;
        } else if (type == NOC_UNICAST_INLINE_WRITE) {
            noc_addr = header_->command_fields.unicast_inline_write.noc_address;
            fill_data_in_desc(d, header_->command_fields.unicast_inline_write.value);
            decode(noc_addr, x, y, l1);
            ok = translate(table, cluster_of_noc, dest_module, x, y, l1, false, dest_bar);
            last = true;
        } else {
            // Payload write chunk: locate chunk `cursor.chunk` within the segment list.
            uint32_t remaining_chunks = cursor.chunk;
            uint32_t src_offset = 0;
            uint32_t seg_index = 0;
            uint32_t seg_len = segment_length(0);
            uint32_t seg_pos = 0;  // bytes of the current segment already covered
            for (;;) {
                const uint32_t seg_chunks = chunks_in(seg_len);
                if (remaining_chunks < seg_chunks) {
                    seg_pos = remaining_chunks * max_chunk_bytes_;
                    src_offset += seg_pos;
                    break;
                }
                remaining_chunks -= seg_chunks;
                src_offset += seg_len;
                seg_len = segment_length(++seg_index);
            }
            const uint32_t chunk_bytes =
                (seg_len - seg_pos) < max_chunk_bytes_ ? (seg_len - seg_pos) : max_chunk_bytes_;
            d.transfer_size = chunk_bytes;
            noc_addr = segment_noc_address(seg_index);
            decode(noc_addr, x, y, l1);
            uint64_t src_bar = 0;
            ok = translate(table, cluster_of_noc, dest_module, x, y, l1 + seg_pos, false, dest_bar) &&
                 translate(
                     table,
                     cluster_of_noc,
                     local_module,
                     header_->src_noc_x,
                     header_->src_noc_y,
                     header_->src_l1_address + src_offset,
                     false,
                     src_bar);
            d.src_addr = src_bar;
            last = !fused && cursor.chunk + 1u == num_writes;
        }
        d.dest_addr = dest_bar;
        if (!ok) {
            status_ = RouterStatus::BadPeerMask;
            pending_nodes_ = 0;
            pending_queues_ = 0;
            err = status_;
            return false;
        }

        dest_queue = dest;
        last_for_dest = last;
        out = d;
        return true;
    }

    // Consumes the descriptor the last successful peek_for(node) built. No-op for a node that is not pending.
    void advance_for(uint8_t node) {
        if (node >= kMaxFabricNodes || !((pending_nodes_ >> node) & 1u)) {
            return;
        }
        const uint8_t queue = queue_of(node);
        DestCursor& cursor = cursors_[queue];
        const bool fused = header_->noc_send_type == NOC_FUSED_UNICAST_ATOMIC_INC;
        if (cursor.sub_op == 0 && static_cast<uint32_t>(cursor.chunk) + 1 < write_chunk_count()) {
            cursor.chunk++;
        } else if (fused && cursor.sub_op == 0) {
            cursor.sub_op = 1;
        } else {
            pending_nodes_ &= ~(1u << node);
            pending_queues_ = static_cast<uint8_t>(pending_queues_ & ~(1u << queue));
        }
    }

    // peek_for() followed, on success, by advance_for().
    bool next_for(
        uint8_t node,
        const AddressTable& table,
        ClusterOfNoc cluster_of_noc,
        NocAddrDecode decode,
        FWWriteDMADescriptor& out,
        uint8_t& dest_queue,
        bool& last_for_dest,
        RouterStatus& err) {
        if (!peek_for(node, table, cluster_of_noc, decode, out, dest_queue, last_for_dest, err)) {
            return false;
        }
        advance_for(node);
        return true;
    }

    // Remote destinations only: the local node's bit is skipped.
    uint8_t num_destinations() const {
        uint8_t n = 0;
        if (status_ != RouterStatus::Ok) {
            return n;
        }
        for (uint32_t m = remote_mask(); m != 0; m &= m - 1) {
            n++;
        }
        return n;
    }

private:
    // Node bits to send to: the peer mask without the local node.
    uint32_t remote_mask() const { return remote_node_mask(header_->peer_mask, routes_->local_node); }

    uint8_t queue_of(uint32_t node) const { return routes_->queue_of_node[node]; }

    // Atomic and inline ops carry a 32-bit value in the low half of src_addr and transfer 4 bytes.
    static void fill_data_in_desc(FWWriteDMADescriptor& d, uint32_t value) {
        d.end_data_in_desc = 1;
        d.transfer_size = sizeof(uint32_t);
        d.src_addr = value;
    }

    // Validation rejects empty write and scatter segments, so only a 0-byte fused write has none (atomic only).
    uint32_t chunks_in(uint32_t bytes) const { return (bytes + max_chunk_bytes_ - 1) / max_chunk_bytes_; }

    bool is_scatter() const { return header_->noc_send_type == NOC_UNICAST_SCATTER_WRITE; }

    uint32_t segment_count() const {
        return is_scatter() ? header_->command_fields.unicast_scatter_write.chunk_count : 1;
    }

    uint64_t segment_noc_address(uint32_t i) const {
        switch (header_->noc_send_type) {
            case NOC_UNICAST_SCATTER_WRITE: return header_->command_fields.unicast_scatter_write.noc_address[i];
            case NOC_FUSED_UNICAST_ATOMIC_INC: return header_->command_fields.unicast_seminc_fused.noc_address;
            default: return header_->command_fields.unicast_write.noc_address;
        }
    }

    // Bytes of source payload in write segment i (scatter: explicit sizes, last implicit; otherwise whole payload).
    uint32_t segment_length(uint32_t i) const {
        const uint32_t payload = header_->payload_size_bytes;
        if (!is_scatter()) {
            return payload;
        }
        const uint32_t count = segment_count();
        if (i + 1 < count) {
            return header_->command_fields.unicast_scatter_write.chunk_size[i];
        }
        uint32_t used = 0;
        for (uint32_t j = 0; j + 1 < count; j++) {
            used += header_->command_fields.unicast_scatter_write.chunk_size[j];
        }
        return payload - used;
    }

    // Number of payload write chunks per destination (0 for pure atomic/inline ops).
    uint32_t write_chunk_count() const {
        switch (header_->noc_send_type) {
            case NOC_UNICAST_ATOMIC_INC:
            case NOC_UNICAST_INLINE_WRITE: return 0;
            default: break;
        }
        uint32_t total = 0;
        const uint32_t segs = segment_count();
        for (uint32_t i = 0; i < segs; i++) {
            total += chunks_in(segment_length(i));
        }
        return total;
    }

    RouterStatus validate() const {
        if (routes_->local_node >= kMaxFabricNodes) {
            return RouterStatus::BadPeerMask;
        }
        // One DMA queue per destination device: valid nodes must not share a queue, or the per-queue cursors and
        // pending_queues() would conflate two nodes and clear a queue while another node's descriptors on it are owed.
        uint32_t queues_seen = 0;
        for (uint32_t m = routes_->valid_node_mask; m != 0; m &= m - 1) {
            const uint32_t q = routes_->queue_of_node[__builtin_ctz(m)];
            if (q < kNumDmaQueues) {
                if ((queues_seen >> q) & 1u) {
                    return RouterStatus::BadPeerMask;
                }
                queues_seen |= 1u << q;
            }
        }
        // An empty or self-only mask is a valid no-op: the worker API performs the local copy (include_self).
        for (uint32_t m = remote_mask(); m != 0; m &= m - 1) {
            const uint32_t n = static_cast<uint32_t>(__builtin_ctz(m));
            if (!((routes_->valid_node_mask >> n) & 1u) || routes_->queue_of_node[n] >= kNumDmaQueues ||
                routes_->module_of_node[n] >= kMaxModules) {
                return RouterStatus::BadPeerMask;
            }
        }
        if (routes_->module_of_node[routes_->local_node] >= kMaxModules) {
            return RouterStatus::BadPeerMask;
        }
        const RouterStatus op_status = validate_op();
        if (op_status != RouterStatus::Ok) {
            return op_status;
        }
        // The router returns a counted op's credit to the worker's counter bank[transaction_id].
        if (consumes_transaction_id(header_->noc_send_type) && header_->transaction_id >= kMaxTransactionIds) {
            return RouterStatus::BadTxnId;
        }
        return RouterStatus::Ok;
    }

    // Opcode and payload shape. A payload op never yields an empty DMA descriptor: a 0-byte write and a scatter with
    // an empty chunk are rejected (BadOpcode); a 0-byte fused write+atomic is accepted and sends only the atomic.
    RouterStatus validate_op() const {
        switch (header_->noc_send_type) {
            case NOC_UNICAST_WRITE:
                return header_->payload_size_bytes == 0 ? RouterStatus::BadOpcode : RouterStatus::Ok;
            case NOC_UNICAST_INLINE_WRITE:
            case NOC_UNICAST_ATOMIC_INC:
            case NOC_FUSED_UNICAST_ATOMIC_INC: return RouterStatus::Ok;
            case NOC_UNICAST_SCATTER_WRITE: {
                const uint32_t count = header_->command_fields.unicast_scatter_write.chunk_count;
                if (count > kMaxScatterChunks) {
                    return RouterStatus::ScatterTooManyChunks;
                }
                if (count == 0) {
                    return RouterStatus::BadOpcode;
                }
                uint32_t used = 0;
                for (uint32_t j = 0; j + 1 < count; j++) {
                    const uint32_t len = header_->command_fields.unicast_scatter_write.chunk_size[j];
                    if (len == 0) {
                        return RouterStatus::BadOpcode;
                    }
                    used += len;
                }
                // The last chunk takes the remainder and must not be empty.
                return used >= header_->payload_size_bytes ? RouterStatus::BadOpcode : RouterStatus::Ok;
            }
            default: return RouterStatus::BadOpcode;
        }
    }

    const volatile SaturnPacketHeader* header_ = nullptr;
    const NodeRouteTable* routes_ = nullptr;
    uint32_t max_chunk_bytes_ = kMaxChunkBytes;
    RouterStatus status_ = RouterStatus::Ok;
    uint32_t pending_nodes_ = 0;
    uint8_t pending_queues_ = 0;
    // Indexed by the destination's DMA queue: valid nodes map 1:1 to distinct queues, so this holds one cursor per
    // possible destination at a quarter of the cost of one per fabric node.
    std::array<DestCursor, kNumDmaQueues> cursors_{};
};

}  // namespace tt::tt_fabric::saturn
