// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Expands one staged YukonPacketHeader into an ordered stream of DMA descriptors: destination modules in ascending
// bit order, each destination's chunks in order. The position lives in a small copyable ExpansionCursor so the router
// can stop between descriptors under backpressure and resume exactly where it left off. Compiled for both the device
// kernel and host gtests, so this header uses no std::optional, heap or device intrinsics.

#include <array>
#include <cstdint>

#include "fabric/fabric_edm_packet_header.hpp"
#include "router_types.hpp"
#include "address_patcher.hpp"

namespace tt::tt_fabric::yukon {

// Decodes a 64-bit arch-encoded NoC address from a header into (x, y, l1). Supplied by the caller.
using NocAddrDecode = void (*)(uint64_t noc_addr, uint8_t& x, uint8_t& y, uint32_t& l1);

// Resumable position. dest_bit == kMaxModules means exhausted. `chunk` indexes the destination's write chunks (after
// splitting); sub_op is 1 once the fused atomic of the current destination is next, otherwise 0.
struct ExpansionCursor {
    uint8_t dest_bit;
    uint8_t chunk;
    uint8_t sub_op;
};

class RequestExpander {
public:
    // Snapshots nothing but the header pointer; the header must stay staged until the stream is exhausted.
    // Validation errors found here (mask, opcode, scatter shape) are reported by the first next() call.
    void reset(
        const volatile YukonPacketHeader* header, uint8_t local_module, uint32_t max_chunk_bytes = kMaxChunkBytes) {
        header_ = header;
        local_module_ = local_module;
        max_chunk_bytes_ = max_chunk_bytes;
        status_ = validate();
        cursor_ = {static_cast<uint8_t>(kMaxModules), 0, 0};
        if (status_ == RouterStatus::Ok) {
            cursor_.dest_bit = next_dest_from(0);
        }
    }

    // Emits the next descriptor. Returns false when exhausted (err == Ok) or on error (err != Ok).
    bool next(
        const AddressTable& table,
        ClusterOfNoc cluster_of_noc,
        NocAddrDecode decode,
        FWWriteDMADescriptor& out,
        uint8_t& dest_module,
        bool& last_for_dest,
        RouterStatus& err) {
        err = status_;
        if (status_ != RouterStatus::Ok || cursor_.dest_bit >= kMaxModules) {
            return false;
        }
        const uint8_t dest = cursor_.dest_bit;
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
        if (cursor_.sub_op == 1) {
            // Fused atomic: the destination's final descriptor.
            noc_addr = header_->command_fields.unicast_seminc_fused.semaphore_noc_address;
            fill_data_in_desc(d, header_->command_fields.unicast_seminc_fused.val);
            decode(noc_addr, x, y, l1);
            ok = translate(table, cluster_of_noc, dest, x, y, l1, true, d.dest_addr);
            last = true;
        } else if (type == NOC_UNICAST_ATOMIC_INC) {
            noc_addr = header_->command_fields.unicast_seminc.noc_address;
            fill_data_in_desc(d, header_->command_fields.unicast_seminc.val);
            decode(noc_addr, x, y, l1);
            ok = translate(table, cluster_of_noc, dest, x, y, l1, true, d.dest_addr);
            last = true;
        } else if (type == NOC_UNICAST_INLINE_WRITE) {
            noc_addr = header_->command_fields.unicast_inline_write.noc_address;
            fill_data_in_desc(d, header_->command_fields.unicast_inline_write.value);
            decode(noc_addr, x, y, l1);
            ok = translate(table, cluster_of_noc, dest, x, y, l1, false, d.dest_addr);
            last = true;
        } else {
            // Payload write chunk: locate chunk `cursor_.chunk` within the segment list.
            uint32_t remaining_chunks = cursor_.chunk;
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
            ok = translate(table, cluster_of_noc, dest, x, y, l1 + seg_pos, false, d.dest_addr) &&
                 translate(
                     table,
                     cluster_of_noc,
                     local_module_,
                     header_->src_noc_x,
                     header_->src_noc_y,
                     header_->src_l1_address + src_offset,
                     false,
                     d.src_addr);
            last = !fused && cursor_.chunk + 1 == num_writes;
        }
        if (!ok) {
            status_ = RouterStatus::BadPeerMask;
            err = status_;
            return false;
        }

        dest_module = dest;
        last_for_dest = last;
        out = d;
        advance(num_writes, fused);
        return true;
    }

    uint8_t num_destinations() const {
        uint8_t n = 0;
        for (uint32_t m = header_->peer_mask; m != 0; m &= m - 1) {
            n++;
        }
        return n;
    }

private:
    // Atomic and inline ops carry a 32-bit value in the low half of src_addr and transfer 4 bytes.
    static void fill_data_in_desc(FWWriteDMADescriptor& d, uint32_t value) {
        d.end_data_in_desc = 1;
        d.transfer_size = sizeof(uint32_t);
        d.src_addr = value;
    }

    uint32_t chunks_in(uint32_t bytes) const {
        // A zero-byte segment still occupies one (empty) chunk so the destination gets a last_for_dest descriptor.
        return bytes == 0 ? 1 : (bytes + max_chunk_bytes_ - 1) / max_chunk_bytes_;
    }

    bool is_scatter() const { return header_->noc_send_type == NOC_UNICAST_SCATTER_WRITE; }

    uint32_t segment_count() const { return is_scatter() ? header_->command_fields.unicast_scatter_write.chunk_count : 1; }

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
        const uint32_t mask = header_->peer_mask;
        if (mask == 0 || (mask >> kMaxModules) != 0 || ((mask >> local_module_) & 1u)) {
            return RouterStatus::BadPeerMask;
        }
        switch (header_->noc_send_type) {
            case NOC_UNICAST_WRITE:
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
                    used += header_->command_fields.unicast_scatter_write.chunk_size[j];
                }
                return used > header_->payload_size_bytes ? RouterStatus::BadOpcode : RouterStatus::Ok;
            }
            default: return RouterStatus::BadOpcode;
        }
    }

    // First set peer-mask bit at or above `from`, or kMaxModules if none.
    uint8_t next_dest_from(uint32_t from) const {
        for (uint32_t b = from; b < kMaxModules; b++) {
            if ((header_->peer_mask >> b) & 1u) {
                return static_cast<uint8_t>(b);
            }
        }
        return static_cast<uint8_t>(kMaxModules);
    }

    void advance(uint32_t num_writes, bool fused) {
        if (cursor_.sub_op == 0 && static_cast<uint32_t>(cursor_.chunk) + 1 < num_writes) {
            cursor_.chunk++;
        } else if (fused && cursor_.sub_op == 0) {
            cursor_.sub_op = 1;
        } else {
            cursor_ = {next_dest_from(static_cast<uint32_t>(cursor_.dest_bit) + 1), 0, 0};
        }
    }

    const volatile YukonPacketHeader* header_ = nullptr;
    uint8_t local_module_ = 0;
    uint32_t max_chunk_bytes_ = kMaxChunkBytes;
    RouterStatus status_ = RouterStatus::Ok;
    ExpansionCursor cursor_{static_cast<uint8_t>(kMaxModules), 0, 0};
};

}  // namespace tt::tt_fabric::yukon
