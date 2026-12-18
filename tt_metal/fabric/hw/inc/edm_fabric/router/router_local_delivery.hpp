// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Local delivery: a packet's NoC commands on this chip. Plain writes, scatter writes, atomic increments and fused write
// + atomic increments (the common send types) are issued here directly, with the NoC commands of the matching arm of
// execute_chip_unicast_to_local_chip_impl but without its send-type dispatch, so a common packet takes one test per
// type it is not. Every other send type goes out of line (deliver_other): inline writes to local_inline_write, the rest
// through execute_chip_unicast_to_local_chip_impl.
//
// Local writes use one command buffer, programmed once with the write state that never changes (local_write_init), so
// each write sets only its transaction ID, source, destination and length. Nothing else on this ERISC uses that command
// buffer while the loop runs (CommandBuffers) but an inline write, which restores it after. Where command buffers keep
// no presets (one ERISC; DPRINT or the watcher), each write programs its whole state instead.
//
// A flushed atomic waits for earlier non-posted writes. Posted forwards need a separate fence for drain markers.

#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_utils.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_edm_packet_transmission.hpp"

#include "router_common.hpp"
#include "router_downstream.hpp"

namespace fabric_router {

constexpr uint8_t LOCAL_DELIVERY_NOC = tt::tt_fabric::edm_to_local_chip_noc;
// Local delivery uses the other VC of the router's pair (local_write_noc_vc), not the forwards' one. Every local write,
// inline write and atomic increment goes out on this one VC, here and in execute_chip_unicast_to_local_chip_impl, and
// a flushed increment waits for the local payload write to be acknowledged.
constexpr uint8_t LOCAL_DELIVERY_NOC_VC = tt::tt_fabric::local_write_noc_vc;

// Whether local writes go into the NoC's software write counters (noc_nonposted_writes_num_issued/acked). Blackhole:
// yes, as its write API always counts (issue 28758), and a flushed atomic then checks the counters once
// (flush_write_to_noc_pipeline's fast path). Wormhole: no. Nothing reads them while the router runs (the flush checks
// transaction IDs there) and teardown reloads them from the NIU (ncrisc_noc_counters_init), so counting would only add
// two L1 read-modify-writes per delivered packet.
constexpr bool counts_local_writes = is_blackhole_arch;

FORCE_INLINE void local_write_init() {
    if constexpr (CommandBuffers::presets) {
        while (!noc_cmd_buf_ready(LOCAL_DELIVERY_NOC, CommandBuffers::local_writes));
        noc_write_init_state<CommandBuffers::local_writes, CQ_NOC_mkp>(LOCAL_DELIVERY_NOC, LOCAL_DELIVERY_NOC_VC);
    }
}

// One local write of `size` bytes tagged with `trid`. COUNTED adds it to the software write counters
// (noc_nonposted_writes_num_issued/acked), as the write API always does on Blackhole; a scatter packet counts its
// writes once, after the last one.
template <bool COUNTED>
FORCE_INLINE void local_write(uint32_t src_addr, uint64_t dst_noc_addr, uint32_t size, uint32_t trid) {
    WAYPOINT("NAWW");
    RECORD_NOC_EVENT_WITH_ADDR(
        NocEventType::WRITE_WITH_TRID, src_addr, dst_noc_addr, size, -1, false, LOCAL_DELIVERY_NOC);
    DEBUG_SANITIZE_NOC_WRITE_TRANSACTION(LOCAL_DELIVERY_NOC, dst_noc_addr, src_addr, size);
    if constexpr (CommandBuffers::presets) {
        // Waits for the command buffer.
        ncrisc_noc_set_transaction_id(LOCAL_DELIVERY_NOC, CommandBuffers::local_writes, trid);
        noc_write_with_state<
            noc_mode,
            CommandBuffers::local_writes,
            CQ_NOC_SNDL,
            CQ_NOC_SEND,
            CQ_NOC_wait,
            /*update_counter=*/COUNTED,
            /*posted=*/false>(LOCAL_DELIVERY_NOC, src_addr, dst_noc_addr, size);
    } else {
        while (!noc_cmd_buf_ready(LOCAL_DELIVERY_NOC, CommandBuffers::local_writes));
        ncrisc_noc_fast_write<noc_mode, /*use_trid=*/true, /*update_counter=*/COUNTED>(
            LOCAL_DELIVERY_NOC,
            CommandBuffers::local_writes,
            src_addr,
            dst_noc_addr,
            size,
            LOCAL_DELIVERY_NOC_VC,
            /*mcast=*/false,
            /*linked=*/false,
            /*num_dests=*/1,
            /*multicast_path_reserve=*/true,
            /*posted=*/false,
            trid);
    }
    WAYPOINT("NWPD");
}

// Adds `writes` local writes to the software write counters (noc_nonposted_writes_num_issued/acked), which the write
// API updates itself for each write it counts (update_counter): a scatter packet's writes skip that and are counted
// here once. The one place the router touches the API's counters.
FORCE_INLINE void count_local_writes(uint32_t writes) {
    if constexpr (counts_local_writes) {
        noc_nonposted_writes_num_issued[LOCAL_DELIVERY_NOC] += writes;
        noc_nonposted_writes_acked[LOCAL_DELIVERY_NOC] += writes;
    }
}

// An atomic increment; a flushed one first waits for earlier non-posted writes to be acknowledged.
FORCE_INLINE void local_atomic_inc(uint64_t addr, uint32_t value, bool flush, uint8_t channel) {
    if (flush) {
        flush_write_to_noc_pipeline</*all_writes_counted=*/counts_local_writes>(channel);
    }
    noc_semaphore_inc<true>(addr, value, LOCAL_DELIVERY_NOC, LOCAL_DELIVERY_NOC_VC);
}

// An inline write (one word) to this chip, then the local-write buffer's preset restored: on Blackhole the library
// emulates a write to L1 with a posted 4-byte write on NCRISC_WR_CMD_BUF, the local-write buffer here. A write to a
// register goes out on the atomics buffer, which keeps no preset.
static_assert(
    CommandBuffers::local_writes == NCRISC_WR_CMD_BUF,
    "the emulated L1 inline write reprograms the local-write command buffer, which local_write_init restores");
FORCE_INLINE void local_inline_write(uint64_t dst_noc_addr, uint32_t value) {
    noc_inline_dw_write<InlineWriteDst::DEFAULT, /*posted=*/true, /*flush=*/true>(
        dst_noc_addr, value, INLINE_WRITE_ALL_BYTES, LOCAL_DELIVERY_NOC, LOCAL_DELIVERY_NOC_VC);
    local_write_init();
}

// Send types without a direct arm, out of line: an inline write (local_inline_write); any other type through
// execute_chip_unicast_to_local_chip_impl, which delivers a sparse multicast write (the NoC multicast types never reach
// local delivery: the impl asserts).
__attribute__((noinline)) void deliver_other(
    tt_l1_ptr PACKET_HEADER_TYPE* header,
    uint16_t payload_size,
    tt::tt_fabric::NocSendType type,
    uint8_t trid,
    uint8_t channel) {
    if (type == tt::tt_fabric::NocSendType::NOC_UNICAST_INLINE_WRITE) {
        channel_trimming_usage_recorder.set_noc_send_type_used(channel, type);
        const auto& inline_write = header->command_fields.unicast_inline_write;
        local_inline_write(inline_write.noc_address, inline_write.value);
        return;
    }
    execute_chip_unicast_to_local_chip_impl(header, payload_size, type, trid, channel);
}

// A marker targets the reserved payload and count on the same live exit router. Its payload is scratch until the
// forwarding-VC read completes. The local write and flushed increment can then use the local-delivery VC.
__attribute__((noinline, cold)) inline void fence_drain_marker(
    const tt_l1_ptr tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader& fused, uint32_t payload) {
    constexpr auto offset =
        offsetof(InterDomainRouterControl, marker_payload) - offsetof(InterDomainRouterControl, marker_count);
    if (!fused.flush || fused.val != 1 || fused.noc_address != fused.semaphore_noc_address + offset) {
        return;
    }
    for (uint32_t i = 0; i < drain_marker_router_count; ++i) {
        const auto x = drain_marker_router_x[i];
        const auto y = drain_marker_router_y[i];
        if (fused.semaphore_noc_address == safe_get_noc_addr(x, y, drain_marker_count_addr, LOCAL_DELIVERY_NOC)) {
            fence_downstream(
                safe_get_noc_addr(x, y, drain_marker_count_addr, tt::tt_fabric::edm_to_downstream_noc), payload);
            return;
        }
    }
}

// Writes the packet to this chip; every write that reads the slot is tagged with `trid`. CH: the host's index of the
// receiver channel (receiver_channel_of), for the channel-trimming capture and the channel's flush.
// A forwarded copy still owns the payload, so only a final delivery can use it for a drain marker read.
template <size_t CH>
FORCE_INLINE void deliver(
    tt_l1_ptr PACKET_HEADER_TYPE* header,
    uint16_t payload_size,
    tt::tt_fabric::NocSendType type,
    uint8_t trid,
    bool forwarded = false) {
    using tt::tt_fabric::NocSendType;
    const uint32_t payload = reinterpret_cast<uint32_t>(header) + sizeof(PACKET_HEADER_TYPE);
    if (type == NocSendType::NOC_UNICAST_WRITE) {
        channel_trimming_usage_recorder.set_noc_send_type_used(CH, type);
        local_write<counts_local_writes>(payload, header->command_fields.unicast_write.noc_address, payload_size, trid);
        return;
    }

#if defined(ARCH_WORMHOLE)
    // Semaphore increment state. The send types that end in a semaphore increment track their respective state, and we
    // have one call at the end to local_atomic_inc() that uses this state. We do this over each branch having its own
    // call to local_atomic_inc() for code size savings (one inlined call vs multiple).
    uint64_t inc_noc_addr;
    uint32_t inc_value;
    bool inc_flush;
#endif
    if (type == NocSendType::NOC_UNICAST_SCATTER_WRITE) {
        channel_trimming_usage_recorder.set_noc_send_type_used(CH, type);
        using ChunkEncoding = tt::tt_fabric::NocScatterWriteChunkEncoding;
        const auto& scatter = header->command_fields.unicast_scatter_write;
        const uint8_t chunks = scatter.chunk_count;
        uint8_t encoding = scatter.chunk_encoding;
        // Up to three writes, then the last chunk: a write of the rest of the payload, or a semaphore increment (its
        // value carried in the chunk size).
        uint32_t offset = scatter.chunk_size[0];
        uint32_t writes = 1;
        local_write<false>(payload, scatter.noc_address[0], offset, trid);
        shift_to_next_chunk(encoding);
        if (chunks > 2) {
            const uint32_t chunk1_size = scatter.chunk_size[1];
            local_write<false>(payload + offset, scatter.noc_address[1], chunk1_size, trid);
            offset += chunk1_size;
            shift_to_next_chunk(encoding);
            writes++;
            if (chunks == 4) {
                const uint32_t chunk2_size = scatter.chunk_size[2];
                local_write<false>(payload + offset, scatter.noc_address[2], chunk2_size, trid);
                offset += chunk2_size;
                shift_to_next_chunk(encoding);
                writes++;
            }
        }
        const auto last = static_cast<ChunkEncoding>(encoding & tt::tt_fabric::NOC_SCATTER_CHUNK_ENCODING_MASK);
        const uint64_t last_noc_addr = scatter.noc_address[chunks - 1];
        if (last == ChunkEncoding::CHUNK_ENCODING_UNICAST_WRITE) {
            local_write<false>(payload + offset, last_noc_addr, static_cast<uint16_t>(payload_size - offset), trid);
            writes++;
        }
        count_local_writes(writes);
        if (last != ChunkEncoding::CHUNK_ENCODING_UNICAST_WRITE) {
            ASSERT(last != ChunkEncoding::CHUNK_ENCODING_NOP);
#if defined(ARCH_WORMHOLE)
            inc_noc_addr = last_noc_addr;
            inc_value = scatter.chunk_size[chunks - 1];
            inc_flush = last == ChunkEncoding::CHUNK_ENCODING_SEMINC_FLUSH;
            goto atomic_inc;
#else
            local_atomic_inc(
                last_noc_addr, scatter.chunk_size[chunks - 1], last == ChunkEncoding::CHUNK_ENCODING_SEMINC_FLUSH, CH);
#endif
        }
        return;
    }
    if (type == NocSendType::NOC_UNICAST_ATOMIC_INC) {
        channel_trimming_usage_recorder.set_noc_send_type_used(CH, type);
        const auto& inc = header->command_fields.unicast_seminc;
#if defined(ARCH_WORMHOLE)
        inc_noc_addr = inc.noc_address;
        inc_value = inc.val;
        inc_flush = inc.flush != 0;
        goto atomic_inc;
#else
        local_atomic_inc(inc.noc_address, inc.val, inc.flush != 0, CH);
#endif
        return;
    }
    if (type == NocSendType::NOC_FUSED_UNICAST_ATOMIC_INC) {
        channel_trimming_usage_recorder.set_noc_send_type_used(CH, type);
        const auto& fused = header->command_fields.unicast_seminc_fused;
        if constexpr (can_deliver_drain_marker && CH != VC2_RECEIVER_CHANNEL) {
            if (!forwarded && payload_size == sizeof(InterDomainRouterControl::marker_payload) &&
                static_cast<uint32_t>(fused.semaphore_noc_address) == drain_marker_count_addr) [[unlikely]] {
                fence_drain_marker(fused, payload);
            }
        }
        local_write<counts_local_writes>(payload, fused.noc_address, payload_size, trid);
#if defined(ARCH_WORMHOLE)
        inc_noc_addr = fused.semaphore_noc_address;
        inc_value = fused.val;
        inc_flush = fused.flush != 0;
        goto atomic_inc;
#else
        local_atomic_inc(fused.semaphore_noc_address, fused.val, fused.flush != 0, CH);
#endif
        return;
    }
    deliver_other(header, payload_size, type, trid, CH);
#if defined(ARCH_WORMHOLE)
    return;
atomic_inc:
    local_atomic_inc(inc_noc_addr, inc_value, inc_flush, CH);
#endif
}

}  // namespace fabric_router
