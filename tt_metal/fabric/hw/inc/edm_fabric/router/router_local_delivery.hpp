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
// Atomics are strict: a flushed atomic waits for every earlier write of this ERISC to be acknowledged first.

#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_utils.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_edm_packet_transmission.hpp"

#include "router_common.hpp"

namespace fabric_router {

constexpr uint8_t LOCAL_DELIVERY_NOC = tt::tt_fabric::edm_to_local_chip_noc;
// Local delivery uses the other VC of the router's pair (local_write_noc_vc), not the forwards' one. Every local write,
// inline write and atomic increment goes out on this one VC, here and in execute_chip_unicast_to_local_chip_impl, and
// the NoC keeps order within a VC, so a packet's data still lands before the increment that announces it.
constexpr uint8_t LOCAL_DELIVERY_NOC_VC = tt::tt_fabric::local_write_noc_vc;

// Whether local writes go into the NoC's software write counters (noc_nonposted_writes_num_issued/acked). Blackhole:
// yes, as its write API always counts (issue 28758), and a flushed atomic then checks the counters once
// (flush_write_to_noc_pipeline's fast path). Wormhole: no. Nothing reads them while the router runs (the flush checks
// transaction IDs there) and teardown reloads them from the NIU (ncrisc_noc_counters_init), so counting would only add
// two L1 read-modify-writes per delivered packet.
constexpr bool counts_local_writes = is_blackhole_arch;

// When non-blocking flushed atomics are enabled on Blackhole, buffer 3 (write_at_cmd_buf) reserves TRID 15 whenever
// receiver channels stay within 0..14 (always true for multi-VC and 2D Mesh; 1-VC 16/32-slot FLA rings keep all 16
// TRIDs since no other VC exists to starve VC0 on TRID 0).
constexpr uint8_t ATOMICS_CMD_BUF_TRID = NOC_MAX_TRANSACTION_ID;

constexpr bool atomics_has_dedicated_trid = [] {
    if constexpr (!enable_nonblocking_atomic_flush) {
        return false;
    } else {
        for (size_t c = 0; c < NUM_RECEIVER_CHANNELS; c++) {
            if (RX_CH_TRID_STARTS[c] + RX_CH_NUM_TRIDS[c] > ATOMICS_CMD_BUF_TRID) {
                return false;
            }
        }
        return true;
    }
}();
static_assert(
    !enable_nonblocking_atomic_flush || NUM_RECEIVER_CHANNELS <= 1 || atomics_has_dedicated_trid,
    "multi-VC non-blocking flushed atomics require TRID 15 reserved exclusively for write_at_cmd_buf");

struct PendingAtomic {
    uint64_t noc_addr = 0;
    uint32_t value = 0;
    uint32_t state = 0;  // [15:0]: unproven TRID mask; bit 16: needs_cmd_buf_sync
};
static_assert(sizeof(PendingAtomic) == 16);

constexpr uint32_t PENDING_NEEDS_CMD_BUF_SYNC = 1u << 16;
constexpr uint32_t PENDING_SKIP_FIRST_POLL = 1u << 17;

// Opportunistic 1-read global write-ACK fast path is valid only when every non-posted write on LOCAL_DELIVERY_NOC is
// tracked by this ERISC's software counter (same predicate as flush_write_to_noc_pipeline).
constexpr bool can_use_global_write_ack_fast_path =
    counts_local_writes && tt::tt_fabric::local_chip_noc_equals_downstream_noc &&
    tt::tt_fabric::edm_to_local_chip_noc == noc_index;

constexpr uint32_t channel_trid_mask(size_t rx) {
    return ((1u << RX_CH_NUM_TRIDS[rx]) - 1u) << RX_CH_TRID_STARTS[rx];
}

// Per-VC (0..2) + receive-relay (3) deferred flushed atomic payloads in static local RAM (.bss), touched only by
// out-of-line cold helpers (defer/settle/drain), never referenced from receiver::run().
template <bool ENABLED>
struct PendingAtomicsTable {};
template <>
struct PendingAtomicsTable<true> {
    uint32_t poll_skip = 0;  // alternating pass toggle for multi-VC active-VC0 rate limiting
    PendingAtomic slots[MAX_NUM_VCS + 1]{};
};
inline PendingAtomicsTable<enable_nonblocking_atomic_flush> pending_atomics{};

// Named through a dependent template parameter so routers with non-blocking flush disabled never instantiate fields.
template <bool ENABLED = enable_nonblocking_atomic_flush>
FORCE_INLINE PendingAtomicsTable<ENABLED>& pending_atomics_table() {
    return pending_atomics;
}

// Polls unproven TRIDs for a channel and returns the remaining unproven TRID mask. Caller must ensure
// `unproven_mask != 0` and `PENDING_NEEDS_CMD_BUF_SYNC` has already been cleared.
// - Single remaining TRID (common case after the first poll): 1 NIU status read.
// - Multiple TRIDs: read the aligned 4-TRID bank containing the lowest unproven TRID in one overlapped read group.
FORCE_INLINE uint32_t poll_unproven_trids(uint32_t unproven_mask) {
    const uint32_t first = lowest_bit(unproven_mask);
    if (without_lowest_bit(unproven_mask) == 0) {
        return NOC_STATUS_READ_REG(LOCAL_DELIVERY_NOC, NIU_MST_REQS_OUTSTANDING_ID(first)) == 0 ? 0u : unproven_mask;
    }
    const uint32_t base = first & ~3u;
    begin_read_group();
    const uint32_t c0 = NOC_STATUS_READ_REG(LOCAL_DELIVERY_NOC, NIU_MST_REQS_OUTSTANDING_ID(base + 0));
    const uint32_t c1 = NOC_STATUS_READ_REG(LOCAL_DELIVERY_NOC, NIU_MST_REQS_OUTSTANDING_ID(base + 1));
    const uint32_t c2 = NOC_STATUS_READ_REG(LOCAL_DELIVERY_NOC, NIU_MST_REQS_OUTSTANDING_ID(base + 2));
    const uint32_t c3 = NOC_STATUS_READ_REG(LOCAL_DELIVERY_NOC, NIU_MST_REQS_OUTSTANDING_ID(base + 3));
    end_read_group();
    const uint32_t cleared = (c0 == 0 ? 1u : 0u) | (c1 == 0 ? 2u : 0u) | (c2 == 0 ? 4u : 0u) | (c3 == 0 ? 8u : 0u);
    return unproven_mask & ~(cleared << base);
}

// Single shared out-of-line semaphore-inc issuer used by defer_or_issue_flushed_atomic and settle_pending_atomics.
template <bool = true>
__attribute__((noinline, cold, optimize("Os"))) void issue_local_atomic_inc(uint64_t addr, uint32_t value) {
    noc_semaphore_inc<true>(addr, value, LOCAL_DELIVERY_NOC, LOCAL_DELIVERY_NOC_VC);
}

// Single shared out-of-line cold path for all flushed atomic send types & VCs, keeping deliver()'s hot write/scatter
// arms compact and leaving GCC's branch prediction oriented toward the non-flushing fall-through path. Returns true
// iff the atomic was deferred into `slots[key]`.
template <bool ENABLED = enable_nonblocking_atomic_flush>
__attribute__((noinline, cold, optimize("Os"))) bool defer_or_issue_flushed_atomic(
    size_t key, uint64_t addr, uint32_t value, uint32_t trid_mask, bool check_fast_path) {
    if (check_fast_path && can_use_global_write_ack_fast_path &&
        ncrisc_noc_nonposted_writes_flushed(LOCAL_DELIVERY_NOC)) {
        issue_local_atomic_inc(addr, value);
        return false;
    }
    auto& slot = pending_atomics_table<ENABLED>().slots[key];
    slot.noc_addr = addr;
    slot.value = value;
    slot.state = trid_mask | PENDING_NEEDS_CMD_BUF_SYNC | (check_fast_path ? 0u : PENDING_SKIP_FIRST_POLL);
    return true;
}

FORCE_INLINE void local_write_init() {
    if constexpr (CommandBuffers::presets) {
        while (!noc_cmd_buf_ready(LOCAL_DELIVERY_NOC, CommandBuffers::local_writes));
        noc_write_init_state<CommandBuffers::local_writes, CQ_NOC_mkp>(LOCAL_DELIVERY_NOC, LOCAL_DELIVERY_NOC_VC);
    }
}

// One-time atomics-buffer tag setup at loop start (separate from local_write_init, which inline writes re-run to
// restore buffer 0's preset).
FORCE_INLINE void local_atomics_init() {
    if constexpr (atomics_has_dedicated_trid) {
        ncrisc_noc_set_transaction_id(LOCAL_DELIVERY_NOC, CommandBuffers::atomics, ATOMICS_CMD_BUF_TRID);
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

// An atomic increment; a flushed one waits for every earlier write on this channel to be acknowledged first.
FORCE_INLINE void local_atomic_inc(uint64_t addr, uint32_t value, bool flush, uint8_t channel) {
    if (flush) {
        flush_write_to_noc_pipeline</*all_writes_counted=*/counts_local_writes>(channel);
    }
    noc_semaphore_inc<true>(addr, value, LOCAL_DELIVERY_NOC, LOCAL_DELIVERY_NOC_VC);
}

// Non-blocking variant (Blackhole only): defers flushed atomics into pending_atomics[KEY]. Returns true iff deferred.
template <size_t CH, size_t KEY, bool JUST_WROTE, bool ENABLED = enable_nonblocking_atomic_flush>
FORCE_INLINE bool local_atomic_inc_nonblocking(uint64_t addr, uint32_t value, bool flush) {
    if (flush) {
        return defer_or_issue_flushed_atomic<ENABLED>(
            KEY, addr, value, channel_trid_mask(CH), /*check_fast_path=*/!JUST_WROTE);
    }
    noc_semaphore_inc<true>(addr, value, LOCAL_DELIVERY_NOC, LOCAL_DELIVERY_NOC_VC);
    return false;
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

// Writes the packet to this chip; every write that reads the slot is tagged with `trid`. CH: the host's index of the
// receiver channel (receiver_channel_of), for the channel-trimming capture and the channel's flush. KEY: VC (0..2) or
// kReceiveRelayKey (3) for pending_atomics indexing. Returns true iff a flushed atomic was deferred.
template <size_t CH, size_t KEY = 0>
FORCE_INLINE bool deliver(
    tt_l1_ptr PACKET_HEADER_TYPE* header, uint16_t payload_size, tt::tt_fabric::NocSendType type, uint8_t trid) {
    using tt::tt_fabric::NocSendType;
    const uint32_t payload = reinterpret_cast<uint32_t>(header) + sizeof(PACKET_HEADER_TYPE);
    if (type == NocSendType::NOC_UNICAST_WRITE) {
        channel_trimming_usage_recorder.set_noc_send_type_used(CH, type);
        local_write<counts_local_writes>(payload, header->command_fields.unicast_write.noc_address, payload_size, trid);
        return false;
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
            if constexpr (enable_nonblocking_atomic_flush) {
                return local_atomic_inc_nonblocking<CH, KEY, /*JUST_WROTE=*/true>(
                    last_noc_addr, scatter.chunk_size[chunks - 1], last == ChunkEncoding::CHUNK_ENCODING_SEMINC_FLUSH);
            } else {
                local_atomic_inc(
                    last_noc_addr,
                    scatter.chunk_size[chunks - 1],
                    last == ChunkEncoding::CHUNK_ENCODING_SEMINC_FLUSH,
                    CH);
            }
#endif
        }
        return false;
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
        if constexpr (enable_nonblocking_atomic_flush) {
            return local_atomic_inc_nonblocking<CH, KEY, /*JUST_WROTE=*/false>(inc.noc_address, inc.val, inc.flush != 0);
        } else {
            local_atomic_inc(inc.noc_address, inc.val, inc.flush != 0, CH);
            return false;
        }
#endif
    }
    if (type == NocSendType::NOC_FUSED_UNICAST_ATOMIC_INC) {
        channel_trimming_usage_recorder.set_noc_send_type_used(CH, type);
        const auto& fused = header->command_fields.unicast_seminc_fused;
        local_write<counts_local_writes>(payload, fused.noc_address, payload_size, trid);
#if defined(ARCH_WORMHOLE)
        inc_noc_addr = fused.semaphore_noc_address;
        inc_value = fused.val;
        inc_flush = fused.flush != 0;
        goto atomic_inc;
#else
        if constexpr (enable_nonblocking_atomic_flush) {
            return local_atomic_inc_nonblocking<CH, KEY, /*JUST_WROTE=*/true>(
                fused.semaphore_noc_address, fused.val, fused.flush != 0);
        } else {
            local_atomic_inc(fused.semaphore_noc_address, fused.val, fused.flush != 0, CH);
            return false;
        }
#endif
    }
    deliver_other(header, payload_size, type, trid, CH);
#if defined(ARCH_WORMHOLE)
    return false;
atomic_inc:
    local_atomic_inc(inc_noc_addr, inc_value, inc_flush, CH);
    return false;
#else
    return false;
#endif
}

}  // namespace fabric_router
