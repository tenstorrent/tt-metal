// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Observer kernel for fabric atomic-inc flush ordering verification.
//
// Runs on Chip 1 semaphore core S (BRISC, explicitly bound to NOC_0).
// Local delivery from the receiving ERISC uses NOC_1 (-X, -Y). Tight-polling the local
// semaphore on S and immediately reading the last 64 bytes of payload core P over NOC_0
// (+X, +Y) maximizes the chance of observing stale payload bytes whenever the ERISC's
// write-to-atomic flush barrier is missing or broken.

#include <cstdint>
#include <type_traits>

#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"

#include "test_atomic_flush_ordering_common.hpp"

using namespace tt::tt_fabric::atomic_flush_ordering;

namespace {

FORCE_INLINE void record_first_failure(
    ObserverResult& result,
    bool& recorded,
    uint32_t packet_idx,
    uint32_t target_idx,
    uint32_t word_idx,
    uint32_t expected,
    uint32_t actual) {
    if (!recorded) {
        recorded = true;
        result.first_fail_packet = packet_idx;
        result.first_fail_target = target_idx;
        result.first_fail_word_idx = word_idx;
        result.first_fail_expected = expected;
        result.first_fail_actual = actual;
    }
}

FORCE_INLINE bool verify_word_range(
    volatile tt_l1_ptr uint32_t* scratch_words,
    uint32_t scratch_start_word,
    uint32_t pattern_word_start,
    uint32_t word_count,
    uint32_t pattern_id,
    uint32_t iter_idx,
    uint32_t target_idx,
    ObserverResult& local_result,
    bool& first_failure_recorded) {
    bool had_mismatch = false;
    for (uint32_t i = 0; i < word_count; ++i) {
        const uint32_t pattern_word_idx = pattern_word_start + i;
        const uint32_t expected =
            tt::tt_fabric::fabric_router_tests::fused_atomic_inc_pattern_word(pattern_id, pattern_word_idx);
        const uint32_t actual = scratch_words[scratch_start_word + i];
        if (actual != expected) {
            had_mismatch = true;
            record_first_failure(
                local_result, first_failure_recorded, iter_idx, target_idx, pattern_word_idx, expected, actual);
        }
    }
    return had_mismatch;
}

FORCE_INLINE void wait_for_semaphore(volatile tt_l1_ptr uint32_t* local_sem_ptr, uint32_t expected_sem) {
    while (true) {
        invalidate_l1_cache();
        if (*local_sem_ptr >= expected_sem) {
            return;
        }
    }
}

}  // namespace

void kernel_main() {
    constexpr bool kIs2DFabric = get_compile_time_arg_val(0) != 0;
    constexpr auto kSendMode = static_cast<SendMode>(get_compile_time_arg_val(1));
    constexpr auto kPlacement = static_cast<TargetPlacement>(get_compile_time_arg_val(2));

    static_assert(
        kIs2DFabric == std::is_same_v<PACKET_HEADER_TYPE, tt::tt_fabric::HybridMeshPacketHeader>,
        "Host is_2d_fabric compile-time arg must match fabric PACKET_HEADER_TYPE");
    static_assert(
        kSendMode == SendMode::FusedWriteAtomicInc || kSendMode == SendMode::ScatterWriteAtomicInc ||
            kSendMode == SendMode::WriteBurstThenAtomicInc,
        "Unsupported SendMode in observer kernel");
    static_assert(
        kPlacement == TargetPlacement::SplitL1 || kPlacement == TargetPlacement::SameCoreL1,
        "Unsupported TargetPlacement in observer kernel");
    static_assert(
        noc_index == 0,
        "Observer kernel must run on NOC_0 so tail reads traverse opposite to ERISC NOC_1 local delivery");

    size_t arg_idx = 0;
    const uint32_t local_sem_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t scratch_buf_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t result_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t payload0_noc_x = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t payload0_noc_y = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t payload0_base_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t payload1_noc_x = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t payload1_noc_y = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t payload1_base_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t sender_credit_noc_x = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t sender_credit_noc_y = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t sender_credit_sem_addr = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t payload_size_bytes = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t num_iterations = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t credit_dst_chip_or_hops = get_arg_val<uint32_t>(arg_idx++);
    const uint32_t credit_dst_mesh_id = get_arg_val<uint32_t>(arg_idx++);

    ASSERT(payload_size_bytes >= kTailCheckBytes);
    ASSERT(payload_size_bytes % sizeof(uint32_t) == 0);

    volatile tt_l1_ptr ObserverResult* result_l1 = reinterpret_cast<volatile tt_l1_ptr ObserverResult*>(result_addr);
    result_l1->status = static_cast<uint32_t>(ObserverStatus::Running);

    auto credit_connection =
        tt::tt_fabric::WorkerToFabricEdmSender::build_from_args<ProgrammableCoreType::TENSIX>(arg_idx);
    credit_connection.open();

    // Credit return packet header is invariant across all iterations.
    auto* credit_hdr = PacketHeaderPool::allocate_header();
    set_unicast_route(credit_hdr, credit_dst_chip_or_hops, credit_dst_mesh_id);
    const uint64_t sender_credit_noc_addr = safe_get_noc_addr(
        static_cast<uint8_t>(sender_credit_noc_x),
        static_cast<uint8_t>(sender_credit_noc_y),
        sender_credit_sem_addr,
        tt::tt_fabric::edm_to_local_chip_noc);
    credit_hdr->to_noc_unicast_atomic_inc(
        tt::tt_fabric::NocUnicastAtomicIncCommandHeader{sender_credit_noc_addr, /*val=*/1u, /*flush=*/false});

    volatile tt_l1_ptr uint32_t* local_sem_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(local_sem_addr);
    volatile tt_l1_ptr uint32_t* scratch_words = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch_buf_addr);

    ObserverResult local_result{};
    bool first_failure_recorded = false;

    if constexpr (kSendMode == SendMode::FusedWriteAtomicInc) {
        const uint32_t tail_offset_bytes = payload_size_bytes - kTailCheckBytes;
        const uint32_t tail_start_word = tail_offset_bytes / sizeof(uint32_t);
        const uint32_t scratch_tail_addr = scratch_buf_addr + tail_offset_bytes;
        volatile tt_l1_ptr uint32_t* verify_words =
            kPlacement == TargetPlacement::SameCoreL1
                ? reinterpret_cast<volatile tt_l1_ptr uint32_t*>(payload0_base_addr)
                : scratch_words;

        const uint64_t tail_noc_addr = safe_get_noc_addr(
            static_cast<uint8_t>(payload0_noc_x),
            static_cast<uint8_t>(payload0_noc_y),
            payload0_base_addr + tail_offset_bytes,
            /*noc_id=*/0);
        const uint64_t body_noc_addr = safe_get_noc_addr(
            static_cast<uint8_t>(payload0_noc_x),
            static_cast<uint8_t>(payload0_noc_y),
            payload0_base_addr,
            /*noc_id=*/0);

        for (uint32_t k = 0; k < num_iterations; ++k) {
            // Wait for the semaphore to be incremented to the next iteration
            const uint32_t expected_sem = k + 1u;
            wait_for_semaphore(local_sem_ptr, expected_sem);

            if constexpr (kPlacement == TargetPlacement::SplitL1) {
                // Read the tail of the packet into scratch
                noc_async_read_one_packet(tail_noc_addr, scratch_tail_addr, kTailCheckBytes, /*noc=*/0);
                noc_async_read_barrier(/*noc=*/0);
            }
            invalidate_l1_cache();

            // Verify the tail of the packet
            if (verify_word_range(
                    verify_words,
                    tail_start_word,
                    tail_start_word,
                    kTailCheckWords,
                    expected_sem,
                    k,
                    /*target_idx=*/0u,
                    local_result,
                    first_failure_recorded)) {
                ++local_result.tail_mismatch_count;
            }

            // Verify the body of the packet
            if (tail_offset_bytes > 0) {
                if constexpr (kPlacement == TargetPlacement::SplitL1) {
                    noc_async_read(body_noc_addr, scratch_buf_addr, tail_offset_bytes, /*noc=*/0);
                    noc_async_read_barrier(/*noc=*/0);
                    invalidate_l1_cache();
                }
                if (verify_word_range(
                        verify_words,
                        /*scratch_start_word=*/0u,
                        /*pattern_word_start=*/0u,
                        tail_start_word,
                        expected_sem,
                        k,
                        /*target_idx=*/0u,
                        local_result,
                        first_failure_recorded)) {
                    ++local_result.body_mismatch_count;
                }
            }
            ++local_result.packets_completed;

            // Wait for a free slot in the edm's packet buffer
            credit_connection.wait_for_empty_write_slot();
            // Send the credit packet to the edm slot
            credit_connection.send_payload_flush_non_blocking_from_address(
                reinterpret_cast<uintptr_t>(credit_hdr), sizeof(PACKET_HEADER_TYPE));
        }
    } else if constexpr (kSendMode == SendMode::ScatterWriteAtomicInc) {
        // Ensure payload size is multiple of 2 * kTailCheckBytes as we have two scatter chunks that each need to have
        // a tail check region
        ASSERT(payload_size_bytes >= 2u * kTailCheckBytes && payload_size_bytes % (2u * kTailCheckBytes) == 0);
        const uint32_t chunk_bytes = payload_size_bytes / 2u;
        const uint32_t chunk_words = chunk_bytes / sizeof(uint32_t);
        const uint32_t chunk_tail_offset_bytes = chunk_bytes - kTailCheckBytes;
        const uint32_t chunk_tail_start_word = chunk_tail_offset_bytes / sizeof(uint32_t);

        const uint32_t scratch_p0_addr = scratch_buf_addr;
        const uint32_t scratch_p1_addr = scratch_buf_addr + chunk_bytes;
        const uint32_t scratch_p0_tail_addr = scratch_p0_addr + chunk_tail_offset_bytes;
        const uint32_t scratch_p1_tail_addr = scratch_p1_addr + chunk_tail_offset_bytes;
        volatile tt_l1_ptr uint32_t* p0_words = kPlacement == TargetPlacement::SameCoreL1
                                                    ? reinterpret_cast<volatile tt_l1_ptr uint32_t*>(payload0_base_addr)
                                                    : scratch_words;
        volatile tt_l1_ptr uint32_t* p1_words = kPlacement == TargetPlacement::SameCoreL1
                                                    ? reinterpret_cast<volatile tt_l1_ptr uint32_t*>(payload1_base_addr)
                                                    : (scratch_words + chunk_words);

        const uint64_t p0_tail_noc_addr = safe_get_noc_addr(
            static_cast<uint8_t>(payload0_noc_x),
            static_cast<uint8_t>(payload0_noc_y),
            payload0_base_addr + chunk_tail_offset_bytes,
            /*noc_id=*/0);
        const uint64_t p0_body_noc_addr = safe_get_noc_addr(
            static_cast<uint8_t>(payload0_noc_x),
            static_cast<uint8_t>(payload0_noc_y),
            payload0_base_addr,
            /*noc_id=*/0);
        const uint64_t p1_tail_noc_addr = safe_get_noc_addr(
            static_cast<uint8_t>(payload1_noc_x),
            static_cast<uint8_t>(payload1_noc_y),
            payload1_base_addr + chunk_tail_offset_bytes,
            /*noc_id=*/0);
        const uint64_t p1_body_noc_addr = safe_get_noc_addr(
            static_cast<uint8_t>(payload1_noc_x),
            static_cast<uint8_t>(payload1_noc_y),
            payload1_base_addr,
            /*noc_id=*/0);

        for (uint32_t k = 0; k < num_iterations; ++k) {
            // Wait for the semaphore to be incremented to the next iteration
            const uint32_t expected_sem = k + 1u;
            wait_for_semaphore(local_sem_ptr, expected_sem);

            if constexpr (kPlacement == TargetPlacement::SplitL1) {
                // Probe chunk 1 (P1, issued second by ERISC) and chunk 0 (P0) back-to-back over NOC_0.
                noc_async_read_one_packet(p1_tail_noc_addr, scratch_p1_tail_addr, kTailCheckBytes, /*noc=*/0);
                noc_async_read_one_packet(p0_tail_noc_addr, scratch_p0_tail_addr, kTailCheckBytes, /*noc=*/0);
                noc_async_read_barrier(/*noc=*/0);
            }
            invalidate_l1_cache();

            // Verify the tails of both chunks
            const bool p1_tail_bad = verify_word_range(
                p1_words,
                chunk_tail_start_word,
                chunk_words + chunk_tail_start_word,
                kTailCheckWords,
                expected_sem,
                k,
                /*target_idx=*/1u,
                local_result,
                first_failure_recorded);
            const bool p0_tail_bad = verify_word_range(
                p0_words,
                chunk_tail_start_word,
                chunk_tail_start_word,
                kTailCheckWords,
                expected_sem,
                k,
                /*target_idx=*/0u,
                local_result,
                first_failure_recorded);
            if (p0_tail_bad || p1_tail_bad) {
                ++local_result.tail_mismatch_count;
            }

            // Verify the bodies of both chunks
            if (chunk_tail_offset_bytes > 0) {
                if constexpr (kPlacement == TargetPlacement::SplitL1) {
                    noc_async_read(p0_body_noc_addr, scratch_p0_addr, chunk_tail_offset_bytes, /*noc=*/0);
                    noc_async_read(p1_body_noc_addr, scratch_p1_addr, chunk_tail_offset_bytes, /*noc=*/0);
                    noc_async_read_barrier(/*noc=*/0);
                    invalidate_l1_cache();
                }
                const bool p0_body_bad = verify_word_range(
                    p0_words,
                    /*scratch_start_word=*/0u,
                    /*pattern_word_start=*/0u,
                    chunk_tail_start_word,
                    expected_sem,
                    k,
                    /*target_idx=*/0u,
                    local_result,
                    first_failure_recorded);
                const bool p1_body_bad = verify_word_range(
                    p1_words,
                    /*scratch_start_word=*/0u,
                    chunk_words,
                    chunk_tail_start_word,
                    expected_sem,
                    k,
                    /*target_idx=*/1u,
                    local_result,
                    first_failure_recorded);
                if (p0_body_bad || p1_body_bad) {
                    ++local_result.body_mismatch_count;
                }
            }
            ++local_result.packets_completed;

            // Wait for a free slot in the edm's packet buffer
            credit_connection.wait_for_empty_write_slot();
            // Send the credit packet to the edm slot
            credit_connection.send_payload_flush_non_blocking_from_address(
                reinterpret_cast<uintptr_t>(credit_hdr), sizeof(PACKET_HEADER_TYPE));
        }
    } else if constexpr (kSendMode == SendMode::WriteBurstThenAtomicInc) {
        const uint32_t payload_words = payload_size_bytes / sizeof(uint32_t);
        const uint32_t tail_offset_bytes = payload_size_bytes - kTailCheckBytes;
        const uint32_t tail_start_word = tail_offset_bytes / sizeof(uint32_t);
        volatile tt_l1_ptr uint32_t* verify_words =
            kPlacement == TargetPlacement::SameCoreL1
                ? reinterpret_cast<volatile tt_l1_ptr uint32_t*>(payload0_base_addr)
                : scratch_words;

        uint64_t slot_tail_noc_addrs[kBurstWrites];
        uint64_t slot_body_noc_addrs[kBurstWrites];
        uint32_t scratch_slot_addrs[kBurstWrites];
        uint32_t scratch_slot_tail_addrs[kBurstWrites];
        for (uint32_t m = 0; m < kBurstWrites; ++m) {
            const uint32_t dst_slot_addr = payload0_base_addr + m * payload_size_bytes;
            slot_tail_noc_addrs[m] = safe_get_noc_addr(
                static_cast<uint8_t>(payload0_noc_x),
                static_cast<uint8_t>(payload0_noc_y),
                dst_slot_addr + tail_offset_bytes,
                /*noc_id=*/0);
            slot_body_noc_addrs[m] = safe_get_noc_addr(
                static_cast<uint8_t>(payload0_noc_x),
                static_cast<uint8_t>(payload0_noc_y),
                dst_slot_addr,
                /*noc_id=*/0);
            scratch_slot_addrs[m] = scratch_buf_addr + m * payload_size_bytes;
            scratch_slot_tail_addrs[m] = scratch_slot_addrs[m] + tail_offset_bytes;
        }

        for (uint32_t k = 0; k < num_iterations; ++k) {
            // Wait for the semaphore to be incremented to the next iteration
            wait_for_semaphore(local_sem_ptr, k + 1u);

            if constexpr (kPlacement == TargetPlacement::SplitL1) {
                // Probe all M burst tails immediately, starting from the most recently issued slot
                for (int m = static_cast<int>(kBurstWrites) - 1; m >= 0; --m) {
                    noc_async_read_one_packet(
                        slot_tail_noc_addrs[m], scratch_slot_tail_addrs[m], kTailCheckBytes, /*noc=*/0);
                }
                noc_async_read_barrier(/*noc=*/0);
            }
            invalidate_l1_cache();

            // Verify the tails of all burst slots
            bool burst_tail_bad = false;
            for (int m = static_cast<int>(kBurstWrites) - 1; m >= 0; --m) {
                const uint32_t slot = static_cast<uint32_t>(m);
                const uint32_t pattern_id = k * kBurstWrites + slot + 1u;
                if (verify_word_range(
                        verify_words,
                        slot * payload_words + tail_start_word,
                        tail_start_word,
                        kTailCheckWords,
                        pattern_id,
                        k,
                        /*target_idx=*/slot,
                        local_result,
                        first_failure_recorded)) {
                    burst_tail_bad = true;
                }
            }
            if (burst_tail_bad) {
                ++local_result.tail_mismatch_count;
            }

            // Verify the bodies of all burst slots
            if (tail_offset_bytes > 0) {
                if constexpr (kPlacement == TargetPlacement::SplitL1) {
                    for (uint32_t m = 0; m < kBurstWrites; ++m) {
                        noc_async_read(slot_body_noc_addrs[m], scratch_slot_addrs[m], tail_offset_bytes, /*noc=*/0);
                    }
                    noc_async_read_barrier(/*noc=*/0);
                    invalidate_l1_cache();
                }

                bool burst_body_bad = false;
                for (uint32_t m = 0; m < kBurstWrites; ++m) {
                    const uint32_t pattern_id = k * kBurstWrites + m + 1u;
                    if (verify_word_range(
                            verify_words,
                            m * payload_words,
                            /*pattern_word_start=*/0u,
                            tail_start_word,
                            pattern_id,
                            k,
                            /*target_idx=*/m,
                            local_result,
                            first_failure_recorded)) {
                        burst_body_bad = true;
                    }
                }
                if (burst_body_bad) {
                    ++local_result.body_mismatch_count;
                }
            }
            ++local_result.packets_completed;

            // Wait for a free slot in the edm's packet buffer
            credit_connection.wait_for_empty_write_slot();
            // Send the credit packet to the edm slot
            credit_connection.send_payload_flush_non_blocking_from_address(
                reinterpret_cast<uintptr_t>(credit_hdr), sizeof(PACKET_HEADER_TYPE));
        }
    }

    const bool passed = (local_result.tail_mismatch_count == 0u) && (local_result.body_mismatch_count == 0u);
    local_result.status = static_cast<uint32_t>(passed ? ObserverStatus::Pass : ObserverStatus::Fail);

    // Publish results to L1.
    result_l1->packets_completed = local_result.packets_completed;
    result_l1->tail_mismatch_count = local_result.tail_mismatch_count;
    result_l1->body_mismatch_count = local_result.body_mismatch_count;
    result_l1->first_fail_packet = local_result.first_fail_packet;
    result_l1->first_fail_target = local_result.first_fail_target;
    result_l1->first_fail_word_idx = local_result.first_fail_word_idx;
    result_l1->first_fail_expected = local_result.first_fail_expected;
    result_l1->first_fail_actual = local_result.first_fail_actual;
    result_l1->status = local_result.status;

    noc_async_writes_flushed();
    credit_connection.close();
}
