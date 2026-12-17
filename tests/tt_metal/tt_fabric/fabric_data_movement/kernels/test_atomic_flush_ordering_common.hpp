// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>

#include "../../common/test_host_kernel_common.hpp"

#ifdef KERNEL_BUILD
#include <type_traits>

#include "tt_metal/fabric/hw/inc/tt_fabric_api.h"
#endif

namespace tt::tt_fabric::atomic_flush_ordering {

// Keep at most 1 packet in flight (strict ping-pong). After verifying packet k, the observer
// returns a credit and immediately resumes polling its semaphore before packet k+1 can even
// leave Chip 0, ensuring every packet races live on the wire. With >1 slots, the sender fills
// ahead while the observer verifies packet 0, so packets 1..N-1 are already landed in L1 by
// the time the observer checks them.
inline constexpr uint32_t kRingSlots = 1;

// Number of back-to-back NOC_UNICAST_WRITE packets issued before the trailing standalone
// NOC_UNICAST_ATOMIC_INC in WriteBurstThenAtomicInc mode (spans multiple ERISC RX TRIDs).
inline constexpr uint32_t kBurstWrites = 4;

// Size of the immediate tail probe read before verifying the rest of the full packet.
// A receiving NIU stripes an incoming NoC write across parallel 16B L1 write lanes
// (2 on WH, 4 on BH) that commit in ascending order within each lane but unordered
// across lanes, so reading the last 64 bytes checks the final bytes of every lane at once.
inline constexpr uint32_t kTailCheckBytes = 64;
inline constexpr uint32_t kTailCheckWords = kTailCheckBytes / sizeof(uint32_t);

inline constexpr uint32_t kSentinelWord = 0xDEAD0000u;
inline constexpr uint32_t kDefaultNumPackets = 2000;
// Number of burst iterations to run for the WriteBurstThenAtomicInc mode. An iteration is
// kBurstWrites NOC_UNICAST_WRITE packets followed by a NOC_UNICAST_ATOMIC_INC packet.
inline constexpr uint32_t kDefaultBurstIterations = 500;

enum class SendMode : uint32_t {
    FusedWriteAtomicInc = 0,
    ScatterWriteAtomicInc = 1,
    WriteBurstThenAtomicInc = 2,
};

enum class TargetPlacement : uint32_t {
    SplitL1 = 0,
    SameCoreL1 = 1,
};

inline constexpr uint32_t payload_slots_for_mode(SendMode mode) {
    return mode == SendMode::WriteBurstThenAtomicInc ? kBurstWrites : kRingSlots;
}

enum class ObserverStatus : uint32_t {
    NotStarted = 0,
    Running = 1,
    Pass = 2,
    Fail = 3,
};

struct alignas(16) ObserverResult {
    uint32_t status;
    uint32_t packets_completed;
    uint32_t tail_mismatch_count;
    uint32_t body_mismatch_count;
    uint32_t first_fail_packet;
    uint32_t first_fail_target;
    uint32_t first_fail_word_idx;
    uint32_t first_fail_expected;
    uint32_t first_fail_actual;
    uint32_t reserved[3];
};
static_assert(sizeof(ObserverResult) % 16 == 0, "ObserverResult must remain 16B-aligned for L1/host reads");

#ifdef KERNEL_BUILD
template <typename HeaderT>
FORCE_INLINE void set_unicast_route(
    volatile tt_l1_ptr HeaderT* packet_header, uint32_t dst_chip_or_hops, uint32_t dst_mesh_id) {
    if constexpr (std::is_same_v<HeaderT, tt::tt_fabric::HybridMeshPacketHeader>) {
        // 2D
        tt::tt_fabric::fabric_set_unicast_route(
            packet_header, static_cast<uint16_t>(dst_chip_or_hops), static_cast<uint16_t>(dst_mesh_id));
    } else {
        // 1D
        packet_header->to_chip_unicast(static_cast<uint8_t>(dst_chip_or_hops));
    }
}
#endif

}  // namespace tt::tt_fabric::atomic_flush_ordering
