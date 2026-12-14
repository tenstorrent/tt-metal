// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// Shared by the Saturn linear / mesh API test kernels and test_saturn_api_sim.cpp: the destination slot layout and the
// command header each op uses for slot k. Every API call of a test writes its own slot, so the host can check each
// call's delivery separately (and that nothing else was written).
//
// Slot k at dst_base + k * kSlotBytes on every destination core; its source is the kPayloadBytes at
// src_base + k * kSlotBytes on the sender (host-filled pattern):
//   kOpWrite         payload -> slot [0, 256)
//   kOpAtomicInc     semaphore at slot + kSemOffset += k + 1
//   kOpInlineWrite   slot [0, 4) = kInlineBase | k
//   kOpScatter       4 chunks of 64 B -> slot + 0, + 128, + 256, + 384
//   kOpFused         payload -> slot [0, 256), then semaphore += k + 1
//   kOpFusedScatter  2 chunks of 128 B -> slot + 0, + 256, then semaphore += k + 1

#include <cstdint>

namespace saturn_api_test {

constexpr uint32_t kOpWrite = 0;
constexpr uint32_t kOpAtomicInc = 1;
constexpr uint32_t kOpInlineWrite = 2;
constexpr uint32_t kOpScatter = 3;
constexpr uint32_t kOpFused = 4;
constexpr uint32_t kOpFusedScatter = 5;
constexpr uint32_t kNumOps = 6;

constexpr uint32_t kSlotBytes = 1024;
constexpr uint32_t kPayloadBytes = 256;
constexpr uint32_t kSemOffset = 768;
constexpr uint32_t kInlineBase = 0xC0DE0000u;
constexpr uint32_t kScatterChunk = 64;
constexpr uint32_t kScatterPitch = 128;
constexpr uint32_t kFusedScatterChunk = 128;
constexpr uint32_t kFusedScatterPitch = 256;
constexpr uint32_t kNumSlots = 12;
constexpr uint32_t kRegionBytes = kNumSlots * kSlotBytes;

// Sparse multicast scatter: payload kSparsePageBytes to dest i at slot + i * kSparsePagePitch.
constexpr uint32_t kSparsePageBytes = 128;
constexpr uint32_t kSparsePagePitch = 256;

}  // namespace saturn_api_test

#if defined(KERNEL_BUILD)

#include "hostdev/fabric_edm_packet_header.hpp"

namespace saturn_api_test {

// The command header of op `op` for slot k, at destination core (x, y) with slots at dst_base.
struct SlotCommands {
    uint32_t x;
    uint32_t y;
    uint32_t dst_base;
    uint32_t src_base;

    uint64_t dst(uint32_t k, uint32_t offset) const { return get_noc_addr(x, y, dst_base + k * kSlotBytes + offset); }
    uint32_t src(uint32_t k) const { return src_base + k * kSlotBytes; }

    tt::tt_fabric::NocUnicastCommandHeader write(uint32_t k) const { return {dst(k, 0)}; }
    tt::tt_fabric::NocUnicastAtomicIncCommandHeader atomic_inc(uint32_t k) const {
        return tt::tt_fabric::NocUnicastAtomicIncCommandHeader(dst(k, kSemOffset), k + 1, true);
    }
    tt::tt_fabric::NocUnicastInlineWriteCommandHeader inline_write(uint32_t k) const {
        return {dst(k, 0), kInlineBase | k};
    }
    tt::tt_fabric::NocUnicastScatterCommandHeader scatter(uint32_t k) const {
        return tt::tt_fabric::NocUnicastScatterCommandHeader(
            {dst(k, 0), dst(k, kScatterPitch), dst(k, 2 * kScatterPitch), dst(k, 3 * kScatterPitch)},
            {static_cast<uint16_t>(kScatterChunk),
             static_cast<uint16_t>(kScatterChunk),
             static_cast<uint16_t>(kScatterChunk)});
    }
    tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader fused(uint32_t k) const {
        return tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader(dst(k, 0), dst(k, kSemOffset), k + 1, true);
    }
    tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader fused_scatter(uint32_t k) const {
        return tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader(
            {dst(k, 0), dst(k, kFusedScatterPitch)},
            dst(k, kSemOffset),
            {static_cast<uint16_t>(kFusedScatterChunk)},
            static_cast<uint16_t>(k + 1),
            true);
    }
};

// Every publish has reached the router (and every write to this core's own node has landed) before the host sees done
// and raises teardown; the router drains what was published before exiting.
inline void signal_done(uint32_t done_l1) {
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    *reinterpret_cast<volatile uint32_t*>(static_cast<uintptr_t>(done_l1) + MEM_L1_UNCACHED_BASE) = 1;
}

}  // namespace saturn_api_test

#endif  // KERNEL_BUILD
