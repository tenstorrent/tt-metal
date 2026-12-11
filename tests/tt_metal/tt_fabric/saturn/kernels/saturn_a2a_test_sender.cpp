// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Drives the header-less a2a fabric API (tt_metal/fabric/hw/inc/a2a/api.h) on Saturn toward other mocked modules,
// then sets its local done word to 1. The payload is num_bytes of this core's L1 at src_l1, filled by the host. The
// host polls the done word and only then raises router teardown; workers never tear the router down.
//
// Compile arg `mode` (destination layout from dst_l1; B = num_bytes):
//   kModeWrite          fabric_unicast_noc_unicast_write of B bytes -> [0, B).
//   kModeWriteAtomic    as kModeWrite, then fabric_unicast_noc_unicast_atomic_inc of 1 on the semaphore at B.
//   kModeMixed          B == 4096: fused write + atomic inc ([0, B), semaphore B += kFusedInc), inline write
//                       (B + 16 = kInlineValue), scatter write (4 chunks of kScatterSizes at kScatterBase + i *
//                       kPitch), fused scatter + atomic inc (2 chunks of kFusedScatterSizes at kFusedScatterBase + i *
//                       kPitch, semaphore kFusedScatterBase + 2 * kPitch += kFusedInc).
//   kModeMulticast      multicast write of B bytes ([0, B)) to every node in mcast_mask (DstDevIds), then a variadic
//                       multicast atomic inc of 1 on the semaphore at B to nodes 0, 1 and 2, then a variadic multicast
//                       inline write of kInlineValue at B + 16 to nodes 1 and 2.
//
// Runtime args: dst_dev, dst_noc_x, dst_noc_y, dst_l1, src_l1, done_l1 (local word, host-polled), mcast_mask.

#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "experimental/kernel_args.h"
#include "tt_metal/fabric/hw/inc/a2a/api.h"

namespace a2a = tt::tt_fabric::a2a::experimental;

constexpr uint32_t mode = get_arg(args::mode);
constexpr uint32_t num_bytes = get_arg(args::num_bytes);

// Must match test_saturn_a2a_sim.cpp.
constexpr uint32_t kModeWrite = 0;
constexpr uint32_t kModeWriteAtomic = 1;
constexpr uint32_t kModeMixed = 2;
constexpr uint32_t kModeMulticast = 3;
constexpr uint32_t kPitch = 2048;
constexpr uint32_t kScatterBase = 3 * 4096;
constexpr uint32_t kFusedScatterBase = kScatterBase + 4 * kPitch;
constexpr uint16_t kScatterSizes[3] = {1024, 512, 1536};  // last chunk: num_bytes - 3072
constexpr uint16_t kFusedScatterSize0 = 2048;             // last chunk: num_bytes - 2048
constexpr uint32_t kFusedInc = 5;
constexpr uint32_t kInlineValue = 0xC0FFEE01u;
constexpr uint16_t kMeshId = 0;
static_assert(mode != kModeMixed || num_bytes == 4096, "the mixed layout is sized for 4 KiB payloads");

void kernel_main() {
    uint32_t i = 0;
    const uint8_t dst_dev = static_cast<uint8_t>(get_vararg(i++));
    const uint32_t dst_x = get_vararg(i++);
    const uint32_t dst_y = get_vararg(i++);
    const uint32_t dst_l1 = get_vararg(i++);
    const uint32_t src_l1 = get_vararg(i++);
    const uint32_t done_l1 = get_vararg(i++);
    const uint32_t mcast_mask = get_vararg(i++);

    auto dst = [&](uint32_t offset) { return get_noc_addr(dst_x, dst_y, dst_l1 + offset); };

    if constexpr (mode == kModeWrite || mode == kModeWriteAtomic) {
        a2a::fabric_unicast_noc_unicast_write(dst_dev, kMeshId, src_l1, num_bytes, {dst(0)});
        if constexpr (mode == kModeWriteAtomic) {
            a2a::fabric_unicast_noc_unicast_atomic_inc(
                dst_dev, kMeshId, tt::tt_fabric::NocUnicastAtomicIncCommandHeader(dst(num_bytes), 1, true));
        }
    } else if constexpr (mode == kModeMixed) {
        a2a::fabric_unicast_noc_fused_unicast_with_atomic_inc(
            dst_dev,
            kMeshId,
            src_l1,
            num_bytes,
            tt::tt_fabric::NocUnicastAtomicIncFusedCommandHeader(dst(0), dst(num_bytes), kFusedInc, true));
        a2a::fabric_unicast_noc_unicast_inline_write(
            dst_dev, kMeshId, tt::tt_fabric::NocUnicastInlineWriteCommandHeader{dst(num_bytes + 16), kInlineValue});
        a2a::fabric_unicast_noc_scatter_write(
            dst_dev,
            kMeshId,
            src_l1,
            num_bytes,
            tt::tt_fabric::NocUnicastScatterCommandHeader(
                {dst(kScatterBase),
                 dst(kScatterBase + kPitch),
                 dst(kScatterBase + 2 * kPitch),
                 dst(kScatterBase + 3 * kPitch)},
                {kScatterSizes[0], kScatterSizes[1], kScatterSizes[2]}));
        a2a::fabric_unicast_noc_fused_scatter_write_atomic_inc(
            dst_dev,
            kMeshId,
            src_l1,
            num_bytes,
            tt::tt_fabric::NocUnicastScatterAtomicIncFusedCommandHeader(
                {dst(kFusedScatterBase), dst(kFusedScatterBase + kPitch)},
                dst(kFusedScatterBase + 2 * kPitch),
                {kFusedScatterSize0},
                kFusedInc,
                true));
    } else if constexpr (mode == kModeMulticast) {
        uint8_t ids[32];
        uint32_t n = 0;
        for (uint8_t node = 0; node < 32; node++) {
            if ((mcast_mask >> node) & 1) {
                ids[n++] = node;
            }
        }
        a2a::fabric_multicast_noc_unicast_write(kMeshId, src_l1, num_bytes, {dst(0)}, a2a::DstDevIds(ids, n));
        a2a::fabric_multicast_noc_unicast_atomic_inc(
            kMeshId, tt::tt_fabric::NocUnicastAtomicIncCommandHeader(dst(num_bytes), 1, true), 0, 1, 2);
        a2a::fabric_multicast_noc_unicast_inline_write(
            kMeshId, tt::tt_fabric::NocUnicastInlineWriteCommandHeader{dst(num_bytes + 16), kInlineValue}, 1, 2);
    }

    // Every publish has reached the router (and every write to this core's own node has landed) before the host can
    // see done and raise teardown; the router drains what was published before exiting.
    noc_async_write_barrier();
    noc_async_atomic_barrier();
    *reinterpret_cast<volatile uint32_t*>(static_cast<uintptr_t>(done_l1) + MEM_L1_UNCACHED_BASE) = 1;
}
