// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// Shared by the two kernels that park frames in host memory and pull them back (kv_park_reader.cpp,
// kv_park_writer.cpp): kv_copy.hpp with one side of the copy in pinned host memory behind the chip's PCIe core.
//
// The job: for every entry of the PLAN, every kind and every layer slot, move the frame's ONE 32-row shard of this
// DRAM bank between the cache tensor and the entry's HOST FRAME. PULL = 1: host -> DRAM, PULL = 0: DRAM -> host.
// Nothing crosses chips: a chip parks its own bytes of a frame in host memory pinned for that chip.
//
// A host frame is `frame_bytes` of one chip's host memory, the same layout on every chip:
//
//     bank b at b * bank_bytes;  inside it kind k at KINDS[k].host_offset;  inside that slot l at l * shard_bytes
//
// Host memory comes in REGIONS (physically contiguous pieces, each pinned on its own: its own PCIe address). A host
// frame is named by one word, (region << 16) | index inside the region.
//
// The plan (uint32, one page of PLAN_WORDS words of a device tensor, so a traced program follows it):
//     [0] entries   [1] 0   [2 + 3 i] device frame of kind 0   [3 + 3 i] device frame of kind 1   [4 + 3 i] host frame
// A device frame number is what the tensor's geometry multiplies (frames.Store.number).
//
// A core serves one bank as lane `lane` of `lanes`; packet number n of the bank goes to lane n % lanes. Both of a
// core's data-movement processors enumerate the same packets in the same order and meet in a circular buffer.
//
// common runtime arguments: [0] plan address   [1], [2] the cache tensors' addresses (kind 0, kind 1)
//                           [3] PCIe core XY encoding   [4 + 2 r], [5 + 2 r] region r's PCIe address (low, high)
// runtime arguments (per core): [bank, lane, lanes]
#pragma once

#include <cstdint>

namespace kv_park {

constexpr uint32_t PLAN_WORDS = 512;
constexpr uint32_t PLAN_BYTES = PLAN_WORDS * sizeof(uint32_t);
constexpr uint32_t PLAN_HEADER = 2;
constexpr uint32_t ENTRY_WORDS = 3;
constexpr uint32_t MAX_FRAMES = (PLAN_WORDS - PLAN_HEADER) / ENTRY_WORDS;  // 170 frames = 1,392,640 tokens a launch
constexpr uint32_t MAX_KINDS = 2;
constexpr uint32_t MAX_REGIONS = 16;

constexpr uint32_t ARG_PLAN = 0;
constexpr uint32_t ARG_TENSOR = 1;
constexpr uint32_t ARG_PCIE = ARG_TENSOR + MAX_KINDS;
constexpr uint32_t ARG_REGION = ARG_PCIE + 1;

// Measurement switches (compile-time `mode`).
constexpr uint32_t MODE_NO_DRAM = 1;  // the DRAM side does nothing: the PCIe side alone
constexpr uint32_t MODE_NO_HOST = 2;  // the PCIe side does nothing: the DRAM side alone

struct Kind {
    uint32_t shard_bytes;  // one layer slot of one frame in one bank
    uint32_t packets;      // NoC packets a shard is cut into
    uint32_t slots;        // layer slots per frame
    uint32_t dev_frame;    // cache tensor: bytes from one frame to the next, and from one slot to the next
    uint32_t dev_slot;
    uint32_t host_offset;  // of the kind's slots inside a bank's part of a host frame
    constexpr uint32_t packet_bytes() const { return shard_bytes / packets; }
};

// f(kind, byte offset in the cache tensor's bank, host frame word, byte offset in the host frame's bank part, bytes)
// for every packet of `lane`, in the bank's packet order.
template <typename Plan, typename F>
inline __attribute__((always_inline)) void for_each_packet(
    const Kind* kinds, uint32_t nkinds, Plan entries, uint32_t count, uint32_t lane, uint32_t lanes, F&& f) {
    uint32_t turn = 0;
    for (uint32_t j = 0; j < count; ++j) {
        const uint32_t host = entries[ENTRY_WORDS * j + MAX_KINDS];
        for (uint32_t k = 0; k < nkinds; ++k) {
            const Kind& kd = kinds[k];
            const uint32_t pkt = kd.packet_bytes();
            uint32_t d = entries[ENTRY_WORDS * j + k] * kd.dev_frame;
            uint32_t h = kd.host_offset;
            for (uint32_t l = 0; l < kd.slots; ++l) {
                for (uint32_t p = 0; p < kd.packets; ++p) {
                    if (turn == lane) {
                        f(k, d + p * pkt, host, h + p * pkt, pkt);
                    }
                    turn = turn + 1 == lanes ? 0 : turn + 1;
                }
                d += kd.dev_slot;
                h += kd.shard_bytes;
            }
        }
    }
}

// PCIe address of byte `offset` of bank `bank`'s part of host frame `host`, from the regions' addresses `base`
// (common runtime arguments from ARG_REGION: low word, high word a region).
template <typename Args>
inline __attribute__((always_inline)) uint64_t
host_address(Args base, uint32_t host, uint32_t bank, uint32_t offset, uint32_t frame_bytes, uint32_t bank_bytes) {
    const uint32_t r = host >> 16;
    const uint64_t region = (static_cast<uint64_t>(base[2 * r + 1]) << 32) | base[2 * r];
    return region + ((host & 0xFFFFu) * frame_bytes + bank * bank_bytes + offset);
}

}  // namespace kv_park
