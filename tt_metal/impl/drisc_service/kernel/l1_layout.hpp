// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once
#include <cstdint>

#include "api/alignment.h"
#include "internal/tt-1xx/blackhole/dev_mem_map.h"
#include "hostdev/drisc_service/abi.hpp"
#include "internal/tt-1xx/blackhole/noc/noc_parameters.h"

// The kernel's L1 outside its ELF: below MEM_DRISC_FIRMWARE_BASE after the command block, at the top of the firmware
// window, and past tt-metal's DRISC map. Namespaced because metal headers own bare names like L1_SIZE.
namespace l1 {

// One line staging values published to the control page.
constexpr uint32_t SCRATCH = tt::tt_metal::internal::drisc_service::abi::L1CommandBlockLayout::end_addr;
constexpr uint32_t SCRATCH_SIZE = PCIE_ALIGNMENT;

// One window per client slot for its CMD_BATCH lists: a ring of two halves, each pulled from the host batch slot with
// one NOC read while the other is carved. A half is a whole number of lines, so its pulls stay aligned like
// the host slot. The windows sit at the top of the firmware window, above the kernel's text (DriscCore::load).
constexpr uint32_t WINDOW_HALF_COMMANDS = 8;
static_assert(is_power_of_2(WINDOW_HALF_COMMANDS));
constexpr uint32_t WINDOW_HALF_SIZE =
    WINDOW_HALF_COMMANDS * sizeof(tt::tt_metal::internal::drisc_service::abi::KernelCommand);
constexpr uint32_t WINDOW_SIZE = 2 * WINDOW_HALF_SIZE;
constexpr uint32_t BATCH_WINDOWS_SIZE = tt::tt_metal::internal::drisc_service::abi::MAX_CLIENTS * WINDOW_SIZE;
constexpr uint32_t BATCH_WINDOWS_START = (MEM_DRISC_MAP_END - BATCH_WINDOWS_SIZE) & ~(PCIE_ALIGNMENT - 1);

// Per-client CMD_STREAM state in unused firmware window below BATCH_WINDOWS_START (leaves 96 KB BounceArena
// untouched!). Per slot (512 B): [0..255]   4x64B StreamDesc ring (supports pipelining up to 4 queued CMD_STREAMs),
//                   [256..383] 8x16B receiver ACK slots,
//                   [384..511] 32x4B MoE indirect loads[] array.
constexpr uint32_t STREAM_DESC_SLOTS = 4;
constexpr uint32_t STREAM_DESC_STRIDE = 64;
constexpr uint32_t STREAM_LOADS_BYTES = tt::tt_metal::internal::drisc_service::abi::STREAM_MAX_LOADS * sizeof(uint32_t);
constexpr uint32_t STREAM_SLOT_SIZE = STREAM_DESC_SLOTS * STREAM_DESC_STRIDE + 128u + STREAM_LOADS_BYTES;
constexpr uint32_t STREAM_STATE_SIZE = tt::tt_metal::internal::drisc_service::abi::MAX_CLIENTS * STREAM_SLOT_SIZE;
constexpr uint32_t STREAM_STATE_START = (BATCH_WINDOWS_START - STREAM_STATE_SIZE) & ~(PCIE_ALIGNMENT - 1);
constexpr uint32_t PROF_BLOCK_ADDR = STREAM_STATE_START - 64u;

// Tensor Prefetcher X280/drisc_service sidecar state below PROF_BLOCK_ADDR (disjoint from .text and STREAM_STATE):
//   [TP_SENDER_STATE_START, TP_SIGNAL_SLOTS_START) — 1 KB DriscL1Arena sender-state zone (0x5880..0x5C80)
//   [TP_SIGNAL_SLOTS_START, PROF_BLOCK_ADDR)       — 256 B CQ/op WAIT_SIGNAL slot table   (0x5C80..0x5D80)
constexpr uint32_t TP_SIGNAL_SLOTS_SIZE = 256u;
constexpr uint32_t TP_SIGNAL_SLOTS_START = (PROF_BLOCK_ADDR - TP_SIGNAL_SLOTS_SIZE) & ~(PCIE_ALIGNMENT - 1);
constexpr uint32_t TP_SENDER_STATE_SIZE = 1024u;
constexpr uint32_t TP_SENDER_STATE_START = (TP_SIGNAL_SLOTS_START - TP_SENDER_STATE_SIZE) & ~(PCIE_ALIGNMENT - 1);
constexpr uint32_t FIRMWARE_TEXT_END = TP_SENDER_STATE_START;
constexpr uint32_t stream_desc_addr(uint32_t slot, uint32_t desc_idx = 0) {
    return STREAM_STATE_START + slot * STREAM_SLOT_SIZE + (desc_idx & (STREAM_DESC_SLOTS - 1u)) * STREAM_DESC_STRIDE;
}
constexpr uint32_t stream_ack_addr(uint32_t slot, uint32_t r) {
    return STREAM_STATE_START + slot * STREAM_SLOT_SIZE + STREAM_DESC_SLOTS * STREAM_DESC_STRIDE + r * 16u;
}
constexpr uint32_t stream_loads_addr(uint32_t slot) {
    return STREAM_STATE_START + slot * STREAM_SLOT_SIZE + STREAM_DESC_SLOTS * STREAM_DESC_STRIDE + 128u;
}
constexpr uint32_t stream_sent_scratch_addr(uint32_t /*slot*/, uint32_t /*r*/) { return SCRATCH + 16u; }

// Bounce arena for the DRAM <-> host streaming pipe: a byte ring of variably
// sized extents (one per in-flight transaction), each capped at CHUNK_SIZE.
constexpr uint32_t BOUNCE_BUFFER_START = align_power_of_2(MEM_DRISC_BANK_TO_NOC_SCRATCH, DRAM_ALIGNMENT);
constexpr uint32_t BOUNCE_BUFFER_SIZE = 4 * tt::tt_metal::internal::drisc_service::abi::CHUNK_SIZE;

static_assert(SCRATCH % PCIE_ALIGNMENT == 0);
static_assert(SCRATCH + SCRATCH_SIZE <= MEM_DRISC_FIRMWARE_BASE);
static_assert(WINDOW_HALF_SIZE % PCIE_ALIGNMENT == 0);
static_assert(FIRMWARE_TEXT_END >= MEM_DRISC_FIRMWARE_BASE);
static_assert(TP_SENDER_STATE_START % PCIE_ALIGNMENT == 0);
static_assert(TP_SIGNAL_SLOTS_START % PCIE_ALIGNMENT == 0);
static_assert(TP_SENDER_STATE_START + TP_SENDER_STATE_SIZE <= TP_SIGNAL_SLOTS_START);
static_assert(TP_SIGNAL_SLOTS_START + TP_SIGNAL_SLOTS_SIZE <= PROF_BLOCK_ADDR);
static_assert(STREAM_STATE_START >= MEM_DRISC_FIRMWARE_BASE);
static_assert(BOUNCE_BUFFER_START + BOUNCE_BUFFER_SIZE <= MEM_DRISC_L1_SIZE);

}  // namespace l1
