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

// One window per client slot for its lists: a ring of two halves, each pulled from the host batch slot or the bank with
// one NOC read while the other is carved. A half is a whole number of lines, so its pulls stay aligned like
// the host slot. The windows sit at the top of the firmware window, above the kernel's text (DriscCore::load).
constexpr uint32_t WINDOW_HALF_COMMANDS = 8;
static_assert(is_power_of_2(WINDOW_HALF_COMMANDS));
constexpr uint32_t WINDOW_HALF_SIZE =
    WINDOW_HALF_COMMANDS * sizeof(tt::tt_metal::internal::drisc_service::abi::KernelCommand);
constexpr uint32_t WINDOW_SIZE = 2 * WINDOW_HALF_SIZE;
constexpr uint32_t BATCH_WINDOWS_SIZE = tt::tt_metal::internal::drisc_service::abi::MAX_CLIENTS * WINDOW_SIZE;
constexpr uint32_t BATCH_WINDOWS_START = (MEM_DRISC_MAP_END - BATCH_WINDOWS_SIZE) & ~(PCIE_ALIGNMENT - 1);

// A ring of StreamDescs per client slot, so a client can queue that many CMD_STREAMs. It sits in the firmware window,
// not the bounce buffer, so copies keep the whole buffer.
constexpr uint32_t STREAM_DESC_SLOTS = 4;
constexpr uint32_t STREAM_DESC_STRIDE = 64;
constexpr uint32_t STREAM_SLOT_SIZE = STREAM_DESC_SLOTS * STREAM_DESC_STRIDE;
constexpr uint32_t STREAM_STATE_SIZE = tt::tt_metal::internal::drisc_service::abi::MAX_CLIENTS * STREAM_SLOT_SIZE;
constexpr uint32_t STREAM_STATE_START = (BATCH_WINDOWS_START - STREAM_STATE_SIZE) & ~(PCIE_ALIGNMENT - 1);

// Room for clients' stream data, which the kernel only reaches through a StreamDesc: pipe config pages
// (config_page_addr) and the words a WAIT_SIG watches (signal_addr).
constexpr uint32_t SIGNAL_SLOTS_SIZE = 256u;
constexpr uint32_t SIGNAL_SLOTS_START = (STREAM_STATE_START - SIGNAL_SLOTS_SIZE) & ~(PCIE_ALIGNMENT - 1);
constexpr uint32_t PIPE_CONFIG_SIZE = 1024u;
constexpr uint32_t PIPE_CONFIG_START = (SIGNAL_SLOTS_START - PIPE_CONFIG_SIZE) & ~(PCIE_ALIGNMENT - 1);
constexpr uint32_t FIRMWARE_TEXT_END = PIPE_CONFIG_START;
constexpr uint32_t stream_desc_addr(uint32_t slot, uint32_t desc_idx = 0) {
    return STREAM_STATE_START + slot * STREAM_SLOT_SIZE + (desc_idx & (STREAM_DESC_SLOTS - 1u)) * STREAM_DESC_STRIDE;
}
constexpr uint32_t stream_sent_scratch_addr() { return SCRATCH + 16u; }

// Bounce arena for the DRAM <-> host streaming pipe: a byte ring of variably
// sized extents (one per in-flight transaction), each capped at CHUNK_SIZE.
constexpr uint32_t BOUNCE_BUFFER_START = align_power_of_2(MEM_DRISC_BANK_TO_NOC_SCRATCH, DRAM_ALIGNMENT);
constexpr uint32_t BOUNCE_BUFFER_SIZE = 4 * tt::tt_metal::internal::drisc_service::abi::CHUNK_SIZE;

static_assert(SCRATCH % PCIE_ALIGNMENT == 0);
static_assert(SCRATCH + SCRATCH_SIZE <= MEM_DRISC_FIRMWARE_BASE);
static_assert(WINDOW_HALF_SIZE % PCIE_ALIGNMENT == 0);
static_assert(FIRMWARE_TEXT_END >= MEM_DRISC_FIRMWARE_BASE);
static_assert(PIPE_CONFIG_START % PCIE_ALIGNMENT == 0);
static_assert(SIGNAL_SLOTS_START % PCIE_ALIGNMENT == 0);
static_assert(PIPE_CONFIG_START + PIPE_CONFIG_SIZE <= SIGNAL_SLOTS_START);
static_assert(SIGNAL_SLOTS_START + SIGNAL_SLOTS_SIZE <= STREAM_STATE_START);
static_assert(STREAM_STATE_START >= MEM_DRISC_FIRMWARE_BASE);
static_assert(BOUNCE_BUFFER_START + BOUNCE_BUFFER_SIZE <= MEM_DRISC_L1_SIZE);

}  // namespace l1
