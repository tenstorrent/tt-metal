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

// Stream job mailbox (1 KB right below BATCH_WINDOWS_START):
//   +0x000: StreamCallCommon (up to 288 B, Tensix leader writes 32 + ceil16(2*n_loads) B per call)
//   +0x140: StreamSeatReceivers (16 B, Tensix leader writes per seat per call)
//   +0x180: uint32_t doorbell (Tensix atomic_inc per call)
//   +0x1C0: grant_scratch (4 x 16 B strided, DRISC async grant read targets)
//   +0x200: data_scratch (4 x 16 B strided, DRISC DATA publish sources)
constexpr uint32_t STREAM_AREA_START = (BATCH_WINDOWS_START - 1024) & ~(PCIE_ALIGNMENT - 1);
constexpr uint32_t STREAM_CALL_ADDR = STREAM_AREA_START + 0x000;
constexpr uint32_t STREAM_RECV_ADDR = STREAM_AREA_START + 0x140;
constexpr uint32_t STREAM_DOORBELL_ADDR = STREAM_AREA_START + 0x180;
constexpr uint32_t STREAM_GRANT_SCRATCH = STREAM_AREA_START + 0x1C0;
constexpr uint32_t STREAM_CALL2_ADDR = STREAM_AREA_START + 0x240;
constexpr uint32_t STREAM_RECV2_ADDR = STREAM_AREA_START + 0x380;

// Bounce arena for the DRAM <-> host streaming pipe: a byte ring of variably
// sized extents (one per in-flight transaction), each capped at CHUNK_SIZE.
constexpr uint32_t BOUNCE_BUFFER_START = align_power_of_2(MEM_DRISC_BANK_TO_NOC_SCRATCH, DRAM_ALIGNMENT);
constexpr uint32_t BOUNCE_BUFFER_SIZE = 4 * tt::tt_metal::internal::drisc_service::abi::CHUNK_SIZE;

static_assert(SCRATCH % PCIE_ALIGNMENT == 0);
static_assert(SCRATCH + SCRATCH_SIZE <= MEM_DRISC_FIRMWARE_BASE);
static_assert(WINDOW_HALF_SIZE % PCIE_ALIGNMENT == 0);
static_assert(BATCH_WINDOWS_START >= MEM_DRISC_FIRMWARE_BASE);
static_assert(BOUNCE_BUFFER_START + BOUNCE_BUFFER_SIZE <= MEM_DRISC_L1_SIZE);

}  // namespace l1
