// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Host access to the TL1 of Quasar CCE DRAM cores, for the CCE Tensor prefetcher sender and the pipe sets
// whose receivers are CCEs, and the DriscL1Arena zone sizes a device with CCE DRAM cores takes.

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-umd/types/io_window_config.hpp>

struct metal_SocDescriptor;

namespace tt::tt_metal {

class IDevice;

namespace distributed {
class MeshDevice;
}  // namespace distributed

// DriscL1Arena zones on CCE DRAM cores. A pipe set with CCE receivers gives each pages_sent and pages_acked
// counter its own line (hostdev/cce_prefetcher_pipe_layout.hpp), so its sender state outgrows the Blackhole
// sender-state zone, and the receiver zone holds those sets' receiver config pages and FIFOs.
inline constexpr uint32_t kCceSenderStateZoneSize = 16 * 1024;
inline constexpr uint32_t kCceReceiverZoneSize = 1024 * 1024;

// Write `bytes` into DRAM-logical core `dram_logical`'s own L1 on `device`, at DRISC-L1 address
// `local_addr`, wherever the sender endpoints run: a DRAM receiver's config page. An unset `ordering`
// takes the Cluster's default for a DRAM core.
void write_dram_core_l1(
    const distributed::MeshDevice& mesh_device,
    IDevice* device,
    const CoreCoord& dram_logical,
    DeviceAddr local_addr,
    std::span<const std::byte> bytes,
    std::optional<tt::umd::IoOrdering> ordering = std::nullopt);

// Read `bytes.size()` bytes of DRAM-logical core `dram_logical`'s own L1 on `device`, from DRISC-L1
// address `local_addr`.
void read_dram_core_l1(
    const distributed::MeshDevice& mesh_device,
    IDevice* device,
    const CoreCoord& dram_logical,
    DeviceAddr local_addr,
    std::span<std::byte> bytes);

// Package index of a DRAM core: its channel times the DRAM cores per channel, plus its subchannel. On
// Quasar this is the CCE index cce_sram_address takes. Two logical coords can name one core.
uint32_t package_dram_core_index(const metal_SocDescriptor& soc_desc, const CoreCoord& dram_logical);

}  // namespace tt::tt_metal
