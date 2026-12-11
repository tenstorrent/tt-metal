// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <set>
#include <span>
#include <string>

#include <tt-metalium/experimental/fabric/fabric_types.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/vocabulary/device_types.hpp>

namespace tt {
class Cluster;
namespace llrt {
class RunTimeOptions;
}
namespace tt_fabric {
class ControlPlane;
}
namespace tt_metal {
class Hal;
}
}  // namespace tt

namespace tt::tt_metal::streaming_profiler {

// Call this while every processor of the devices is in reset and before any program is loaded.
void lease_devices(
    const std::set<ChipId>& chip_ids,
    const tt::Cluster& cluster,
    const Hal& hal,
    const tt::llrt::RunTimeOptions& rtoptions,
    const tt::tt_fabric::ControlPlane& control_plane,
    tt::tt_fabric::FabricConfig fabric_config);

bool is_lent_tile(ChipId chip_id, const CoreCoord& translated);

void patch_image(const std::string& elf_path, std::span<std::byte> elf);

void start_capture(const tt::Cluster& cluster, const tt::llrt::RunTimeOptions& rtoptions);

void stop_capture();

void end_leases();

}  // namespace tt::tt_metal::streaming_profiler
