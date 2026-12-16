// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <optional>
#include <string>

namespace ttml::ttnn_fixed::distributed {

// Returns the MGD (Mesh Graph Descriptor) path from the TT_MESH_GRAPH_DESC_PATH env var, or std::nullopt if it is not
// set. Without it, tt-metal finds the topology itself: it discovers the devices on one host, and across hosts it uses
// its default MGD for the detected machine.
std::optional<std::string> get_mgd_path();

// Sets the fabric config: inferred from the MGD's dim_types when TT_MESH_GRAPH_DESC_PATH is set, FABRIC_2D otherwise.
// num_devices is unused; it stays so that callers don't change.
void enable_fabric(uint32_t num_devices);

// Tear down any previously installed fabric config by transitioning to
// FabricConfig::DISABLED. Safe to call when no devices are open (per
// tt_metal/impl/context/metal_env.cpp: "Going TO DISABLED is allowed"),
// which is the case immediately after AutoContext::close_device() and
// during the failure path of open_device_mesh().
void disable_fabric();

// Destroy the process-global MetalContext (and the MetalEnv it owns) via
// tt::tt_metal::detail::ReleaseOwnership(), so the next device access rebuilds
// both from the current environment (e.g. updated env vars or fabric config).
// All devices must be closed before calling this.
void release_metal_env();

}  // namespace ttml::ttnn_fixed::distributed
