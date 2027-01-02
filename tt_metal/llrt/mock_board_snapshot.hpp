// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

// What a real open learns from the board that the mock's cluster descriptor YAML does not carry. A capture on the
// board host (tests/plugins/capture_board_snapshot.py) writes <descriptor>.snapshot.yaml beside the descriptor; a mock
// opened from that descriptor (TT_METAL_MOCK_CLUSTER_DESC_PATH) reads it here. Every reader is used only for a mock and
// only when its key is present; otherwise the caller keeps main's behaviour.
// Format (version 1):
//   format: tt-metal-mock-board-snapshot
//   version: 1
//   host: {board_name: <DMI motherboard name>}
//   cluster: {firmware_bundle_version: [major, minor, patch, pre_release], eth_fw_version: [major, minor, patch]}
//   chips: {<chip id>: {active_eth_channels: [..], mrisc_noc2axi_ports: <telemetry tag 72 or null>, ...}}
// The YAML is parsed in mock_board_snapshot.cpp, so that this header needs no yaml-cpp.

#include <cstdint>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include "llrt/tt_target_device.hpp"

namespace tt::llrt::mock_board_snapshot {

// Whether a snapshot was captured beside the mock's descriptor. Behaviour that makes a mock act like its board, beyond
// the snapshot's own values, is used only then, so a mock without one keeps main's behaviour.
bool captured();

std::optional<std::string> board_name();

// [major, minor, patch(, pre_release)] of a cluster-wide version: "firmware_bundle_version" or "eth_fw_version".
std::optional<std::vector<uint64_t>> cluster_version(const std::string& key);

std::optional<std::set<uint32_t>> active_eth_channels(uint32_t chip_id);

// Telemetry tag 72 (GDDR_MRISC_NOC2AXI_PORT) as the board read it; nullopt when the board had none or no key.
std::optional<uint32_t> mrisc_noc2axi_ports(uint32_t chip_id);

// The active ethernet channels of a chip: on a mock, the board's from the snapshot when it has them (a YAML-loaded
// descriptor marks a channel active only if a link entry uses it; the board also marks trained channels without one),
// else the descriptor's. A template so that this header needs no Cluster declaration.
template <typename ClusterT>
std::set<uint32_t> active_eth_channels_of(const ClusterT& cluster, uint32_t chip_id) {
    if (cluster.get_target_device_type() == tt::TargetDevice::Mock) {
        if (auto channels = active_eth_channels(chip_id); channels.has_value()) {
            return *channels;
        }
    }
    return cluster.get_cluster_desc()->get_active_eth_channels(chip_id);
}

}  // namespace tt::llrt::mock_board_snapshot
