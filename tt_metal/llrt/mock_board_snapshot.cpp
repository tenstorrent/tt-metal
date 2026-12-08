// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// See mock_board_snapshot.hpp.

#include "mock_board_snapshot.hpp"

#include <cstdlib>
#include <filesystem>
#include <stdexcept>

#include <yaml-cpp/yaml.h>

namespace tt::llrt::mock_board_snapshot {

namespace {

const YAML::Node& snapshot() {
    static const YAML::Node node = [] {
        const char* descriptor = std::getenv("TT_METAL_MOCK_CLUSTER_DESC_PATH");
        if (descriptor == nullptr || descriptor[0] == '\0') {
            return YAML::Node();
        }
        const std::string path = std::string(descriptor) + ".snapshot.yaml";
        if (!std::filesystem::exists(path)) {
            return YAML::Node();
        }
        YAML::Node loaded = YAML::LoadFile(path);
        if (!loaded["version"] || loaded["version"].as<int>() != 1) {
            throw std::runtime_error("Mock board snapshot " + path + " is not version 1");
        }
        return loaded;
    }();
    return node;
}

bool present(const YAML::Node& node) { return node.IsDefined() && !node.IsNull(); }

// One level down; undefined when the level above is missing (yaml-cpp throws when indexing a missing node, which made
// every mock open throw when there was no snapshot at all).
template <typename Key>
YAML::Node at(const YAML::Node& node, const Key& key) {
    if (!node.IsDefined() || !node.IsMap()) {
        return YAML::Node(YAML::NodeType::Undefined);
    }
    return node[key];
}

YAML::Node chip(uint32_t chip_id) { return at(at(snapshot(), "chips"), chip_id); }

}  // namespace

bool captured() { return snapshot().IsMap(); }

std::optional<std::string> board_name() {
    const YAML::Node node = at(at(snapshot(), "host"), "board_name");
    return present(node) ? std::optional<std::string>(node.as<std::string>()) : std::nullopt;
}

std::optional<std::vector<uint64_t>> cluster_version(const std::string& key) {
    const YAML::Node node = at(at(snapshot(), "cluster"), key);
    return present(node) ? std::optional<std::vector<uint64_t>>(node.as<std::vector<uint64_t>>()) : std::nullopt;
}

std::optional<std::set<uint32_t>> active_eth_channels(uint32_t chip_id) {
    const YAML::Node node = at(chip(chip_id), "active_eth_channels");
    if (!present(node)) {
        return std::nullopt;
    }
    const auto channels = node.as<std::vector<uint32_t>>();
    return std::set<uint32_t>(channels.begin(), channels.end());
}

std::optional<uint32_t> mrisc_noc2axi_ports(uint32_t chip_id) {
    const YAML::Node node = at(chip(chip_id), "mrisc_noc2axi_ports");
    return present(node) ? std::optional<uint32_t>(node.as<uint32_t>()) : std::nullopt;
}

}  // namespace tt::llrt::mock_board_snapshot
