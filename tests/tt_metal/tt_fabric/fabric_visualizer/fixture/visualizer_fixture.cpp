// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "visualizer_fixture.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <tt-metalium/mesh/multihost/distributed_context.hpp>

#include <cstdint>
#include <exception>
#include <fstream>
#include <string>
#include <utility>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_files.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_paths.hpp"

namespace tt::tt_fabric::visualizer_tests {
namespace {

// Every router on this manifest's local chips.
void index_routers(const manifest::ManifestFacts& facts, std::vector<RouterEntry>& routers) {
    for (const auto& mesh : facts.meshes) {
        for (const auto& chip : mesh.chips) {
            if (!chip.local.has_value()) {
                continue;
            }
            const FabricNodeId node = manifest::get_fabric_node_id(mesh, chip);
            for (const auto& router : chip.local->routers) {
                const std::string path = manifest::router_path({.node = node, .key = router.key.value});
                const auto eth_chan = channel_for_key(node, router.key.value);
                ASSERT_TRUE(eth_chan.has_value()) << path << " is not one of ControlPlane's active channels";
                routers.push_back({path, node, *eth_chan, &router});
            }
        }
    }
}

}  // namespace

std::optional<chan_id_t> channel_for_key(FabricNodeId node, const manifest::RouterKey& key) {
    for (const auto& [chan, direction] : control_plane().get_active_fabric_eth_channels(node)) {
        if (direction == key.direction && control_plane().get_routing_plane_id(node, chan) == key.routing_plane) {
            return chan;
        }
    }
    return std::nullopt;
}

void load_fixture_manifest(
    FabricConfig fabric_config,
    std::filesystem::file_time_type suite_start,
    std::optional<FixtureManifest>& manifest) {
    FixtureManifest loaded;
    loaded.fabric_config = fabric_config;
    loaded.suite_start = suite_start;
    const auto world = tt::tt_metal::distributed::multihost::DistributedContext::get_world_context();
    const std::string manifest_file_name = visualizer::make_manifest_file_name(
        static_cast<uint32_t>(*world->rank()), static_cast<uint32_t>(*world->size()));
    const auto run_directory = visualizer::find_latest_run_directory(
        tt::tt_metal::MetalContext::instance().rtoptions().get_logs_dir(), manifest_file_name);
    ASSERT_TRUE(run_directory.has_value()) << "no run folder holds " << manifest_file_name;
    loaded.path = *run_directory / manifest_file_name;
    std::ifstream stream(loaded.path);
    ASSERT_TRUE(stream.is_open()) << loaded.path;
    loaded.written = nlohmann::ordered_json::parse(stream);
    try {
        loaded.facts = parse_manifest_json(loaded.written);
    } catch (const std::exception& error) {
        FAIL() << "reading " << loaded.path << ": " << error.what();
    }
    // Index the routers where they'll stay, since each entry points into the facts.
    manifest = std::move(loaded);
    index_routers(manifest->facts, manifest->routers);
}

}  // namespace tt::tt_fabric::visualizer_tests
