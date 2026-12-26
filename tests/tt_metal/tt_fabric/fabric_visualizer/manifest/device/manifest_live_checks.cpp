// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The manifest's checks for the visualizer fixtures: the device-free checks from support/manifest_checks.hpp, run on
// the manifest the fixture's fabric wrote, and the live checks here, which compare that manifest with the live fabric.

#include "manifest_live_checks.hpp"

#include <gtest/gtest.h>
#include <fmt/format.h>
#include <tt_stl/overloaded.hpp>
#include "tt_metal/fabric/control_plane.hpp"
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <optional>
#include <regex>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "impl/context/metal_context.hpp"
#include "llrt/hal.hpp"
#include "tt_metal/fabric/builder/fabric_edge_capability.hpp"
#include "tt_metal/fabric/fabric_builder_context.hpp"
#include "tt_metal/fabric/fabric_context.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_paths.hpp"

#include "../support/manifest_checks.hpp"

namespace tt::tt_fabric::visualizer_tests {
namespace {

const FabricBuilderContext& builder_context() { return control_plane().get_fabric_context().get_builder_context(); }

// ============ Checks ============
//
// Each check compares what the manifest says with its source: the fixture's own settings, ControlPlane, the HAL, the
// builder or the run options. The rules the manifest sets for itself are validate_manifest's, which the Valid check
// runs, and rules about how fabric behaves are fabric's to test.

// The manifest describes this run's fabric config, was written by this run, and the write left no temporary file.
void check_top_level(const FixtureManifest& fixture_manifest) {
    const auto& facts = fixture_manifest.facts;
    const std::filesystem::path& manifest_path = fixture_manifest.path;
    EXPECT_EQ(facts.fabric.config.fabric_config, fixture_manifest.fabric_config);
    EXPECT_NE(facts.fabric.config.num_routing_planes, std::numeric_limits<uint8_t>::max());
    EXPECT_EQ(
        std::holds_alternative<manifest::Routing2D>(facts.fabric.routing),
        is_2d_fabric_config(fixture_manifest.fabric_config));
    EXPECT_GE(std::filesystem::last_write_time(manifest_path), fixture_manifest.suite_start);

    // The run id is a UTC time and 8 hex digits, and it names the folder the manifest is in.
    const std::string& run_id = facts.run.run_id;
    EXPECT_TRUE(std::regex_match(run_id, std::regex("[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}"))) << run_id;
    EXPECT_EQ(manifest_path.parent_path().filename(), run_id);

    // Other ranks write their manifests into the same directory, and may still be writing.
    const auto temp_prefix = manifest_path.filename().string() + ".tmp.";
    for (const auto& entry : std::filesystem::directory_iterator(manifest_path.parent_path())) {
        EXPECT_FALSE(entry.path().filename().string().starts_with(temp_prefix)) << entry.path();
    }
}

// Every chip names the host rank that owns it. With one local mesh, the local chips are this process's: their host rank
// is the one ControlPlane binds this process to.
void check_chip_host_ranks(const manifest::ManifestFacts& facts) {
    const bool one_local_mesh = control_plane().get_local_mesh_id_bindings().size() == 1;
    const auto local_host_rank = *control_plane().get_local_host_rank_id_binding();
    for (const auto& mesh : facts.meshes) {
        for (const auto& chip : mesh.chips) {
            SCOPED_TRACE(manifest::chip_path(manifest::get_fabric_node_id(mesh, chip)));
            ASSERT_TRUE(chip.host_rank.has_value());
            if (one_local_mesh && chip.local.has_value()) {
                EXPECT_EQ(*chip.host_rank, local_host_rank);
            }
        }
    }
}

// A local chip's Z port role is the one the neighbor graph gives.
void check_chip_z_port_role(const manifest::ManifestFacts& facts) {
    for (const auto& mesh : facts.meshes) {
        for (const auto& chip : mesh.chips) {
            if (chip.local.has_value()) {
                const FabricNodeId node = manifest::get_fabric_node_id(mesh, chip);
                EXPECT_EQ(chip.local->z_port_role, z_port_role(control_plane(), node)) << manifest::chip_path(node);
            }
        }
    }
}

// Each router's channel, peer and edge capability are ControlPlane's. The peer is the router on the channel
// ControlPlane cables this one to; when that chip is in this manifest and has no router on that channel, the peer is
// null.
void check_router_link(const manifest::ManifestFacts& facts, const std::vector<RouterEntry>& routers) {
    for (const auto& entry : routers) {
        SCOPED_TRACE(entry.path);
        const auto& router = *entry.router;
        EXPECT_EQ(router.placement.eth_chan, entry.eth_chan);
        EXPECT_EQ(
            router.link.edge_capability,
            capability_in_direction(
                control_plane(), entry.node, control_plane().eth_direction_to_routing_direction(router.key.direction)));

        const auto cabled_to = control_plane().try_get_connected_mesh_chip_chan_ids(entry.node, entry.eth_chan);
        if (!cabled_to.has_value()) {
            EXPECT_FALSE(router.link.peer.has_value()) << manifest::router_path(*router.link.peer);
            continue;
        }
        const auto& [peer_node, peer_chan] = *cabled_to;
        if (router.link.peer.has_value()) {
            EXPECT_EQ(router.link.peer->node, peer_node);
            EXPECT_EQ(channel_for_key(peer_node, router.link.peer->key), peer_chan)
                << manifest::router_path(*router.link.peer);
            continue;
        }
        const manifest::Chip* peer_chip = manifest::find_chip(facts, peer_node);
        if (peer_chip != nullptr && peer_chip->local.has_value()) {
            EXPECT_FALSE(std::ranges::any_of(
                peer_chip->local->routers,
                [&](const manifest::Router& candidate) { return candidate.placement.eth_chan == peer_chan; }))
                << "the peer is null, but its chip has a router on channel " << peer_chan;
        }
    }
}

// A diagnostic buffer is where the builder's buffer map puts it, or null when the builder did not allocate it.
template <typename T>
void expect_diagnostic_buffer(
    const std::optional<manifest::L1At<T>>& member,
    std::string_view name,
    const FabricRouterDiagnosticBufferMap::BufferRegion& region) {
    SCOPED_TRACE(name);
    if (!region.is_enabled()) {
        EXPECT_FALSE(member.has_value());
        return;
    }
    ASSERT_TRUE(member.has_value());
    EXPECT_EQ(member->address, region.l1_address);
    EXPECT_EQ(member->num_elements * member->element_size, region.size_bytes);
}

// The config the builder built a router from, as the router builder picks it (compute_mesh_router_builder.cpp): with
// the tensix MUX extension, a router that gets a tensix builder (any not on a dispatch link) has its direction's
// config, and every other router the shared one.
const FabricEriscDatamoverConfig& get_router_config(const RouterEntry& entry) {
    const FabricTensixConfig tensix_config = control_plane().get_fabric_tensix_config();
    const bool gets_tensix_builder = tensix_config != FabricTensixConfig::DISABLED && !entry.router->link.dispatch_link;
    return builder_context().get_fabric_router_config(
        gets_tensix_builder ? tensix_config : FabricTensixConfig::DISABLED,
        manifest::parse_router_path(entry.path).key.direction);
}

// The diagnostic buffers the kernel is fed are where the buffer map of the router's config puts them, and the router
// records a channel trimming capture and a channel progress log exactly when that config allocated them.
// notify_worker_src is where the config puts it.
void check_router_diagnostics(const std::vector<RouterEntry>& routers) {
    for (const auto& entry : routers) {
        const FabricEriscDatamoverConfig& config = get_router_config(entry);
        const auto buffers = config.get_telemetry_and_metadata_buffer_map();
        const auto notify_address = config.notify_worker_of_read_counter_update_src_address;
        const bool capture = buffers.channel_trimming_capture.is_enabled();
        const bool progress_log = buffers.channel_progress_log.is_enabled();
        const auto& fields_by_erisc = entry.router->fields;
        for (size_t erisc = 0; erisc < fields_by_erisc.size(); ++erisc) {
            SCOPED_TRACE(fmt::format("{} erisc{}", entry.path, erisc));
            const manifest::RouterFields& fields = fields_by_erisc[erisc];
            expect_diagnostic_buffer(fields.perf_telemetry, "perf_telemetry", buffers.perf_telemetry);
            expect_diagnostic_buffer(fields.code_profiling, "code_profiling", buffers.code_profiling);
            EXPECT_EQ(fields.channel_trimming_capture_enabled, capture);
            if (capture) {
                expect_diagnostic_buffer(
                    fields.channel_trimming_capture, "channel_trimming_capture", buffers.channel_trimming_capture);
            }
            EXPECT_EQ(fields.channel_progress_log_enabled, progress_log);
            if (progress_log) {
                expect_diagnostic_buffer(
                    fields.channel_progress_log, "channel_progress_log", buffers.channel_progress_log);
            }
            if (notify_address == 0) {
                EXPECT_FALSE(fields.notify_worker_src.has_value());
            } else {
                ASSERT_TRUE(fields.notify_worker_src.has_value());
                EXPECT_EQ(fields.notify_worker_src->address, notify_address);
            }
        }
    }
}

// The host clears are the builder context's clear list, each the size of fabric init's zero buffer.
void check_host_clears(const manifest::ManifestFacts& facts) {
    const auto to_clear = builder_context().get_fabric_router_addresses_to_clear();
    const auto clear_size =
        builder_context().get_fabric_router_config().router_buffer_clear_size_words * sizeof(uint32_t);
    const auto& host_clears = facts.fabric.host_clears;
    ASSERT_EQ(host_clears.size(), to_clear.size());
    for (size_t i = 0; i < to_clear.size(); ++i) {
        EXPECT_EQ(host_clears[i].address, to_clear[i]);
        EXPECT_EQ(host_clears[i].size_bytes, clear_size);
    }
}

// Base firmware's link status words exist on Blackhole and not on Wormhole, and where base firmware has a heartbeat
// word, the router's heartbeat is that word.
void check_arch(const manifest::ManifestFacts& facts) {
    const auto& hal = tt::tt_metal::MetalContext::instance().hal();
    const manifest::ArchAreas& areas = facts.arch.l1_areas;
    const bool is_blackhole = BaseFabricFixture::arch_ == tt::ARCH::BLACKHOLE;
    EXPECT_EQ(areas.base_fw_port_status.has_value(), is_blackhole) << "base_fw_port_status";
    EXPECT_EQ(areas.base_fw_train_status.has_value(), is_blackhole) << "base_fw_train_status";
    EXPECT_EQ(areas.base_fw_retrain_count.has_value(), is_blackhole) << "base_fw_retrain_count";
    EXPECT_EQ(areas.base_fw_rx_link_up.has_value(), is_blackhole) << "base_fw_rx_link_up";
    EXPECT_EQ(areas.base_fw_postcode.has_value(), is_blackhole) << "base_fw_postcode";
    const uint32_t base_fw_heartbeat = hal.get_eth_fw_mailbox_val(tt::tt_metal::FWMailboxMsg::HEARTBEAT);
    if (base_fw_heartbeat != 0) {
        EXPECT_EQ(areas.heartbeat.address, base_fw_heartbeat);
    }
}

// Every stream register a router names is in the HAL's register space.
void check_router_stream_registers(const std::vector<RouterEntry>& routers) {
    const auto& hal = tt::tt_metal::MetalContext::instance().hal();
    for (const auto& entry : routers) {
        SCOPED_TRACE(entry.path);
        const auto& router = *entry.router;
        size_t num_streams = 0;
        const auto expect_in_register_space = [&](const auto& fields_by_erisc) {
            for (const auto& fields : fields_by_erisc) {
                manifest::for_each_region_member(
                    fields,
                    ttsl::overloaded{
                        [&](std::string_view member, const manifest::content::StreamReg& stream) {
                            ++num_streams;
                            EXPECT_TRUE(hal.valid_reg_addr(stream.address)) << member << " at " << stream.address;
                        },
                        [](std::string_view /*member*/, const manifest::content::L1& /*region*/) {},
                    });
            }
        };
        expect_in_register_space(router.fields);
        for (const auto& router_vc : router.vcs) {
            expect_in_register_space(router_vc.fields);
            for (const auto& sender : router_vc.senders) {
                expect_in_register_space(sender.fields);
            }
            for (const auto& receiver : router_vc.receivers) {
                expect_in_register_space(receiver.fields);
            }
            for (const auto& edge : router_vc.intra_chip_downstream_edges) {
                expect_in_register_space(edge.fields);
            }
        }
        EXPECT_GT(num_streams, 0u);
    }
}

// Each edge into a sibling router is told the landing sender channel's own ring: its slots and base. Channels of one
// VC may have different rings, so a router can't assume its own.
void check_edge_landing_rings(const manifest::ManifestFacts& facts, const std::vector<RouterEntry>& routers) {
    for (const auto& entry : routers) {
        for (const auto& router_vc : entry.router->vcs) {
            for (const auto& edge : router_vc.intra_chip_downstream_edges) {
                if (edge.through_tensix_mux) {
                    continue;
                }
                const auto& landing = edge.downstream_channel;
                const auto* sibling = manifest::find_router(facts, landing.router);
                ASSERT_NE(sibling, nullptr) << entry.path << " edge" << edge.number;
                const auto& ring = sibling->vcs.at(landing.vc).senders.at(landing.channel).ring_buffer;
                ASSERT_TRUE(ring.has_value()) << entry.path << " edge" << edge.number;
                EXPECT_EQ(edge.landing_num_slots, ring->num_elements) << entry.path << " edge" << edge.number;
                for (const auto& fields : edge.fields) {
                    if (fields.landing_ring_buffer_base.has_value()) {
                        EXPECT_EQ(*fields.landing_ring_buffer_base, ring->address) << entry.path;
                    }
                }
            }
        }
    }
}

// soft_reset has a reset mask for each physical ERISC: one on Wormhole, two on Blackhole. Each router ERISC runs on the
// physical ERISC of its processor, except in Blackhole single-ERISC mode, where base firmware keeps ERISC0 and the one
// processor runs on ERISC1.
void check_arch_core_registers(const manifest::ManifestFacts& facts, const std::vector<RouterEntry>& routers) {
    const auto arch = BaseFabricFixture::arch_;
    EXPECT_EQ(facts.arch.core_registers.soft_reset.reset_masks.size(), arch == tt::ARCH::BLACKHOLE ? 2u : 1u);

    const bool single_erisc_blackhole =
        arch == tt::ARCH::BLACKHOLE && !tt::tt_metal::MetalContext::instance().rtoptions().get_enable_2_erisc_mode();
    for (const auto& entry : routers) {
        const auto& eriscs = entry.router->eriscs;
        for (size_t erisc = 0; erisc < eriscs.size(); ++erisc) {
            const bool on_riscv_1 = eriscs[erisc].processor == tt::tt_metal::DataMovementProcessor::RISCV_1;
            EXPECT_EQ(eriscs[erisc].physical_erisc, single_erisc_blackhole || on_riscv_1 ? 1u : 0u)
                << entry.path << " erisc" << erisc;
        }
    }
}

// Checks against the live fabric, in the order each fixture runs them.
const FixtureCheck k_live_checks[] = {
    {"TopLevel", check_top_level},
    {"ChipZPortRole", [](const FixtureManifest& m) { check_chip_z_port_role(m.facts); }},
    {"ChipHostRanks", [](const FixtureManifest& m) { check_chip_host_ranks(m.facts); }},
    {"RouterLink", [](const FixtureManifest& m) { check_router_link(m.facts, m.routers); }},
    {"EdgeLandingRings", [](const FixtureManifest& m) { check_edge_landing_rings(m.facts, m.routers); }},
    {"Arch", [](const FixtureManifest& m) { check_arch(m.facts); }},
    {"RouterStreamRegisters", [](const FixtureManifest& m) { check_router_stream_registers(m.routers); }},
    {"ArchCoreRegisters", [](const FixtureManifest& m) { check_arch_core_registers(m.facts, m.routers); }},
    {"RouterDiagnostics", [](const FixtureManifest& m) { check_router_diagnostics(m.routers); }},
    {"HostClears", [](const FixtureManifest& m) { check_host_clears(m.facts); }},
};

}  // namespace

std::vector<FixtureCheck> manifest_fixture_checks() {
    std::vector<FixtureCheck> checks;
    for (const manifest::ManifestCheck& check : manifest::device_free_manifest_checks()) {
        checks.push_back({fmt::format("Manifest_{}", check.name), check.run});
    }
    for (const FixtureCheck& check : k_live_checks) {
        checks.push_back({fmt::format("Manifest_{}", check.name), check.run});
    }
    return checks;
}

}  // namespace tt::tt_fabric::visualizer_tests
