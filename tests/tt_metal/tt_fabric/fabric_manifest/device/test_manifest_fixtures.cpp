// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The manifest fixtures: each brings up fabric with manifest generation on, and runs every check on the manifest it
// wrote, one test each. The device-free checks come from support/manifest_checks.hpp; the live checks here compare the
// manifest with the live fabric.

#include <gtest/gtest.h>
#include <fmt/format.h>
#include <nlohmann/json.hpp>
#include <tt_stl/overloaded.hpp>
#include <tt-metalium/mesh/multihost/distributed_context.hpp>
#include <tt-metalium/experimental/fabric/control_plane.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <optional>
#include <ostream>
#include <regex>
#include <string>
#include <string_view>
#include <utility>
#include <variant>
#include <vector>

#include "fabric_fixture.hpp"
#include "impl/context/metal_context.hpp"
#include "llrt/hal.hpp"
#include "tt_metal/fabric/builder/fabric_edge_capability.hpp"
#include "tt_metal/fabric/fabric_builder_context.hpp"
#include "tt_metal/fabric/fabric_context.hpp"
#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_files.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_names.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_paths.hpp"

#include "../support/manifest_checks.hpp"

namespace tt::tt_fabric::fabric_router_tests {
namespace {

const ControlPlane& control_plane() { return tt::tt_metal::MetalContext::instance().get_control_plane(); }

const FabricBuilderContext& builder_context() { return control_plane().get_fabric_context().get_builder_context(); }

// ============ Helpers ============

using manifest::lower_enum_name;

// The active channel ControlPlane keys as `key` on `node`, e.g. the plane-0 east channel for E0.
std::optional<chan_id_t> channel_for_key(FabricNodeId node, const manifest::RouterKey& key) {
    for (const auto& [chan, direction] : control_plane().get_active_fabric_eth_channels(node)) {
        if (direction == key.direction && control_plane().get_routing_plane_id(node, chan) == key.routing_plane) {
            return chan;
        }
    }
    return std::nullopt;
}

// ============ Fixture ============

// One router on a local chip, and the channel ControlPlane gives its key.
struct RouterEntry {
    std::string path;  // e.g. "M0/C7/E0"
    FabricNodeId node;
    chan_id_t eth_chan;
    const manifest::Router* router;
};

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

// What a fixture brought up and wrote, and what the live checks read.
struct FixtureManifest : manifest::ManifestUnderTest {
    std::filesystem::path path;
    FabricConfig fabric_config;
    // When the suite started bringing up fabric. A manifest written before it is a stale one.
    std::filesystem::file_time_type suite_start;
    std::vector<RouterEntry> routers;
};

// One check a fixture runs: the name of its test, and the function that runs it.
struct FixtureCheck {
    std::string_view name;
    std::function<void(const FixtureManifest&)> run;
};

// Names the check in gtest's output, rather than its bytes.
void PrintTo(const FixtureCheck& check, std::ostream* os) { *os << check.name; }

std::vector<FixtureCheck> every_manifest_check();

// Brings up fabric with manifest generation on, then reads this rank's manifest once for the suite, and runs one check
// per test.
template <FabricConfig kFabricConfig, FabricTensixConfig kTensixConfig = FabricTensixConfig::DISABLED>
class FabricManifestFixture : public BaseFabricFixture, public testing::WithParamInterface<FixtureCheck> {
protected:
    static void SetUpTestSuite() {
        auto& rtoptions = tt::tt_metal::MetalContext::instance().rtoptions();
        generate_manifest_before_ = rtoptions.get_generate_fabric_manifest();
        rtoptions.set_generate_fabric_manifest(true);
        suite_start_ = std::filesystem::file_time_type::clock::now();
        manifest_.reset();
        DoSetUpTestSuite(kFabricConfig, std::nullopt, kTensixConfig);
    }

    static void TearDownTestSuite() {
        DoTearDownTestSuite();
        manifest_.reset();
        tt::tt_metal::MetalContext::instance().rtoptions().set_generate_fabric_manifest(generate_manifest_before_);
    }

    void SetUp() override {
        BaseFabricFixture::SetUp();
        if (IsSkipped() || manifest_.has_value()) {
            return;
        }
        load_manifest();
    }

    // This rank's manifest, in the newest run's folder: the one this suite's fabric init just wrote.
    static void load_manifest() {
        FixtureManifest manifest;
        manifest.fabric_config = kFabricConfig;
        manifest.suite_start = suite_start_;
        const auto world = tt::tt_metal::distributed::multihost::DistributedContext::get_world_context();
        const std::string manifest_file_name = visualizer::make_manifest_file_name(
            static_cast<uint32_t>(*world->rank()), static_cast<uint32_t>(*world->size()));
        const auto run_directory = visualizer::find_latest_run_directory(
            tt::tt_metal::MetalContext::instance().rtoptions().get_logs_dir(), manifest_file_name);
        ASSERT_TRUE(run_directory.has_value()) << "no run folder holds " << manifest_file_name;
        manifest.path = *run_directory / manifest_file_name;
        std::ifstream stream(manifest.path);
        ASSERT_TRUE(stream.is_open()) << manifest.path;
        manifest.written = nlohmann::ordered_json::parse(stream);
        try {
            manifest.facts = parse_manifest_json(manifest.written);
        } catch (const std::exception& error) {
            FAIL() << "reading " << manifest.path << ": " << error.what();
        }
        // Index the routers where they'll stay, since each entry points into the facts.
        manifest_ = std::move(manifest);
        index_routers(manifest_->facts, manifest_->routers);
    }

    // Used for restoring the generate_manifest runtime arg value to its initial value after the suite.
    inline static bool generate_manifest_before_ = false;
    inline static std::filesystem::file_time_type suite_start_;
    // Read by the suite's first test, and shared by the rest.
    inline static std::optional<FixtureManifest> manifest_;
};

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
    EXPECT_EQ(facts.fabric.is_2d_routing, is_2d_fabric_config(fixture_manifest.fabric_config));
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
                control_plane(),
                entry.node,
                control_plane().eth_direction_to_routing_direction(router.key.value.direction)));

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

// The diagnostic buffers the kernel is fed are where the builder's buffer map puts them, and the router records a
// channel trimming capture exactly when the builder allocated one. notify_worker_src is where the builder's config puts
// it.
void check_router_diagnostics(const std::vector<RouterEntry>& routers) {
    const auto& context = builder_context();
    const auto buffers = context.get_telemetry_and_metadata_buffer_map();
    const auto notify_address = context.get_fabric_router_config().notify_worker_of_read_counter_update_src_address;
    const bool capture = buffers.channel_trimming_capture.is_enabled();
    for (const auto& entry : routers) {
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
    using manifest::ArchArea;
    const auto& hal = tt::tt_metal::MetalContext::instance().hal();
    const auto& areas = facts.arch.l1_areas;
    const bool is_blackhole = BaseFabricFixture::arch_ == tt::ARCH::BLACKHOLE;
    for (const ArchArea area :
         {ArchArea::BASE_FW_PORT_STATUS,
          ArchArea::BASE_FW_TRAIN_STATUS,
          ArchArea::BASE_FW_RETRAIN_COUNT,
          ArchArea::BASE_FW_RX_LINK_UP,
          ArchArea::BASE_FW_POSTCODE}) {
        EXPECT_EQ(areas.get(area).has_value(), is_blackhole) << lower_enum_name(area);
    }
    const uint32_t base_fw_heartbeat = hal.get_eth_fw_mailbox_val(tt::tt_metal::FWMailboxMsg::HEARTBEAT);
    if (base_fw_heartbeat != 0) {
        ASSERT_TRUE(areas.get(ArchArea::HEARTBEAT).has_value());
        EXPECT_EQ(areas.get(ArchArea::HEARTBEAT)->address, base_fw_heartbeat);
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
        for (const auto& senders : router.channels.senders) {
            for (const auto& sender : senders) {
                expect_in_register_space(sender.fields);
            }
        }
        for (const auto& receivers : router.channels.receivers) {
            for (const auto& receiver : receivers) {
                expect_in_register_space(receiver.fields);
            }
        }
        for (const auto& edges : router.intra_chip_downstream_edges) {
            for (const auto& edge : edges) {
                expect_in_register_space(edge.fields);
            }
        }
        EXPECT_GT(num_streams, 0u);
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
    {"Arch", [](const FixtureManifest& m) { check_arch(m.facts); }},
    {"RouterStreamRegisters", [](const FixtureManifest& m) { check_router_stream_registers(m.routers); }},
    {"ArchCoreRegisters", [](const FixtureManifest& m) { check_arch_core_registers(m.facts, m.routers); }},
    {"RouterDiagnostics", [](const FixtureManifest& m) { check_router_diagnostics(m.routers); }},
    {"HostClears", [](const FixtureManifest& m) { check_host_clears(m.facts); }},
};

// Every check a fixture runs: the device-free ones, then the live ones.
std::vector<FixtureCheck> every_manifest_check() {
    std::vector<FixtureCheck> checks;
    for (const manifest::ManifestCheck& check : manifest::device_free_manifest_checks()) {
        checks.push_back({check.name, check.run});
    }
    checks.insert(checks.end(), std::begin(k_live_checks), std::end(k_live_checks));
    return checks;
}

}  // namespace

// ============ Tests ============

// A fixture that runs every check, one test each, named by the check: e.g. Manifest1DFixture.Checks/RouterLink.
#define MANIFEST_FIXTURE(Name, ...)                                                                    \
    using Name = FabricManifestFixture<__VA_ARGS__>;                                                   \
    TEST_P(Name, Checks) { GetParam().run(*manifest_); }                                               \
    INSTANTIATE_TEST_SUITE_P(, Name, testing::ValuesIn(every_manifest_check()), [](const auto& info) { \
        return std::string(info.param.name);                                                           \
    })

MANIFEST_FIXTURE(Manifest1DFixture, FabricConfig::FABRIC_1D);
MANIFEST_FIXTURE(Manifest2DFixture, FabricConfig::FABRIC_2D);
MANIFEST_FIXTURE(ManifestTorusXFixture, FabricConfig::FABRIC_2D_TORUS_X);
MANIFEST_FIXTURE(ManifestTorusYFixture, FabricConfig::FABRIC_2D_TORUS_Y);
MANIFEST_FIXTURE(ManifestTorusXYFixture, FabricConfig::FABRIC_2D_TORUS_XY);
MANIFEST_FIXTURE(ManifestMuxFixture, FabricConfig::FABRIC_2D, FabricTensixConfig::MUX);

}  // namespace tt::tt_fabric::fabric_router_tests
