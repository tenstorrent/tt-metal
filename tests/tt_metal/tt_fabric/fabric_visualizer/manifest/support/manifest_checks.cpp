// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "manifest_checks.hpp"

#include <gtest/gtest.h>
#include <fmt/format.h>

#include <algorithm>
#include <cstddef>
#include <optional>
#include <string>
#include <type_traits>

#include "tt_metal/fabric/debug/visualizer/common/fabric_visualizer_names.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_names.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_paths.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_regions.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_serialize.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_type_registry.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_validate.hpp"

namespace tt::tt_fabric::manifest {
namespace {

using json = nlohmann::ordered_json;

void expect_same_manifest(const json& expected, const json& actual) {
    EXPECT_TRUE(actual == expected) << describe_manifest_diff(expected, actual);
}

// Reading what the fixture wrote and writing it again gives back the same JSON, and the facts read round trip.
void check_round_trip(const ManifestUnderTest& manifest) {
    expect_same_manifest(manifest.written, make_manifest_json(manifest.facts));
    expect_round_trips(manifest.facts);
}

// Whether `part` is stored inside `whole`'s own bytes, as a member or a member's member is.
template <typename Whole>
bool lies_within(const void* part, const Whole& whole) {
    const auto* begin = reinterpret_cast<const std::byte*>(&whole);
    const auto* address = static_cast<const std::byte*>(part);
    return address >= begin && address < begin + sizeof(Whole);
}

// `region`, which the walk gave at `path` below `router`, is a member of what the path's parts name: the fields of the
// ERISC find_region_path_erisc gives, of the channel, edge, or VC that find_region_path_* gives, or else of the router
// itself.
template <typename Region>
void expect_path_names_owner(const Router& router, std::string_view path, const Region& region) {
    const std::optional<RegionPathChannel> channel = find_region_path_channel(path);
    const std::optional<RegionPathEdge> edge = find_region_path_edge(path);
    const std::optional<uint32_t> vc = find_region_path_vc(path);
    const std::optional<uint32_t> erisc = find_region_path_erisc(path);
    ASSERT_FALSE(channel.has_value() && edge.has_value());

    // Checks the region against `owner`, a router, VC, channel, or edge, whose fields the ERISC indexes.
    const auto expect_member_of = [&](const auto& owner) {
        if (!erisc.has_value()) {
            EXPECT_TRUE(lies_within(&region, owner)) << "isn't a member of what its path names";
            return;
        }
        ASSERT_LT(*erisc, owner.fields.size()) << "names an ERISC its owner has no fields for";
        EXPECT_TRUE(lies_within(&region, owner.fields[*erisc])) << "isn't a member of its ERISC's fields";
    };
    if (channel.has_value()) {
        ASSERT_LT(channel->vc, router.vcs.size());
        const RouterVc& router_vc = router.vcs[channel->vc];
        if (channel->is_receiver) {
            ASSERT_LT(channel->channel, router_vc.receivers.size());
            expect_member_of(router_vc.receivers[channel->channel]);
        } else {
            ASSERT_LT(channel->channel, router_vc.senders.size());
            expect_member_of(router_vc.senders[channel->channel]);
        }
        EXPECT_TRUE(path.starts_with(format_channel_region_path(*channel) + "/"));
    } else if (edge.has_value()) {
        ASSERT_LT(edge->vc, router.vcs.size());
        const auto& edges = router.vcs[edge->vc].intra_chip_downstream_edges;
        const auto found = std::ranges::find_if(
            edges, [&](const DownstreamEdge& candidate) { return candidate.number == edge->number; });
        ASSERT_NE(found, edges.end()) << "names an edge the router doesn't have";
        expect_member_of(*found);
        EXPECT_TRUE(path.starts_with(format_edge_region_path(*edge) + "/"));
    } else if (vc.has_value()) {
        ASSERT_LT(*vc, router.vcs.size());
        expect_member_of(router.vcs[*vc]);
        EXPECT_TRUE(path.starts_with(format_vc_region_path(*vc) + "/"));
    } else {
        expect_member_of(router);
    }
}

// Resolves `path` (e.g. "vcs/vc0/senders/ch0/ring_buffer" or "fields/erisc0/edm_status") inside a router's manifest
// JSON object.
const json* find_router_region_json(const json& router_json, std::string_view path) {
    const std::optional<RegionPathChannel> channel = find_region_path_channel(path);
    const std::optional<RegionPathEdge> edge = find_region_path_edge(path);
    const std::optional<uint32_t> vc = find_region_path_vc(path);
    const std::optional<uint32_t> erisc = find_region_path_erisc(path);
    const json* owner = &router_json;
    if (channel.has_value()) {
        const auto& vcs = router_json.at("vcs");
        if (channel->vc >= vcs.size()) {
            return nullptr;
        }
        const auto& channels = vcs[channel->vc].at(channel->is_receiver ? "receivers" : "senders");
        if (channel->channel >= channels.size()) {
            return nullptr;
        }
        owner = &channels[channel->channel];
    } else if (edge.has_value()) {
        const auto& vcs = router_json.at("vcs");
        if (edge->vc >= vcs.size()) {
            return nullptr;
        }
        const json* found = nullptr;
        for (const auto& candidate : vcs[edge->vc].at("intra_chip_downstream_edges")) {
            if (candidate.at("number") == edge->number) {
                found = &candidate;
                break;
            }
        }
        if (found == nullptr) {
            return nullptr;
        }
        owner = found;
    } else if (vc.has_value()) {
        const auto& vcs = router_json.at("vcs");
        if (*vc >= vcs.size()) {
            return nullptr;
        }
        owner = &vcs[*vc];
    }
    if (erisc.has_value()) {
        const size_t last_slash = path.rfind('/');
        if (last_slash == std::string_view::npos || *erisc >= owner->at("fields").size()) {
            return nullptr;
        }
        const std::string member(path.substr(last_slash + 1));
        const auto& fields_json = owner->at("fields").at(*erisc);
        return fields_json.contains(member) ? &fields_json.at(member) : nullptr;
    }
    if (path.ends_with("/ring_buffer")) {
        return owner->contains("ring_buffer") ? &owner->at("ring_buffer") : nullptr;
    }
    constexpr std::string_view k_credit_prefix = "credit_counters/";
    if (path.starts_with(k_credit_prefix)) {
        const std::string counter_key(path.substr(k_credit_prefix.size()));
        const auto& counters = owner->at("credit_counters");
        return counters.contains(counter_key) ? &counters.at(counter_key) : nullptr;
    }
    const std::string key(path);
    return owner->contains(key) ? &owner->at(key) : nullptr;
}

template <typename Region>
void expect_region_matches(const json* region_json, std::string_view trace, const Region& region) {
    SCOPED_TRACE(std::string(trace));
    ASSERT_NE(region_json, nullptr) << "isn't in the manifest JSON";
    EXPECT_EQ(region_json->at("address"), region.address);
    EXPECT_EQ(region_json->at("type"), region.type);
    if constexpr (is_l1_at_v<Region> || is_stream_reg_v<Region>) {
        EXPECT_EQ(region.type, get_manifest_type_name<typename Region::value_type>());
    } else {
        static_assert(is_ring_buffer_v<Region>, "the walk gives only typed regions and ring buffers");
        EXPECT_TRUE(trace.ends_with("/ring_buffer")) << "only a ring buffer comes as a RingBuffer";
    }
}

constexpr ManifestCheck k_device_free_checks[] = {
    {"RoundTrip", check_round_trip},
    {"Valid", [](const ManifestUnderTest& manifest) { expect_valid(manifest.facts); }},
    {"RegionPaths", [](const ManifestUnderTest& manifest) { expect_region_paths_hold(manifest.facts); }},
};

}  // namespace

std::string describe_manifest_diff(const json& expected, const json& actual) {
    constexpr size_t k_max_operations = 20;
    const json patch = json::diff(expected, actual);
    std::string out = fmt::format("{} differences", patch.size());
    for (size_t index = 0; index < std::min(patch.size(), k_max_operations); ++index) {
        std::string operation = patch[index].dump();
        if (operation.size() > 300) {
            operation.resize(300);
            operation += "...";
        }
        out += "\n  " + operation;
    }
    return out;
}

void expect_valid(const ManifestFacts& facts) {
    for (const ManifestViolation& violation : validate_manifest(facts)) {
        ADD_FAILURE() << violation.path << ": " << violation.message;
    }
}

void expect_round_trips(const ManifestFacts& facts) {
    const json written = make_manifest_json(facts);
    expect_same_manifest(written, make_manifest_json(parse_manifest_json(written)));
}

void expect_region_paths_hold(const ManifestFacts& facts) {
    const json manifest_json = make_manifest_json(facts);
    for (size_t mi = 0; mi < facts.meshes.size(); ++mi) {
        const Mesh& mesh = facts.meshes[mi];
        for (size_t ci = 0; ci < mesh.chips.size(); ++ci) {
            const Chip& chip = mesh.chips[ci];
            if (!chip.local.has_value()) {
                continue;
            }
            for (size_t ri = 0; ri < chip.local->routers.size(); ++ri) {
                const Router& router = chip.local->routers[ri];
                const json& router_json =
                    manifest_json.at("meshes").at(mi).at("chips").at(ci).at("local").at("routers").at(ri);
                const std::string router_pointer =
                    router_node_pointer({.node = get_fabric_node_id(mesh, chip), .key = router.key});
                for_each_router_region(router, [&](std::string_view path, const auto& region) {
                    const std::string trace = fmt::format("{}/{}", router_pointer, path);
                    expect_region_matches(find_router_region_json(router_json, path), trace, region);
                    SCOPED_TRACE(trace);
                    expect_path_names_owner(router, path, region);
                });
            }
        }
    }
    for_each_arch_area(facts.arch, [&](std::string_view name, const auto& area) {
        const std::string key(name);
        const auto& areas_json = manifest_json.at("arch").at("l1_areas");
        const json* area_json = areas_json.contains(key) ? &areas_json.at(key) : nullptr;
        expect_region_matches(area_json, fmt::format("/arch/l1_areas/{}", name), area);
    });
}

std::span<const ManifestCheck> device_free_manifest_checks() { return k_device_free_checks; }

}  // namespace tt::tt_fabric::manifest
