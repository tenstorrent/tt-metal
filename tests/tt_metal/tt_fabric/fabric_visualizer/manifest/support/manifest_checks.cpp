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

#include "../../common/support/serialize_checks.hpp"

namespace tt::tt_fabric::manifest {
namespace {

using json = nlohmann::ordered_json;

void expect_same_manifest(const json& expected, const json& actual) {
    EXPECT_TRUE(actual == expected) << describe_manifest_diff(expected, actual);
}

// Reading what the fixture wrote and writing it again gives back the same JSON, and the facts read round trip.
void check_round_trip(const ManifestUnderTest& manifest) {
    expect_same_manifest(manifest.written, make_manifest_json(manifest.facts, FieldsLayout::SHARED));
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
// ERISC find_region_path_erisc gives, of the channel or edge find_region_path_channel or find_region_path_edge gives,
// or else of the router itself.
template <typename Region>
void expect_path_names_owner(const Router& router, std::string_view path, const Region& region) {
    const std::optional<RegionPathChannel> channel = find_region_path_channel(path);
    const std::optional<RegionPathEdge> edge = find_region_path_edge(path);
    const std::optional<uint32_t> erisc = find_region_path_erisc(path);
    ASSERT_FALSE(channel.has_value() && edge.has_value());

    // Checks the region against `owner`, a router, channel or edge, whose fields the ERISC indexes.
    const auto expect_member_of = [&](const auto& owner) {
        if (!erisc.has_value()) {
            EXPECT_TRUE(lies_within(&region, owner)) << "isn't a member of what its path names";
            return;
        }
        ASSERT_LT(*erisc, owner.fields.size()) << "names an ERISC its owner has no fields for";
        EXPECT_TRUE(lies_within(&region, owner.fields[*erisc])) << "isn't a member of its ERISC's fields";
    };
    // Checks the region against the channel the path names, among `by_vc`, the router's senders or receivers.
    const auto expect_member_of_channel = [&](const auto& by_vc) {
        ASSERT_LT(channel->vc, by_vc.size());
        ASSERT_LT(channel->channel, by_vc[channel->vc].size());
        expect_member_of(by_vc[channel->vc][channel->channel]);
    };
    if (channel.has_value()) {
        if (channel->is_receiver) {
            expect_member_of_channel(router.channels.receivers);
        } else {
            expect_member_of_channel(router.channels.senders);
        }
        EXPECT_TRUE(path.starts_with(format_channel_region_path(*channel) + "/"));
    } else if (edge.has_value()) {
        ASSERT_LT(edge->vc, router.intra_chip_downstream_edges.size());
        const auto& edges = router.intra_chip_downstream_edges[edge->vc];
        const auto found = std::ranges::find_if(
            edges, [&](const DownstreamEdge& candidate) { return candidate.number.value == edge->number; });
        ASSERT_NE(found, edges.end()) << "names an edge the router doesn't have";
        expect_member_of(*found);
        EXPECT_TRUE(path.starts_with(format_edge_region_path(*edge) + "/"));
    } else {
        expect_member_of(router);
    }
}

// `region` is at `pointer` in `manifest_json`, with its address and type, and comes as the model types it.
template <typename Region>
void expect_region_at(const json& manifest_json, const std::string& pointer, const Region& region) {
    SCOPED_TRACE(pointer);
    const json::json_pointer at(pointer);
    ASSERT_TRUE(manifest_json.contains(at)) << "isn't in the PER_ROUTER JSON";
    EXPECT_EQ(manifest_json.at(at).at("address"), region.address);
    EXPECT_EQ(manifest_json.at(at).at("type"), region.type);
    if constexpr (is_l1_at_v<Region> || is_stream_reg_v<Region>) {
        EXPECT_EQ(region.type, get_manifest_type_name<typename Region::value_type>());
    } else {
        static_assert(is_ring_buffer_v<Region>, "the walk gives only typed regions and ring buffers");
        EXPECT_TRUE(pointer.ends_with("/ring_buffer")) << "only a ring buffer comes as a RingBuffer";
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
    // What's written matches what describe says is written: this covers each of the manifest's serializers.
    visualizer::serialize_checks::expect_written_as_described(facts);
    for (const FieldsLayout layout : {FieldsLayout::SHARED, FieldsLayout::PER_ROUTER}) {
        SCOPED_TRACE(visualizer::lower_enum_name(layout));
        const json written = make_manifest_json(facts, layout);
        expect_same_manifest(written, make_manifest_json(parse_manifest_json(written), layout));
    }
    // Either layout reads into the same facts.
    expect_same_manifest(
        make_manifest_json(facts, FieldsLayout::PER_ROUTER),
        make_manifest_json(parse_manifest_json(make_manifest_json(facts)), FieldsLayout::PER_ROUTER));
}

void expect_region_paths_hold(const ManifestFacts& facts) {
    const json manifest_json = make_manifest_json(facts, FieldsLayout::PER_ROUTER);
    for (const Mesh& mesh : facts.meshes) {
        for (const Chip& chip : mesh.chips) {
            if (!chip.local.has_value()) {
                continue;
            }
            for (const Router& router : chip.local->routers) {
                const std::string router_pointer =
                    router_node_pointer({.node = get_fabric_node_id(mesh, chip), .key = router.key.value});
                for_each_router_region(router, [&](std::string_view path, const auto& region) {
                    const std::string pointer = fmt::format("{}/{}", router_pointer, path);
                    expect_region_at(manifest_json, pointer, region);
                    SCOPED_TRACE(pointer);
                    expect_path_names_owner(router, path, region);
                });
            }
        }
    }
    for_each_arch_area(facts.arch, [&](std::string_view name, const auto& area) {
        expect_region_at(manifest_json, fmt::format("/arch/l1_areas/{}", name), area);
    });
}

std::span<const ManifestCheck> device_free_manifest_checks() { return k_device_free_checks; }

}  // namespace tt::tt_fabric::manifest
