// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The fields layouts: SHARED writes each distinct fields block once in field_sets and its id where the block was, and
// PER_ROUTER writes each block where it is.

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <cstddef>
#include <set>
#include <string>
#include <vector>

#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_names.hpp"

#include "../support/manifest_test_facts.hpp"

namespace tt::tt_fabric::manifest {
namespace {

using json = nlohmann::ordered_json;

// Calls f(holder) for every object under `node` whose fields is an id, in file order.
template <typename Json, typename F>
void for_each_fields_id_holder(Json& node, F&& f) {
    if (node.is_object()) {
        for (const auto& [key, value] : node.items()) {
            if (key == "fields" && value.is_string()) {
                f(node);
            } else {
                for_each_fields_id_holder(value, f);
            }
        }
    } else if (node.is_array()) {
        for (auto& element : node) {
            for_each_fields_id_holder(element, f);
        }
    }
}

// Each fields id in a SHARED manifest replaced by its block from field_sets, and field_sets dropped.
json expand_field_sets(json manifest) {
    const json field_sets = manifest.at("field_sets");
    manifest.erase("field_sets");
    for_each_fields_id_holder(
        manifest, [&](json& holder) { holder["fields"] = field_sets.at(holder.at("fields").get<std::string>()); });
    return manifest;
}

// Every fields id names a block in field_sets, every block is named, no two blocks are the same, and the blocks are
// keyed F0, F1, ... in the order they're first named.
TEST(ManifestFieldSets, SharedLayoutWritesEachDistinctBlockOnce) {
    const json manifest = make_manifest_json(make_facts_with_every_part());
    const json& field_sets = manifest.at("field_sets");
    std::vector<std::string> first_named;
    std::set<std::string> named;
    for_each_fields_id_holder(manifest, [&](const json& holder) {
        const std::string id = holder.at("fields").get<std::string>();
        EXPECT_TRUE(field_sets.contains(id)) << id << " isn't in field_sets";
        if (named.insert(id).second) {
            first_named.push_back(id);
        }
    });
    std::vector<std::string> keys;
    std::set<std::string> blocks;
    for (const auto& [key, block] : field_sets.items()) {
        keys.push_back(key);
        EXPECT_TRUE(blocks.insert(block.dump()).second) << key << " is the same as an earlier block";
    }
    std::vector<std::string> expected_keys;
    expected_keys.reserve(first_named.size());
    for (size_t index = 0; index < first_named.size(); ++index) {
        expected_keys.push_back(field_set_key(index));
    }
    EXPECT_EQ(first_named, expected_keys);
    EXPECT_EQ(keys, expected_keys);

    // Z0's two sender channels have the same fields, so they share one block.
    const json& z0_senders = manifest.at("meshes")
                                 .at(0)
                                 .at("chips")
                                 .at(0)
                                 .at("local")
                                 .at("routers")
                                 .at(1)
                                 .at("channels")
                                 .at("senders")
                                 .at(0);
    EXPECT_EQ(z0_senders.at(0).at("fields"), z0_senders.at(1).at("fields"));
}

// PER_ROUTER writes each block where it is, with no field_sets; otherwise the two layouts write the same manifest.
TEST(ManifestFieldSets, LayoutsDifferOnlyInWhereFieldsAre) {
    const auto facts = make_facts_with_every_part();
    const auto per_router = make_manifest_json(facts, FieldsLayout::PER_ROUTER);
    EXPECT_FALSE(per_router.contains("field_sets"));
    EXPECT_EQ(expand_field_sets(make_manifest_json(facts)), per_router);
}

// A fields id names a block in field_sets, and in the PER_ROUTER layout there are no ids.
TEST(ManifestFieldSets, FailsOnAFieldsIdItCannotResolve) {
    json shared = make_manifest_json(make_facts());
    router_e0(shared).at("fields") = "F9";
    expect_parse_fails_with(
        shared, R"(Fabric manifest: /meshes/0/chips/0/local/routers/0/fields is "F9", which field_sets doesn't have)");

    json per_router = make_manifest_json(make_facts(), FieldsLayout::PER_ROUTER);
    router_e0(per_router).at("fields") = "F0";
    expect_parse_fails_with(
        per_router, R"(Fabric manifest: /meshes/0/chips/0/local/routers/0/fields is "F0", not an array)");

    json block_in_place = make_manifest_json(make_facts());
    router_e0(block_in_place).at("fields") = json::object();
    expect_parse_fails_with(
        block_in_place, R"(Fabric manifest: /meshes/0/chips/0/local/routers/0/fields is {}, not a field_sets id)");
}

// Every block in field_sets is named by some fields.
TEST(ManifestFieldSets, FailsOnABlockNoFieldsName) {
    json manifest = make_manifest_json(make_facts());
    json& field_sets = manifest.at("field_sets");
    const std::string unnamed = field_set_key(field_sets.size());
    field_sets[unnamed] = field_sets.at("F0");
    expect_parse_fails_with(manifest, "Fabric manifest: /field_sets/" + unnamed + " is named by no fields");
}

}  // namespace
}  // namespace tt::tt_fabric::manifest
