// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Interpreters that need more than their value: each reads what it needs from the value's context, built as the walk
// builds it, against the manifest's hand-built facts. No device.

#include <gtest/gtest.h>

#include <array>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_interpret.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_mesh_geometry.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_paths.hpp"

#include "../../manifest/support/manifest_test_facts.hpp"

namespace tt::tt_fabric::decode {
namespace {

// make_facts' rank: router E0 on M0/C0, a 1D run whose header is LowLatencyPacketHeaderT<0>.
class DecodeInterpretTest : public ::testing::Test {
protected:
    // The context of element `element_index` of E0's region at `path`. The facts must not change after the first
    // call, which builds the mesh geometry from them.
    ValueContext make_context(std::string_view path, uint32_t element_index = 0) {
        if (!geometry_.has_value()) {
            geometry_.emplace(facts_);
            rank_.emplace(RankContext{.facts = facts_, .geometry = *geometry_});
        }
        return ValueContext{
            .rank = *rank_,
            .mesh = facts_.meshes.at(0),
            .router = get_router(),
            .router_ref = router_ref_,
            .path = path,
            .element_index = element_index};
    }

    manifest::Router& get_router() { return manifest::get_router(facts_, "M0/C0/E0"); }

    const manifest::RouterRef router_ref_{
        .node = FabricNodeId(MeshId{0}, 0), .key = {.direction = eth_chan_directions::EAST}};

    manifest::ManifestFacts facts_ = manifest::make_facts();
    std::optional<MeshGeometry> geometry_;
    std::optional<RankContext> rank_;
};

// A header never written: all zero bytes, as decode reads a slot. The header has no default constructor.
LowLatencyPacketHeaderT<0> make_unwritten_header() {
    return std::bit_cast<LowLatencyPacketHeaderT<0>>(std::array<std::byte, sizeof(LowLatencyPacketHeaderT<0>)>{});
}

// A 1D header that writes on the first router that reads it.
LowLatencyPacketHeaderT<0> make_write_here_header() {
    LowLatencyPacketHeaderT<0> header = make_unwritten_header();
    header.payload_size_bytes = 16;
    header.routing_fields.value = RoutingFieldsConstants::LowLatency::WRITE_ONLY;
    return header;
}

TEST_F(DecodeInterpretTest, CodeProfilingTimerEnabledByItsPathsErisc) {
    get_router().fields.at(0).code_profiling_timers = 0b10;
    const std::string path = manifest::format_fields_member_region_path("", 0, "code_profiling");
    const CodeProfilingTimerResult result{};

    EXPECT_EQ(Interpreter<CodeProfilingTimerResult>::make_json(result, make_context(path, 1)).at("enabled"), true);
    EXPECT_EQ(Interpreter<CodeProfilingTimerResult>::make_json(result, make_context(path, 0)).at("enabled"), false);
}

TEST_F(DecodeInterpretTest, CodeProfilingTimerOutsideAnEriscsFieldsHasNoEnabled) {
    get_router().fields.at(0).code_profiling_timers = 0b1;
    const json out =
        Interpreter<CodeProfilingTimerResult>::make_json(CodeProfilingTimerResult{}, make_context("leftover_l1"));

    EXPECT_FALSE(out.contains("enabled"));
    EXPECT_TRUE(out.contains("timer"));
}

TEST_F(DecodeInterpretTest, ReceiverSlotsPathStartsAtItsOwnRouter) {
    const std::string path =
        manifest::format_channel_region_path({.is_receiver = true, .vc = 0, .channel = 0}) + "/ring_buffer";
    const json out = Interpreter<LowLatencyPacketHeaderT<0>>::make_json(make_write_here_header(), make_context(path));

    const json& nodes = out.at("path");
    ASSERT_TRUE(nodes.is_array());
    ASSERT_EQ(nodes.size(), 1u);
    EXPECT_EQ(nodes[0].at("router"), "M0/C0/E0");
    EXPECT_EQ(nodes[0].at("vc"), 0);
    EXPECT_EQ(nodes[0].at("delivers"), true);
}

TEST_F(DecodeInterpretTest, SlotOutsideAChannelHasNoPath) {
    const json out =
        Interpreter<LowLatencyPacketHeaderT<0>>::make_json(make_write_here_header(), make_context("leftover_l1"));

    EXPECT_TRUE(out.at("path").is_null());
    EXPECT_FALSE(out.at("route").is_null());
}

TEST_F(DecodeInterpretTest, UnwrittenSlotIsNull) {
    const LowLatencyPacketHeaderT<0> header = make_unwritten_header();
    const std::string path =
        manifest::format_channel_region_path({.is_receiver = true, .vc = 0, .channel = 0}) + "/ring_buffer";

    EXPECT_TRUE(Interpreter<LowLatencyPacketHeaderT<0>>::make_json(header, make_context(path)).is_null());
}

TEST_F(DecodeInterpretTest, RouterMeshIsFoundByItsRef) {
    EXPECT_EQ(&get_router_mesh(facts_, router_ref_), &facts_.meshes.at(0));
}

}  // namespace
}  // namespace tt::tt_fabric::decode
