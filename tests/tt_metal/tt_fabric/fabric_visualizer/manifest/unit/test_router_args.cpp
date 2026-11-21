// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// RouterArgs and its check that every kernel input is read or unrecorded, over hand-built kernel inputs. No device.

#include <gtest/gtest.h>

#include <cstdint>
#include <exception>
#include <initializer_list>
#include <map>
#include <optional>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_fields.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_kernel_inputs.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_runtime_args.hpp"

namespace tt::tt_fabric::manifest {
namespace {

KernelInputs make_erisc_inputs(
    std::unordered_map<std::string, uint32_t> named_compile_args, std::map<std::string, std::string> defines = {}) {
    return {
        .processor = tt::tt_metal::DataMovementProcessor::RISCV_0,
        .noc = tt::tt_metal::NOC::NOC_0,
        .opt_level = tt::tt_metal::KernelBuildOptLevel::O3,
        .compile_args = {},
        .named_compile_args = std::move(named_compile_args),
        .defines = std::move(defines),
        .runtime_args = {}};
}

TEST(ManifestRouterArgs, RouterArgFailsWhenEriscsDisagree) {
    const std::vector<KernelInputs> kernel_inputs_by_erisc = {
        make_erisc_inputs({{"CHANNEL_BUFFER_SIZE", 4096}}), make_erisc_inputs({{"CHANNEL_BUFFER_SIZE", 2048}})};
    RouterArgs args(kernel_inputs_by_erisc);

    EXPECT_EQ(args.read_erisc_arg(1, "CHANNEL_BUFFER_SIZE"), 2048);
    EXPECT_THROW(args.read_router_arg("CHANNEL_BUFFER_SIZE"), std::exception);
}

TEST(ManifestRouterArgs, ReadFailsWhenTheEriscWasNotGivenIt) {
    // ERISC 0 given CHANNEL_BUFFER_SIZE, ERISC 1 has no args.
    const std::vector<KernelInputs> kernel_inputs_by_erisc = {
        make_erisc_inputs({{"CHANNEL_BUFFER_SIZE", 4096}}), make_erisc_inputs({})};
    RouterArgs args(kernel_inputs_by_erisc);

    EXPECT_EQ(args.read_erisc_arg(0, "CHANNEL_BUFFER_SIZE"), 4096);
    EXPECT_THROW(args.read_erisc_arg(1, "CHANNEL_BUFFER_SIZE"), std::exception);
    EXPECT_THROW(args.read_erisc_arg(2, "CHANNEL_BUFFER_SIZE"), std::exception);
}

// A gated argument must be fed exactly when its gate is on.
TEST(ManifestRouterArgs, GatedReadChecksTheGateBothWays) {
    const std::vector<KernelInputs> kernel_inputs_by_erisc = {
        make_erisc_inputs({{"MESH_X_SIZE", 4}}), make_erisc_inputs({})};
    RouterArgs args(kernel_inputs_by_erisc);

    EXPECT_EQ(args.read_gated_erisc_arg(0, "MESH_X_SIZE", {"IS_2D_FABRIC", true}), 4);
    EXPECT_EQ(args.read_gated_erisc_arg(1, "MESH_X_SIZE", {"IS_2D_FABRIC", false}), std::nullopt);
    // Gate on, not fed.
    EXPECT_THROW(args.read_gated_erisc_arg(1, "MESH_X_SIZE", {"IS_2D_FABRIC", true}), std::exception);
    // Gate off, fed.
    EXPECT_THROW(args.read_gated_erisc_arg(0, "MESH_X_SIZE", {"IS_2D_FABRIC", false}), std::exception);
}

TEST(ManifestRouterArgs, ServicingComesFromTheServicedFlags) {
    const std::vector<KernelInputs> kernel_inputs_by_erisc = {
        make_erisc_inputs({{"IS_SENDER_CHANNEL_3_SERVICED", 1}, {"IS_RECEIVER_CHANNEL_0_SERVICED", 1}}),
        make_erisc_inputs({{"IS_SENDER_CHANNEL_3_SERVICED", 0}, {"IS_RECEIVER_CHANNEL_0_SERVICED", 1}})};
    RouterArgs args(kernel_inputs_by_erisc);

    EXPECT_EQ(args.find_eriscs_servicing_sender(3), std::vector<uint32_t>{0});
    EXPECT_EQ(args.find_eriscs_servicing_receiver(0), (std::vector<uint32_t>{0, 1}));
}

TEST(ManifestRouterArgs, DefineFailsWhenEriscsDisagree) {
    const std::vector<KernelInputs> both = {
        make_erisc_inputs({}, {{"FABRIC_2D_VC1_SERVICED", ""}}),
        make_erisc_inputs({}, {{"FABRIC_2D_VC1_SERVICED", ""}})};
    EXPECT_TRUE(RouterArgs(both).has_define("FABRIC_2D_VC1_SERVICED"));
    EXPECT_FALSE(RouterArgs(both).has_define("FABRIC_2D_VC2_SERVICED"));

    const std::vector<KernelInputs> one = {
        make_erisc_inputs({}, {{"FABRIC_2D_VC1_SERVICED", ""}}), make_erisc_inputs({})};
    EXPECT_THROW(RouterArgs(one).has_define("FABRIC_2D_VC1_SERVICED"), std::exception);
}

TEST(ManifestRouterArgs, MatchesArgPattern) {
    EXPECT_TRUE(matches_arg_pattern("SENDER_CH_{}_IS_INJECTION", "SENDER_CH_7_IS_INJECTION"));
    EXPECT_TRUE(matches_arg_pattern("SENDER_CH_{}_IS_INJECTION", "SENDER_CH_12_IS_INJECTION"));
    EXPECT_TRUE(matches_arg_pattern(
        "VC{}_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_{}_STREAM_ID", "VC1_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_3_STREAM_ID"));
    EXPECT_TRUE(matches_arg_pattern("VC2_CROSSOVER_TO_VC1", "VC2_CROSSOVER_TO_VC1"));
    EXPECT_FALSE(matches_arg_pattern("SENDER_CH_{}_IS_INJECTION", "SENDER_CH_IS_INJECTION"));
    EXPECT_FALSE(matches_arg_pattern("SENDER_CH_{}_IS_INJECTIONS", "SENDER_CH_7_IS_INJECTION"));
    EXPECT_FALSE(matches_arg_pattern("SENDER_CH_{}_IS_INJECTION", "SENDER_CH_7"));

    // Digits in a pattern match only themselves.
    EXPECT_FALSE(matches_arg_pattern("SENDER_CH_12_IS_INJECTION", "SENDER_CH_7_IS_INJECTION"));
    EXPECT_FALSE(matches_arg_pattern("SENDER_CH_1_IS_INJECTION", "SENDER_CH_12_IS_INJECTION"));
    EXPECT_FALSE(matches_arg_pattern("VC1_CROSSOVER_TO_VC2", "VC2_CROSSOVER_TO_VC1"));
    EXPECT_FALSE(matches_arg_pattern("ENABLE_SPEEDY_VC0", "ENABLE_SPEEDY_VC1"));
    EXPECT_FALSE(matches_arg_pattern("VC0_RECEIVER_FREE_SLOTS_STREAM_ID", "VC2_RECEIVER_FREE_SLOTS_STREAM_ID"));
    EXPECT_FALSE(matches_arg_pattern("IS_2D_FABRIC", "IS_3D_FABRIC"));
    EXPECT_FALSE(matches_arg_pattern("OPEN_DOWNSTREAM_VC0_CONNECTIONS", "OPEN_DOWNSTREAM_VC2_CONNECTIONS"));

    // A {} in a name, as when one pattern is checked against another, matches a {} in the pattern.
    EXPECT_TRUE(matches_arg_pattern("VC{}_USES_COUNTER_CREDITS", "VC{}_USES_COUNTER_CREDITS"));
    EXPECT_FALSE(matches_arg_pattern("VC0_USES_COUNTER_CREDITS", "VC{}_USES_COUNTER_CREDITS"));
    EXPECT_TRUE(arg_patterns_overlap("VC0_USES_COUNTER_CREDITS", "VC{}_USES_COUNTER_CREDITS"));
    EXPECT_FALSE(arg_patterns_overlap("VC0_USES_COUNTER_CREDITS", "VC1_USES_COUNTER_CREDITS"));
}

// A router's inputs pass when each is read or listed as unrecorded, and fail on one that is neither.
TEST(ManifestRouterArgs, FailsOnUnclaimedInputs) {
    const std::vector<KernelInputs> kernel_inputs_by_erisc = {make_erisc_inputs(
        {{"NUM_ACTIVE_ERISCS", 1}, {"SENDER_CH_7_IS_INJECTION", 0}, {"MAX_NUM_VCS", 3}, {"LINK_SYNC_ROLE", 0}},
        {{"FABRIC_2D", ""}, {"FABRIC_2D_VC1_SERVICED", ""}})};
    const auto read_all = [](RouterArgs& args) {
        args.read_router_arg("NUM_ACTIVE_ERISCS");
        args.read_router_arg("SENDER_CH_7_IS_INJECTION");
        args.has_define("FABRIC_2D_VC1_SERVICED");
    };

    RouterArgs read(kernel_inputs_by_erisc);
    read_all(read);
    EXPECT_NO_THROW(read.fail_on_unclaimed());

    // Fed, but neither read nor unrecorded.
    RouterArgs unread_arg(kernel_inputs_by_erisc);
    unread_arg.read_router_arg("NUM_ACTIVE_ERISCS");
    unread_arg.has_define("FABRIC_2D_VC1_SERVICED");
    EXPECT_THROW(unread_arg.fail_on_unclaimed(), std::exception);

    RouterArgs unread_define(kernel_inputs_by_erisc);
    unread_define.read_router_arg("NUM_ACTIVE_ERISCS");
    unread_define.read_router_arg("SENDER_CH_7_IS_INJECTION");
    EXPECT_THROW(unread_define.fail_on_unclaimed(), std::exception);

    // Read, though listed as unrecorded.
    RouterArgs read_unrecorded(kernel_inputs_by_erisc);
    read_all(read_unrecorded);
    read_unrecorded.read_router_arg("MAX_NUM_VCS");
    EXPECT_THROW(read_unrecorded.fail_on_unclaimed(), std::exception);

    // A gated argument not fed claims nothing, and one fed but not read fails.
    auto with_gated = kernel_inputs_by_erisc;
    with_gated.front().named_compile_args["MESH_X_SIZE"] = 4;
    RouterArgs gated_unread(with_gated);
    read_all(gated_unread);
    EXPECT_THROW(gated_unread.fail_on_unclaimed(), std::exception);
    gated_unread.read_gated_erisc_arg(0, "MESH_X_SIZE", {"IS_2D_FABRIC", true});
    EXPECT_NO_THROW(gated_unread.fail_on_unclaimed());
}

// An argument fed for a VC the router doesn't have is accounted for once claimed as padding. Which arguments are
// padding is claim_router_padding's (test_padding.cpp).
TEST(ManifestRouterArgs, PaddingIsClaimedWithoutReading) {
    const std::vector<KernelInputs> kernel_inputs_by_erisc = {
        make_erisc_inputs({{"ENABLE_FIRST_LEVEL_ACK_VC0", 1}, {"ENABLE_FIRST_LEVEL_ACK_VC1", 0}}),
        make_erisc_inputs({{"ENABLE_FIRST_LEVEL_ACK_VC0", 1}, {"ENABLE_FIRST_LEVEL_ACK_VC1", 0}})};
    RouterArgs args(kernel_inputs_by_erisc);
    args.read_router_arg("ENABLE_FIRST_LEVEL_ACK_VC0");
    // We didn't read the VC1 arg and didn't claim padding so we should fail on unclaimed
    EXPECT_THROW(args.fail_on_unclaimed(), std::exception);

    // We read the VC1 arg and claimed padding so we should pass on unclaimed
    args.claim_padding("ENABLE_FIRST_LEVEL_ACK_VC1");
    EXPECT_NO_THROW(args.fail_on_unclaimed());
}

// The compile-time args that size the runtime-arg walk: `max_sender_channels` sender channels' worth of semaphores,
// `downstreams_vc0` downstreams on VC0 and one on each other VC, VC1's block when `has_vc1`, VC2's when `vc2_forwards`,
// the relay block when `udm_mode`, and the downstreams' producer cursors when `software_credits`.
struct RuntimeArgShape {
    uint32_t max_sender_channels = 2;
    uint32_t downstreams_vc0 = 1;
    bool has_vc1 = false;
    bool vc2_forwards = false;
    bool udm_mode = false;
    bool software_credits = false;
    RouterRoles roles{};
};

KernelInputs make_runtime_args_inputs(RuntimeArgShape shape, std::vector<uint32_t> runtime_args) {
    constexpr uint32_t k_max_receiver_channels = 2;
    std::unordered_map<std::string, uint32_t> named_args = {
        {"MAX_NUM_SENDER_CHANNELS", shape.max_sender_channels},
        {"MAX_NUM_RECEIVER_CHANNELS", k_max_receiver_channels},
        {"NUM_DOWNSTREAM_SENDERS_VC0", shape.downstreams_vc0},
        {"NUM_DOWNSTREAM_SENDERS_VC1", 1},
        {"ACTUAL_VC1_SENDER_CHANNELS", shape.has_vc1 ? 1 : 0},
        {"UDM_MODE", shape.udm_mode ? 1 : 0},
        {"STREAM_REGISTERS_AVAILABLE", shape.software_credits ? 0 : 1},
    };
    for (uint32_t i = 0; i < shape.max_sender_channels; ++i) {
        named_args.emplace(fmt::format("IS_SENDER_CHANNEL_{}_SERVICED", i), (i == 0 && shape.roles.sender) ? 1u : 0u);
    }
    for (uint32_t i = 0; i < k_max_receiver_channels; ++i) {
        named_args.emplace(
            fmt::format("IS_RECEIVER_CHANNEL_{}_SERVICED", i), (i == 0 && shape.roles.receiver) ? 1u : 0u);
    }
    if (shape.vc2_forwards) {
        named_args.emplace("NUM_DOWNSTREAM_SENDERS_VC2", 1);
        named_args.emplace("VC2_DOWNSTREAM_EDM_SIZE", 3);
    }
    KernelInputs inputs = make_erisc_inputs(std::move(named_args));
    inputs.runtime_args = std::move(runtime_args);
    return inputs;
}

// A downstream block with one downstream, edge `edge`: its mask, then buffer base `first` + 1, NoC x 0x11 and y 0x21,
// registration `first` + 4 and location info `first` + 5.
std::vector<uint32_t> make_downstream_block(uint32_t edge, uint32_t first) {
    return {1u << (edge - 1), first + 1, 0x11, 0x21, first + 4, first + 5};
}

std::vector<uint32_t> concatenate(std::initializer_list<std::vector<uint32_t>> parts) {
    std::vector<uint32_t> all;
    for (const auto& part : parts) {
        all.insert(all.end(), part.begin(), part.end());
    }
    return all;
}

// Labels ERISC 0's runtime args as describe_router does, claiming the padding parse_runtime_args names.
void label_erisc0(RouterArgs& args) {
    LabelledRuntimeArgs labelled = parse_runtime_args(args, 0);
    args.label_runtime_args(0, std::move(labelled.words), labelled.padding);
}

TEST(ManifestRuntimeArgs, FormatsEachWalkLabel) {
    EXPECT_EQ(
        format_runtime_arg_label(RouterRuntimeArg::SENDER_CONNECTION_SEMAPHORE, 0, 3),
        "SENDER_CH_3_CONNECTION_SEMAPHORE_ID");
    EXPECT_EQ(
        format_runtime_arg_label(RouterRuntimeArg::DOWNSTREAM_BUFFER_BASE, 1, 2), "VC1_DOWNSTREAM_EDGE_2_BUFFER_BASE");
    EXPECT_EQ(format_runtime_arg_label(RouterRuntimeArg::DOWNSTREAM_NOC_X, 2, 1), "VC2_DOWNSTREAM_EDGE_1_NOC_X");
    EXPECT_EQ(
        format_runtime_arg_label(RouterRuntimeArg::TEARDOWN_SEMAPHORE, 1, 2),
        "VC1_DOWNSTREAM_EDGE_2_TEARDOWN_SEMAPHORE_ID");
    EXPECT_EQ(format_runtime_arg_label(RouterRuntimeArg::RELAY_TEARDOWN_WORD, 0, 0), "RELAY_TEARDOWN_WORD");
}

// Each value is labelled by the part it belongs to: a sender channel's by its index, a downstream word and a teardown
// semaphore by its edge. The mask isn't a value of its own.
TEST(ManifestRuntimeArgs, LabelsEachValueByThePartItBelongsTo) {
    const std::vector<KernelInputs> kernel_inputs_by_erisc = {make_runtime_args_inputs(
        {.has_vc1 = true},
        concatenate({{10, 11}, {20, 21}, make_downstream_block(1, 100), make_downstream_block(2, 200), {30, 31}}))};
    RouterArgs args(kernel_inputs_by_erisc);
    const LabelledRuntimeArgs labelled = parse_runtime_args(args, 0);
    EXPECT_TRUE(labelled.padding.empty());

    label_erisc0(args);
    EXPECT_EQ(args.read_runtime_arg(0, "SENDER_CH_1_CONNECTION_SEMAPHORE_ID"), 11);
    EXPECT_EQ(args.read_runtime_arg(0, "SENDER_CH_0_BUFFER_INDEX_SEMAPHORE_ID"), 20);
    EXPECT_EQ(args.read_runtime_arg(0, "VC0_DOWNSTREAM_EDGE_1_BUFFER_BASE"), 101);
    EXPECT_EQ(args.read_runtime_arg(0, "VC0_DOWNSTREAM_EDGE_1_NOC_Y"), 0x21);
    EXPECT_EQ(args.read_runtime_arg(0, "VC1_DOWNSTREAM_EDGE_2_LOCATION_INFO_ADDR"), 205);
    EXPECT_EQ(args.read_runtime_arg(0, "VC0_DOWNSTREAM_EDGE_1_TEARDOWN_SEMAPHORE_ID"), 30);
    EXPECT_EQ(args.read_runtime_arg(0, "VC1_DOWNSTREAM_EDGE_2_TEARDOWN_SEMAPHORE_ID"), 31);
    EXPECT_THROW(args.read_runtime_arg(0, "VC0_DOWNSTREAM_MASK"), std::exception);
    EXPECT_THROW(args.read_runtime_arg(0, "SENDER_CH_2_CONNECTION_SEMAPHORE_ID"), std::exception);
}

// Without stream registers each VC's block ends with its downstreams' producer cursors.
TEST(ManifestRuntimeArgs, LabelsProducerCursorsWithoutStreamRegisters) {
    const std::vector<KernelInputs> kernel_inputs_by_erisc = {make_runtime_args_inputs(
        {.has_vc1 = true, .software_credits = true},
        concatenate(
            {{10, 11},
             {20, 21},
             make_downstream_block(1, 100),
             {106},
             make_downstream_block(2, 200),
             {206},
             {30, 31}}))};
    RouterArgs args(kernel_inputs_by_erisc);
    label_erisc0(args);
    EXPECT_EQ(args.read_runtime_arg(0, "VC0_DOWNSTREAM_EDGE_1_PRODUCER_CURSOR"), 106);
    EXPECT_EQ(args.read_runtime_arg(0, "VC1_DOWNSTREAM_EDGE_2_PRODUCER_CURSOR"), 206);
    EXPECT_EQ(args.read_runtime_arg(0, "VC1_DOWNSTREAM_EDGE_2_TEARDOWN_SEMAPHORE_ID"), 31);
}

// A VC's downstream words go by the mask's set bits in order, and its NoC words hold one byte per edge in that order.
TEST(ManifestRuntimeArgs, LabelsDownstreamWordsByTheMasksEdges) {
    // Edges 1 and 3 (mask 0b101).
    const auto block = [](uint32_t noc_x) {
        return std::vector<uint32_t>{0b101, 101, 103, noc_x, 0x0D0C, 201, 203, 301, 303};
    };
    const auto make_inputs = [&](uint32_t noc_x) {
        return std::vector<KernelInputs>{make_runtime_args_inputs(
            {.downstreams_vc0 = 2}, concatenate({{10, 11}, {20, 21}, block(noc_x), {30, 31}}))};
    };

    const auto inputs = make_inputs(0x0B0A);
    RouterArgs args(inputs);
    label_erisc0(args);
    EXPECT_EQ(args.read_runtime_arg(0, "VC0_DOWNSTREAM_EDGE_1_BUFFER_BASE"), 101);
    EXPECT_EQ(args.read_runtime_arg(0, "VC0_DOWNSTREAM_EDGE_3_BUFFER_BASE"), 103);
    EXPECT_EQ(args.read_runtime_arg(0, "VC0_DOWNSTREAM_EDGE_1_NOC_X"), 0x0A);
    EXPECT_EQ(args.read_runtime_arg(0, "VC0_DOWNSTREAM_EDGE_3_NOC_X"), 0x0B);
    EXPECT_EQ(args.read_runtime_arg(0, "VC0_DOWNSTREAM_EDGE_3_NOC_Y"), 0x0D);
    EXPECT_EQ(args.read_runtime_arg(0, "VC0_DOWNSTREAM_EDGE_3_LOCATION_INFO_ADDR"), 303);
    EXPECT_EQ(args.read_runtime_arg(0, "VC0_DOWNSTREAM_EDGE_3_TEARDOWN_SEMAPHORE_ID"), 31);
    EXPECT_THROW(args.read_runtime_arg(0, "VC0_DOWNSTREAM_EDGE_2_BUFFER_BASE"), std::exception);

    // A byte past the VC's two edges is not a value the kernel reads, so the host packed it wrong.
    const auto stray_byte = make_inputs(0x010B0A);
    RouterArgs stray_byte_args(stray_byte);
    EXPECT_THROW(parse_runtime_args(stray_byte_args, 0), std::exception);
}

// A mask whose set bits aren't the VC's downstream count, or that sets a slot past a VC's, can't say which edge each
// downstream word is.
TEST(ManifestRuntimeArgs, FailsOnAMaskThatIsNotTheDownstreams) {
    const auto parse_with_mask = [](uint32_t mask) {
        const std::vector<KernelInputs> inputs = {
            make_runtime_args_inputs({}, concatenate({{10, 11}, {20, 21}, {mask, 101, 0, 0, 104, 105}, {30, 31}}))};
        RouterArgs args(inputs);
        return parse_runtime_args(args, 0);
    };
    EXPECT_NO_THROW(parse_with_mask(0b10));
    EXPECT_THROW(parse_with_mask(0b11), std::exception);
    EXPECT_THROW(parse_with_mask(0), std::exception);
    EXPECT_THROW(parse_with_mask(0b10000), std::exception);
}

// VC2's block follows VC1's when VC2_DOWNSTREAM_EDM_SIZE is fed, as the kernel's vc2_forwards has it, and its teardown
// semaphores follow VC0's and VC1's downstreams (RuntimeArgs::vc2).
TEST(ManifestRuntimeArgs, LabelsVc2BlockWhenVc2Forwards) {
    const std::vector<KernelInputs> kernel_inputs_by_erisc = {make_runtime_args_inputs(
        {.max_sender_channels = 3, .has_vc1 = true, .vc2_forwards = true},
        concatenate(
            {{10, 11, 12},
             {20, 21, 22},
             make_downstream_block(1, 100),
             make_downstream_block(2, 200),
             make_downstream_block(3, 300),
             {30, 31, 32}}))};
    RouterArgs args(kernel_inputs_by_erisc);
    label_erisc0(args);
    EXPECT_EQ(args.read_runtime_arg(0, "VC2_DOWNSTREAM_EDGE_3_REGISTRATION_ADDR"), 304);
    EXPECT_EQ(args.read_runtime_arg(0, "VC2_DOWNSTREAM_EDGE_3_TEARDOWN_SEMAPHORE_ID"), 32);
}

// A teardown slot no edge takes is padding: one a VC's downstream count reserves when the kernel doesn't read the VC's
// block, or one past every VC's downstreams.
TEST(ManifestRuntimeArgs, MarksTeardownSlotsNoEdgeTakesAsPadding) {
    // No VC1 block, though NUM_DOWNSTREAM_SENDERS_VC1 reserves slot 1.
    const std::vector<KernelInputs> kernel_inputs_by_erisc = {make_runtime_args_inputs(
        {.max_sender_channels = 3},
        concatenate({{10, 11, 12}, {20, 21, 22}, make_downstream_block(1, 100), {30, 31, 32}}))};
    RouterArgs args(kernel_inputs_by_erisc);
    const LabelledRuntimeArgs labelled = parse_runtime_args(args, 0);
    EXPECT_EQ(
        labelled.padding,
        (std::vector<std::string>{"DOWNSTREAM_1_TEARDOWN_SEMAPHORE_ID", "DOWNSTREAM_2_TEARDOWN_SEMAPHORE_ID"}));
    label_erisc0(args);
    EXPECT_EQ(args.read_runtime_arg(0, "VC0_DOWNSTREAM_EDGE_1_TEARDOWN_SEMAPHORE_ID"), 30);
}

// In UDM mode the relay block ends the words: its present flag, then the relay's 7 words only when it is set.
TEST(ManifestRuntimeArgs, LabelsTheRelayBlockByItsPresentFlag) {
    const auto base = concatenate({{10, 11}, {20, 21}, make_downstream_block(1, 100), {30, 31}});

    const std::vector<KernelInputs> absent = {make_runtime_args_inputs({.udm_mode = true}, concatenate({base, {0}}))};
    RouterArgs absent_args(absent);
    const auto absent_labelled = parse_runtime_args(absent_args, 0);
    ASSERT_FALSE(absent_labelled.words.empty());
    EXPECT_EQ(absent_labelled.words.back(), LabelledWord("RELAY_PRESENT", 0));

    const std::vector<KernelInputs> present = {
        make_runtime_args_inputs({.udm_mode = true}, concatenate({base, {1, 40, 41, 42, 43, 44, 45, 46}}))};
    RouterArgs present_args(present);
    label_erisc0(present_args);
    EXPECT_EQ(present_args.read_runtime_arg(0, "RELAY_BUFFER_BASE"), 40);
    EXPECT_EQ(present_args.read_runtime_arg(0, "RELAY_TEARDOWN_WORD"), 46);

    // A present flag with the relay's words left out runs the words out.
    const std::vector<KernelInputs> truncated = {
        make_runtime_args_inputs({.udm_mode = true}, concatenate({base, {1}}))};
    RouterArgs truncated_args(truncated);
    EXPECT_THROW(parse_runtime_args(truncated_args, 0), std::exception);
}

// The kernel reads VC1's block only with VC1 sender channels, so a host that packs it anyway leaves words over, and one
// that leaves it out runs the words out.
TEST(ManifestRuntimeArgs, FailsWhenTheHostAndTheKernelDisagreeOnTheLayout) {
    const auto without_vc1 = concatenate({{10, 11}, {20, 21}, make_downstream_block(1, 100), {30, 31}});
    const auto with_vc1 =
        concatenate({{10, 11}, {20, 21}, make_downstream_block(1, 100), make_downstream_block(2, 200), {30, 31}});

    const std::vector<KernelInputs> extra = {make_runtime_args_inputs({.has_vc1 = false}, with_vc1)};
    RouterArgs extra_args(extra);
    EXPECT_THROW(parse_runtime_args(extra_args, 0), std::exception);

    const std::vector<KernelInputs> missing = {make_runtime_args_inputs({.has_vc1 = true}, without_vc1)};
    RouterArgs missing_args(missing);
    EXPECT_THROW(parse_runtime_args(missing_args, 0), std::exception);

    const std::vector<KernelInputs> agree = {make_runtime_args_inputs({.has_vc1 = false}, without_vc1)};
    RouterArgs agree_args(agree);
    EXPECT_NO_THROW(parse_runtime_args(agree_args, 0));
}

// A count past the fabric's maximum fails before any word is read past the storage.
TEST(ManifestRuntimeArgs, FailsOnACountPastTheMaximum) {
    KernelInputs inputs = make_runtime_args_inputs({}, std::vector<uint32_t>(1000, 0));
    inputs.named_compile_args["MAX_NUM_SENDER_CHANNELS"] = 100;
    const std::vector<KernelInputs> kernel_inputs_by_erisc = {inputs};
    RouterArgs args(kernel_inputs_by_erisc);
    EXPECT_THROW(parse_runtime_args(args, 0), std::exception);
}

// A runtime value nothing reads fails unless unrecorded or claimed as padding; an ERISC's words must be labelled.
TEST(ManifestRuntimeArgs, UnreadWordsFail) {
    const std::vector<KernelInputs> kernel_inputs_by_erisc = {
        make_runtime_args_inputs({}, concatenate({{10, 11}, {20, 21}, make_downstream_block(1, 100), {30, 31}}))};

    RouterArgs unlabelled(kernel_inputs_by_erisc);
    EXPECT_THROW(unlabelled.fail_on_unclaimed(), std::exception);

    RouterArgs args(kernel_inputs_by_erisc);
    // Labelling reads the walk's counts, UDM_MODE among them. Teardown slot 1, VC1's with no VC1 block, is padding.
    label_erisc0(args);
    for (const char* label :
         {"SENDER_CH_0_CONNECTION_SEMAPHORE_ID",
          "SENDER_CH_0_BUFFER_INDEX_SEMAPHORE_ID",
          "VC0_DOWNSTREAM_EDGE_1_TEARDOWN_SEMAPHORE_ID"}) {
        args.read_runtime_arg(0, label);
    }
    // Channel 1's words are neither read nor claimed.
    EXPECT_THROW(args.fail_on_unclaimed(), std::exception);
    args.claim_runtime_padding("SENDER_CH_1_CONNECTION_SEMAPHORE_ID");
    args.claim_runtime_padding("SENDER_CH_1_BUFFER_INDEX_SEMAPHORE_ID");
    // The downstream wiring values are the edge's, so nothing has read them yet.
    EXPECT_THROW(args.fail_on_unclaimed(), std::exception);
    for (const char* label :
         {"VC0_DOWNSTREAM_EDGE_1_BUFFER_BASE",
          "VC0_DOWNSTREAM_EDGE_1_NOC_X",
          "VC0_DOWNSTREAM_EDGE_1_NOC_Y",
          "VC0_DOWNSTREAM_EDGE_1_REGISTRATION_ADDR",
          "VC0_DOWNSTREAM_EDGE_1_LOCATION_INFO_ADDR"}) {
        args.read_runtime_arg(0, label);
    }
    EXPECT_NO_THROW(args.fail_on_unclaimed());
}

// Each ERISC only receives the runtime-arg blocks its roles read (sender, receiver, both, or neither).
TEST(ManifestRuntimeArgs, LabelsOnlyEachRolesBlocks) {
    // Sender-only ERISC: sender semaphores only, no downstream blocks or teardown semaphores.
    {
        const std::vector<KernelInputs> inputs = {make_runtime_args_inputs(
            {.roles = {.sender = true, .receiver = false}}, concatenate({{10, 11}, {20, 21}}))};
        RouterArgs args(inputs);
        const LabelledRuntimeArgs labelled = parse_runtime_args(args, 0);
        EXPECT_TRUE(labelled.roles.sender);
        EXPECT_FALSE(labelled.roles.receiver);
        EXPECT_TRUE(labelled.padding.empty());
        args.label_runtime_args(0, labelled.words, labelled.padding);
        EXPECT_EQ(args.read_runtime_arg(0, "SENDER_CH_0_CONNECTION_SEMAPHORE_ID"), 10);
        EXPECT_EQ(args.read_runtime_arg(0, "SENDER_CH_1_BUFFER_INDEX_SEMAPHORE_ID"), 21);
        EXPECT_THROW(args.read_runtime_arg(0, "VC0_DOWNSTREAM_EDGE_1_BUFFER_BASE"), std::exception);
    }

    // Receiver-only ERISC: downstream blocks and teardown semaphores only, no sender semaphores.
    {
        const std::vector<KernelInputs> inputs = {make_runtime_args_inputs(
            {.roles = {.sender = false, .receiver = true}},
            concatenate({make_downstream_block(1, 100), {30, 31}}))};
        RouterArgs args(inputs);
        const LabelledRuntimeArgs labelled = parse_runtime_args(args, 0);
        EXPECT_FALSE(labelled.roles.sender);
        EXPECT_TRUE(labelled.roles.receiver);
        args.label_runtime_args(0, labelled.words, labelled.padding);
        EXPECT_EQ(args.read_runtime_arg(0, "VC0_DOWNSTREAM_EDGE_1_BUFFER_BASE"), 101);
        EXPECT_EQ(args.read_runtime_arg(0, "VC0_DOWNSTREAM_EDGE_1_TEARDOWN_SEMAPHORE_ID"), 30);
        EXPECT_THROW(args.read_runtime_arg(0, "SENDER_CH_0_CONNECTION_SEMAPHORE_ID"), std::exception);
    }

    // Idle trimmed ERISC (neither role): zero runtime args; any extra word fails.
    {
        const std::vector<KernelInputs> idle = {
            make_runtime_args_inputs({.roles = {.sender = false, .receiver = false}}, {})};
        RouterArgs args(idle);
        const LabelledRuntimeArgs labelled = parse_runtime_args(args, 0);
        EXPECT_FALSE(labelled.roles.sender);
        EXPECT_FALSE(labelled.roles.receiver);
        EXPECT_TRUE(labelled.words.empty());
        EXPECT_TRUE(labelled.padding.empty());

        const std::vector<KernelInputs> idle_with_extra = {
            make_runtime_args_inputs({.roles = {.sender = false, .receiver = false}}, {42})};
        RouterArgs extra_args(idle_with_extra);
        EXPECT_THROW(parse_runtime_args(extra_args, 0), std::exception);
    }
}

}  // namespace
}  // namespace tt::tt_fabric::manifest
