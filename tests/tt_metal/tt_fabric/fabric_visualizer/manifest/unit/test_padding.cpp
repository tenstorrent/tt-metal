// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// claim_router_padding over hand-built kernel inputs: which arguments fed past a router's own channels, VCs and edges
// it claims, and which it leaves for fail_on_unclaimed to report. No device.

#include <gtest/gtest.h>

#include <cstdint>
#include <exception>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "tt_metal/fabric/builder/fabric_builder_config.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_kernel_inputs.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_padding.hpp"

namespace tt::tt_fabric::manifest {
namespace {

// One ERISC fed each of `names` as a compile-time argument, with value 0.
std::vector<KernelInputs> make_inputs(const std::vector<std::string>& names) {
    std::unordered_map<std::string, uint32_t> named_compile_args;
    for (const auto& name : names) {
        named_compile_args.emplace(name, 0);
    }
    return {KernelInputs{
        .processor = tt::tt_metal::DataMovementProcessor::RISCV_0,
        .noc = tt::tt_metal::NOC::NOC_0,
        .opt_level = tt::tt_metal::KernelBuildOptLevel::O3,
        .compile_args = {},
        .named_compile_args = std::move(named_compile_args),
        .defines = {},
        .runtime_args = {}}};
}

// The inputs fail_on_unclaimed reports, one per line; empty when it passes.
std::string get_unclaimed_report(const RouterArgs& args) {
    try {
        args.fail_on_unclaimed();
    } catch (const std::exception& e) {
        return e.what();
    }
    return {};
}

bool reports_arg(const std::string& report, std::string_view name) {
    return report.find(fmt::format(" argument {} =", name)) != std::string::npos;
}

bool reports_runtime_arg(const std::string& report, std::string_view label) {
    return report.find(fmt::format(" runtime argument {} =", label)) != std::string::npos;
}

// A router with two senders and one receiver, on one VC.
RouterFieldIndices make_two_sender_indices() {
    return {
        .vcs = {{.vc = 0}},
        .senders = {{.compact = 0, .fabric_position = 0}, {.compact = 1, .fabric_position = 1, .channel = 1}},
        .receivers = {{.compact = 0}},
    };
}

// The builder feeds the per-channel arguments at every index of the kernel's tables, so one past the router's own
// channels is padding, up to the fabric's maximum: from the source tables and from the arguments describe_router reads
// itself.
TEST(ManifestPadding, ChannelArgsPastTheRouterArePadding) {
    const std::vector<std::string> past_the_router = {
        "SENDER_CH_2_IS_INJECTION",
        "LOCAL_SENDER_CH_2_CONN_INFO_ADDR",
        "IS_SENDER_CHANNEL_2_SERVICED",
        "SENDER_CH_2_IS_WORKER_CHANNEL",
        "RX_CH_1_NUM_TRIDS",
        "IS_RECEIVER_CHANNEL_1_SERVICED",
        "TO_RECEIVER_2_PKTS_SENT_ID",
        "VC1_DOWNSTREAM_SENDER_NUM_BUFFERS",
        "OPEN_DOWNSTREAM_VC1_CONNECTIONS",
        "VC1_DOWNSTREAM_EDM_SIZE",
    };
    std::vector<std::string> fed = {
        "SENDER_CH_0_IS_INJECTION",
        "SENDER_CH_1_IS_INJECTION",
        "RX_CH_0_NUM_TRIDS",
        "VC0_DOWNSTREAM_SENDER_NUM_BUFFERS",
        "OPEN_DOWNSTREAM_VC0_CONNECTIONS",
        "VC0_DOWNSTREAM_EDM_SIZE"};
    fed.insert(fed.end(), past_the_router.begin(), past_the_router.end());
    const auto inputs = make_inputs(fed);
    RouterArgs args(inputs);

    // Only read sender ch 0+1, receiver ch 0, and VC0
    args.read_router_arg("SENDER_CH_0_IS_INJECTION");
    args.read_router_arg("SENDER_CH_1_IS_INJECTION");
    args.read_router_arg("RX_CH_0_NUM_TRIDS");
    args.read_router_arg("VC0_DOWNSTREAM_SENDER_NUM_BUFFERS");
    args.read_router_arg("OPEN_DOWNSTREAM_VC0_CONNECTIONS");
    args.read_router_arg("VC0_DOWNSTREAM_EDM_SIZE");

    // Claim padding for the extra sender and receiver channels
    claim_router_padding(args, make_two_sender_indices());

    EXPECT_EQ(get_unclaimed_report(args), "");
}

// A per-channel argument fed past the fabric's maximum is not padding: it stays unclaimed and fails.
TEST(ManifestPadding, ChannelArgPastTheMaximumFails) {
    // Args that are 1 past the maximum. These should never be emitted in the first place, and since padding only goes
    // up to the maximum, we should fail
    const std::string past_senders = fmt::format("SENDER_CH_{}_IS_INJECTION", builder_config::num_max_sender_channels);
    const std::string past_receivers = fmt::format("RX_CH_{}_NUM_TRIDS", builder_config::num_max_receiver_channels);
    const auto inputs = make_inputs({past_senders, past_receivers});
    RouterArgs args(inputs);

    // Claim padding for the extra sender and receiver channels. This should NOT claim the past_senders and
    // past_receivers args since they are 1 past the maximum.
    claim_router_padding(args, make_two_sender_indices());

    const std::string report = get_unclaimed_report(args);
    EXPECT_TRUE(reports_arg(report, past_senders)) << report;
    EXPECT_TRUE(reports_arg(report, past_receivers)) << report;
}

// The runtime args hold every sender array at the fabric's maximum sender count, so a sender's runtime words past the
// router's own are padding, up to that count and no further.
TEST(ManifestPadding, SenderRuntimeWordsArePaddedToTheMaximum) {
    const auto inputs = make_inputs({});
    std::vector<std::pair<std::string, uint32_t>> words;
    for (uint32_t sender = 0; sender <= builder_config::num_max_sender_channels; ++sender) {
        words.emplace_back(fmt::format("SENDER_CH_{}_CONNECTION_SEMAPHORE_ID", sender), sender);
    }
    RouterArgs args(inputs);
    args.label_runtime_args(0, std::move(words));
    args.read_runtime_arg(0, "SENDER_CH_0_CONNECTION_SEMAPHORE_ID");
    args.read_runtime_arg(0, "SENDER_CH_1_CONNECTION_SEMAPHORE_ID");

    claim_router_padding(args, make_two_sender_indices());

    const std::string report = get_unclaimed_report(args);
    for (uint32_t sender = 2; sender < builder_config::num_max_sender_channels; ++sender) {
        EXPECT_FALSE(reports_runtime_arg(report, fmt::format("SENDER_CH_{}_CONNECTION_SEMAPHORE_ID", sender)))
            << report;
    }
    EXPECT_TRUE(reports_runtime_arg(
        report, fmt::format("SENDER_CH_{}_CONNECTION_SEMAPHORE_ID", builder_config::num_max_sender_channels)))
        << report;
}

// Padding is only what lies past the router's own VCs, edges and fabric positions: the router's own are left for
// describe_router to read, so an own one it doesn't read still fails.
TEST(ManifestPadding, ClaimsNothingAtTheRoutersOwnIndices) {
    const std::vector<std::string> own = {
        "DISABLE_RX_CH0_FORWARDING",
        "DISABLE_RX_CH1_FORWARDING",
        "VC0_DOWNSTREAM_EDM_SIZE",
        "VC1_DOWNSTREAM_EDM_SIZE",
        "VC0_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_1_STREAM_ID",
        "VC1_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_2_STREAM_ID",
        "SENDER_CHANNEL_3_FREE_SLOTS_STREAM_ID",
    };
    const std::vector<std::string> padding = {
        "DISABLE_RX_CH2_FORWARDING",
        "VC2_DOWNSTREAM_EDM_SIZE",
        "VC0_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_2_STREAM_ID",
        "VC1_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_1_STREAM_ID",
        "VC2_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_1_STREAM_ID",
        "SENDER_CHANNEL_0_FREE_SLOTS_STREAM_ID",
    };
    std::vector<std::string> fed = own;
    fed.insert(fed.end(), padding.begin(), padding.end());
    const auto inputs = make_inputs(fed);
    RouterArgs args(inputs);

    // Two VCs, one sender at fabric position 3, and one edge on each VC: VC0's edge 1 and VC1's edge 2.
    claim_router_padding(
        args,
        {.vcs = {{.vc = 0}, {.vc = 1}},
         .senders = {{.compact = 0, .fabric_position = 3}},
         .receivers = {{.compact = 0}},
         .edges = {{.vc = 0, .edge = 1}, {.vc = 1, .edge = 2}}});

    const std::string report = get_unclaimed_report(args);
    for (const auto& name : own) {
        EXPECT_TRUE(reports_arg(report, name)) << name << " is the router's own, so not padding:\n" << report;
    }
    for (const auto& name : padding) {
        EXPECT_FALSE(reports_arg(report, name)) << name << " should be claimed as padding:\n" << report;
    }
}

// parse_runtime_args labels an edge's runtime values only for the edges the downstream mask sets, so one that isn't the
// router's own is a mask bit with no edge. It is never padding, unlike a compile-time argument at another edge.
TEST(ManifestPadding, EdgeRuntimeValuesAreNeverPadding) {
    const auto inputs = make_inputs({"VC0_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_2_STREAM_ID"});
    RouterArgs args(inputs);
    args.label_runtime_args(0, {{"VC0_DOWNSTREAM_EDGE_1_BUFFER_BASE", 0}, {"VC0_DOWNSTREAM_EDGE_2_BUFFER_BASE", 0}});

    // VC0 has edge 1 only.
    claim_router_padding(
        args,
        {.vcs = {{.vc = 0}},
         .senders = {{.compact = 0}},
         .receivers = {{.compact = 0}},
         .edges = {{.vc = 0, .edge = 1}}});

    const std::string report = get_unclaimed_report(args);
    EXPECT_FALSE(reports_arg(report, "VC0_FREE_SLOTS_FROM_DOWNSTREAM_EDGE_2_STREAM_ID")) << report;
    EXPECT_TRUE(reports_runtime_arg(report, "VC0_DOWNSTREAM_EDGE_1_BUFFER_BASE")) << report;
    EXPECT_TRUE(reports_runtime_arg(report, "VC0_DOWNSTREAM_EDGE_2_BUFFER_BASE")) << report;
}

}  // namespace
}  // namespace tt::tt_fabric::manifest
