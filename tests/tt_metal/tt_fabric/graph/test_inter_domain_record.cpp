// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// What a router checks of its peer's record before connecting across domains

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include <hostdevcommon/fabric_inter_domain_peer.h>
#include <internal/fabric/inter_domain.hpp>

namespace tt::tt_fabric::internal {
namespace {

constexpr uint64_t kPeerAsic = 0x1234567890ull;
constexpr uint32_t kPeerChan = 9;
constexpr uint32_t kRegister = 9;
constexpr InterDomainLocalEnd kLocal{.register_bumped = kRegister, .peer_asic = kPeerAsic, .peer_chan = kPeerChan};

InterDomainMetadata peer_record() {
    return {
        .domain_id = 1,
        .vc2_receiver_channel_addr = 0x40000,
        .vc2_receiver_channel_slots = 6,
        .max_packet_size_bytes = 8288,
        .layout_fingerprint = 7,
        .vc2_receiver_register = kRegister,
        .endpoint_chan = kPeerChan,
        .endpoint_asic = kPeerAsic};
}

template <typename Edit>
std::vector<std::string> problems_after(Edit edit) {
    auto record = peer_record();
    edit(record);
    return inter_domain_peer_problems(kLocal, record);
}

template <typename Edit>
void expect_refused(Edit edit, std::string_view why) {
    const auto problems = problems_after(edit);
    EXPECT_TRUE(std::ranges::any_of(problems, [&](const auto& p) { return p.find(why) != std::string::npos; }))
        << "expected \"" << why << "\", got " << (problems.empty() ? "nothing" : problems.front());
}

TEST(FabricInterDomainRecord, AMatchingPeerConnects) {
    EXPECT_TRUE(inter_domain_peer_problems(kLocal, peer_record()).empty());
}

// host_rdma::add_completions_to_metadata fills these in between reading a port's record and sending it to the peer
TEST(FabricInterDomainRecord, FieldsAddedAfterReadingTheRecordKeepItValid) {
    EXPECT_TRUE(problems_after([](auto& m) {
                    m.completion_region_base = 0x20000;
                    m.assigned_domain_credit_slot = 3;
                    m.flows_per_domain = 8;
                    m.completion_core_x = 1;
                    m.completion_core_y = 2;
                }).empty());
}

TEST(FabricInterDomainRecord, RefusesAnotherEndpoint) {
    expect_refused([](auto& m) { m.endpoint_chan += 1; }, "not this port's peer");
    expect_refused([](auto& m) { m.endpoint_asic += 1; }, "not this port's peer");
    auto elsewhere = peer_record();
    elsewhere.endpoint_chan += 1;
    EXPECT_TRUE(inter_domain_peer_problems({.register_bumped = kRegister}, elsewhere).empty())
        << "a port that does not know its peer checks nothing";
}

TEST(FabricInterDomainRecord, RefusesAPeerWithNoReceiver) {
    expect_refused([](auto& m) { m.vc2_receiver_channel_slots = 0; }, "no VC2 receiver");
    expect_refused([](auto& m) { m.vc2_receiver_channel_addr = 0; }, "no VC2 receiver");
}

TEST(FabricInterDomainRecord, RefusesARegisterThisRouterDoesNotBump) {
    expect_refused([](auto& m) { m.vc2_receiver_register += 1; }, "the link would stall");
}

// The host refuses exactly the rings the device's progress word cannot hold, at the peer's own slot size
TEST(FabricInterDomainRecord, RefusesRingsTheDeviceCannotHold) {
    using inter_domain_peer::encodable;
    constexpr std::string_view kPast = "past what the device's progress word holds";
    constexpr uint32_t kSlot = 8288;
    constexpr uint32_t kLastBase = 0xffff0 - 5 * kSlot;  // the last of 6 slots sits just below 1 MiB
    static_assert(kLastBase % 16 == 0);
    EXPECT_TRUE(encodable(kLastBase, 6, kSlot));
    EXPECT_FALSE(encodable(kLastBase + 16, 6, kSlot));
    EXPECT_TRUE(problems_after([](auto& m) { m.vc2_receiver_channel_addr = kLastBase; }).empty());
    expect_refused([](auto& m) { m.vc2_receiver_channel_addr = kLastBase + 16; }, kPast);
    expect_refused([](auto& m) { m.vc2_receiver_channel_addr = 0x40008; }, kPast);
    expect_refused([](auto& m) { m.max_packet_size_bytes = 4360; }, kPast);
    EXPECT_TRUE(problems_after([](auto& m) { m.max_packet_size_bytes = 4352; }).empty())
        << "a peer with smaller slots takes a packet in pieces";

    EXPECT_TRUE(encodable(16, 4095, 16));
    EXPECT_FALSE(encodable(16, 4096, 16));
    EXPECT_FALSE(encodable(16, 0, 16));
    EXPECT_FALSE(encodable(0xfffffff0u, 2, 0x20)) << "a range that wraps 32 bits stays refused";
    EXPECT_FALSE(encodable(16, 4, 0)) << "no slot size";
}

}  // namespace
}  // namespace tt::tt_fabric::internal
