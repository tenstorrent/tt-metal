// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Slot states: the ring a channel's counts make, and analyze_slot_states reading the channel progress log and each
// channel's count register from a router's capture. Against the manifest's hand-built facts, with a capture written by
// capture's own .bin writer. No device.

#include <gtest/gtest.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#include <unistd.h>

#include "tt_metal/fabric/debug/visualizer/capture/fabric_capture_files.hpp"
#include "tt_metal/fabric/debug/visualizer/capture/fabric_capture_load.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_capture.hpp"
#include "tt_metal/fabric/debug/visualizer/decode/fabric_decode_slot_states.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_model.hpp"
#include "tt_metal/fabric/debug/visualizer/manifest/fabric_manifest_paths.hpp"

#include "../../manifest/support/manifest_test_facts.hpp"

namespace tt::tt_fabric::decode {
namespace {

using States = std::vector<std::vector<SlotState>>;
constexpr SlotState F = SlotState::FREE;
constexpr SlotState P = SlotState::WRITTEN_NOT_SENT;
constexpr SlotState H = SlotState::SENT_AWAITING_CREDIT;

TEST(DecodeSlotRing, PendingFromTheNextSlotAndHeldBeforeIt) {
    const SlotRing ring = make_slot_ring(8, 6, 3, 2, P, H);

    EXPECT_EQ(ring.pending, 3u);
    EXPECT_EQ(ring.held, 2u);
    EXPECT_EQ(ring.overlap, 0u);
    // Pending 6, 7, 0 (wrapping); held 5, 4.
    EXPECT_EQ(ring.states, (States{{P}, {F}, {F}, {F}, {H}, {H}, {P}, {P}}));
}

TEST(DecodeSlotRing, CountsOverTheDepthOverlap) {
    const SlotRing ring = make_slot_ring(4, 0, 3, 3, P, H);

    EXPECT_EQ(ring.overlap, 2u);
    // Pending 0, 1, 2; held 3, 2, 1.
    EXPECT_EQ(ring.states, (States{{P}, {P, H}, {P, H}, {H}}));
}

TEST(DecodeSlotRing, CountsAboveTheDepthAreCut) {
    const SlotRing ring = make_slot_ring(4, 1, 9, 0, P, H);

    EXPECT_EQ(ring.pending, 4u);
    EXPECT_EQ(ring.states, (States{{P}, {P}, {P}, {P}}));
}

// make_facts_with_every_part's E0, on M0/C0: a VC0 sender channel of 8 slots at 0x10000, credited at first-level ack
// on ERISC 0; a VC0 receiver of 8 slots at 0x18000 on ERISC 0, which takes packets at first-level ack; and a VC1
// receiver of 4 slots on ERISC 1, with no pkts_sent register.
const manifest::RouterRef k_e0{.node = FabricNodeId(MeshId{0}, 0), .key = {.direction = eth_chan_directions::EAST}};
constexpr uint32_t k_slot_size = 0x1000;
constexpr uint32_t k_sender_ring_address = 0x10000;
constexpr uint32_t k_sender_free_slots_address = 0xffb58000;
constexpr uint32_t k_receiver_pkts_sent_address = 0xffb5c000;
// Each ERISC's edm_status and log, which the test places in the captured L1.
constexpr std::array<uint32_t, 2> k_edm_status_addresses = {0x200, 0x210};
constexpr std::array<uint32_t, 2> k_log_addresses = {0x400, 0x600};
constexpr manifest::EthCoreL1 k_l1{.address = 0, .size_bytes = 0x800};

// E0 with the channel progress log on both its ERISCs, captured once: its L1 holding each ERISC's status and log, and
// its sender's free_slots and VC0 receiver's pkts_sent registers.
class DecodeSlotStatesTest : public ::testing::Test {
protected:
    void SetUp() override {
        directory_ =
            std::filesystem::temp_directory_path() / ("fabric_decode_slot_states_" + std::to_string(::getpid()) + "_" +
                                                      ::testing::UnitTest::GetInstance()->current_test_info()->name());
        std::filesystem::remove_all(directory_);
        std::filesystem::create_directories(directory_);
    }
    void TearDown() override { std::filesystem::remove_all(directory_); }

    // Turns the log on in E0's manifest entry.
    void turn_log_on() {
        manifest::Router& router = manifest::get_router(facts_, k_e0);
        for (size_t erisc = 0; erisc < router.fields.size(); ++erisc) {
            manifest::RouterFields& fields = router.fields[erisc];
            fields.edm_status =
                manifest::L1At<EDMStatus>{manifest::register_l1_region<EDMStatus>(k_edm_status_addresses[erisc])};
            fields.channel_progress_log_enabled = true;
            fields.channel_progress_log = manifest::L1At<RouterChannelProgressLog>{
                manifest::register_l1_region<RouterChannelProgressLog>(k_log_addresses[erisc])};
        }
    }

    // Captures E0 with both ERISCs at `status`, each with `log`, and its registers reading `free_slots` and
    // `pkts_sent`.
    RouterCapture capture_e0(
        EDMStatus status, const RouterChannelProgressLog& log, uint32_t free_slots, uint32_t pkts_sent) {
        std::vector<std::byte> l1(k_l1.size_bytes);
        for (size_t erisc = 0; erisc < k_log_addresses.size(); ++erisc) {
            std::memcpy(l1.data() + k_edm_status_addresses[erisc], &status, sizeof(status));
            std::memcpy(l1.data() + k_log_addresses[erisc], &log, sizeof(log));
        }
        const std::filesystem::path bin_path = directory_ / "capture.bin";
        capture::CaptureRecord record;
        record.chips.push_back(
            capture::ChipRecord{.path = FabricNodeId(MeshId{0}, 0), .location = capture::ChipLocation::FOUND});
        {
            capture::CaptureBinWriter writer(bin_path);
            record.chips[0].routers.push_back(writer.append_router(
                capture::RouterTarget{
                    .router = {.path = manifest::parse_router_path("M0/C0/E0")},
                    .location = capture::CoreLocation::FOUND},
                {},
                capture::CapturedCore{
                    .reads = {
                        {.address = k_l1.address,
                         .size_bytes = static_cast<uint32_t>(k_l1.size_bytes),
                         .t_ns = 1,
                         .bytes = std::move(l1)},
                        make_register_read(k_sender_free_slots_address, free_slots),
                        make_register_read(k_receiver_pkts_sent_address, pkts_sent),
                    }}));
            record.bin = writer.finish();
        }
        loaded_.emplace(std::move(record), bin_path);
        const capture::ChipRecord& chip_record = loaded_->get_record().chips[0];
        return RouterCapture(
            PairedRouter{
                .ref = k_e0,
                .path = "M0/C0/E0",
                .router = manifest::find_router(facts_, k_e0),
                .chip_record = &chip_record,
                .record = chip_record.routers.data()},
            *loaded_,
            k_l1);
    }

    manifest::ManifestFacts facts_ = manifest::make_facts_with_every_part();

private:
    static capture::CapturedRead make_register_read(uint32_t address, uint32_t count) {
        std::vector<std::byte> word(sizeof(count));
        std::memcpy(word.data(), &count, sizeof(count));
        return {.address = address, .size_bytes = 4, .t_ns = 2, .bytes = std::move(word)};
    }

    std::filesystem::path directory_;
    std::optional<capture::LoadedCapture> loaded_;
};

// A log with the sender's next slot at slot 2, 10 sent, 4 completed and 7 acked; and the VC0 receiver's next packet at
// slot 5, 2 uncredited and 1 acked but not sent on.
RouterChannelProgressLog make_log() {
    RouterChannelProgressLog log{};
    log.sender_channels[0] = {
        .next_slot_addr = k_sender_ring_address + 2 * k_slot_size, .sent = 10, .completed = 4, .first_level_acked = 7};
    log.receiver_channels[0] = {.next_index = 5, .uncredited = 2, .packets_ready = 1};
    return log;
}

TEST_F(DecodeSlotStatesTest, RouterWithTheLogOffHasNone) {
    const RouterCapture capture = capture_e0(EDMStatus::READY_FOR_TRAFFIC, make_log(), 5, 3);
    std::vector<Finding> findings;

    EXPECT_EQ(analyze_slot_states(capture, facts_, findings), std::nullopt);
    EXPECT_TRUE(findings.empty());
}

TEST_F(DecodeSlotStatesTest, SenderAndReceiverRingsFromTheLogAndTheirRegisters) {
    turn_log_on();
    // 3 unsent: 8 slots less 5 free.
    const RouterCapture capture = capture_e0(EDMStatus::READY_FOR_TRAFFIC, make_log(), 5, 3);
    std::vector<Finding> findings;

    const std::optional<RouterSlots> slots = analyze_slot_states(capture, facts_, findings);

    ASSERT_TRUE(slots.has_value());
    const std::optional<SenderSlots>& sender = slots->senders.at(0).at(0);
    ASSERT_TRUE(sender.has_value());
    EXPECT_EQ(sender->credit_mode, CreditMode::FIRST_LEVEL_ACK);
    const SlotRing* sender_ring = std::get_if<SlotRing>(&sender->state);
    ASSERT_NE(sender_ring, nullptr);
    // Pending 2, 3, 4; held at first-level ack, 10 - 7 = 3: slots 1, 0, 7.
    EXPECT_EQ(sender_ring->states, (States{{H}, {H}, {P}, {P}, {P}, {F}, {F}, {H}}));
    // VC1's sender channel isn't serviced, so it has no slots.
    EXPECT_EQ(slots->senders.at(1).at(0), std::nullopt);

    const std::optional<ReceiverSlots>& receiver = slots->receivers.at(0).at(0);
    ASSERT_TRUE(receiver.has_value());
    EXPECT_EQ(receiver->credit_mode, CreditMode::FIRST_LEVEL_ACK);
    const SlotRing* receiver_ring = std::get_if<SlotRing>(&receiver->state);
    ASSERT_NE(receiver_ring, nullptr);
    // Arrived: pkts_sent 3 plus 1 acked, from slot 5: 5, 6, 7, 0. Uncredited 2: slots 4, 3.
    constexpr SlotState A = SlotState::ARRIVED_NOT_SENT_ON;
    constexpr SlotState U = SlotState::SENT_ON_AWAITING_CREDIT;
    EXPECT_EQ(receiver_ring->states, (States{{A}, {F}, {F}, {U}, {U}, {A}, {A}, {A}}));
    // VC1's receiver is read from ERISC 1's log at compact index 1, but has no pkts_sent register.
    const std::optional<ReceiverSlots>& vc1_receiver = slots->receivers.at(1).at(0);
    ASSERT_TRUE(vc1_receiver.has_value());
    EXPECT_EQ(vc1_receiver->state, SlotRingState(SlotsUnknownReason::REGISTER_UNREAD));
    EXPECT_TRUE(vc1_receiver->record.has_value());
    EXPECT_TRUE(findings.empty());
}

TEST_F(DecodeSlotStatesTest, LogBeforeStartedIsNotFromThisRun) {
    turn_log_on();
    const RouterCapture capture = capture_e0(EDMStatus::STREAM_REG_INITIALIZED, make_log(), 5, 3);
    std::vector<Finding> findings;

    const std::optional<RouterSlots> slots = analyze_slot_states(capture, facts_, findings);

    ASSERT_TRUE(slots.has_value());
    EXPECT_EQ(slots->senders.at(0).at(0)->state, SlotRingState(SlotsUnknownReason::NOT_STARTED));
    EXPECT_EQ(slots->senders.at(0).at(0)->record, std::nullopt);
}

TEST_F(DecodeSlotStatesTest, CountsOverTheDepthAreAFinding) {
    turn_log_on();
    // Every slot unsent, and 3 held: 3 counted as both.
    const RouterCapture capture = capture_e0(EDMStatus::READY_FOR_TRAFFIC, make_log(), 0, 3);
    std::vector<Finding> findings;

    const std::optional<RouterSlots> slots = analyze_slot_states(capture, facts_, findings);

    ASSERT_TRUE(slots.has_value());
    const SlotRing* sender_ring = std::get_if<SlotRing>(&slots->senders.at(0).at(0)->state);
    ASSERT_NE(sender_ring, nullptr);
    EXPECT_EQ(sender_ring->overlap, 3u);
    ASSERT_EQ(findings.size(), 1u);
    EXPECT_EQ(findings[0].code, FindingCode::SLOT_COUNTS_OVER_DEPTH);
    EXPECT_EQ(
        findings[0].paths.at(0),
        "M0/C0/E0/" + manifest::format_channel_region_path({.is_receiver = false, .vc = 0, .channel = 0}));
}

TEST_F(DecodeSlotStatesTest, NextSlotOutsideTheRingIsAFinding) {
    turn_log_on();
    RouterChannelProgressLog log = make_log();
    log.sender_channels[0].next_slot_addr = k_sender_ring_address + 8 * k_slot_size;
    const RouterCapture capture = capture_e0(EDMStatus::READY_FOR_TRAFFIC, log, 5, 3);
    std::vector<Finding> findings;

    const std::optional<RouterSlots> slots = analyze_slot_states(capture, facts_, findings);

    ASSERT_TRUE(slots.has_value());
    EXPECT_EQ(slots->senders.at(0).at(0)->state, SlotRingState(SlotsUnknownReason::NEXT_SLOT_OUTSIDE_RING));
    ASSERT_EQ(findings.size(), 1u);
    EXPECT_EQ(findings[0].code, FindingCode::PROGRESS_LOG_NEXT_SLOT_OUTSIDE_RING);
}

}  // namespace
}  // namespace tt::tt_fabric::decode
