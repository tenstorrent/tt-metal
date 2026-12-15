// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <future>
#include <limits>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "inter_domain_fixture.hpp"
#include "cleanup_helpers.hpp"
#include "fabric_command_interface.hpp"

namespace tt::tt_fabric::inter_domain_test {
namespace {

using namespace tt::tt_metal;
using namespace tt::tt_fabric::internal;
using ::testing::HasSubstr;
using ::testing::Not;
using Clock = std::chrono::steady_clock;
using PortKeys = std::set<std::pair<FabricNodeId, chan_id_t>>;

constexpr uint32_t kUnknownDomain = 255;
constexpr uint32_t kPacketsPerSender = 64;
constexpr uint32_t kSenderBytes = kPacketsPerSender * kPacketSize;
constexpr auto kSettle = std::chrono::seconds(2);
constexpr auto kFinishDeadline = std::chrono::seconds(30);

// Compare every control word, including words that a rejected request must leave untouched.
bool same_block(const InterDomainRouterControl& a, const InterDomainRouterControl& b) {
    return std::memcmp(&a, &b, sizeof(a)) == 0;
}

// Return the diagnostic for an expected router failure, or an empty string if the call succeeds.
template <typename F>
std::string error_of(F&& f) {
    try {
        f();
    } catch (const std::runtime_error& e) {
        return e.what();
    }
    return "";
}

// Identify the local routers returned by a peer cleanup, independent of traversal order.
PortKeys keys(const std::vector<InterDomainPort>& ports) {
    PortKeys out;
    for (const auto& p : ports) {
        out.emplace(p.node, p.eth_chan);
    }
    return out;
}

class InterDomainCleanup : public InterDomainFixture {
protected:
    uint32_t failed_ = 1;
    std::vector<InterDomainPort> ports_;
    std::vector<size_t> selected_;
    std::map<size_t, CableKey> cable_keys_;
    std::shared_future<void> finish_;

    // Both single-rank domains must agree on the failed side before injecting any fault.
    void SetUp() override {
        InterDomainFixture::SetUp();
        if (IsSkipped() || HasFatalFailure()) {
            return;
        }
        if (*protocol_.world->size() != 2) {
            GTEST_SKIP() << "cleanup needs one rank per domain";
        }
        if (const char* value = std::getenv("TT_INTER_DOMAIN_FAILED_ID")) {
            ASSERT_TRUE(std::string_view(value) == "0" || std::string_view(value) == "1")
                << "TT_INTER_DOMAIN_FAILED_ID must be 0 or 1, got " << value;
            failed_ = static_cast<uint32_t>(*value - '0');
        }
        ports_ = get_inter_domain_ports(*mesh_);
        std::erase_if(ports_, [](const auto& port) { return !port.has_router || !port.link_trained; });
        protocol_.begin_attempt();
        protocol_.announce(Lifecycle::Up);
        struct Config {
            uint32_t failed;
            uint32_t has_router;
        };
        const Config config{failed_, !ports_.empty()};
        const auto remote = protocol_.all_gather_by_domain<Config>(RecordKind::FailedDomain, {&config, 1}).second;
        ASSERT_EQ(remote.size(), 1u);
        ASSERT_EQ(remote.front().failed, failed_) << "domains disagree on TT_INTER_DOMAIN_FAILED_ID";
        if (!config.has_router || !remote.front().has_router) {
            GTEST_SKIP() << "cleanup needs a live router in both domains";
        }
        log_info(tt::LogTest, "domain {}: failed domain {}", domain_, failed_);
        exchange_with_peer();
        ASSERT_FALSE(local_rx_.empty());
        ASSERT_LE(local_rx_.begin()->second.addr + peer_rx_.size() * kSenderBytes, mesh_->l1_size_per_core())
            << "domain " << domain_ << " has no room for " << peer_rx_.size() << " receive slots";
        // Faults use discovery order to identify the first forced router. Connects follow the shared cable order.
        for (const auto& [key, cable] : cables_) {
            ASSERT_TRUE(cable.port);
            const auto pos = std::ranges::find_if(ports_, [&](const auto& port) {
                return port.node == cable.port->node && port.eth_chan == cable.port->eth_chan;
            });
            ASSERT_NE(pos, ports_.end()) << "missing local router " << cable.port->node;
            const size_t i = std::distance(ports_.begin(), pos);
            ASSERT_TRUE(cable_keys_.emplace(i, key).second) << "duplicate router " << i;
            selected_.push_back(i);
        }
        ASSERT_FALSE(selected_.empty()) << "no cable to domain " << peer_domain_;
    }

    // Closing a mesh can block on outstanding work, so a stuck queue requires process termination.
    void TearDown() override {
        if (finish_.valid() && !finished_within(std::chrono::seconds::zero())) {
            log_error(
                tt::LogTest, "domain {}: enqueued work never finished, exiting without closing the device", domain_);
            std::_Exit(1);
        }
        InterDomainFixture::TearDown();
    }

    // True on the side designated for fault injection, even while its routers are running.
    bool is_failed() const { return domain_ == failed_; }

    // Refresh both domains' metadata without changing the port indices used to inspect the fault.
    // Old-session fault injections may leave the peer serving while the next attempt starts.
    void next_attempt(bool expect_idle = true) {
        protocol_.begin_attempt();
        exchange_with_peer(expect_idle);
        ASSERT_EQ(cables_.size(), selected_.size());
        for (size_t i : selected_) {
            const auto& cable = cables_.at(cable_keys_.at(i));
            ASSERT_TRUE(cable.port);
            ASSERT_EQ(cable.port->node, ports_[i].node);
            ASSERT_EQ(cable.port->eth_chan, ports_[i].eth_chan);
            ASSERT_EQ(cable.peer.chan, ports_[i].peer_chan);
        }
    }

    // Current peer metadata for a selected local port. Replaced by the next exchange.
    const InterDomainMetadata& peer_metadata(size_t i) const { return cables_.at(cable_keys_.at(i)).peer.md; }

    // Connect only this host's ports. The caller synchronizes after the intended peer stimulus.
    void connect_all() const {
        for (size_t i : selected_) {
            connect_inter_domain(ports_[i], domain_, peer_metadata(i));
            ASSERT_EQ(get_inter_domain_control(ports_[i]).state, InterDomainState::SERVICE_TRAFFIC);
        }
    }

    // Return the peer's observed count from the same exchange, including a count of zero.
    uint32_t exchange_count(uint32_t packets) const {
        const auto remote = protocol_.all_gather_by_domain<uint32_t>(RecordKind::PacketCount, {&packets, 1}).second;
        TT_FATAL(remote.size() == 1, "Domain {} expected one peer count, received {}", domain_, remote.size());
        log_info(
            tt::LogTest,
            "domain {} sequence {}: local packets {}, peer packets {}",
            domain_,
            protocol_.sequence,
            packets,
            remote.front());
        return remote.front();
    }

    // Map selected discovery indices to the expected set of local routers.
    PortKeys selected_keys(const std::vector<size_t>& indices) const {
        PortKeys out;
        for (size_t i : indices) {
            out.emplace(ports_.at(i).node, ports_.at(i).eth_chan);
        }
        return out;
    }

    // Check for a confirmed wave on all selected routers, including ones confirmed by an earlier call.
    void expect_confirmed() const {
        for (size_t i : selected_) {
            const auto c = get_inter_domain_control(ports_[i]);
            ASSERT_EQ(c.state, InterDomainState::DRAIN) << ports_[i].node;
            ASSERT_EQ(c.peer_domain_id, peer_domain_) << ports_[i].node;
            ASSERT_EQ(c.marker_target, chips_.size()) << ports_[i].node << ": one count per chip";
            ASSERT_EQ(c.marker_count, c.marker_target) << ports_[i].node << ": drain not confirmed";
            ASSERT_EQ(c.confirmed_sender_drained_packets, c.sender_drained_packets) << ports_[i].node;
            ASSERT_EQ(c.confirmed_drained_packets, c.drained_packets) << ports_[i].node;
        }
    }

    // Force the full peer set and verify the affected routers and their recorded drop counts.
    void cleanup_all() const {
        EXPECT_EQ(keys(cleanup(*mesh_, ports_, peer_domain_)), selected_keys(selected_));
        expect_confirmed();
    }

    // Park or resume selected routers, failing if any transition takes more than five seconds.
    void set_routers(const std::vector<size_t>& cables, RouterCommand command) const {
        FabricCommandInterface routers(MetalContext::instance().get_control_plane());
        for (size_t i : cables) {
            routers.issue_command_to_router(ports_.at(i).node, ports_.at(i).eth_chan, command);
        }
        const auto want = command == RouterCommand::PAUSE ? RouterState::PAUSED : RouterState::RUNNING;
        const auto deadline = Clock::now() + std::chrono::seconds(5);
        for (size_t i : cables) {
            while (routers.read_router_state(ports_.at(i).node, ports_.at(i).eth_chan) != want) {
                ASSERT_LT(Clock::now(), deadline) << "router " << ports_.at(i).node << " chan " << ports_.at(i).eth_chan
                                                  << " never reached " << static_cast<uint32_t>(want);
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        }
    }

    // Inject a request without a waiting host to model a caller that leaves the transaction outstanding.
    uint32_t request(const InterDomainPort& port, InterDomainCommand command) const {
        const uint32_t word = next_inter_domain_request(get_inter_domain_control(port).command, command);
        write_control(port, offsetof(InterDomainRouterControl, command), word);
        return word;
    }

    // Poll the live control block until the predicate holds or the deadline expires.
    template <typename Done>
    std::optional<InterDomainRouterControl> control_when(
        const InterDomainPort& port, Done done, std::chrono::seconds within = kFinishDeadline) const {
        const auto deadline = Clock::now() + within;
        while (true) {
            const auto c = get_inter_domain_control(port);
            if (done(c)) {
                return c;
            }
            if (Clock::now() > deadline) {
                return std::nullopt;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }

    // Fault injection covers the padded block. Only configured channels have meaningful counts.
    std::vector<uint32_t> peer_fed_completions(const InterDomainPort& port, std::optional<uint32_t> value) const {
        const auto& config = MetalContext::instance()
                                 .get_control_plane()
                                 .get_fabric_context()
                                 .get_builder_context()
                                 .get_fabric_router_config();
        const uint64_t addr = config.to_sender_channel_remote_completion_counters_base_addr;
        const uint64_t ack = config.to_sender_channel_remote_ack_counters_base_addr;
        TT_FATAL(
            addr > ack && (addr - ack) % sizeof(uint32_t) == 0 && addr - ack <= std::numeric_limits<uint32_t>::max(),
            "Invalid completion block between {:#x} and {:#x}",
            ack,
            addr);
        const auto bytes = static_cast<uint32_t>(addr - ack);
        TT_FATAL(
            config.num_used_sender_channels > 0 && config.num_used_sender_channels <= bytes / sizeof(uint32_t),
            "{} sender channels outside the {}-byte counter array",
            config.num_used_sender_channels,
            bytes);
        const auto core = router_core(port);
        auto& cluster = MetalContext::instance().get_cluster();
        std::vector<uint32_t> words(bytes / sizeof(uint32_t), 0);
        if (value) {
            std::ranges::fill(words, *value);
            cluster.write_core(words.data(), bytes, core, addr);
            cluster.l1_barrier(core.chip, {CoreCoord(core.x, core.y)});
        }
        cluster.read_core(words, bytes, core, addr);
        words.resize(config.num_used_sender_channels);
        return words;
    }

    // Admit traffic only after both hosts observe all selected routers in service.
    void confirm_connected() const {
        bool connected = std::ranges::all_of(selected_, [&](size_t i) {
            return get_inter_domain_control(ports_[i]).state == InterDomainState::SERVICE_TRAFFIC;
        });
        protocol_.announce(Lifecycle::Connected, Reply::Required, &connected);
        ASSERT_TRUE(connected) << "domain " << domain_ << " failed to connect at sequence " << protocol_.sequence;
    }

    // Disconnect local cables in pairing order. Hosts coordinate separately for delayed-marker cases.
    void disconnect_all() const {
        for (size_t i : selected_) {
            disconnect_inter_domain(ports_[i]);
            ASSERT_EQ(get_inter_domain_control(ports_[i]).state, InterDomainState::DRAIN);
        }
    }

    // Enqueue one 64-packet batch per selected chip and return the total submitted.
    // The exit chip uses the worker channel. Other chips exercise the forwarding channels that cleanup drains.
    uint32_t start_senders(size_t index, uint32_t batch, bool from_exit_chip = false) {
        TT_FATAL(
            !finish_.valid() || finished_within(std::chrono::seconds::zero()),
            "Domain {} has an outstanding batch on port {}",
            domain_,
            index);
        const auto& cable = cables_.at(cable_keys_.at(index));
        const auto destination = peer_rx_.begin()->first;
        distributed::MeshWorkload workload;
        std::vector<SentRecord> submitted;
        for (const auto& [asic, chip] : chips_) {
            if ((asic == cable.exit.asic) != from_exit_chip) {
                continue;
            }
            Program program = CreateProgram();
            const SendSpec send{asic, &cable, {destination}};
            add_sender_worker(program, 0, batch, send, submitted, kPacketsPerSender);
            workload.add_program(distributed::MeshCoordinateRange(chip.coord), std::move(program));
        }
        const size_t expected = from_exit_chip ? 1 : chips_.size() - 1;
        TT_FATAL(
            expected > 0 && submitted.size() == expected,
            "Domain {} expected {} senders, submitted {}",
            domain_,
            expected,
            submitted.size());
        distributed::EnqueueMeshWorkload(mesh_->mesh_command_queue(0), workload, false);
        finish_ = std::async(std::launch::async, [queue = &mesh_->mesh_command_queue(0)] {
                      distributed::Finish(*queue);
                  }).share();
        return static_cast<uint32_t>(submitted.size()) * kPacketsPerSender;
    }

    // Wait at most within for the active batch. Propagate any queue failure.
    bool finished_within(std::chrono::seconds within) const {
        if (finish_.wait_for(within) != std::future_status::ready) {
            return false;
        }
        finish_.get();
        return true;
    }

    // Count fully matching packets for a batch on the first local chip. Only observed payloads receive credit.
    uint32_t landed_packets(const DomainProtocol& session, uint32_t batch) const {
        const auto& [to, rx] = *local_rx_.begin();
        uint32_t n = 0;
        uint32_t slot = 0;
        for (const auto& [from, _] : peer_rx_) {
            const auto got = read_worker_l1(chips_.at(to).id, kCore, rx.addr + slot * kSenderBytes, kSenderBytes);
            for (uint32_t p = 0; p < kPacketsPerSender; ++p) {
                bool whole = true;
                for (uint32_t w = p * kWordsPerPacket; w < (p + 1) * kWordsPerPacket; ++w) {
                    whole = whole && got[w] == pattern(session, peer_domain_, from, to, batch, w);
                }
                n += whole;
            }
            ++slot;
        }
        return n;
    }

    // Clear the 64-packet receive slot for each peer chip before the next batch.
    void clear_rx() const {
        const auto& [to, rx] = *local_rx_.begin();
        std::vector<uint32_t> zeros(kSenderBytes / sizeof(uint32_t) * peer_rx_.size(), 0);
        write_worker_l1(chips_.at(to).id, kCore, rx.addr, zeros);
    }

    // Sample delivery every 50 ms until five consecutive counts agree or the check times out.
    uint32_t landed_when_still(const DomainProtocol& session, uint32_t batch) const {
        const auto deadline = Clock::now() + kFinishDeadline;
        uint32_t n = landed_packets(session, batch);
        for (int still = 0; still < 5;) {
            TT_FATAL(
                Clock::now() < deadline, "Domain {} batch {} delivery did not settle at {} packets", domain_, batch, n);
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
            const uint32_t m = landed_packets(session, batch);
            still = m == n ? still + 1 : 0;
            n = m;
        }
        return n;
    }

    // Inject a completion count into an active worker or forwarding channel and verify both batches.
    void sender_ignores_credit_count(bool from_exit_chip, uint32_t count);
};

TEST_F(InterDomainCleanup, CleanupAfterReceiverHang) {
    const size_t healthy_chips = is_failed() ? peer_rx_.size() : local_rx_.size();
    if (healthy_chips < 2) {
        GTEST_SKIP() << "the healthy domain needs a chip besides the exit chip to send through a forwarding channel";
    }
    const size_t cable = selected_.front();
    clear_rx();
    ASSERT_TRUE(connect_peer_domain(protocol_.sequence - 1));

    if (is_failed()) {
        set_routers(selected_, RouterCommand::PAUSE);
    }
    protocol_.announce(Lifecycle::Hung);

    uint32_t sent = 0;
    if (!is_failed()) {
        sent = start_senders(cable, 0);
        const uint32_t peer_slots = peer_metadata(cable).vc2_receiver_channel_slots;
        log_info(tt::LogTest, "domain {}: {} packets started, peer VC2 channel {} slots", domain_, sent, peer_slots);
        ASSERT_GT(sent, 2 * peer_slots) << "too few packets to fill both ends of the cable";
        EXPECT_FALSE(finished_within(kSettle)) << "nothing stalled: the peer still consumes";
        const auto before = get_inter_domain_control(ports_[cable]);
        EXPECT_EQ(before.state, InterDomainState::SERVICE_TRAFFIC);

        cleanup_all();
        ASSERT_TRUE(finished_within(kFinishDeadline)) << "the senders' work never finished after the cleanup";

        // Packets already sent to the peer can occupy its VC2 slots without contributing to local drops.
        const uint32_t dropped =
            get_inter_domain_control(ports_[cable]).sender_drained_packets - before.sender_drained_packets;
        EXPECT_LE(dropped, sent);
        EXPECT_GE(dropped + peer_slots, sent) << "more packets lost than the peer's VC2 channel can hold";
        verify_survivor_traffic(0);
    }
    protocol_.announce(Lifecycle::Cleaned);

    uint32_t landed = 0;
    if (is_failed()) {
        set_routers(selected_, RouterCommand::RUN);
        landed = landed_when_still(protocol_, 0);
        cleanup_all();
    }
    protocol_.announce(Lifecycle::BothClean);
    const uint32_t peer_landed = exchange_count(landed);

    if (!is_failed()) {
        landed = peer_landed;
        const auto c = get_inter_domain_control(ports_[cable]);
        EXPECT_EQ(landed + c.sender_drained_packets, sent)
            << "landed " << landed << ", dropped " << c.sender_drained_packets;

        std::vector<InterDomainRouterControl> was;
        for (const auto& port : ports_) {
            was.push_back(get_inter_domain_control(port));
        }
        EXPECT_TRUE(cleanup(*mesh_, ports_, peer_domain_).empty());
        for (size_t i = 0; i < ports_.size(); ++i) {
            EXPECT_TRUE(same_block(was[i], get_inter_domain_control(ports_[i]))) << ports_[i].node;
        }

        const uint32_t late = start_senders(cable, 1);
        ASSERT_TRUE(finished_within(kFinishDeadline)) << "senders into a router in DRAIN never finished";
        const auto moved = get_inter_domain_control(ports_[cable]);
        EXPECT_EQ(moved.sender_drained_packets, was[cable].sender_drained_packets + late);
        EXPECT_THAT(
            error_of(
                [&] { connect_inter_domain(ports_[cable], domain_, peer_metadata(cable), std::chrono::seconds(5)); }),
            HasSubstr("dropped packets after its drain was confirmed"));
        EXPECT_TRUE(same_block(moved, get_inter_domain_control(ports_[cable]))) << "a refused connect changed it";

        EXPECT_EQ(keys(cleanup(*mesh_, ports_, peer_domain_)), selected_keys({cable}));
        expect_confirmed();
    }
    protocol_.announce(Lifecycle::Reconfirmed);

    clear_rx();
    protocol_.announce(Lifecycle::Cleared);
    next_attempt();
    connect_all();
    for (size_t i : selected_) {
        EXPECT_EQ(get_inter_domain_control(ports_[i]).marker_target, 0u) << "a successful connect clears the wave";
    }
    confirm_connected();
    if (!is_failed()) {
        sent = start_senders(cable, 2);
        ASSERT_TRUE(finished_within(kFinishDeadline)) << "traffic after the reconnect never finished";
    }
    protocol_.announce(Lifecycle::Sent);
    if (is_failed()) {
        landed = landed_when_still(protocol_, 2);
    }
    const uint32_t relanded = exchange_count(landed);
    if (!is_failed()) {
        EXPECT_EQ(relanded, sent);
    }
    disconnect_peer_domain(protocol_.sequence - 1);
}

TEST_F(InterDomainCleanup, ReconnectAfterStaleCredit) {
    constexpr uint32_t kStaleCount = 8;
    const size_t healthy_chips = is_failed() ? peer_rx_.size() : local_rx_.size();
    if (healthy_chips < 2) {
        GTEST_SKIP() << "the healthy domain needs a chip besides the exit chip to send through a forwarding channel";
    }
    const size_t cable = selected_.front();
    ASSERT_TRUE(connect_peer_domain(protocol_.sequence - 1));
    if (is_failed()) {
        set_routers(selected_, RouterCommand::PAUSE);
    }
    protocol_.announce(Lifecycle::Hung);
    if (!is_failed()) {
        cleanup_all();
    }
    protocol_.announce(Lifecycle::Cleaned);
    if (is_failed()) {
        set_routers(selected_, RouterCommand::RUN);
        cleanup_all();
    }
    protocol_.announce(Lifecycle::BothClean);

    if (!is_failed()) {
        for (const uint32_t w : peer_fed_completions(ports_[cable], kStaleCount)) {
            ASSERT_EQ(w, kStaleCount) << "the stale count did not stick";
        }
    }
    clear_rx();
    protocol_.announce(Lifecycle::Stale);
    next_attempt();
    connect_all();
    if (!is_failed()) {
        for (const uint32_t w : peer_fed_completions(ports_[cable], std::nullopt)) {
            EXPECT_EQ(w, 0u) << "the connect left a count";
        }
    }
    confirm_connected();

    if (is_failed()) {
        set_routers(selected_, RouterCommand::PAUSE);
    }
    protocol_.announce(Lifecycle::Parked);
    uint32_t sent = 0;
    if (!is_failed()) {
        sent = start_senders(cable, 0);
        ASSERT_GT(sent, peer_metadata(cable).vc2_receiver_channel_slots + kStaleCount);
        EXPECT_FALSE(finished_within(kSettle)) << "the parked peer took every packet";
    }
    protocol_.announce(Lifecycle::Sent);
    if (is_failed()) {
        set_routers(selected_, RouterCommand::RUN);
    }
    protocol_.announce(Lifecycle::Resumed);
    if (!is_failed()) {
        ASSERT_TRUE(finished_within(kFinishDeadline)) << "traffic after the reconnect never finished";
    }
    protocol_.announce(Lifecycle::Finished);
    uint32_t landed = 0;
    if (is_failed()) {
        landed = landed_when_still(protocol_, 0);
    }
    const uint32_t peer_landed = exchange_count(landed);
    if (!is_failed()) {
        EXPECT_EQ(peer_landed, sent);
    }
    disconnect_peer_domain(protocol_.sequence - 1);
}

// The peer must stay paused during injection because its credit frames replace the entire counter block.
void InterDomainCleanup::sender_ignores_credit_count(bool from_exit_chip, uint32_t count) {
    const size_t healthy_chips = is_failed() ? peer_rx_.size() : local_rx_.size();
    if (!from_exit_chip && healthy_chips < 2) {
        GTEST_SKIP() << "the healthy domain needs a chip besides the exit chip to send through a forwarding channel";
    }
    const size_t cable = selected_.front();
    clear_rx();
    ASSERT_TRUE(connect_peer_domain(protocol_.sequence - 1));

    uint32_t sent = 0;
    if (!is_failed()) {
        sent = start_senders(cable, 0, from_exit_chip);
        ASSERT_TRUE(finished_within(kFinishDeadline)) << "the first batch never finished";
    }
    protocol_.announce(Lifecycle::Sent);
    uint32_t landed = 0;
    if (is_failed()) {
        landed = landed_when_still(protocol_, 0);
        clear_rx();
        set_routers(selected_, RouterCommand::PAUSE);
    }
    protocol_.announce(Lifecycle::Parked);
    const uint32_t first_landed = exchange_count(landed);
    if (!is_failed()) {
        ASSERT_EQ(first_landed, sent) << "the first batch did not land whole";
        sent = start_senders(cable, 1, from_exit_chip);
        EXPECT_FALSE(finished_within(kSettle)) << "the parked peer took every packet";
        for (const uint32_t w : peer_fed_completions(ports_[cable], count)) {
            ASSERT_EQ(w, count) << "the written count did not stick";
        }
        std::this_thread::sleep_for(kSettle);
    }
    protocol_.announce(Lifecycle::Written);
    if (is_failed()) {
        set_routers(selected_, RouterCommand::RUN);
    }
    protocol_.announce(Lifecycle::Resumed);
    if (!is_failed()) {
        ASSERT_TRUE(finished_within(kFinishDeadline)) << "the second batch never finished";
    }
    protocol_.announce(Lifecycle::Finished);
    if (is_failed()) {
        landed = landed_when_still(protocol_, 1);
    }
    const uint32_t peer_landed = exchange_count(landed);
    if (!is_failed()) {
        EXPECT_EQ(peer_landed, sent);
    }
    disconnect_peer_domain(protocol_.sequence - 1);
}

// Keep the injected count above the batch size and positive under either signed or unsigned comparison.
constexpr uint32_t kHigherCount = 1u << 20;

TEST_F(InterDomainCleanup, SenderIgnoresLowerCreditCount) { sender_ignores_credit_count(false, 0); }

TEST_F(InterDomainCleanup, WorkerSenderIgnoresLowerCreditCount) { sender_ignores_credit_count(true, 0); }

TEST_F(InterDomainCleanup, SenderIgnoresHigherCreditCount) { sender_ignores_credit_count(false, kHigherCount); }

TEST_F(InterDomainCleanup, WorkerSenderIgnoresHigherCreditCount) { sender_ignores_credit_count(true, kHigherCount); }

TEST_F(InterDomainCleanup, CleanupIdle) {
    ASSERT_TRUE(connect_peer_domain(protocol_.sequence - 1));
    if (is_failed()) {
        set_routers(selected_, RouterCommand::PAUSE);
    }
    protocol_.announce(Lifecycle::Hung);
    if (!is_failed()) {
        std::vector<InterDomainRouterControl> was;
        for (size_t i : selected_) {
            was.push_back(get_inter_domain_control(ports_[i]));
        }
        cleanup_all();
        for (size_t k = 0; k < selected_.size(); ++k) {
            const auto c = get_inter_domain_control(ports_[selected_[k]]);
            EXPECT_EQ(c.sender_drained_packets, was[k].sender_drained_packets);
            EXPECT_EQ(c.drained_packets, was[k].drained_packets);
        }
    }
    next_attempt(false);
    if (!is_failed()) {
        const auto& port = ports_[selected_.front()];
        const auto confirmed = get_inter_domain_control(port);
        EXPECT_THAT(
            error_of([&] {
                connect_inter_domain(port, domain_, peer_metadata(selected_.front()), std::chrono::seconds(2));
            }),
            HasSubstr("no peer within"));
        const auto failed_connect = get_inter_domain_control(port);
        EXPECT_EQ(failed_connect.state, InterDomainState::DRAIN);
        EXPECT_EQ(failed_connect.marker_target, confirmed.marker_target) << "a failed connect cleared the wave";
        EXPECT_EQ(failed_connect.marker_count, confirmed.marker_count) << "a failed connect cleared the wave";
        write_control(port, offsetof(InterDomainRouterControl, marker_count), confirmed.marker_target + 1);
        EXPECT_THAT(error_of([&] { cleanup(*mesh_, ports_, peer_domain_, false); }), HasSubstr("more than its target"));
    }
    protocol_.announce(Lifecycle::Cleaned);
    if (is_failed()) {
        set_routers(selected_, RouterCommand::RUN);
        cleanup_all();
    }
    protocol_.announce(Lifecycle::Done);
}

TEST_F(InterDomainCleanup, CleanupUnknownPeer) {
    const auto expect_untouched = [&](uint32_t peer) {
        std::vector<InterDomainRouterControl> was;
        for (const auto& port : ports_) {
            was.push_back(get_inter_domain_control(port));
        }
        EXPECT_TRUE(cleanup(*mesh_, ports_, peer, false, std::chrono::seconds(3)).empty()) << "peer " << peer;
        for (size_t i = 0; i < ports_.size(); ++i) {
            EXPECT_TRUE(same_block(was[i], get_inter_domain_control(ports_[i]))) << ports_[i].node;
        }
    };
    expect_untouched(kUnknownDomain);
    expect_untouched(peer_domain_);
    ASSERT_TRUE(connect_peer_domain(protocol_.sequence - 1));
    expect_untouched(kUnknownDomain);
    protocol_.announce(Lifecycle::Checked);
    disconnect_peer_domain(protocol_.sequence - 1);
}

TEST_F(InterDomainCleanup, CleanupAfterHealthyDisconnect) {
    ASSERT_TRUE(connect_peer_domain(protocol_.sequence - 1));
    disconnect_peer_domain(protocol_.sequence - 1);
    std::vector<InterDomainRouterControl> was;
    for (const auto& port : ports_) {
        was.push_back(get_inter_domain_control(port));
    }
    for (size_t i : selected_) {
        EXPECT_EQ(was[i].state, InterDomainState::DRAIN);
        EXPECT_EQ(was[i].peer_domain_id, peer_domain_);
    }
    EXPECT_TRUE(cleanup(*mesh_, ports_, peer_domain_).empty());
    for (size_t i = 0; i < ports_.size(); ++i) {
        EXPECT_TRUE(same_block(was[i], get_inter_domain_control(ports_[i]))) << ports_[i].node;
    }
    protocol_.announce(Lifecycle::Done);
}

TEST_F(InterDomainCleanup, CleanupAfterHealthyDisconnectTimesOut) {
    ASSERT_TRUE(connect_peer_domain(protocol_.sequence - 1));
    if (is_failed()) {
        set_routers(selected_, RouterCommand::PAUSE);
    }
    protocol_.announce(Lifecycle::Hung);
    if (!is_failed()) {
        for (size_t i : selected_) {
            EXPECT_THROW(disconnect_inter_domain(ports_[i], std::chrono::seconds(2)), std::runtime_error);
            EXPECT_EQ(get_inter_domain_control(ports_[i]).state, InterDomainState::WAIT_PEER_MARKER)
                << ports_[i].node << ": the disconnect forced itself";
            EXPECT_THAT(
                error_of([&] { connect_inter_domain(ports_[i], domain_, peer_metadata(i), std::chrono::seconds(5)); }),
                HasSubstr(", not DRAIN"));
        }
        cleanup_all();
    }
    protocol_.announce(Lifecycle::Cleaned);
    if (is_failed()) {
        set_routers(selected_, RouterCommand::RUN);
        const auto affected = keys(cleanup(*mesh_, ports_, peer_domain_));
        const auto expected = selected_keys(selected_);
        EXPECT_TRUE(std::ranges::includes(expected, affected)) << "cleanup touched another peer";
        for (size_t i : selected_) {
            EXPECT_EQ(get_inter_domain_control(ports_[i]).state, InterDomainState::DRAIN);
        }
    }
    protocol_.announce(Lifecycle::Done);
}

TEST_F(InterDomainCleanup, CleanupStopsAtAStuckRouter) {
    const size_t healthy_chips = is_failed() ? peer_rx_.size() : local_rx_.size();
    if (healthy_chips < 2 || selected_.size() < 2) {
        GTEST_SKIP() << "needs a domain of more than one chip and more than one cable";
    }
    ASSERT_TRUE(connect_peer_domain(protocol_.sequence - 1));
    if (!is_failed()) {
        const size_t stuck = *std::min_element(selected_.begin(), selected_.end());
        set_routers({stuck}, RouterCommand::PAUSE);
        EXPECT_THAT(
            error_of([&] { cleanup(*mesh_, ports_, peer_domain_, false, std::chrono::seconds(3)); }),
            HasSubstr(fmt::format(
                "{} eth channel {}: forced router did not go back to DRAIN",
                ports_[stuck].node,
                ports_[stuck].eth_chan)));
        for (size_t i : selected_) {
            const auto c = get_inter_domain_control(ports_[i]);
            if (i == stuck) {
                EXPECT_EQ(c.marker_target, chips_.size()) << ports_[i].node << ": forced without its wave";
                EXPECT_NE(c.state, InterDomainState::DRAIN) << ports_[i].node;
            } else {
                EXPECT_EQ(c.state, InterDomainState::SERVICE_TRAFFIC)
                    << ports_[i].node << ": forced after the stuck one";
                EXPECT_EQ(c.marker_target, 0u) << ports_[i].node << ": given a wave after the stuck one";
            }
        }
        // RUNNING is optional here because the pending force request takes precedence over resuming service.
        FabricCommandInterface(MetalContext::instance().get_control_plane())
            .issue_command_to_router(ports_[stuck].node, ports_[stuck].eth_chan, RouterCommand::RUN);
        EXPECT_EQ(
            keys(cleanup(*mesh_, ports_, peer_domain_, true, std::chrono::seconds(30), std::chrono::seconds(1))),
            selected_keys(selected_));
        expect_confirmed();
    }
    protocol_.announce(Lifecycle::Cleaned);
    if (is_failed()) {
        cleanup_all();
    }
    protocol_.announce(Lifecycle::Done);
}

// A zero count distinguishes a resumed wave from a new wave seeded with the exit chip's count of one.
TEST_F(InterDomainCleanup, CleanupWaveTimeout) {
    const size_t healthy_chips = is_failed() ? peer_rx_.size() : local_rx_.size();
    if (healthy_chips < 2) {
        GTEST_SKIP() << "a domain of one chip confirms its wave with no marker";
    }
    ASSERT_TRUE(connect_peer_domain(protocol_.sequence - 1));
    if (is_failed()) {
        set_routers(selected_, RouterCommand::PAUSE);
    }
    protocol_.announce(Lifecycle::Hung);
    if (!is_failed()) {
        try {
            cleanup(*mesh_, ports_, peer_domain_, false, std::chrono::seconds(3));
            ADD_FAILURE() << "the wave was confirmed with no marker";
        } catch (const std::runtime_error& e) {
            log_info(tt::LogTest, "domain {}: wave timeout: {}", domain_, e.what());
        }
        std::vector<InterDomainRouterControl> pending;
        for (size_t i : selected_) {
            const auto c = get_inter_domain_control(ports_[i]);
            EXPECT_EQ(c.state, InterDomainState::DRAIN);
            EXPECT_EQ(c.marker_target, chips_.size());
            EXPECT_LT(c.marker_count, c.marker_target);
            pending.push_back(c);
        }
        for (size_t i : selected_) {
            EXPECT_THAT(
                error_of([&] { connect_inter_domain(ports_[i], domain_, peer_metadata(i), std::chrono::seconds(5)); }),
                HasSubstr("is not confirmed"));
        }
        for (size_t k = 0; k < selected_.size(); ++k) {
            EXPECT_TRUE(same_block(pending[k], get_inter_domain_control(ports_[selected_[k]])))
                << "a refused connect changed the router";
        }
        for (size_t i : selected_) {
            write_control(ports_[i], offsetof(InterDomainRouterControl, marker_count), 0);
        }
        EXPECT_THAT(
            error_of([&] { cleanup(*mesh_, ports_, peer_domain_, false, std::chrono::seconds(3)); }),
            HasSubstr("not confirmed within"));
        for (size_t i : selected_) {
            EXPECT_EQ(get_inter_domain_control(ports_[i]).marker_count, 0u) << ports_[i].node << ": wave restarted";
        }
        EXPECT_EQ(
            keys(cleanup(*mesh_, ports_, peer_domain_, true, std::chrono::seconds(30), std::chrono::seconds(1))),
            selected_keys(selected_));
        expect_confirmed();
    }
    protocol_.announce(Lifecycle::Cleaned);
    if (is_failed()) {
        set_routers(selected_, RouterCommand::RUN);
        cleanup_all();
    }
    protocol_.announce(Lifecycle::Done);
}

TEST_F(InterDomainCleanup, CleanupConfirmsSomeWaves) {
    constexpr uint32_t kDropped = 5;
    const size_t healthy_chips = is_failed() ? peer_rx_.size() : local_rx_.size();
    if (healthy_chips < 2 || selected_.size() < 2) {
        GTEST_SKIP() << "needs a domain of more than one chip and more than one cable";
    }
    ASSERT_TRUE(connect_peer_domain(protocol_.sequence - 1));
    if (is_failed()) {
        set_routers(selected_, RouterCommand::PAUSE);
    }
    protocol_.announce(Lifecycle::Hung);
    if (!is_failed()) {
        const size_t confirmed = selected_.front();
        const std::vector<size_t> rest(selected_.begin() + 1, selected_.end());
        for (size_t i : selected_) {
            write_control(ports_[i], offsetof(InterDomainRouterControl, sender_drained_packets), kDropped);
        }
        auto marker = std::async(std::launch::async, [&] {
            supply_markers(ports_[confirmed], std::chrono::seconds(10), std::chrono::milliseconds(0));
        });
        const auto error = error_of([&] { cleanup(*mesh_, ports_, peer_domain_, false, std::chrono::seconds(3)); });
        marker.get();
        EXPECT_THAT(error, HasSubstr("not confirmed within"));
        for (size_t i : selected_) {
            const auto c = get_inter_domain_control(ports_[i]);
            const auto named = fmt::format(" {} eth channel {} (", ports_[i].node, ports_[i].eth_chan);
            if (i == confirmed) {
                EXPECT_THAT(error, Not(HasSubstr(named)));
                EXPECT_EQ(c.marker_count, c.marker_target) << ports_[i].node;
                EXPECT_EQ(c.confirmed_sender_drained_packets, kDropped)
                    << ports_[i].node << ": drop count not recorded";
            } else {
                EXPECT_THAT(error, HasSubstr(named));
                EXPECT_LT(c.marker_count, c.marker_target) << ports_[i].node;
                EXPECT_EQ(c.confirmed_sender_drained_packets, 0u) << ports_[i].node;
            }
        }
        EXPECT_EQ(
            keys(cleanup(*mesh_, ports_, peer_domain_, true, std::chrono::seconds(30), std::chrono::seconds(1))),
            selected_keys(rest));
        expect_confirmed();
    }
    protocol_.announce(Lifecycle::Cleaned);
    if (is_failed()) {
        set_routers(selected_, RouterCommand::RUN);
        cleanup_all();
    }
    protocol_.announce(Lifecycle::Done);
}

TEST_F(InterDomainCleanup, CleanupCountsPacketsFromTheFailedDomain) {
    const size_t failed_chips = is_failed() ? local_rx_.size() : peer_rx_.size();
    if (failed_chips < 2) {
        GTEST_SKIP() << "the failed domain needs a chip besides the exit chip to send through a forwarding channel";
    }
    const size_t cable = selected_.front();
    ASSERT_TRUE(connect_peer_domain(protocol_.sequence - 1));
    if (is_failed()) {
        set_routers(selected_, RouterCommand::PAUSE);
    }
    protocol_.announce(Lifecycle::Hung);
    if (!is_failed()) {
        cleanup_all();
    }
    protocol_.announce(Lifecycle::Cleaned);

    uint32_t sent = 0;
    if (is_failed()) {
        set_routers(selected_, RouterCommand::RUN);
        sent = start_senders(cable, 0);
        ASSERT_GT(sent, peer_metadata(cable).vc2_receiver_channel_slots) << "too few packets to fill the peer's VC2";
        EXPECT_FALSE(finished_within(kSettle)) << "nothing stalled: the healthy domain returned credits from DRAIN";
    }
    protocol_.announce(Lifecycle::Sent);

    uint32_t received = 0;
    if (!is_failed()) {
        const auto moved = get_inter_domain_control(ports_[cable]);
        received = moved.drained_packets - moved.confirmed_drained_packets;
        EXPECT_GT(received, 0u) << "no packet of the failed domain reached the receiver";
        EXPECT_EQ(moved.sender_drained_packets, moved.confirmed_sender_drained_packets);
        EXPECT_THAT(
            error_of(
                [&] { connect_inter_domain(ports_[cable], domain_, peer_metadata(cable), std::chrono::seconds(5)); }),
            HasSubstr("dropped packets after its drain was confirmed"));
        EXPECT_EQ(keys(cleanup(*mesh_, ports_, peer_domain_)), selected_keys({cable}));
        expect_confirmed();
    }
    protocol_.announce(Lifecycle::Reconfirmed);
    const uint32_t peer_received = exchange_count(received);

    if (is_failed()) {
        const auto before = get_inter_domain_control(ports_[cable]);
        cleanup_all();
        ASSERT_TRUE(finished_within(kFinishDeadline)) << "the senders' work never finished after the cleanup";
        received = peer_received;
        const uint32_t dropped =
            get_inter_domain_control(ports_[cable]).sender_drained_packets - before.sender_drained_packets;
        EXPECT_EQ(received + dropped, sent) << "received " << received << ", dropped " << dropped;
    }
    protocol_.announce(Lifecycle::Done);
}

TEST_F(InterDomainCleanup, DisconnectInDrainLeavesThePortConnectable) {
    const size_t cable = selected_.front();
    const auto expect_disconnect_untouched = [&] {
        for (size_t i : selected_) {
            const auto was = get_inter_domain_control(ports_[i]);
            EXPECT_EQ(error_of([&] { disconnect_inter_domain(ports_[i], std::chrono::seconds(2)); }), "")
                << ports_[i].node;
            EXPECT_TRUE(same_block(was, get_inter_domain_control(ports_[i]))) << ports_[i].node;
        }
    };
    expect_disconnect_untouched();
    ASSERT_TRUE(connect_peer_domain(protocol_.sequence - 1));
    disconnect_peer_domain(protocol_.sequence - 1);
    expect_disconnect_untouched();
    for (size_t i : selected_) {
        const uint32_t word = request(ports_[i], InterDomainCommand::FORCE_DISCONNECT);
        EXPECT_TRUE(control_when(
                        ports_[i],
                        [word](const InterDomainRouterControl& c) {
                            return c.command_ack == word && c.state == InterDomainState::DRAIN;
                        })
                        .has_value())
            << ports_[i].node << ": a forced request in DRAIN was never finished";
    }
    clear_rx();
    protocol_.announce(Lifecycle::Forced);
    next_attempt();
    ASSERT_TRUE(connect_peer_domain(protocol_.sequence - 1));
    uint32_t sent = 0;
    if (!is_failed()) {
        sent = start_senders(cable, 0, true);
        ASSERT_TRUE(finished_within(kFinishDeadline)) << "traffic after the reconnect never finished";
    }
    protocol_.announce(Lifecycle::Sent);
    uint32_t landed = 0;
    if (is_failed()) {
        landed = landed_when_still(protocol_, 0);
    }
    const uint32_t peer_landed = exchange_count(landed);
    if (!is_failed()) {
        EXPECT_EQ(peer_landed, sent);
    }
    disconnect_peer_domain(protocol_.sequence - 1);
}

TEST_F(InterDomainCleanup, CleanupRecoversARouterLeftConnecting) {
    if (!is_failed()) {
        for (size_t i : selected_) {
            const auto& port = ports_[i];
            const auto& md = peer_metadata(i);
            write_control(port, offsetof(InterDomainRouterControl, local_domain_id), domain_);
            write_control(port, offsetof(InterDomainRouterControl, peer_domain_id), md.domain_id);
            write_control(
                port, offsetof(InterDomainRouterControl, peer_vc2_receiver_addr), md.vc2_receiver_channel_addr);
            write_control(
                port, offsetof(InterDomainRouterControl, peer_vc2_receiver_slots), md.vc2_receiver_channel_slots);
            write_control(
                port, offsetof(InterDomainRouterControl, peer_max_packet_size_bytes), md.max_packet_size_bytes);
            request(port, InterDomainCommand::CONNECT);
            EXPECT_TRUE(
                control_when(
                    port, [](const InterDomainRouterControl& c) { return c.state == InterDomainState::CONNECT; })
                    .has_value())
                << port.node << ": the request never started a connect";
        }
        cleanup_all();
    }
    protocol_.announce(Lifecycle::Cleaned);
    next_attempt();
    ASSERT_TRUE(connect_peer_domain(protocol_.sequence - 1));
    disconnect_peer_domain(protocol_.sequence - 1);
}

TEST_F(InterDomainCleanup, ConnectTimeoutRestoresThePeer) {
    ASSERT_TRUE(connect_peer_domain(protocol_.sequence - 1));
    disconnect_peer_domain(protocol_.sequence - 1);
    next_attempt();
    if (!is_failed()) {
        for (size_t i : selected_) {
            auto md = peer_metadata(i);
            md.domain_id = kUnknownDomain;
            const auto was = get_inter_domain_control(ports_[i]);
            EXPECT_THAT(
                error_of([&] { connect_inter_domain(ports_[i], domain_, md, std::chrono::seconds(2)); }),
                HasSubstr("no peer within"));
            const auto c = get_inter_domain_control(ports_[i]);
            EXPECT_EQ(c.state, InterDomainState::DRAIN) << ports_[i].node;
            EXPECT_FALSE(inter_domain_request_pending(c.command, c.command_ack)) << ports_[i].node;
            EXPECT_EQ(c.peer_domain_id, was.peer_domain_id) << ports_[i].node << ": the failed connect's peer stayed";
            EXPECT_EQ(c.connect_failures, was.connect_failures + 1) << ports_[i].node;
        }
    }
    protocol_.announce(Lifecycle::TimedOut);
    next_attempt();
    ASSERT_TRUE(connect_peer_domain(protocol_.sequence - 1));
    disconnect_peer_domain(protocol_.sequence - 1);
}

TEST_F(InterDomainCleanup, RequestsAreNumberedAndFinished) {
    std::map<size_t, uint32_t> number;
    for (size_t i : selected_) {
        number[i] = inter_domain_request_number(get_inter_domain_control(ports_[i]).command);
    }
    const auto expect_requests = [&](uint32_t requests, const char* call) {
        for (size_t i : selected_) {
            const auto c = get_inter_domain_control(ports_[i]);
            EXPECT_FALSE(inter_domain_request_pending(c.command, c.command_ack)) << ports_[i].node << " after " << call;
            EXPECT_EQ(inter_domain_request_number(c.command), number[i] + requests)
                << ports_[i].node << " after " << call;
            number[i] = inter_domain_request_number(c.command);
        }
    };

    connect_all();
    expect_requests(1, "a connect");
    for (size_t i : selected_) {
        EXPECT_THAT(
            error_of([&] { connect_inter_domain(ports_[i], domain_, peer_metadata(i), std::chrono::seconds(2)); }),
            HasSubstr(", not DRAIN"));
    }
    expect_requests(0, "a refused connect");
    confirm_connected();
    disconnect_all();
    expect_requests(1, "a disconnect");
    disconnect_all();
    expect_requests(0, "a disconnect in DRAIN");
    protocol_.announce(Lifecycle::Disconnected);
    next_attempt();
    if (!is_failed()) {
        for (size_t i : selected_) {
            auto md = peer_metadata(i);
            md.domain_id = kUnknownDomain;
            EXPECT_THAT(
                error_of([&] { connect_inter_domain(ports_[i], domain_, md, std::chrono::seconds(2)); }),
                HasSubstr("no peer within"));
        }
        expect_requests(2, "a connect that timed out");
    }
    protocol_.announce(Lifecycle::TimedOut);
    next_attempt();
    connect_all();
    expect_requests(1, "a connect");
    confirm_connected();
    EXPECT_EQ(keys(cleanup(*mesh_, ports_, peer_domain_)), selected_keys(selected_));
    expect_requests(1, "a cleanup");
    EXPECT_TRUE(cleanup(*mesh_, ports_, peer_domain_).empty());
    expect_requests(0, "a cleanup with nothing to do");
    protocol_.announce(Lifecycle::Done);
}

TEST_F(InterDomainCleanup, DisconnectIgnoresAnOldSessionMarker) {
    const auto& first = ports_[selected_.front()];
    ASSERT_TRUE(connect_peer_domain(protocol_.sequence - 1));

    std::future<std::string> connecting;
    if (!is_failed()) {
        cleanup_all();
    }
    next_attempt(false);
    if (!is_failed()) {
        connecting = std::async(std::launch::async, [&] {
            return error_of([&] {
                for (size_t i : selected_) {
                    connect_inter_domain(ports_[i], domain_, peer_metadata(i), std::chrono::seconds(60));
                }
            });
        });
        EXPECT_TRUE(
            control_when(first, [](const InterDomainRouterControl& c) { return c.state == InterDomainState::CONNECT; })
                .has_value())
            << first.node << ": the connect never started";
    }
    protocol_.announce(Lifecycle::Connecting);
    if (is_failed()) {
        for (size_t i : selected_) {
            EXPECT_THAT(
                error_of([&] { disconnect_inter_domain(ports_[i], std::chrono::seconds(3)); }),
                HasSubstr("no disconnect from the peer"));
        }
        cleanup_all();
        connect_all();
    } else {
        EXPECT_EQ(connecting.get(), "");
    }
    confirm_connected();

    std::future<std::string> disconnecting;
    if (!is_failed()) {
        disconnecting = std::async(std::launch::async, [&] {
            return error_of([&] {
                for (size_t i : selected_) {
                    disconnect_inter_domain(ports_[i]);
                }
            });
        });
        const auto c = control_when(first, [](const InterDomainRouterControl& now) {
            return now.state == InterDomainState::WAIT_PEER_MARKER || now.state == InterDomainState::DRAIN;
        });
        ASSERT_TRUE(c.has_value()) << first.node << ": the disconnect never started";
        EXPECT_EQ(c->state, InterDomainState::WAIT_PEER_MARKER) << first.node << ": the disconnect took an old marker";
        EXPECT_NE(disconnecting.wait_for(std::chrono::seconds(0)), std::future_status::ready)
            << "the disconnect returned while the peer still serves";
    } else {
        for (size_t i : selected_) {
            EXPECT_EQ(get_inter_domain_control(ports_[i]).state, InterDomainState::SERVICE_TRAFFIC) << ports_[i].node;
        }
    }
    protocol_.announce(Lifecycle::Disconnecting);
    if (is_failed()) {
        disconnect_all();
    } else {
        EXPECT_EQ(disconnecting.get(), "");
    }
    for (size_t i : selected_) {
        EXPECT_EQ(get_inter_domain_control(ports_[i]).state, InterDomainState::DRAIN) << ports_[i].node;
    }
    protocol_.announce(Lifecycle::Done);
}

TEST_F(InterDomainCleanup, ReconnectWhileThePeerStillSends) {
    if (local_rx_.size() < 2 || peer_rx_.size() < 2) {
        GTEST_SKIP() << "each domain needs a chip besides the exit chip to send through a forwarding channel";
    }
    const size_t cable = selected_.front();
    const auto& port = ports_[cable];
    clear_rx();
    ASSERT_TRUE(connect_peer_domain(protocol_.sequence - 1));

    uint32_t old_sent = 0;
    if (is_failed()) {
        set_routers(selected_, RouterCommand::PAUSE);
        old_sent = start_senders(cable, 0);
    }
    protocol_.announce(Lifecycle::Hung);

    std::future<std::string> connecting;
    uint32_t drained_before = 0;
    if (!is_failed()) {
        cleanup_all();
        drained_before = get_inter_domain_control(port).drained_packets;
    }
    const auto old_session = protocol_;
    next_attempt(false);
    if (!is_failed()) {
        connecting = std::async(std::launch::async, [&] {
            return error_of([&] {
                for (size_t i : selected_) {
                    connect_inter_domain(ports_[i], domain_, peer_metadata(i), std::chrono::seconds(60));
                }
            });
        });
        EXPECT_TRUE(
            control_when(port, [](const InterDomainRouterControl& c) { return c.state == InterDomainState::CONNECT; })
                .has_value())
            << port.node << ": the connect never started";
    }
    protocol_.announce(Lifecycle::Connecting);

    if (is_failed()) {
        set_routers(selected_, RouterCommand::RUN);
    } else {
        EXPECT_TRUE(
            control_when(
                port,
                [drained_before](const InterDomainRouterControl& c) { return c.drained_packets != drained_before; })
                .has_value())
            << port.node << ": no packet of the old session was counted while the router connects";
    }
    protocol_.announce(Lifecycle::Received);

    uint32_t dropped = 0;
    if (is_failed()) {
        const auto before = get_inter_domain_control(port);
        EXPECT_EQ(keys(cleanup(*mesh_, ports_, peer_domain_)), selected_keys(selected_));
        ASSERT_TRUE(finished_within(kFinishDeadline)) << "the old batch never finished after the cleanup";
        // Drain confirmation covers only the drops recorded at confirmation time.
        const auto affected = keys(cleanup(*mesh_, ports_, peer_domain_));
        EXPECT_TRUE(std::ranges::includes(selected_keys(selected_), affected)) << "cleanup touched another peer";
        expect_confirmed();
        dropped = get_inter_domain_control(port).sender_drained_packets - before.sender_drained_packets;
        clear_rx();
        connect_all();
    } else {
        EXPECT_EQ(connecting.get(), "");
    }
    uint32_t received = 0;
    if (!is_failed()) {
        received = get_inter_domain_control(port).drained_packets - drained_before;
    }
    confirm_connected();
    const uint32_t peer_received = exchange_count(received);
    if (is_failed()) {
        received = peer_received;
        EXPECT_EQ(received + dropped, old_sent) << "received " << received << ", dropped " << dropped;
    } else {
        EXPECT_EQ(landed_when_still(old_session, 0), 0u) << "a packet of the old session was delivered in the new one";
    }

    const uint32_t sent = start_senders(cable, 1);
    ASSERT_TRUE(finished_within(kFinishDeadline)) << "the new batch never finished";
    protocol_.announce(Lifecycle::Sent);
    const uint32_t landed = landed_when_still(protocol_, 1);
    const uint32_t peer_landed = exchange_count(landed);
    EXPECT_EQ(peer_landed, sent);
    disconnect_peer_domain(protocol_.sequence - 1);
}

}  // namespace
}  // namespace tt::tt_fabric::inter_domain_test
