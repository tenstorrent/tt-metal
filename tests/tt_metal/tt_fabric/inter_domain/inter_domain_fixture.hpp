// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <gtest/gtest.h>

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include <internal/fabric/inter_domain.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include "domain_traffic.hpp"

namespace tt::tt_fabric::inter_domain_test {

using internal::InterDomainMetadata;
using internal::InterDomainPort;
using tt_metal::CoreCoord;
using tt_metal::Program;
namespace distributed = tt_metal::distributed;

constexpr uint32_t kNumPackets = 4;  // per pair
constexpr uint32_t kPacketSize = 1024;
constexpr uint32_t kBytes = kNumPackets * kPacketSize;
constexpr uint32_t kWords = kBytes / sizeof(uint32_t);
constexpr uint32_t kWordsPerPacket = kPacketSize / sizeof(uint32_t);
constexpr uint32_t kHeaderOffset = 0;
constexpr uint32_t kSrcOffset = 4096;  // a sender's data, a pair after another
constexpr uint32_t kDstOffset = 4096;  // on kCore, a slot per sending chip
inline const CoreCoord kCore{0, 0};    // receives; the senders are on the cores after it

struct PortInfo {
    uint64_t asic = 0;
    uint64_t peer_asic = 0;
    uint32_t chan = 0;
    uint32_t peer_chan = 0;
    InterDomainMetadata md{};
    uint32_t mesh = 0, chip = 0, plane = 0;
    uint32_t action = 0;  // its link's direction bit
};
struct RxInfo {
    uint64_t asic = 0;
    uint32_t x = 0, y = 0, addr = 0;
    uint32_t mesh = 0, chip = 0, reserved = 0;
};
static_assert(sizeof(PortInfo) == 72 && std::has_unique_object_representations_v<PortInfo>);
static_assert(sizeof(RxInfo) == 32 && std::has_unique_object_representations_v<RxInfo>);

using RxMap = std::map<uint64_t, RxInfo>;
using CableKey = std::pair<uint64_t, uint64_t>;

struct Cable {
    PortInfo exit;
    PortInfo peer;
    std::optional<InterDomainPort> port;
    uint32_t min_asic_chan = 0;
};
using CableMap = std::map<CableKey, Cable>;

struct LocalChip {
    distributed::MeshCoordinate coord{0, 0};
    ChipId id = 0;
    FabricNodeId node{MeshId{0}, 0};
};
using LocalChipMap = std::map<uint64_t, LocalChip>;

// One worker per sending chip and cable, sending to each destination in `to` in turn.
struct SendSpec {
    uint64_t from = 0;
    const Cable* cable = nullptr;
    std::vector<uint64_t> to;
};

// Write worker L1 at a byte address and wait for the write to become visible.
void write_worker_l1(ChipId chip, CoreCoord logical_core, uint32_t addr, const std::vector<uint32_t>& data);

// Read a whole number of words from a worker at a byte address.
std::vector<uint32_t> read_worker_l1(ChipId chip, CoreCoord logical_core, uint32_t addr, uint32_t bytes);

class InterDomainFixture : public ::testing::Test {
protected:
    inline static ::testing::TestEventListener* abort_listener_ = nullptr;

    DomainProtocol protocol_;
    FabricConfig fabric_ = FabricConfig::DISABLED;
    std::optional<uint8_t> routing_planes_;
    std::shared_ptr<distributed::MeshDevice> mesh_;
    uint32_t domain_ = 0;
    uint32_t peer_domain_ = 0;
    uint32_t my_mesh_ = 0;
    uint32_t closes_ = 0;
    std::optional<uint32_t> late_domain_;
    bool active_ = false;
    bool saved_graph_builder_ = false;
    bool saved_inter_domain_ = false;

    LocalChipMap chips_;
    CableMap cables_;
    std::optional<CableFlowSnapshot> idle_;
    RxMap local_rx_;
    RxMap peer_rx_;

    // Abort the MPI job on fatal assertions so other ranks cannot hang in a collective.
    static void SetUpTestSuite();

    // Detach the fatal listener after the last case in this suite.
    static void TearDownTestSuite();

    // Save process options and open the first epoch unless this rank belongs to the late domain.
    void SetUp() override;

    // All ranks in this domain open one epoch together. No peer participation is required.
    void open_domain();

    // All local ranks retire the epoch after workloads and cable users have finished.
    void close_domain();

    // Close any remaining epoch, meet all ranks at the case boundary and restore process options.
    void TearDown() override;

    // Both domains rebuild the cable and receive maps before connecting the current pair of epochs.
    void exchange_with_peer(bool expect_idle = true);

    // Force the full peer set and verify the affected routers and their recorded drop counts.
    void cleanup_all() const;

    // Check for a confirmed wave on all selected routers, including ones confirmed by an earlier call.
    void expect_confirmed() const;

    // Collective on the live domain. The receiver verifies the session payload before the peer may reopen.
    void verify_survivor_traffic(uint32_t round) const;

    // Connect local ports in cable order, stopping this rank at its first failure. Every rank exchanges the
    // result after its last blocking call. Only unanimous success permits submissions.
    [[nodiscard]] bool connect_peer_domain(uint32_t round, bool inject_connect_failure = false) const;

    // Disconnects local cables in `cables_` key order (DISCONNECT_ROUTERS) with no collective between calls, then
    // synchronizes the domains.
    void disconnect_peer_domain(uint32_t round) const;

    // Add a worker to a caller-owned program and append its destinations to my_sent. The caller submits the program.
    uint32_t add_sender_worker(
        Program& program,
        uint32_t slot,
        uint32_t round,
        const SendSpec& send,
        std::vector<SentRecord>& my_sent,
        uint32_t num_packets = kNumPackets) const;

    // A cable router's worker, forwarding, receiver and downstream stream registers: idle before traffic, and again
    // once its traffic has drained.
    std::vector<uint32_t> read_router_flow_counts(const InterDomainPort& port) const;

private:
    // Index the chips owned by this rank for the lifetime of its mesh.
    void discover_local_chips();

    // Exchanges PortInfo across domains (EXCHANGE_METADATA_HOST) and pairs cables between `domain_` and
    // `peer_domain_` in minmax(asic, peer_asic) order, keeping the lowest channel on the lower ASIC.
    void exchange_domain_ports(bool expect_idle);

    // Exchanges RxInfo across domains (EXCHANGE_METADATA_HOST) and indexes `local_rx_` and `peer_rx_` by ASIC ID.
    void exchange_metadata_host_rx();

    // Read all paired local ports using their physical identity, independent of the peer.
    CableFlowSnapshot snapshot_idle_cables() const;
};

}  // namespace tt::tt_fabric::inter_domain_test
