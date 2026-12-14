// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// TT_METAL_FABRIC_ETH_FEC_DECODER_BYPASS (Blackhole, two-ERISC fabric routers): while the fabric runs, every fabric
// Ethernet core has its RX FEC decoder bypassed (rx_pcs_Cfg_2 bit 8) and its fabric TX queues' resend timeout
// (ETH_TXQ_REMOTE_SEQ_TIMEOUT) set to 4000 cycles; after the fabric is torn down both read back as before. Without the
// flag the router leaves both alone.

#include <gtest/gtest.h>

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <tuple>
#include <vector>

#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>

#include "impl/context/metal_context.hpp"
#include "llrt/tt_cluster.hpp"
#include "tt_metal/fabric/control_plane.hpp"

namespace tt::tt_fabric::fabric_router_tests {
namespace {

using tt::tt_metal::CoreCoord;

constexpr uint64_t kRxPcsCfg2 = 0xFFBA3634;        // rx_pcs_Cfg_2
constexpr uint32_t kRxFecDecoderBypass = 1u << 8;  // its RX FEC decoder bypass bit
constexpr uint64_t kTxqBase = 0xFFB90000;          // TXQ q's registers at kTxqBase + q * kTxqStride
constexpr uint64_t kTxqStride = 0x1000;
constexpr uint64_t kTxqRemoteSeqTimeout = 0x48;  // ETH_TXQ_REMOTE_SEQ_TIMEOUT
constexpr uint32_t kFabricResendTimeout = 4000;  // the router's value under the flag
constexpr uint32_t kFabricTxqs = 2;              // a two-ERISC router's sender (0) and receiver (1) queues

// rx_pcs_Cfg_2 and the fabric TX queues' resend timeouts of one Ethernet core.
using LinkRegs = std::tuple<uint32_t, uint32_t, uint32_t>;
using EthCore = std::pair<ChipId, CoreCoord>;  // chip, virtual Ethernet core

LinkRegs read_link_regs(const EthCore& core) {
    const auto& cluster = tt::tt_metal::MetalContext::instance().get_cluster();
    uint32_t v[1 + kFabricTxqs] = {};
    const tt_cxy_pair target(core.first, core.second);
    cluster.read_reg(&v[0], target, kRxPcsCfg2);
    for (uint32_t q = 0; q < kFabricTxqs; q++) {
        cluster.read_reg(&v[1 + q], target, kTxqBase + kTxqStride * q + kTxqRemoteSeqTimeout);
    }
    return {v[0], v[1], v[2]};
}

// Opens every device with a 2D fabric, runs `while_up` on the fabric's Ethernet cores, and tears the fabric down.
template <typename F>
void with_fabric(bool decoder_bypass, F&& while_up) {
    auto& rtoptions = tt::tt_metal::MetalContext::instance().rtoptions();
    rtoptions.set_fabric_eth_fec_decoder_bypass(decoder_bypass);
    std::vector<ChipId> ids;
    for (ChipId id = 0; id < static_cast<ChipId>(tt::tt_metal::GetNumAvailableDevices()); id++) {
        ids.push_back(id);
    }
    tt::tt_fabric::SetFabricConfig(tt::tt_fabric::FabricConfig::FABRIC_2D);
    const auto& dispatch_core_config = tt::tt_metal::MetalContext::instance().resolve_dispatch_core_config();
    auto devices = tt::tt_metal::distributed::MeshDevice::create_unit_meshes(
        ids, DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE, 1, dispatch_core_config);
    const auto& cluster = tt::tt_metal::MetalContext::instance().get_cluster();
    const auto& control_plane = tt::tt_metal::MetalContext::instance().get_control_plane();
    std::vector<EthCore> cores;
    for (ChipId id : ids) {
        for (const auto& [chan, direction] :
             control_plane.get_active_fabric_eth_channels(control_plane.get_fabric_node_id_from_physical_chip_id(id))) {
            cores.emplace_back(id, cluster.get_virtual_eth_core_from_channel(id, chan));
        }
    }
    while_up(cores);
    for (auto& [id, device] : devices) {
        device->close();
    }
    devices.clear();
    tt::tt_fabric::SetFabricConfig(tt::tt_fabric::FabricConfig::DISABLED);
    rtoptions.set_fabric_eth_fec_decoder_bypass(false);
}

}  // namespace

TEST(FabricFecDecoderBypass, SetWhileFabricRunsAndRestoredAtTeardown) {
    const auto& rtoptions = tt::tt_metal::MetalContext::instance().rtoptions();
    if (tt::tt_metal::MetalContext::instance().get_cluster().arch() != tt::ARCH::BLACKHOLE ||
        tt::tt_metal::GetNumAvailableDevices() < 2 || !rtoptions.get_enable_2_erisc_mode() ||
        rtoptions.get_target_device() == tt::TargetDevice::Simulator) {
        GTEST_SKIP() << "Needs two or more Blackhole chips with two-ERISC fabric routers, on silicon";
    }
    const bool saved = rtoptions.get_fabric_eth_fec_decoder_bypass();

    // Without the flag the router leaves both settings as it found them: those are the values to come back to.
    std::vector<EthCore> cores;
    std::map<EthCore, LinkRegs> before;
    with_fabric(false, [&](const std::vector<EthCore>& up) {
        cores = up;
        for (const auto& core : cores) {
            before[core] = read_link_regs(core);
        }
    });
    ASSERT_FALSE(cores.empty()) << "no fabric Ethernet cores";
    for (const auto& core : cores) {
        EXPECT_EQ(std::get<0>(before[core]) & kRxFecDecoderBypass, 0u)
            << "chip " << core.first << " eth " << core.second.str() << ": decoder bypassed with the flag off";
        EXPECT_EQ(read_link_regs(core), before[core])
            << "chip " << core.first << " eth " << core.second.str() << ": changed by a run without the flag";
    }

    // With the flag: bypassed and shortened while the fabric runs.
    with_fabric(true, [&](const std::vector<EthCore>& up) {
        EXPECT_EQ(up.size(), cores.size());
        for (const auto& core : up) {
            const auto [pcs, txq0, txq1] = read_link_regs(core);
            EXPECT_NE(pcs & kRxFecDecoderBypass, 0u)
                << "chip " << core.first << " eth " << core.second.str() << ": decoder not bypassed";
            EXPECT_EQ(txq0, kFabricResendTimeout) << "chip " << core.first << " eth " << core.second.str();
            EXPECT_EQ(txq1, kFabricResendTimeout) << "chip " << core.first << " eth " << core.second.str();
        }
    });

    // Torn down: every core reads back exactly as before.
    for (const auto& core : cores) {
        EXPECT_EQ(read_link_regs(core), before[core])
            << "chip " << core.first << " eth " << core.second.str() << ": not restored at teardown";
    }

    tt::tt_metal::MetalContext::instance().rtoptions().set_fabric_eth_fec_decoder_bypass(saved);
}

}  // namespace tt::tt_fabric::fabric_router_tests
