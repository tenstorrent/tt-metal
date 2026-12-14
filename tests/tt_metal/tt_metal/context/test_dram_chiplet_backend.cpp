// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Backend checks. These open a Cluster directly and use the host NOC tag, so they stay out of the
// contract suite. A PCIe/ATT backend would replace this file; the contract tests would not change.
#include <gtest/gtest.h>

#include <fmt/format.h>

#include <cstdint>
#include <cstdlib>

#include "dev_mem_map.h"
#include "llrt/rtoptions.hpp"
#include "llrt/tt_cluster.hpp"
#include "dram_chiplet_contract.hpp"

namespace tt::tt_metal {
namespace {
using namespace dram_chiplet_contract;

bool backend_transport_configured() {
    const bool emu = std::getenv("TT_METAL_EMU_SERVER") != nullptr && std::getenv("TT_METAL_EMU_SOC_DESC") != nullptr;
    const bool jtag = std::getenv("TT_METAL_GRENDEL_JTAG_SERVER") != nullptr &&
                      std::getenv("TT_METAL_GRENDEL_JTAG_SOC_DESC") != nullptr;
    return emu || jtag;
}

class DramCceSramRoundTripThroughMetalCluster : public ::testing::TestWithParam<uint32_t> {};

TEST_P(DramCceSramRoundTripThroughMetalCluster, RoundTrip) {
    if (!backend_transport_configured()) {
        GTEST_SKIP() << "Set TT_METAL_EMU_SERVER=host:port and TT_METAL_EMU_SOC_DESC=<DRAM chiplet YAML>.";
    }

    llrt::RunTimeOptions rtoptions;
    Cluster cluster(rtoptions);

    ASSERT_EQ(cluster.arch(), tt::ARCH::QUASAR);
    ASSERT_EQ(cluster.all_chip_ids().size(), 1);

    constexpr ChipId chip_id = 0;
    const uint32_t dram_cce_index = GetParam();
    const auto& soc_desc = cluster.get_soc_desc(chip_id);
    const uint32_t num_dram_cces = num_dram_cces_from_soc(soc_desc);
    if (dram_cce_index >= num_dram_cces) {
        GTEST_SKIP() << "Configured descriptor exposes only " << num_dram_cces << " CCEs.";
    }
    const CoreCoord dram_cce = translated_dram_core(soc_desc, dram_cce_index);
    constexpr uint64_t address = MEM_DRISC_L1_NOC_OFFSET + kDramCceSramTestOffset;
    const uint32_t written = 0xC0FFEE01 + dram_cce_index;
    uint32_t read_back = 0;

    cluster.write_core(&written, sizeof(written), {chip_id, dram_cce}, address);
    cluster.read_core(&read_back, sizeof(read_back), {chip_id, dram_cce}, address);

    EXPECT_EQ(read_back, written);
}

TEST(DramChipletEmu, DramCceSramChannelsDoNotAliasThroughMetalCluster) {
    if (!backend_transport_configured()) {
        GTEST_SKIP() << "Set TT_METAL_EMU_SERVER=host:port and TT_METAL_EMU_SOC_DESC=<DRAM chiplet YAML>.";
    }

    llrt::RunTimeOptions rtoptions;
    Cluster cluster(rtoptions);

    ASSERT_EQ(cluster.arch(), tt::ARCH::QUASAR);
    ASSERT_EQ(cluster.all_chip_ids().size(), 1);

    constexpr ChipId chip_id = 0;
    const auto& soc_desc = cluster.get_soc_desc(chip_id);
    const uint32_t num_dram_cces = num_dram_cces_from_soc(soc_desc);
    ASSERT_GE(num_dram_cces, 2u);

    // Every channel is written before any is read: an aliasing window only shows up once a later
    // channel has landed on top of an earlier one.
    constexpr uint64_t address = MEM_DRISC_L1_NOC_OFFSET + kDramCceSramTestOffset;
    for (uint32_t dram_cce_index = 0; dram_cce_index < num_dram_cces; ++dram_cce_index) {
        const uint32_t written = 0xC0FFEE01 + dram_cce_index;
        cluster.write_core(
            &written, sizeof(written), {chip_id, translated_dram_core(soc_desc, dram_cce_index)}, address);
    }
    for (uint32_t dram_cce_index = 0; dram_cce_index < num_dram_cces; ++dram_cce_index) {
        uint32_t read_back = 0;
        cluster.read_core(
            &read_back, sizeof(read_back), {chip_id, translated_dram_core(soc_desc, dram_cce_index)}, address);
        EXPECT_EQ(read_back, 0xC0FFEE01 + dram_cce_index) << "CCE" << dram_cce_index;
    }
}

INSTANTIATE_TEST_SUITE_P(
    DramChipletEmu,
    DramCceSramRoundTripThroughMetalCluster,
    ::testing::ValuesIn(dram_cce_indices()),
    dram_cce_param_name);

}  // namespace
}  // namespace tt::tt_metal
