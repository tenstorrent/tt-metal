// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <array>
#include <cstdint>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-umd/soc_arch_descriptor.hpp>
#include <tt-umd/soc_descriptor.hpp>
#include <tt-umd/types/arch.hpp>
#include <tt-umd/types/cluster_descriptor_types.hpp>
#include <tt-umd/types/core_coordinates.hpp>

#include "device_fixture.hpp"
#include "distributed/mesh_device_impl.hpp"
#include "impl/context/metal_context.hpp"
#include "llrt/metal_soc_descriptor.hpp"

namespace tt::tt_metal {

class DramSubchannelHelperFixture : public BlackholeSingleCardFixture {};

TEST_F(DramSubchannelHelperFixture, PicksUnreservedSubchannelPerBank) {
    const auto& soc_desc = MetalContext::instance().get_cluster().get_soc_desc(this->device().get_device_ids()[0]);

    const uint32_t num_banks = soc_desc.get_num_dram_views();
    const uint32_t num_subchannels = soc_desc.get_grid_size(tt::CoreType::DRAM).y;
    ASSERT_GT(num_banks, 0u);
    ASSERT_GT(num_subchannels, 1u);

    for (uint32_t bank = 0; bank < num_banks; ++bank) {
        std::set<std::pair<size_t, size_t>> reserved;
        for (const auto& c : soc_desc.dram_view_worker_cores.at(bank)) {
            reserved.emplace(c.x, c.y);
        }
        for (const auto& c : soc_desc.dram_view_eth_cores.at(bank)) {
            reserved.emplace(c.x, c.y);
        }

        // Logical/compacted channel — get_dram_core_for_channel indexes the compacted DRAM grid,
        // so on a harvested board this must match what pick_unused_dram_logical_core uses (passing
        // the raw physical channel here indexes the wrong core and the harvested grid throws).
        const size_t channel = soc_desc.get_channel_for_dram_view(static_cast<int>(bank));
        uint32_t expected_free = num_subchannels;
        for (uint32_t sub = 0; sub < num_subchannels; ++sub) {
            tt::umd::CoreCoord coord = soc_desc.get_dram_core_for_channel(
                static_cast<int>(channel), static_cast<int>(sub), tt::CoordSystem::TRANSLATED);
            if (!reserved.contains({coord.x, coord.y})) {
                expected_free = sub;
                break;
            }
        }
        ASSERT_LT(expected_free, num_subchannels) << "Test setup error: no free subchannel for bank " << bank;

        const CoreCoord expected_logical =
            soc_desc.get_logical_dram_core_for_subchannel(static_cast<int>(bank), static_cast<int>(expected_free));
        const CoreCoord picked_logical =
            this->device().impl().pick_unused_dram_logical_core(this->device().impl().get_devices()[0], bank);
        EXPECT_EQ(picked_logical, expected_logical) << "Mismatch for bank " << bank;

        tt::umd::CoreCoord picked_coord = soc_desc.get_dram_core_for_channel(
            static_cast<int>(channel), static_cast<int>(expected_free), tt::CoordSystem::TRANSLATED);
        EXPECT_FALSE(reserved.contains({picked_coord.x, picked_coord.y}))
            << "Picked logical core for bank " << bank << " collides with a worker/eth endpoint";
    }
}

// A DRAM sender mapping is resolved against one device and then reused for the whole mesh, which
// only holds while a logical y names the same endpoint role on every bank and every device. That is
// the property to hold the descriptor to -- not the order it happens to build the table in: y=0 the
// syseng-owned NOC0 worker endpoint, y=1 the NOC1 worker endpoint, and the free subchannels a
// sender may actually run on above both. dram_sender_logical_cores enforces the same invariant at
// runtime.
TEST_F(DramSubchannelHelperFixture, LogicalSubchannelOrderFollowsEndpointRole) {
    auto mesh_device = devices_[0];
    auto* device = mesh_device->impl().get_devices()[0];
    const auto& soc_desc = MetalContext::instance().get_cluster().get_soc_desc(device->id());

    const uint32_t num_banks = soc_desc.get_num_dram_views();
    const uint32_t num_subchannels = soc_desc.get_grid_size(tt::CoreType::DRAM).y;
    ASSERT_GT(num_banks, 0u);
    ASSERT_GT(num_subchannels, 2u) << "a bank needs a subchannel beyond its two worker endpoints to host a sender";

    for (uint32_t bank = 0; bank < num_banks; ++bank) {
        SCOPED_TRACE(fmt::format("bank {}", bank));
        const CoreCoord noc0_endpoint = soc_desc.get_preferred_worker_core_for_dram_view(static_cast<int>(bank), 0);
        const CoreCoord noc1_endpoint = soc_desc.get_preferred_worker_core_for_dram_view(static_cast<int>(bank), 1);
        const auto& endpoints = soc_desc.dram_bank_endpoint_coords.at(bank);

        // The table renames this bank's subchannels; it must not drop, duplicate, or invent one.
        const size_t channel = soc_desc.get_channel_for_dram_view(static_cast<int>(bank));
        std::set<std::pair<size_t, size_t>> subchannel_coords;
        for (uint32_t sub = 0; sub < num_subchannels; ++sub) {
            const tt::umd::CoreCoord coord = soc_desc.get_dram_core_for_channel(
                static_cast<int>(channel), static_cast<int>(sub), tt::CoordSystem::TRANSLATED);
            subchannel_coords.emplace(coord.x, coord.y);
        }
        std::set<std::pair<size_t, size_t>> table_coords;
        for (const CoreCoord& coord : endpoints) {
            table_coords.emplace(coord.x, coord.y);
        }
        ASSERT_EQ(endpoints.size(), num_subchannels);
        EXPECT_EQ(table_coords, subchannel_coords) << "the table is not a permutation of the bank's subchannels";

        // Roles sit at fixed logical y. The NOC0/NOC1 split is what keeps them there: a descriptor
        // naming one subchannel for both NOCs would let the free and NOC1 roles trade places
        // between devices, and a mesh-wide sender mapping would then drive the wrong DRISC core.
        ASSERT_NE(noc1_endpoint, noc0_endpoint) << "bank's NOC0 and NOC1 worker endpoints must be distinct";
        EXPECT_EQ(endpoints.at(0), noc0_endpoint) << "logical y=0 must be the NOC0 worker endpoint";
        EXPECT_EQ(endpoints.at(1), noc1_endpoint) << "logical y=1 must be the NOC1 worker endpoint";

        // A sender only ever runs on a subchannel above the endpoints, on every bank alike.
        const CoreCoord free_logical = mesh_device->impl().pick_unused_dram_logical_core(device, bank);
        EXPECT_EQ(free_logical.x, bank);
        EXPECT_GE(free_logical.y, 2u) << "the free subchannel collides with a worker endpoint role";

        // The two sender roles the prefetcher provisions are exactly [free, NOC1 endpoint].
        const std::vector<CoreCoord> senders = mesh_device->impl().dram_sender_logical_cores(device, bank);
        EXPECT_EQ(senders, (std::vector<CoreCoord>{free_logical, CoreCoord(bank, 1)}));
    }
}

// get_metal_dram_cores(LOGICAL) must name the same cores as get_metal_dram_cores(TRANSLATED), which is
// the set firmware init and watcher's mailbox init write to. Resolving the logical coords back through
// the same path a caller uses is what catches a coordinate-space mismatch: UMD's logical DRAM coord is
// {channel, raw subchannel} while Metal's is {dram_view, dram_bank_endpoint_coords index}, and the
// table orders each view's NOC0 worker endpoint first, so returning the UMD coord resolved onto the
// syseng-owned NOC0 endpoint for every view whose worker_endpoint[0] is not subchannel 0.
TEST_F(DramSubchannelHelperFixture, MetalDramCoresLogicalResolvesToTranslatedSet) {
    const auto device_id = this->device().get_device_ids()[0];
    const auto& soc_desc = MetalContext::instance().get_cluster().get_soc_desc(device_id);
    const auto& cluster = MetalContext::instance().get_cluster();

    const auto translated_cores = soc_desc.get_metal_dram_cores(tt::CoordSystem::TRANSLATED);
    const auto logical_cores = soc_desc.get_metal_dram_cores(tt::CoordSystem::LOGICAL);
    ASSERT_FALSE(translated_cores.empty());
    ASSERT_EQ(logical_cores.size(), translated_cores.size());

    // Every DRAM view's NOC0 worker endpoint is syseng-owned on Blackhole and runs no DRISC firmware,
    // so no returned core may land on one.
    std::set<std::pair<size_t, size_t>> noc0_endpoints;
    for (uint32_t view = 0; view < soc_desc.get_num_dram_views(); ++view) {
        const auto& noc0_endpoint = soc_desc.dram_view_worker_cores.at(view).at(0);
        noc0_endpoints.emplace(noc0_endpoint.x, noc0_endpoint.y);
    }

    std::set<std::pair<size_t, size_t>> expected;
    for (const auto& c : translated_cores) {
        expected.emplace(c.x, c.y);
        EXPECT_FALSE(noc0_endpoints.contains({c.x, c.y}))
            << "TRANSLATED core (" << c.x << ", " << c.y << ") is a NOC0 worker endpoint";
    }

    std::set<std::pair<size_t, size_t>> resolved;
    for (const auto& logical_core : logical_cores) {
        // The conversion watcher and any other logical-coord consumer goes through.
        const CoreCoord virtual_core =
            cluster.get_virtual_coordinate_from_logical_coordinates(device_id, logical_core, CoreType::DRAM);
        EXPECT_FALSE(noc0_endpoints.contains({virtual_core.x, virtual_core.y}))
            << "LOGICAL core " << logical_core.str() << " resolved to NOC0 worker endpoint (" << virtual_core.x << ", "
            << virtual_core.y << ")";
        resolved.emplace(virtual_core.x, virtual_core.y);
    }

    EXPECT_EQ(resolved, expected) << "LOGICAL and TRANSLATED requests named different DRAM cores";
    // No two logical coords may collapse onto one core, or a core would go unvisited.
    EXPECT_EQ(resolved.size(), logical_cores.size()) << "LOGICAL DRAM coords are not distinct after resolution";
}

// CI boards run pre-relocation CMFW, so the other assignments are only reachable by passing their
// telemetry words directly, on descriptors built with the DRAM harvesting under test.
namespace {

// GDDR_MRISC_NOC2AXI_PORT per kMriscFwNoc2AxiPort in bh_arc/gddr.c: nibble i is GDDR instance i's port.
constexpr uint32_t kPreRelocationTelemetry = 0x00000002u;
constexpr uint32_t kRelocatedTelemetry = 0x00001110u;

constexpr size_t kNumDramChannels = 8;

// {noc0, noc1} subchannel per DRAM channel; eth endpoints match worker endpoints.
using EndpointTable = std::array<std::array<int, 2>, kNumDramChannels>;
constexpr EndpointTable kPreRelocationEndpoints = {{{2, 1}, {0, 1}, {0, 1}, {0, 1}, {2, 1}, {2, 1}, {2, 1}, {2, 1}}};
constexpr EndpointTable kRelocatedEndpoints = {{{0, 2}, {1, 2}, {1, 2}, {1, 2}, {2, 0}, {2, 0}, {2, 0}, {2, 0}}};

// A UMD descriptor for the live board's device descriptor with `dram_harvesting_mask` in place of the
// board's own DRAM harvesting.
tt::umd::SocDescriptor with_dram_harvesting_mask(const metal_SocDescriptor& live, size_t dram_harvesting_mask) {
    tt::ChipInfo chip_info;
    chip_info.noc_translation_enabled = true;
    chip_info.harvesting_masks = live.get_harvesting_masks();
    chip_info.harvesting_masks.dram_harvesting_mask = dram_harvesting_mask;
    return tt::umd::SocDescriptor(
        std::make_shared<const tt::umd::SocArchDescriptor>(live.get_dram_metadata_yaml_path()), chip_info);
}

}  // namespace

TEST_F(DramSubchannelHelperFixture, MriscTelemetrySelectsMatchingEndpointAssignment) {
    auto mesh_device = devices_[0];
    auto* device = mesh_device->get_devices()[0];
    const auto& live = MetalContext::instance().get_cluster().get_soc_desc(device->id());
    // Every channel enabled, so view index is the physical channel.
    const tt::umd::SocDescriptor soc_desc = with_dram_harvesting_mask(live, 0);

    struct Assignment {
        const char* name;
        uint32_t telemetry;
        const EndpointTable& endpoints;
    };
    for (const Assignment& assignment :
         {Assignment{"pre-relocation", kPreRelocationTelemetry, kPreRelocationEndpoints},
          Assignment{"relocated", kRelocatedTelemetry, kRelocatedEndpoints}}) {
        SCOPED_TRACE(assignment.name);
        const metal_SocDescriptor selected(soc_desc, tt::BoardType::UNKNOWN, assignment.telemetry);
        ASSERT_EQ(selected.get_num_dram_views(), kNumDramChannels);

        for (size_t channel = 0; channel < kNumDramChannels; ++channel) {
            const auto& expected = assignment.endpoints.at(channel);
            const auto& worker_cores = selected.dram_view_worker_cores.at(channel);
            ASSERT_EQ(worker_cores.size(), expected.size()) << "channel " << channel;
            for (size_t noc = 0; noc < expected.size(); ++noc) {
                const tt::umd::CoreCoord expected_core = selected.get_dram_core_for_channel(
                    static_cast<int>(channel), expected.at(noc), tt::CoordSystem::TRANSLATED);
                const CoreCoord expected_coord(expected_core.x, expected_core.y);
                EXPECT_EQ(
                    selected.get_preferred_worker_core_for_dram_view(
                        static_cast<int>(channel), static_cast<uint8_t>(noc)),
                    expected_coord)
                    << "channel " << channel << " noc" << noc << " did not load subchannel " << expected.at(noc);
                EXPECT_EQ(worker_cores.at(noc), expected_coord)
                    << "channel " << channel << " noc" << noc << " worker core";
                EXPECT_EQ(selected.dram_view_eth_cores.at(channel).at(noc), expected_coord)
                    << "channel " << channel << " noc" << noc << " eth core";
            }

            // MRISC shares the NOC0 worker endpoint (SYS-1419). Assumes noc2axi port N is MPFE port N + 1.
            const uint32_t mrisc_noc2axi_port = mrisc_port_for_channel(assignment.telemetry, channel);
            EXPECT_EQ(selected.get_gddr_mpfe_port(CoreCoord(channel, 0)), mrisc_noc2axi_port + 1)
                << "channel " << channel << " MPFE port of the NOC0 worker endpoint";
        }
    }

    const metal_SocDescriptor legacy(soc_desc, tt::BoardType::UNKNOWN, kPreRelocationTelemetry);
    const metal_SocDescriptor relocated(soc_desc, tt::BoardType::UNKNOWN, kRelocatedTelemetry);
    EXPECT_NE(legacy.dram_view_worker_cores, relocated.dram_view_worker_cores);

    const metal_SocDescriptor absent(soc_desc, tt::BoardType::UNKNOWN, std::nullopt);
    EXPECT_EQ(absent.dram_view_worker_cores, legacy.dram_view_worker_cores);

    const uint32_t unknown_port_word = (kPreRelocationTelemetry & ~0xFu) | 0x3u;
    EXPECT_ANY_THROW(metal_SocDescriptor(soc_desc, tt::BoardType::UNKNOWN, unknown_port_word));

    const uint32_t mixed_word = kRelocatedTelemetry & ~0xF0u;
    EXPECT_ANY_THROW(metal_SocDescriptor(soc_desc, tt::BoardType::UNKNOWN, mixed_word));
}

// Channels 4..7 mirror the port order: an MPFE weight on subchannel + 1 there lands on another subchannel.
TEST(BlackholeGddrMpfePort, MirroredOnChannelsFourToSeven) {
    for (size_t channel = 0; channel < kNumDramChannels; ++channel) {
        SCOPED_TRACE(fmt::format("channel {}", channel));
        const std::array<uint32_t, 3> expected =
            channel < 4 ? std::array<uint32_t, 3>{1, 2, 3} : std::array<uint32_t, 3>{3, 2, 1};
        for (size_t subchannel = 0; subchannel < expected.size(); ++subchannel) {
            EXPECT_EQ(blackhole_gddr_mpfe_port(channel, subchannel), expected[subchannel])
                << "subchannel " << subchannel;
        }
    }
    EXPECT_ANY_THROW(blackhole_gddr_mpfe_port(kNumDramChannels, 0));
    EXPECT_ANY_THROW(blackhole_gddr_mpfe_port(0, 3));
}

// With DRAM channel 1 harvested, bank 3 is physical channel 4, so the port order must follow the physical channel,
// not the bank.
TEST_F(DramSubchannelHelperFixture, MpfePortFollowsPhysicalChannelWhenDramIsHarvested) {
    const auto& soc_desc = MetalContext::instance().get_cluster().get_soc_desc(this->device().get_device_ids()[0]);
    tt::ChipInfo chip_info{};
    chip_info.noc_translation_enabled = soc_desc.get_noc_translation_enabled();
    chip_info.harvesting_masks = soc_desc.get_harvesting_masks();
    chip_info.harvesting_masks.dram_harvesting_mask = 0x2;
    const tt::umd::SocDescriptor harvested_umd(
        std::make_shared<tt::umd::SocArchDescriptor>(soc_desc.get_dram_metadata_yaml_path()), chip_info);
    const metal_SocDescriptor harvested(harvested_umd, tt::BoardType::UNKNOWN, kPreRelocationTelemetry);

    // MPFE port of logical y = 0, 1, 2 per bank. Pre-relocation, y = 0, 1, 2 are subchannels 2, 1, 0 on channels 0
    // and 4..7, and 0, 1, 2 on channels 1..3.
    const std::array<std::array<uint32_t, 3>, kNumDramChannels - 1> expected = {{
        {3, 2, 1},  // bank 0 = channel 0
        {1, 2, 3},  // bank 1 = channel 2
        {1, 2, 3},  // bank 2 = channel 3
        {1, 2, 3},  // bank 3 = channel 4, mirrored
        {1, 2, 3},  // bank 4 = channel 5, mirrored
        {1, 2, 3},  // bank 5 = channel 6, mirrored
        {1, 2, 3},  // bank 6 = channel 7, mirrored
    }};
    ASSERT_EQ(harvested.get_num_dram_views(), expected.size());
    for (uint32_t bank = 0; bank < expected.size(); ++bank) {
        for (uint32_t y = 0; y < expected[bank].size(); ++y) {
            EXPECT_EQ(harvested.get_gddr_mpfe_port(CoreCoord(bank, y)), expected[bank][y])
                << "bank " << bank << " logical y " << y;
        }
    }
}

// SYS-5391 CMFW on a DRAM-harvested chip places MRISC by translated position: its
// GDDR_MRISC_TRANSLATED_ROW is 0xF0200202, one nibble per translated channel slot (the four x=17 slots
// from y=12 down, then the three x=18 ones) giving MRISC's row within the slot.
namespace {

constexpr size_t kNumHarvestedDramViews = kNumDramChannels - 1;
constexpr uint32_t kMriscPortHarvested = 0xF;
constexpr uint32_t kHarvestedMriscTranslatedRow = 0xF0200202;

// GDDR_MRISC_NOC2AXI_PORT for each harvested channel under that layout. Each live channel reports the
// port of the subchannel its translated slot gives MRISC; CMFW numbers west ports in subchannel order
// and east ports in reverse.
constexpr std::array<uint32_t, kNumDramChannels> kHarvestedCmfwTelemetry = {
    0x0202020F, 0x022002F0, 0x02200F20, 0x2020F020, 0x202F2020, 0x20F22002, 0x2F022002, 0xF2020202};

// Marks `harvested_channel` harvested in a telemetry word from a chip with every channel enabled.
uint32_t with_channel_harvested(uint32_t telemetry, size_t harvested_channel) {
    return telemetry | (kMriscPortHarvested << (4 * harvested_channel));
}

}  // namespace

TEST_F(DramSubchannelHelperFixture, HarvestedCmfwTelemetryGivesSameEndpointsForEveryHarvestedChannel) {
    const auto& live = MetalContext::instance().get_cluster().get_soc_desc(devices_[0]->get_devices()[0]->id());

    // CMFW's translated DRAM origin: the column with four live channels is x=17, the other x=18, and
    // each column's channels take three rows apiece from y=12. NOC0 is MRISC's row in each slot, NOC1
    // the other end, and the middle row stays free.
    constexpr uint32_t kTranslatedDramX = 17;
    constexpr uint32_t kTranslatedDramY = 12;
    constexpr uint32_t kRowsPerChannel = 3;
    constexpr size_t kViewsInFullColumn = kNumDramChannels / 2;
    std::vector<std::vector<CoreCoord>> expected_bank_endpoints;
    for (size_t view = 0; view < kNumHarvestedDramViews; ++view) {
        const bool full_column = view < kViewsInFullColumn;
        const uint32_t x = kTranslatedDramX + (full_column ? 0 : 1);
        const uint32_t first_row =
            kTranslatedDramY + kRowsPerChannel * static_cast<uint32_t>(full_column ? view : view - kViewsInFullColumn);
        const uint32_t mrisc_offset = (kHarvestedMriscTranslatedRow >> (4 * view)) & 0xFu;
        const uint32_t noc0_row = first_row + mrisc_offset;
        const uint32_t noc1_row = first_row + 2 - mrisc_offset;
        expected_bank_endpoints.push_back({{x, noc0_row}, {x, noc1_row}, {x, first_row + 1}});
    }

    for (size_t harvested_channel = 0; harvested_channel < kNumDramChannels; ++harvested_channel) {
        SCOPED_TRACE("harvested channel " + std::to_string(harvested_channel));
        const tt::umd::SocDescriptor harvested = with_dram_harvesting_mask(live, size_t{1} << harvested_channel);

        const metal_SocDescriptor selected(
            harvested, tt::BoardType::UNKNOWN, kHarvestedCmfwTelemetry.at(harvested_channel));
        ASSERT_EQ(selected.get_num_dram_views(), kNumHarvestedDramViews);
        EXPECT_EQ(selected.dram_bank_endpoint_coords, expected_bank_endpoints);
        for (size_t view = 0; view < kNumHarvestedDramViews; ++view) {
            for (uint8_t noc = 0; noc < 2; ++noc) {
                EXPECT_EQ(
                    selected.get_preferred_worker_core_for_dram_view(static_cast<int>(view), noc),
                    expected_bank_endpoints[view][noc])
                    << "view " << view << " noc" << static_cast<int>(noc);
                EXPECT_EQ(
                    selected.get_preferred_eth_core_for_dram_view(static_cast<int>(view), noc),
                    expected_bank_endpoints[view][noc])
                    << "view " << view << " noc" << static_cast<int>(noc);
            }
        }
        // MRISC owns the NOC0 endpoint, so Metal may use the NOC1 endpoint and the free subchannel.
        std::set<std::pair<size_t, size_t>> expected_metal_cores;
        for (const auto& endpoints : expected_bank_endpoints) {
            expected_metal_cores.emplace(endpoints[1].x, endpoints[1].y);
            expected_metal_cores.emplace(endpoints[2].x, endpoints[2].y);
        }
        std::set<std::pair<size_t, size_t>> metal_cores;
        for (const CoreCoord& core : selected.get_metal_dram_cores(tt::CoordSystem::TRANSLATED)) {
            metal_cores.emplace(core.x, core.y);
        }
        EXPECT_EQ(metal_cores, expected_metal_cores);

        // Firmware that has not moved MRISC keeps today's per-channel views on the same chip.
        for (const auto& [name, telemetry, endpoints] :
             {std::tuple{"pre-relocation", kPreRelocationTelemetry, kPreRelocationEndpoints},
              std::tuple{"relocated", kRelocatedTelemetry, kRelocatedEndpoints}}) {
            SCOPED_TRACE(name);
            const metal_SocDescriptor per_channel(
                harvested, tt::BoardType::UNKNOWN, with_channel_harvested(telemetry, harvested_channel));
            ASSERT_EQ(per_channel.get_num_dram_views(), kNumHarvestedDramViews);
            for (size_t view = 0; view < kNumHarvestedDramViews; ++view) {
                const size_t channel = view < harvested_channel ? view : view + 1;
                const tt::umd::CoreCoord noc0_core = per_channel.get_dram_core_for_channel(
                    static_cast<int>(view), endpoints.at(channel)[0], tt::CoordSystem::TRANSLATED);
                EXPECT_EQ(
                    per_channel.get_preferred_worker_core_for_dram_view(static_cast<int>(view), 0),
                    CoreCoord(noc0_core.x, noc0_core.y))
                    << "view " << view << " (channel " << channel << ")";
            }
        }
    }
}

TEST_F(DramSubchannelHelperFixture, RejectsOutOfRangeBank) {
    const auto& soc_desc = MetalContext::instance().get_cluster().get_soc_desc(this->device().get_device_ids()[0]);
    const uint32_t num_banks = soc_desc.get_num_dram_views();
    EXPECT_ANY_THROW(
        this->device().impl().pick_unused_dram_logical_core(this->device().impl().get_devices()[0], num_banks));
}

}  // namespace tt::tt_metal
