// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <map>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "hostdevcommon/common_values.hpp"
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/mesh/dispatch_core_config.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include "distributed/mesh_device_impl.hpp"
#include "common/core_assignment.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/context/metal_env_impl.hpp"
#include "llrt/tt_cluster.hpp"

namespace tt::tt_metal {
namespace {

// Regression coverage for issue #41031, fixed in PR #42819.
//
// get_optimal_dram_bank_to_logical_worker_assignment returns one Tensix worker core per
// DRAM bank. This test asserts the two invariants the API guarantees:
//   * Cardinality: the returned vector size equals the DRAM grid size (one core per bank).
//   * Validity: every returned (x, y) is inside compute_with_storage_grid_size(). That
//     grid is the logical Tensix worker grid (it already excludes harvested rows and
//     dispatch columns), so an in-grid logical core is by construction a valid worker.
//
// Parameterised over the dispatch axes supported on the current arch. Slow- vs
// fast-dispatch coverage is provided by CI invoking this binary twice (with/without
// TT_METAL_SLOW_DISPATCH_MODE).
class OptimalDramWorkers : public ::testing::TestWithParam<DispatchCoreAxis> {};

// Supported axes follow the per-arch core descriptor YAMLs (tt_metal/core_descriptors/):
// Blackhole defines only a col axis and Quasar only a row axis. This assumes fabric tensix
// is disabled; Blackhole's fabric-mux descriptor also defines a row axis.
bool is_axis_supported(tt::ARCH arch, DispatchCoreAxis axis) {
    switch (arch) {
        case tt::ARCH::BLACKHOLE: return axis == DispatchCoreAxis::COL;
        case tt::ARCH::QUASAR: return axis == DispatchCoreAxis::ROW;
        default: return true;
    }
}

// Resolved at static-init from the ARCH_NAME env var (set by build/test scripts), so
// gtest enumeration only lists axes that the platform actually supports — no runtime
// skips appear in the test output. When ARCH_NAME is unset or wrong, the test body
// skips unsupported axes at run time instead.
std::vector<DispatchCoreAxis> supported_dispatch_axes() {
    const char* arch_env = std::getenv("ARCH_NAME");
    const std::string arch_name = arch_env == nullptr ? "" : arch_env;
    // Not tt::get_arch_from_string: it throws on an unset or unknown name.
    tt::ARCH arch = tt::ARCH::Invalid;
    if (arch_name == "blackhole") {
        arch = tt::ARCH::BLACKHOLE;
    } else if (arch_name == "quasar") {
        arch = tt::ARCH::QUASAR;
    }
    std::vector<DispatchCoreAxis> axes;
    for (DispatchCoreAxis axis : {DispatchCoreAxis::COL, DispatchCoreAxis::ROW}) {
        if (is_axis_supported(arch, axis)) {
            axes.push_back(axis);
        }
    }
    return axes;
}

TEST_P(OptimalDramWorkers, ReturnsOneValidWorkerPerDramBank) {
    const DispatchCoreAxis axis = GetParam();
    const DispatchCoreConfig cfg{DispatchCoreType::WORKER, axis};

    const auto& ids_set = MetalContext::instance().get_cluster().user_exposed_chip_ids();
    if (ids_set.empty()) {
        GTEST_SKIP() << "No user-exposed chips available";
    }

    const tt::ARCH arch = MetalContext::instance().get_cluster().arch();
    if (!is_axis_supported(arch, axis)) {
        GTEST_SKIP() << (axis == DispatchCoreAxis::ROW ? "ROW" : "COL") << " dispatch core axis is not supported on "
                     << arch;
    }
    std::vector<int> ids(ids_set.begin(), ids_set.end());

    auto devs = distributed::MeshDevice::create_unit_meshes(
        ids, DEFAULT_L1_SMALL_SIZE, DEFAULT_TRACE_REGION_SIZE, /*num_command_queues=*/1, cfg);

    for (auto& [chip_id, dev] : devs) {
        const uint32_t num_nocs = dev->impl().metal_env().get_hal().get_num_nocs();
        const CoreCoord grid = dev->compute_with_storage_grid_size();
        const CoreCoord dram_grid = dev->dram_grid_size();
        const size_t expected_banks = static_cast<size_t>(dram_grid.x) * dram_grid.y;

        for (uint32_t noc_idx = 0; noc_idx < num_nocs; ++noc_idx) {
            const NOC noc = static_cast<NOC>(noc_idx);
            const auto bank_to_core = dev->get_optimal_dram_bank_to_logical_worker_assignment(
                noc, distributed::MeshCoordinate::zero_coordinate(dev->shape().dims()));
            std::vector<CoreCoord> cores(bank_to_core.size());
            for (const auto& [bank, core] : bank_to_core) {
                cores.at(bank) = core;
            }

            EXPECT_EQ(cores.size(), expected_banks)
                << "Device " << chip_id << ", NOC " << static_cast<int>(noc) << ": expected " << expected_banks
                << " optimal worker cores (one per DRAM bank), got " << cores.size();
            EXPECT_EQ(std::set<CoreCoord>(cores.begin(), cores.end()).size(), cores.size())
                << "Device " << chip_id << ", NOC " << static_cast<int>(noc)
                << ": two DRAM banks share an optimal worker core";

            for (size_t i = 0; i < cores.size(); ++i) {
                const CoreCoord& c = cores[i];
                EXPECT_LT(c.x, grid.x) << "Device " << chip_id << ", NOC " << static_cast<int>(noc) << ", DRAM bank "
                                       << i << ": optimal worker core (" << c.x << ", " << c.y
                                       << ") x is outside compute grid (" << grid.x << ", " << grid.y << ")";
                EXPECT_LT(c.y, grid.y) << "Device " << chip_id << ", NOC " << static_cast<int>(noc) << ", DRAM bank "
                                       << i << ": optimal worker core (" << c.x << ", " << c.y
                                       << ") y is outside compute grid (" << grid.x << ", " << grid.y << ")";
            }
        }
    }

    for (auto& [_, dev] : devs) {
        dev->close();
        dev.reset();
    }
}

// Blackhole rows 0 and 1 hold no Tensix, so endpoints on rows 0 and 2 of one DRAM column both sit
// nearest the worker on row 2. The later bank has to move to the nearest free row.
TEST(TensixOptimalDramWorkers, BlackholeBanksNearestOneWorkerGetDistinctWorkers) {
    // Blackhole's NOC0 grid (blackhole_140_arch.yaml): DRAM in columns 0 and 9, Tensix in columns 1-7
    // and 10-16 on rows 2-11.
    constexpr uint32_t kGridX = 17;
    constexpr uint32_t kGridY = 12;
    const std::vector<uint32_t> worker_x = {1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16};
    const std::vector<uint32_t> worker_y = {2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
    struct Case {
        const char* name;
        std::vector<CoreCoord> dram_endpoints;
        std::vector<CoreCoord> expected_workers;
    };
    const std::vector<Case> cases = {
        // NOC1 endpoints of SYS-4948 relocated CMFW: subchannel 2 of GDDR0-3, subchannel 0 of GDDR4-7.
        {"SYS-4948 relocated NOC1",
         {{0, 11}, {0, 3}, {0, 8}, {0, 6}, {9, 0}, {9, 2}, {9, 9}, {9, 5}},
         {{1, 11}, {1, 3}, {1, 8}, {1, 6}, {10, 2}, {10, 3}, {10, 9}, {10, 5}}},
    };
    for (const Case& c : cases) {
        SCOPED_TRACE(c.name);
        EXPECT_EQ(
            get_optimal_dram_to_physical_worker_assignment(
                ARCH::BLACKHOLE, c.dram_endpoints, kGridX, kGridY, worker_x, worker_y),
            c.expected_workers);
    }
}

// Wormhole's NOC0 grid (wormhole_b0_80_arch.yaml): DRAM in columns 0 and 5, Tensix in columns 1-4 and 6-9
// on rows 1-5 and 7-11.
constexpr uint32_t kWormholeGridX = 10;
constexpr uint32_t kWormholeGridY = 12;
const std::vector<uint32_t> kWormholeWorkerX = {1, 2, 3, 4, 6, 7, 8, 9};
const std::vector<uint32_t> kWormholeWorkerY = {1, 2, 3, 4, 5, 7, 8, 9, 10, 11};
// The dram_views worker endpoints, one per bank. Both NOCs use the same subchannel.
const std::vector<CoreCoord> kWormholeDramEndpoints = {
    {0, 11}, {0, 1}, {0, 5}, {0, 7}, {5, 1}, {5, 11}, {5, 2}, {5, 9}, {5, 8}, {5, 3}, {5, 5}, {5, 7}};

// Each bank gets its own worker, on one of the worker columns and rows.
void expect_distinct_in_grid_workers(
    const std::vector<CoreCoord>& workers,
    const std::vector<uint32_t>& worker_x,
    const std::vector<uint32_t>& worker_y) {
    ASSERT_EQ(workers.size(), kWormholeDramEndpoints.size());
    EXPECT_EQ(std::set<CoreCoord>(workers.begin(), workers.end()).size(), workers.size())
        << "two DRAM banks share an optimal worker core";
    for (const CoreCoord& worker : workers) {
        EXPECT_NE(std::find(worker_x.begin(), worker_x.end(), worker.x), worker_x.end())
            << "worker (" << worker.x << ", " << worker.y << ") is off the worker columns";
        EXPECT_NE(std::find(worker_y.begin(), worker_y.end(), worker.y), worker_y.end())
            << "worker (" << worker.x << ", " << worker.y << ") is off the worker rows";
    }
}

// COL dispatch reserves column 9. With rows 7 and 8 harvested, banks 8 and 11 both move to the free row 4
// and both land on column 8. Bank 11 takes the nearest free row of that column instead.
TEST(TensixOptimalDramWorkers, WormholeColDispatchBanksShiftedOntoOneWorkerGetDistinctWorkers) {
    const std::vector<uint32_t> worker_x = {1, 2, 3, 4, 6, 7, 8};
    const std::vector<uint32_t> worker_y = {1, 2, 3, 4, 5, 9, 10, 11};
    const std::vector<CoreCoord> expected_workers = {
        {1, 11}, {1, 1}, {1, 5}, {4, 2}, {6, 1}, {6, 11}, {6, 2}, {6, 9}, {8, 4}, {6, 3}, {6, 5}, {8, 5}};
    EXPECT_EQ(
        get_optimal_dram_to_physical_worker_assignment(
            ARCH::WORMHOLE_B0, kWormholeDramEndpoints, kWormholeGridX, kWormholeGridY, worker_x, worker_y),
        expected_workers);
}

// Every harvest of up to two Tensix rows, with no dispatch cores, a COL dispatch column, or a ROW dispatch row.
TEST(TensixOptimalDramWorkers, WormholeHarvestsGiveEachBankItsOwnWorker) {
    std::vector<std::vector<uint32_t>> harvests = {{}};
    for (size_t i = 0; i < kWormholeWorkerY.size(); ++i) {
        harvests.push_back({kWormholeWorkerY[i]});
        for (size_t j = i + 1; j < kWormholeWorkerY.size(); ++j) {
            harvests.push_back({kWormholeWorkerY[i], kWormholeWorkerY[j]});
        }
    }
    struct Dispatch {
        const char* name;
        bool reserves_last_column;
        bool reserves_last_row;
    };
    const std::vector<Dispatch> dispatches = {{"none", false, false}, {"COL", true, false}, {"ROW", false, true}};
    for (const std::vector<uint32_t>& harvested_rows : harvests) {
        std::vector<uint32_t> unharvested_y;
        std::copy_if(
            kWormholeWorkerY.begin(), kWormholeWorkerY.end(), std::back_inserter(unharvested_y), [&](uint32_t y) {
                return std::find(harvested_rows.begin(), harvested_rows.end(), y) == harvested_rows.end();
            });
        for (const Dispatch& dispatch : dispatches) {
            std::vector<uint32_t> worker_x = kWormholeWorkerX;
            std::vector<uint32_t> worker_y = unharvested_y;
            if (dispatch.reserves_last_column) {
                worker_x.pop_back();
            }
            if (dispatch.reserves_last_row) {
                worker_y.pop_back();
            }
            std::string harvested_names;
            for (const uint32_t y : harvested_rows) {
                harvested_names += " " + std::to_string(y);
            }
            SCOPED_TRACE("harvested rows:" + harvested_names + ", dispatch " + dispatch.name);

            expect_distinct_in_grid_workers(
                get_optimal_dram_to_physical_worker_assignment(
                    ARCH::WORMHOLE_B0, kWormholeDramEndpoints, kWormholeGridX, kWormholeGridY, worker_x, worker_y),
                worker_x,
                worker_y);
        }
    }
}

// A reduced worker grid, such as one set by TT_METAL_CORE_GRID_OVERRIDE_TODEPRECATE, can leave a bank no free row
// in its column. That bank takes the nearest free worker in another column.
TEST(TensixOptimalDramWorkers, WormholeReducedGridsGiveEachBankItsOwnWorker) {
    struct Grid {
        const char* name;
        std::vector<uint32_t> worker_x;
        std::vector<uint32_t> worker_y;
    };
    const std::vector<Grid> grids = {
        {"8x2 on rows 1 and 2", kWormholeWorkerX, {1, 2}},
        {"8x2 on rows 1 and 3", kWormholeWorkerX, {1, 3}},
        {"8x2 on rows 2 and 3", kWormholeWorkerX, {2, 3}},
        {"8x4", kWormholeWorkerX, {1, 2, 3, 4}},
        {"4x3, one worker per bank", {1, 2, 3, 4}, {1, 2, 3}},
    };
    for (const Grid& grid : grids) {
        SCOPED_TRACE(grid.name);
        expect_distinct_in_grid_workers(
            get_optimal_dram_to_physical_worker_assignment(
                ARCH::WORMHOLE_B0,
                kWormholeDramEndpoints,
                kWormholeGridX,
                kWormholeGridY,
                grid.worker_x,
                grid.worker_y),
            grid.worker_x,
            grid.worker_y);
    }
}

// With fewer worker cores than DRAM banks, two banks would have to share a worker.
TEST(TensixOptimalDramWorkers, WormholeGridSmallerThanBankCountFails) {
    const std::vector<uint32_t> worker_x = {1, 2};
    const std::vector<uint32_t> worker_y = {1, 2};
    EXPECT_ANY_THROW(get_optimal_dram_to_physical_worker_assignment(
        ARCH::WORMHOLE_B0, kWormholeDramEndpoints, kWormholeGridX, kWormholeGridY, worker_x, worker_y));
}

INSTANTIATE_TEST_SUITE_P(
    DispatchAxes,
    OptimalDramWorkers,
    ::testing::ValuesIn(supported_dispatch_axes()),
    [](const ::testing::TestParamInfo<DispatchCoreAxis>& info) {
        return info.param == DispatchCoreAxis::ROW ? "Row" : "Col";
    });

}  // namespace
}  // namespace tt::tt_metal
