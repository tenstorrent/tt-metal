// SPDX-FileCopyrightText: © 2024 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstddef>
#include <limits>
#include <numeric>
#include <optional>

#include <tt_stl/assert.hpp>
#include "core_assignment.hpp"
#include <tt-umd/types/arch.hpp>
#include <tt-umd/types/xy_pair.hpp>

namespace tt::tt_metal {

std::vector<CoreCoord> reassign_dram_interface_cores_for_wormhole(
    const std::vector<uint32_t>& non_worker_rows,
    const std::vector<uint32_t>& non_worker_cols,
    const std::vector<CoreCoord>& dram_interface_workers,
    uint32_t num_dram_banks,
    uint32_t max_worker_y_physical,
    uint32_t min_worker_y_physical,
    uint32_t full_grid_size_x) {
    // Reassign optimally placed DRAM Interface worker cores based on harvesting for WH
    std::vector<CoreCoord> dram_interface_workers_g1;
    std::vector<CoreCoord> dram_interface_workers_g2;
    std::vector<size_t> dram_interface_worker_y_coords_g1;
    std::vector<size_t> dram_interface_worker_y_coords_g2;

    dram_interface_workers_g1.reserve(num_dram_banks);
    dram_interface_worker_y_coords_g1.reserve(num_dram_banks);
    dram_interface_workers_g2.reserve(num_dram_banks);
    dram_interface_worker_y_coords_g2.reserve(num_dram_banks);

    // Separate Workers into 2 groups based on which DRAM column they are meant to interface with
    for (const auto& core : dram_interface_workers) {
        if (core.x == dram_interface_workers.front().x) {
            dram_interface_workers_g1.push_back(core);
        } else {
            dram_interface_workers_g2.push_back(core);
        }
    }

    // Track the indices of the workers inside each group
    std::vector<int> indices_g1(dram_interface_workers_g1.size());
    std::vector<int> indices_g2(dram_interface_workers_g2.size());
    std::iota(indices_g1.begin(), indices_g1.end(), 0);
    std::iota(indices_g2.begin(), indices_g2.end(), 0);

    // Sort workers and associated group indices based on y coord
    std::sort(indices_g1.begin(), indices_g1.end(), [&dram_interface_workers_g1](int i1, int i2) {
        return dram_interface_workers_g1[i1].y < dram_interface_workers_g1[i2].y;
    });
    std::sort(indices_g2.begin(), indices_g2.end(), [&dram_interface_workers_g2](int i1, int i2) {
        return dram_interface_workers_g2[i1].y < dram_interface_workers_g2[i2].y;
    });
    std::sort(
        dram_interface_workers_g1.begin(), dram_interface_workers_g1.end(), [](const CoreCoord& a, const CoreCoord& b) {
            return a.y < b.y;
        });
    std::sort(
        dram_interface_workers_g2.begin(), dram_interface_workers_g2.end(), [](const CoreCoord& a, const CoreCoord& b) {
            return a.y < b.y;
        });
    // Place the bottom-most worker and associated index at the start of the group
    std::rotate(
        dram_interface_workers_g1.begin(), dram_interface_workers_g1.end() - 1, dram_interface_workers_g1.end());
    std::rotate(
        dram_interface_workers_g2.begin(), dram_interface_workers_g2.end() - 1, dram_interface_workers_g2.end());
    std::rotate(indices_g1.begin(), indices_g1.end() - 1, indices_g1.end());
    std::rotate(indices_g2.begin(), indices_g2.end() - 1, indices_g2.end());

    // Track the shuffled indices
    std::vector<int> indices_g1_realloc(dram_interface_workers_g1.size());
    std::vector<int> indices_g2_realloc(dram_interface_workers_g2.size());
    for (int new_index = 0; new_index < indices_g1.size(); ++new_index) {
        indices_g1_realloc[indices_g1[new_index]] = new_index;
    }
    for (int new_index = 0; new_index < indices_g2.size(); ++new_index) {
        indices_g2_realloc[indices_g2[new_index]] = new_index;
    }
    // Extract worker y coordinates per group
    for (auto core : dram_interface_workers_g1) {
        dram_interface_worker_y_coords_g1.push_back(core.y);
    }
    for (auto core : dram_interface_workers_g2) {
        dram_interface_worker_y_coords_g2.push_back(core.y);
    }
    uint32_t x_step = 3;
    // Helper function to shift harvested workers
    auto shift_group_based_on_harvesting = [&](std::vector<CoreCoord>& group,
                                               std::vector<size_t>& group_y,
                                               uint32_t x_step) {
        for (auto& coord : group) {
            auto y = coord.y;

            if (std::find(non_worker_rows.begin(), non_worker_rows.end(), y) != non_worker_rows.end() ||
                std::count(group_y.begin(), group_y.end(), y) >= 2) {
                auto shift_coord_based_on_harvesting = [&](int start, int end, int step) {
                    auto clamp_x_to_valid_col = [&]() {
                        // x_step shifts above can push coord.x past the right edge of
                        // the physical grid. non_worker_cols only contains in-grid x
                        // values, so the walk-left below alone would not bring such an
                        // out-of-grid coord back in. Clamp to the rightmost in-grid
                        // index first, then walk left past any reserved dispatch /
                        // DRAM / harvested columns.
                        if (full_grid_size_x > 0 && coord.x >= full_grid_size_x) {
                            coord.x = full_grid_size_x - 1;
                        }
                        while (std::find(non_worker_cols.begin(), non_worker_cols.end(), coord.x) !=
                                   non_worker_cols.end() &&
                               coord.x > 0) {
                            coord.x--;
                        }
                    };
                    // Saturating decrement: x_step is unsigned and the number of
                    // shifts in pathological harvesting configurations could otherwise
                    // wrap it to UINT32_MAX, producing out-of-grid coord.x values.
                    auto decrement_x_step = [&]() {
                        if (x_step > 0) {
                            x_step--;
                        }
                    };
                    bool found_new_row = false;
                    for (int j = start; step > 0 ? j <= end : j >= end; j += step) {
                        if (std::find(non_worker_rows.begin(), non_worker_rows.end(), j) == non_worker_rows.end() &&
                            std::count(group_y.begin(), group_y.end(), j) == 0) {
                            coord.y = j;
                            coord.x += x_step;
                            clamp_x_to_valid_col();
                            decrement_x_step();
                            found_new_row = true;
                            break;
                        }
                    }
                    if (not found_new_row) {
                        for (int j = start; step > 0 ? j <= end : j >= end; j += step) {
                            if (std::find(non_worker_rows.begin(), non_worker_rows.end(), j) == non_worker_rows.end()) {
                                coord.y = j;
                                coord.x += x_step;
                                clamp_x_to_valid_col();
                                decrement_x_step();
                                found_new_row = true;
                                break;
                            }
                        }
                    }
                };

                if (y >= num_dram_banks - 1) {
                    shift_coord_based_on_harvesting(max_worker_y_physical, min_worker_y_physical, -1);
                } else {
                    shift_coord_based_on_harvesting(min_worker_y_physical, max_worker_y_physical, 1);
                }
            }
        }
    };
    // Shift harvested workers
    shift_group_based_on_harvesting(dram_interface_workers_g1, dram_interface_worker_y_coords_g1, x_step);
    shift_group_based_on_harvesting(dram_interface_workers_g2, dram_interface_worker_y_coords_g2, x_step);

    // Merge both groups based on original indices (maintain ordering by dram bank_id here)
    std::vector<CoreCoord> shifted_dram_interface_workers;
    shifted_dram_interface_workers.reserve(num_dram_banks);
    for (int i : indices_g1_realloc) {
        shifted_dram_interface_workers.push_back(dram_interface_workers_g1[i]);
    }
    for (int i : indices_g2_realloc) {
        shifted_dram_interface_workers.push_back(dram_interface_workers_g2[i]);
    }
    return shifted_dram_interface_workers;
}

void reassign_dram_interface_cores_for_blackhole(
    const std::vector<uint32_t>& harvested_cols,
    std::vector<CoreCoord>& dram_interface_workers,
    uint32_t full_grid_size_x) {
    for (auto& coord : dram_interface_workers) {
        // if col is harvested, move core right by 1
        while (std::find(harvested_cols.begin(), harvested_cols.end(), coord.x) != harvested_cols.end() and
               coord.x < (full_grid_size_x - 1)) {
            coord.x += 1;
        }
    }
}

// Moves a DRAM interface worker that an earlier bank already holds to a worker that no earlier bank
// holds: the nearest free row in its column, preferring the row below on a tie. When earlier banks hold
// every row of that column, as on a reduced worker grid, it takes the free worker with the smallest
// Manhattan distance instead, the first in worker-grid order on a tie. Callers take one core per bank,
// so two banks must not share one. The per-arch reassignments collide in these cases:
// - Wormhole: banks displaced by harvested rows can all take the same free row, each shifted right by one
//   column less than the one before. When COL dispatch reserves the column the first shift lands on, that
//   bank steps left onto the column the next shift lands on.
// - Blackhole: rows 0 and 1 hold no Tensix, so an endpoint there gets the worker on row 2, the same worker
//   as an endpoint on row 2 of that column. The SYS-4948 relocated endpoints put NOC1 on both rows in the
//   east column.
void separate_colliding_dram_interface_cores(
    std::vector<CoreCoord>& dram_interface_workers,
    const std::vector<uint32_t>& worker_phy_x,
    const std::vector<uint32_t>& worker_phy_y) {
    const auto distance = [](uint32_t a, uint32_t b) { return a > b ? a - b : b - a; };
    for (size_t bank = 0; bank < dram_interface_workers.size(); ++bank) {
        const auto held_by_earlier_bank = [&](const CoreCoord& core) {
            const auto earlier_end = dram_interface_workers.begin() + bank;
            return std::find(dram_interface_workers.begin(), earlier_end, core) != earlier_end;
        };
        CoreCoord& worker = dram_interface_workers[bank];
        if (!held_by_earlier_bank(worker)) {
            continue;
        }
        std::optional<uint32_t> nearest_free_y;
        uint32_t nearest_y_distance = std::numeric_limits<uint32_t>::max();
        for (const uint32_t y : worker_phy_y) {
            if (held_by_earlier_bank(CoreCoord(worker.x, y))) {
                continue;
            }
            const uint32_t y_distance = distance(y, worker.y);
            if (y_distance < nearest_y_distance || (y_distance == nearest_y_distance && y > *nearest_free_y)) {
                nearest_free_y = y;
                nearest_y_distance = y_distance;
            }
        }
        if (nearest_free_y.has_value()) {
            worker.y = *nearest_free_y;
            continue;
        }
        std::optional<CoreCoord> nearest_free_core;
        uint32_t nearest_core_distance = std::numeric_limits<uint32_t>::max();
        for (const uint32_t x : worker_phy_x) {
            for (const uint32_t y : worker_phy_y) {
                const CoreCoord candidate(x, y);
                if (held_by_earlier_bank(candidate)) {
                    continue;
                }
                const uint32_t core_distance = distance(x, worker.x) + distance(y, worker.y);
                if (core_distance < nearest_core_distance) {
                    nearest_free_core = candidate;
                    nearest_core_distance = core_distance;
                }
            }
        }
        TT_FATAL(
            nearest_free_core.has_value(),
            "DRAM bank {} has no free worker: earlier banks hold all {} cores of the {}x{} worker grid. Each of "
            "the {} DRAM banks needs its own worker core, so the worker grid needs at least that many cores.",
            bank,
            worker_phy_x.size() * worker_phy_y.size(),
            worker_phy_x.size(),
            worker_phy_y.size(),
            dram_interface_workers.size());
        worker = *nearest_free_core;
    }
}

std::vector<CoreCoord> get_optimal_dram_to_physical_worker_assignment(
    ARCH arch,
    const std::vector<CoreCoord>& dram_phy_coords,
    uint32_t full_grid_size_x,
    uint32_t full_grid_size_y,
    std::vector<uint32_t> worker_phy_x,
    std::vector<uint32_t> worker_phy_y) {
    // Reassign optimally placed DRAM Interface worker cores based on harvesting for BH
    std::vector<uint32_t> non_worker_rows;
    std::vector<uint32_t> non_worker_cols;
    uint32_t max_worker_y_physical = 0;
    uint32_t min_worker_y_physical = std::numeric_limits<uint32_t>::max();
    // For WH, rows are harvested. Track non-worker rows and non-worker columns (e.g. dispatch columns).
    if (arch == ARCH::WORMHOLE_B0) {
        non_worker_rows.reserve(full_grid_size_y);
        non_worker_cols.reserve(full_grid_size_x);
        for (int y_coord = 0; y_coord < full_grid_size_y; ++y_coord) {
            if (std::find(worker_phy_y.begin(), worker_phy_y.end(), y_coord) == worker_phy_y.end()) {
                non_worker_rows.push_back(y_coord);
            }
            max_worker_y_physical = std::max<uint32_t>(y_coord, max_worker_y_physical);
            min_worker_y_physical = std::min<uint32_t>(y_coord, min_worker_y_physical);
        }
        for (int x_coord = 0; x_coord < full_grid_size_x; ++x_coord) {
            if (std::find(worker_phy_x.begin(), worker_phy_x.end(), x_coord) == worker_phy_x.end()) {
                non_worker_cols.push_back(x_coord);
            }
        }
    }
    std::vector<CoreCoord> dram_interface_workers;
    uint32_t num_dram_banks = dram_phy_coords.size();
    dram_interface_workers.reserve(num_dram_banks);

    if (arch == ARCH::QUASAR) {
        // Quasar DRAM controllers sit outside the Tensix rows (e.g. y=0 and y=7 on the 32-core
        // part), so the WH/BH "walk right from the DRAM core" heuristic below does not produce a
        // worker. Until a NOC-distance-aware placement exists for Quasar, hand out worker cores
        // round-robin in row-major order over the worker grid. Each bank gets a distinct worker
        // as long as there are at least as many workers as DRAM banks.
        TT_FATAL(
            !worker_phy_x.empty() && !worker_phy_y.empty(),
            "Cannot assign DRAM interface workers on Quasar with an empty worker grid");
        const uint32_t num_worker_cols = worker_phy_x.size();
        const uint32_t num_worker_rows = worker_phy_y.size();
        for (uint32_t i = 0; i < num_dram_banks; ++i) {
            const uint32_t col = i % num_worker_cols;
            const uint32_t row = (i / num_worker_cols) % num_worker_rows;
            dram_interface_workers.push_back(CoreCoord(worker_phy_x[col], worker_phy_y[row]));
        }
        return dram_interface_workers;
    }

    // Get the optimal dram -> worker configuration here.
    // For WH and BH, worker cores are placed to the right of the DRAM Controller.
    // Need to shift down if the row is a non-tensix row (0 or 6 on WH and 0 or 1 on BH)
    TT_ASSERT(
        arch == ARCH::WORMHOLE_B0 or arch == ARCH::BLACKHOLE or arch == ARCH::QUASAR,
        "Only Wormhole, Blackhole and Quasar are supported to get optimal worker placement for interfacing with "
        "DRAM");
    for (int i = 0; i < num_dram_banks; ++i) {
        auto dram_core = dram_phy_coords[i];
        uint32_t dram_core_y;
        if (arch == ARCH::BLACKHOLE) {
            dram_core_y = std::max(static_cast<uint32_t>(dram_core.y), 2u);
        } else if (dram_core.y == 0 || dram_core.y == 6) {
            dram_core_y = dram_core.y + 1;
        } else {
            dram_core_y = dram_core.y;
        }
        uint32_t worker_x = dram_core.x + 1;
        while (std::find(non_worker_cols.begin(), non_worker_cols.end(), worker_x) != non_worker_cols.end() &&
               worker_x < full_grid_size_x - 1) {
            worker_x++;
        }
        // If walking right hit the boundary on a non-worker column (e.g. the rightmost
        // column is the reserved dispatch column on harvested WH + COL dispatch), fall
        // back to walking left to find the nearest valid worker column.
        while (std::find(non_worker_cols.begin(), non_worker_cols.end(), worker_x) != non_worker_cols.end() &&
               worker_x > 0) {
            worker_x--;
        }
        TT_FATAL(
            std::find(non_worker_cols.begin(), non_worker_cols.end(), worker_x) == non_worker_cols.end(),
            "Could not find a valid worker column adjacent to DRAM core at physical (x={}, y={})",
            dram_core.x,
            dram_core.y);
        dram_interface_workers.push_back(CoreCoord(worker_x, dram_core_y));
    }

    if (arch == ARCH::WORMHOLE_B0) {
        // Reassign worker cores based on harvesting and non-worker columns (e.g. dispatch) for WH.
        std::vector<CoreCoord> reassigned_workers = reassign_dram_interface_cores_for_wormhole(
            non_worker_rows,
            non_worker_cols,
            dram_interface_workers,
            num_dram_banks,
            max_worker_y_physical,
            min_worker_y_physical,
            full_grid_size_x);
        separate_colliding_dram_interface_cores(reassigned_workers, worker_phy_x, worker_phy_y);
        return reassigned_workers;
    }
    if (arch == ARCH::BLACKHOLE) {
        // Reassign worker cores based on harvesting for BH.
        // Need to account for column harvesting here.
        non_worker_cols.reserve(full_grid_size_x);
        for (int x_coord = 0; x_coord < full_grid_size_x; ++x_coord) {
            if (std::find(worker_phy_x.begin(), worker_phy_x.end(), x_coord) == worker_phy_x.end()) {
                non_worker_cols.push_back(x_coord);
            }
        }
        reassign_dram_interface_cores_for_blackhole(non_worker_cols, dram_interface_workers, full_grid_size_x);
        separate_colliding_dram_interface_cores(dram_interface_workers, worker_phy_x, worker_phy_y);
        return dram_interface_workers;
    }
    TT_THROW("Invalid Arch Name specified");
}

}  // namespace tt::tt_metal
