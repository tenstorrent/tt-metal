// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// The Tensix sender layouts (noc_schedule.cpp): no two multicasts of a launch share a router, and the launch windows
// line up. No device: ./build/tools/diagnostics/noc_integrity/noc_integrity --gtest_filter='NocSchedule.*'

#include <gtest/gtest.h>

#include <algorithm>
#include <map>
#include <set>
#include <string>
#include <tuple>
#include <unordered_set>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "noc_schedule.hpp"

namespace tt::tt_metal::noc_integrity::schedule {
namespace {

const std::vector<std::pair<int, int>> GRIDS = {
    {13, 10}, {14, 10}, {12, 10}, {13, 5}, {7, 10}, {13, 2}, {13, 1}, {1, 10}, {2, 2}};
// Blackhole: Tensix in NOC0 columns 1-7 and 10-16 and rows 2-11 of a 17 x 12 torus; DRAM in columns 0 and 9, ARC and
// the router column 8, Ethernet in row 1, PCIe and ARC in row 0. A Galaxy chip has one harvested column, a P150 two.
const std::vector<int> TENSIX_COLUMNS = {1, 2, 3, 4, 5, 6, 7, 10, 11, 12, 13, 14, 15, 16};
constexpr int NOC_COLUMNS = 17;
constexpr int NOC_ROWS = 12;

std::vector<int> without(const std::vector<int>& harvested) {
    std::vector<int> columns;
    std::copy_if(TENSIX_COLUMNS.begin(), TENSIX_COLUMNS.end(), std::back_inserter(columns), [&](int c) {
        return std::find(harvested.begin(), harvested.end(), c) == harvested.end();
    });
    return columns;
}

std::set<Cell> all_cores(int gx, int rows) {
    std::set<Cell> cores;
    for (int x = 0; x < gx; x++) {
        for (int y = 0; y < rows; y++) {
            cores.insert({x, y});
        }
    }
    return cores;
}

// The NOC routers a one-receiver multicast from logical core a to its neighbour b passes, on Blackhole's torus: along
// the row (NOC0 east, NOC1 west) or the column (NOC0 south, NOC1 north), ends included
std::set<Cell> physical_route(const Cell& a, const Cell& b, int noc, const std::vector<int>& columns) {
    const Cell from{columns[a.first], a.second + 2};
    const Cell to{columns[b.first], b.second + 2};
    const int step = noc == 0 ? 1 : -1;
    std::set<Cell> route = {from};
    for (Cell at = from; at != to;) {
        at = from.second == to.second ? Cell{(at.first + step + NOC_COLUMNS) % NOC_COLUMNS, at.second}
                                      : Cell{at.first, (at.second + step + NOC_ROWS) % NOC_ROWS};
        route.insert(at);
    }
    return route;
}

// The routers a multicast from logical core sender to the rectangle of cores passes, on Blackhole's torus: the route to
// the corner its NOC enters by (NOC0 the top-left, routed east then south; NOC1 the bottom-right, north then west),
// then every router of the rectangle, the non-worker columns between its cores included
std::set<Cell> mcast_routers(
    const Cell& sender, const std::set<Cell>& cores, int noc, const std::vector<int>& columns) {
    int min_x = NOC_COLUMNS, min_y = NOC_ROWS, max_x = -1, max_y = -1;
    for (const auto& [cx, cy] : cores) {
        min_x = std::min(min_x, columns[cx]);
        max_x = std::max(max_x, columns[cx]);
        min_y = std::min(min_y, cy + 2);
        max_y = std::max(max_y, cy + 2);
    }
    const Cell entry = noc == 0 ? Cell{min_x, min_y} : Cell{max_x, max_y};
    int x = columns[sender.first];
    int y = sender.second + 2;
    const int step = noc == 0 ? 1 : -1;
    std::set<Cell> routers = {{x, y}};
    for (const int axis : noc == 0 ? std::vector<int>{0, 1} : std::vector<int>{1, 0}) {
        while ((axis == 0 ? x : y) != (axis == 0 ? entry.first : entry.second)) {
            if (axis == 0) {
                x = (x + step + NOC_COLUMNS) % NOC_COLUMNS;
            } else {
                y = (y + step + NOC_ROWS) % NOC_ROWS;
            }
            routers.insert({x, y});
        }
    }
    for (int i = min_x; i <= max_x; i++) {
        for (int j = min_y; j <= max_y; j++) {
            routers.insert({i, j});
        }
    }
    return routers;
}

bool disjoint(const std::set<Cell>& a, const std::set<Cell>& b) {
    return std::none_of(a.begin(), a.end(), [&](const Cell& c) { return b.contains(c); });
}

// The unicast case's other Blackhole endpoints: Ethernet in row 1 above the Tensix columns, each GDDR channel's
// endpoint per NOC from the bank table (blackhole_140_arch.yaml dram_views, worker_endpoint), and PCIe (a Galaxy
// chip's), ARC and the four X280 tiles
const std::vector<std::vector<Cell>> GDDR = {
    {{0, 11}, {0, 2}, {0, 9}, {0, 5}, {9, 11}, {9, 3}, {9, 8}, {9, 6}},
    {{0, 1}, {0, 10}, {0, 4}, {0, 7}, {9, 1}, {9, 10}, {9, 4}, {9, 7}},
};
const std::vector<Cell> OTHER_ENDPOINTS = {{11, 0}, {8, 0}, {8, 3}, {8, 5}, {8, 7}, {8, 9}};
enum Port : uint32_t { LOCAL, EAST, WEST, SOUTH, NORTH };

// Every router a unicast packet passes on Blackhole's torus as one key (noc, router, in port, out port, request or
// response), the tile's own port LOCAL: NOC0 east along the source's row, then south; NOC1 north along the source's
// column, then west
void add_route(std::unordered_set<uint32_t>& paths, int noc, Cell src, const Cell& dst, uint32_t response) {
    struct Leg {
        int axis, step;
        Port leave, arrive;
    };
    const std::vector<Leg> legs = noc == 0 ? std::vector<Leg>{{0, 1, EAST, WEST}, {1, 1, SOUTH, NORTH}}
                                           : std::vector<Leg>{{1, -1, NORTH, SOUTH}, {0, -1, WEST, EAST}};
    const auto key = [&](const Cell& at, Port in, Port out) {
        return static_cast<uint32_t>(noc) | static_cast<uint32_t>(at.first) << 1 |
               static_cast<uint32_t>(at.second) << 6 | in << 10 | out << 13 | response << 16;
    };
    Port came = LOCAL;
    for (const Leg& leg : legs) {
        while ((leg.axis == 0 ? src.first : src.second) != (leg.axis == 0 ? dst.first : dst.second)) {
            paths.insert(key(src, came, leg.leave));
            src = leg.axis == 0 ? Cell{(src.first + leg.step + NOC_COLUMNS) % NOC_COLUMNS, src.second}
                                : Cell{src.first, (src.second + leg.step + NOC_ROWS) % NOC_ROWS};
            came = leg.arrive;
        }
    }
    paths.insert(key(src, came, LOCAL));
}

}  // namespace

TEST(NocSchedule, EveryCoreRunsItsHopsOnceAndNoLaunchSharesARouter) {
    for (const auto& [gx, rows] : GRIDS) {
        for (const int noc : {0, 1}) {
            std::multiset<Cell> cores;
            for (const auto& launch : hop_launches(gx, rows, noc)) {
                cores.insert(launch.begin(), launch.end());
                for (size_t a = 0; a < launch.size(); a++) {
                    for (size_t b = a + 1; b < launch.size(); b++) {
                        EXPECT_TRUE(disjoint(
                            hop_routers(launch[a].first, launch[a].second, gx, rows, noc),
                            hop_routers(launch[b].first, launch[b].second, gx, rows, noc)))
                            << gx << "x" << rows << " noc " << noc;
                    }
                }
            }
            const std::set<Cell> grid = all_cores(gx, rows);
            EXPECT_EQ(cores, std::multiset<Cell>(grid.begin(), grid.end())) << gx << "x" << rows << " noc " << noc;
        }
    }
}

TEST(NocSchedule, LaunchCounts) {
    for (const int noc : {0, 1}) {
        std::vector<size_t> sizes;
        for (const auto& launch : hop_launches(13, 10, noc)) {
            sizes.push_back(launch.size());
        }
        EXPECT_EQ(sizes, (std::vector<size_t>{36, 36, 36, 14, 8}));  // a Galaxy chip
        EXPECT_EQ(hop_launches(14, 10, noc).size(), 4u);
        EXPECT_EQ(hop_launches(12, 10, noc).size(), 4u);  // a P150 (QuietBox)
    }
}

// Disjoint ends are enough: the routers between neighbours (harvested columns, columns 8-9, the wrap through the DRAM
// column and the Ethernet and PCIe rows) carry one hop each
TEST(NocSchedule, RoutesBetweenNeighboursShareNoRouterInALaunch) {
    std::vector<std::vector<int>> harvests;
    harvests.reserve(TENSIX_COLUMNS.size());
    for (const int c : TENSIX_COLUMNS) {
        harvests.push_back({c});
    }
    for (const auto& h : std::vector<std::vector<int>>{{4, 13}, {7, 10}, {12, 13}, {1, 2}, {15, 16}, {1, 16}}) {
        harvests.push_back(h);
    }
    for (const auto& harvested : harvests) {
        const std::vector<int> columns = without(harvested);
        const auto gx = static_cast<int>(columns.size());
        for (const int noc : {0, 1}) {
            for (const auto& launch : hop_launches(gx, 10, noc)) {
                std::map<Cell, Cell> used;
                for (const Cell& core : launch) {
                    for (const auto& [shape, target] : hop_targets(core.first, core.second, gx, 10, noc)) {
                        for (const Cell& router : physical_route(core, target, noc, columns)) {
                            const auto [it, added] = used.try_emplace(router, core);
                            EXPECT_EQ(it->second, core) << fmt::format(
                                "{}-{} and {}-{} both pass {}-{}",
                                core.first,
                                core.second,
                                it->second.first,
                                it->second.second,
                                router.first,
                                router.second);
                        }
                    }
                }
            }
        }
    }
}

TEST(NocSchedule, EachCornerFansOutAloneAfterTheHops) {
    std::map<Cell, uint32_t> fanout;
    for (const Cell& c : corners(13, 10)) {
        uint32_t n = 0;
        for (const Group& g : fanout_groups(c.first, c.second, 13, 10)) {
            n += g.cores.size() + (g.leak ? 1 : 0);
        }
        fanout[c] = n;
        EXPECT_EQ(n, 178u);  // grid 130, row 13 + leak, column 10 + leak, opposite row 13, column 10
    }
    for (const int noc : {0, 1}) {
        const std::vector<McastWindow> windows = mcast_windows(13, 10, noc, fanout, 64);
        std::set<Cell> hop_senders;
        size_t hops = 0;
        for (const McastWindow& w : windows) {
            if (w.label.starts_with("hops")) {
                hops++;
                EXPECT_EQ(w.offset, 0u);
                EXPECT_EQ(w.size, 2u);
                hop_senders.insert(w.senders.begin(), w.senders.end());
            }
        }
        EXPECT_EQ(hops, 5u);
        EXPECT_EQ(hop_senders, all_cores(13, 10));
        using Sweep = std::tuple<std::string, uint32_t, uint32_t, size_t>;
        const std::vector<Sweep> sweeps = {
            Sweep{"rows", 2, 13, 10},
            Sweep{"columns", 2, 10, 13},
            Sweep{"bands 1 of 2", 2, 26, 5},
            Sweep{"bands 2 of 2", 2, 26, 4}};
        for (size_t k = 0; k < sweeps.size(); k++) {
            const McastWindow& w = windows.at(hops + k);
            EXPECT_EQ(Sweep(w.label, w.offset, w.size, w.senders.size()), sweeps[k]);
        }
        const size_t rest = hops + sweeps.size();
        ASSERT_EQ(windows.size() - rest, 12u);
        const std::vector<Cell> cs = corners(13, 10);
        for (size_t c = 0; c < cs.size(); c++) {
            const std::vector<std::pair<uint32_t, uint32_t>> batches = {{2, 64}, {66, 64}, {130, 50}};
            for (size_t b = 0; b < batches.size(); b++) {
                const McastWindow& w = windows.at(rest + 3 * c + b);
                EXPECT_EQ(std::make_pair(w.offset, w.size), batches[b]);
                EXPECT_EQ(w.senders, std::set<Cell>{cs[c]});
            }
            EXPECT_EQ(windows.at(rest + 3 * c).label, fmt::format("corner {}-{}, 1 of 3", cs[c].first, cs[c].second));
        }
    }
}

// NOC_CMD_BRCST_SRC_INCLUDE: such a multicast never completes with path reservation
TEST(NocSchedule, NoMulticastIsToItsSenderAlone) {
    for (const auto& [gx, rows] : std::vector<std::pair<int, int>>{{13, 10}, {13, 1}, {1, 10}, {2, 1}, {1, 1}}) {
        for (int x = 0; x < gx; x++) {
            for (int y = 0; y < rows; y++) {
                for (const int noc : {0, 1}) {
                    for (const auto& [shape, c] : hop_targets(x, y, gx, rows, noc)) {
                        EXPECT_NE(c, Cell(x, y));
                    }
                }
                for (const Group& g : fanout_groups(x, y, gx, rows)) {
                    EXPECT_NE(g.cores, (std::set<Cell>{{x, y}}));
                }
            }
        }
    }
    std::vector<std::string> shapes;
    for (const Group& g : fanout_groups(0, 0, 13, 1)) {
        shapes.push_back(g.shape);
    }
    EXPECT_EQ(shapes, (std::vector<std::string>{"grid", "row", "opposite column"}));
    EXPECT_TRUE(fanout_groups(0, 0, 1, 1).empty());
}

TEST(NocSchedule, HopsWrapAroundTheGrid) {
    using Hops = std::vector<std::pair<std::string, Cell>>;
    EXPECT_EQ(hop_targets(12, 9, 13, 10, 0), (Hops{{"hop east", {0, 9}}, {"hop south", {12, 0}}}));
    EXPECT_EQ(hop_targets(0, 0, 13, 10, 1), (Hops{{"hop west", {12, 0}}, {"hop north", {0, 9}}}));
    EXPECT_TRUE(fanout_groups(5, 5, 13, 10).empty());  // not a corner
}

TEST(NocSchedule, CoverSendersAreTwoInEveryRowAndOneInEveryColumn) {
    for (const auto& [gx, rows] : GRIDS) {
        const std::set<Cell> senders = cover_senders(gx, rows);
        std::set<int> columns;
        std::map<int, int> per_row;
        for (const auto& [x, y] : senders) {
            EXPECT_TRUE(0 <= x && x < gx && 0 <= y && y < rows);
            columns.insert(x);
            per_row[y]++;
        }
        EXPECT_EQ(static_cast<int>(columns.size()), gx);
        for (int r = 0; r < rows; r++) {
            EXPECT_GE(per_row[r], std::min(2, gx)) << gx << "x" << rows << " row " << r;
        }
    }
}

TEST(NocSchedule, CoverSendersOfAGalaxyChipAreTwoDiagonals) {
    std::set<Cell> diagonals;
    for (int y = 0; y < 10; y++) {
        diagonals.insert({y, y});
        diagonals.insert({y + 3, y});
    }
    EXPECT_EQ(cover_senders(13, 10), diagonals);
}

// cover_senders to every endpoint, every other Tensix core to every Ethernet core and the next core in its row, and the
// Ethernet step (every Ethernet core to every endpoint) exercise every router path, and every way in and out of a core,
// that every Tensix core writing to every endpoint would
TEST(NocSchedule, TheUnicastSendersCoverEveryPathEveryTensixCoreWould) {
    std::vector<Cell> ethernet;
    ethernet.reserve(TENSIX_COLUMNS.size());
    for (const int x : TENSIX_COLUMNS) {
        ethernet.emplace_back(x, 1);
    }
    for (const auto& harvested : std::vector<std::vector<int>>{{}, {4}, {7, 10}}) {
        const std::vector<int> columns = without(harvested);
        const auto gx = static_cast<int>(columns.size());
        std::vector<Cell> tensix;
        for (int y = 0; y < 10; y++) {
            for (const int x : columns) {
                tensix.emplace_back(x, y + 2);
            }
        }
        std::set<Cell> full;
        for (const auto& [x, y] : cover_senders(gx, 10)) {
            full.insert({columns[x], y + 2});
        }
        const auto everything = [&](const Cell& src, int noc) {
            std::vector<Cell> dests;
            for (const auto* group : {&tensix, &ethernet}) {
                std::copy_if(
                    group->begin(), group->end(), std::back_inserter(dests), [&](const Cell& t) { return t != src; });
            }
            dests.insert(dests.end(), GDDR[noc].begin(), GDDR[noc].end());
            dests.insert(dests.end(), OTHER_ENDPOINTS.begin(), OTHER_ENDPOINTS.end());
            return dests;
        };
        const auto ethernet_and_next = [&](const Cell& src) {
            std::vector<Cell> dests = ethernet;
            const auto at = std::find(columns.begin(), columns.end(), src.first) - columns.begin();
            dests.emplace_back(columns[(at + 1) % columns.size()], src.second);
            return dests;
        };
        const auto add_pairs =
            [](std::unordered_set<uint32_t>& paths, const Cell& src, int noc, const std::vector<Cell>& dests) {
                for (const Cell& dst : dests) {
                    add_route(paths, noc, src, dst, 0);
                    add_route(paths, noc, dst, src, 1);
                }
            };
        std::unordered_set<uint32_t> wanted;
        std::unordered_set<uint32_t> got;
        for (const int noc : {0, 1}) {
            for (const Cell& t : tensix) {
                add_pairs(wanted, t, noc, everything(t, noc));
                add_pairs(got, t, noc, full.contains(t) ? everything(t, noc) : ethernet_and_next(t));
            }
            for (const Cell& e : ethernet) {
                add_pairs(got, e, noc, everything(e, noc));
            }
        }
        EXPECT_EQ(full.size(), 20u);
        const size_t missing =
            std::count_if(wanted.begin(), wanted.end(), [&](uint32_t path) { return !got.contains(path); });
        EXPECT_EQ(missing, 0u) << "harvested " << harvested.size() << " column(s)";
    }
}

// Each sender's list is its hops and one group, so the launch windows line up
TEST(NocSchedule, SweepSendersAreNoCornersAndSendInOneLaunch) {
    for (const auto& [gx, rows] : GRIDS) {
        for (const int noc : {0, 1}) {
            const std::vector<Cell> cs = corners(gx, rows);
            std::set<Cell> senders;
            for (const SweepLaunch& launch : sweep_launches(gx, rows, noc)) {
                for (const auto& [sender, group] : launch.groups) {
                    EXPECT_TRUE(senders.insert(sender).second);
                    EXPECT_EQ(std::find(cs.begin(), cs.end(), sender), cs.end());
                    EXPECT_TRUE(group.second.contains(sender));
                    for (const auto& [cx, cy] : group.second) {
                        EXPECT_TRUE(0 <= cx && cx < gx && 0 <= cy && cy < rows);
                    }
                }
            }
        }
    }
}

TEST(NocSchedule, EveryRowAndColumnHasASweepAndEveryRowABand) {
    for (const int noc : {0, 1}) {
        std::map<std::string, const SweepLaunch*> by_label;
        const std::vector<SweepLaunch> launches = sweep_launches(13, 10, noc);
        for (const SweepLaunch& l : launches) {
            by_label[l.label] = &l;
        }
        std::vector<int> rows;
        for (const auto& [sender, group] : by_label.at("rows")->groups) {
            rows.push_back(sender.second);
        }
        std::sort(rows.begin(), rows.end());
        EXPECT_EQ(rows, (std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}));
        std::vector<int> columns;
        for (const auto& [sender, group] : by_label.at("columns")->groups) {
            columns.push_back(sender.first);
        }
        std::sort(columns.begin(), columns.end());
        EXPECT_EQ(columns, (std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}));
        std::vector<int> band_rows;
        for (const char* half : {"bands 1 of 2", "bands 2 of 2"}) {
            for (const auto& [sender, group] : by_label.at(half)->groups) {
                int top = 10;
                for (const auto& [x, y] : group.second) {
                    top = std::min(top, y);
                }
                band_rows.push_back(top);
            }
        }
        std::sort(band_rows.begin(), band_rows.end());
        EXPECT_EQ(band_rows, (std::vector<int>{0, 1, 2, 3, 4, 5, 6, 7, 8}));  // a band at every row but the last
    }
}

// The Blackhole path-reservation rule for the sweep launches: every multicast stays inside its own rows or column, its
// route to the rectangle included
TEST(NocSchedule, SweepMulticastsShareNoRouterInALaunch) {
    for (const auto& harvested : std::vector<std::vector<int>>{{}, {4}, {13}, {1}, {16}, {7, 10}}) {
        const std::vector<int> columns = without(harvested);
        for (const int noc : {0, 1}) {
            for (const SweepLaunch& launch : sweep_launches(static_cast<int>(columns.size()), 10, noc)) {
                std::map<Cell, Cell> used;
                for (const auto& [sender, group] : launch.groups) {
                    for (const Cell& router : mcast_routers(sender, group.second, noc, columns)) {
                        const auto [it, added] = used.try_emplace(router, sender);
                        EXPECT_EQ(it->second, sender) << launch.label;
                    }
                }
            }
        }
    }
}

// The check above can fail: on NOC1 a band's sender in its top row reaches the band round the whole column
TEST(NocSchedule, ABandSentFromTheWrongRowWouldCrossTheOthers) {
    std::vector<int> columns(TENSIX_COLUMNS.begin(), TENSIX_COLUMNS.begin() + 7);
    columns.insert(columns.end(), TENSIX_COLUMNS.begin() + 8, TENSIX_COLUMNS.end());
    std::set<Cell> band;
    for (int i = 0; i < 13; i++) {
        band.insert({i, 2});
        band.insert({i, 3});
    }
    const Cell outside{columns[0], 6};  // NOC row 6: logical row 4, two rows below the band's rows 2-3 (NOC rows 4-5)
    EXPECT_TRUE(mcast_routers({0, 2}, band, 1, columns).contains(outside));
    EXPECT_FALSE(mcast_routers({0, 3}, band, 1, columns).contains(outside));
}

}  // namespace tt::tt_metal::noc_integrity::schedule
