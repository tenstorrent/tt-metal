// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

// The NOC integrity tool's Tensix sender layouts, on the logical Tensix grid: the unicast case's senders to every
// destination (from_tensix_unicast, cover_senders), and the multicast case's groups and which cores multicast together
// (from_tensix_multicast). No device: the NocSchedule unit tests run anywhere.
//
// Blackhole hardware bug (tt-isa-documentation BlackholeA0/NoC/MemoryMap.md, NOC_CMD_PATH_RESERVE): a multicast with
// path reservation, as the dataflow API and this tool send them, can lose a flit and hang the NOC when its reservation
// is refused two or more hops past its sender's router, because another multicast holds the virtual channel there. So
// no two multicasts of a launch pass through the same router of its NOC:
// - a source never has two in flight: the kernel waits for each multicast's acks before the next one;
// - the hop chains run in launches whose senders' routers are disjoint (hop_routers: a sender's own and its next
//   cores'). The routers a hop passes between them, such as a harvested column, Blackhole's DRAM and ARC columns 8-9,
//   or the DRAM column and the Ethernet and PCIe rows when it wraps, carry that hop only: no Tensix core sends or
//   receives there, and a row (column) has one hop across each such gap;
// - each corner's fan-out (the grid, its own row and column, the opposite ones) runs alone: the grid multicast crosses
//   every router;
// - the sweep launches (sweep_launches) have one multicast per row, per column or per two-row band, each inside its
//   own rows or column: a row's multicast wraps around its row, a column's around its column, and a band's sender sits
//   in the row its NOC enters the band from (NOC0 the top, NOC1 the bottom), so its route never leaves the band.
// The same page: a multicast whose rectangle holds only its sender never completes with path reservation
// (NOC_CMD_BRCST_SRC_INCLUDE). No group is one.
namespace tt::tt_metal::noc_integrity::schedule {

using Cell = std::pair<int, int>;  // logical (x, y)

// The logical (x, y) of the from_tensix_unicast senders that write to every destination: two in every row, on two
// diagonals (row y sends from columns y and y + shift), and at least one in every column. A request on NOC0 runs along
// its sender's row, then down the destination's column, and its response along the destination's row, then down the
// sender's column (NOC1: north first, then west). So a sender turns at every router of its row but its own, which the
// row's second sender covers, and its responses turn down its own column. 20 senders on a Blackhole Galaxy chip (13
// columns, 10 rows); with fewer rows than half the columns, each column left out gets a sender too.
std::set<Cell> cover_senders(int columns, int rows);

// The corners of the gx x rows grid, row by row
std::vector<Cell> corners(int gx, int rows);

// The next core in each of the NOC's directions (NOC0 east and south, NOC1 west and north), around the grid's edge, as
// (shape, core); none that is the sender itself. Every core has the same number of them.
std::vector<std::pair<std::string, Cell>> hop_targets(int x, int y, int gx, int rows, int noc);

// A multicast group: its shape, its cores, and the core next to it that must keep its poison
struct Group {
    std::string shape;
    std::set<Cell> cores;
    std::optional<Cell> leak;
};

// A corner's fan-out: the grid, its own row and column, each with the core next to it that must keep its poison, and
// the opposite row and column. None for any other core. No group is the sender alone.
std::vector<Group> fanout_groups(int x, int y, int gx, int rows);

// The routers a core's hop chain multicasts start or end at: its own and its next cores'
std::set<Cell> hop_routers(int x, int y, int gx, int rows, int noc);

// The hop chains' launches on noc: every core of the grid in exactly one, and no two cores of a launch with a router in
// common (hop_routers). The fewer launches of a greedy and a DSATUR colouring, largest launch first.
std::vector<std::vector<Cell>> hop_launches(int gx, int rows, int noc);

// A sweep launch: its label and, in the order picked, each sender with its group (shape and cores)
struct SweepLaunch {
    std::string label;
    std::vector<std::pair<Cell, std::pair<std::string, std::set<Cell>>>> groups;

    const std::pair<std::string, std::set<Cell>>* find(const Cell& sender) const;
};

// The sweep launches of the multicast case on noc: one multicast along every row, one down every column, then two-row
// bands (rows 0-1, 2-3 ..., then 1-2, 3-4 ...), so that every router of the grid splits a multicast along its row and
// down its column, not only the corners' rows and columns. Each launch has one sender per row, column or band, whose
// multicast stays inside its own rows or column, so no two multicasts of a launch pass the same router. A band's
// sender is in its top row on NOC0 and its bottom row on NOC1, the row the NOC enters the band from. No sender is a
// corner or a sender of another launch, so each sender's list is its hops and one group. Empty launches are left out.
std::vector<SweepLaunch> sweep_launches(int gx, int rows, int noc);

// A kernel launch of the multicast case: the entries [offset, offset + size) of each sender's list, the senders, and
// the launch's name in the log lines
struct McastWindow {
    uint32_t offset = 0;
    uint32_t size = 0;
    std::set<Cell> senders;
    std::string label;
};

// The multicast case's launches on noc, in order: the hop chains' (hop_launches), the sweep launches, then each corner
// alone, its fan-out's entries in batches of at most max_entries. Every source's entries are its hops first (as many
// for every core), then its one group of a sweep launch or its fan-out, so each launch reads the same offset of every
// sender's list. fanout_entries: corner -> how many entries its fan-out has.
std::vector<McastWindow> mcast_windows(
    int gx, int rows, int noc, const std::map<Cell, uint32_t>& fanout_entries, uint32_t max_entries);

}  // namespace tt::tt_metal::noc_integrity::schedule
