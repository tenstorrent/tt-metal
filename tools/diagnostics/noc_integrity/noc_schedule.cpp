// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "noc_schedule.hpp"

#include <algorithm>
#include <tuple>

#include <fmt/format.h>

namespace tt::tt_metal::noc_integrity::schedule {
namespace {

// Python's a % m for m > 0: never negative
int wrap(int a, int m) { return ((a % m) + m) % m; }

bool intersect(const std::set<Cell>& a, const std::set<Cell>& b) {
    return std::any_of(a.begin(), a.end(), [&](const Cell& c) { return b.contains(c); });
}

// The lowest colour not in used
int lowest(const std::set<int>& used) {
    int n = 0;
    while (used.contains(n)) {
        n++;
    }
    return n;
}

}  // namespace

std::set<Cell> cover_senders(int columns, int rows) {
    const int shift = columns > rows ? columns - rows : std::max(1, columns / 2);
    std::set<Cell> senders;
    for (int y = 0; y < rows; y++) {
        senders.insert({y % columns, y});
        senders.insert({(y + shift) % columns, y});
    }
    for (int x = 0; x < columns; x++) {
        if (std::none_of(senders.begin(), senders.end(), [&](const Cell& c) { return c.first == x; })) {
            senders.insert({x, x % rows});
        }
    }
    return senders;
}

std::vector<Cell> corners(int gx, int rows) {
    const std::set<Cell> unique = {{0, 0}, {gx - 1, 0}, {0, rows - 1}, {gx - 1, rows - 1}};
    std::vector<Cell> out(unique.begin(), unique.end());
    std::sort(out.begin(), out.end(), [](const Cell& a, const Cell& b) {
        return std::tie(a.second, a.first) < std::tie(b.second, b.first);
    });
    return out;
}

std::vector<std::pair<std::string, Cell>> hop_targets(int x, int y, int gx, int rows, int noc) {
    const int step = noc == 0 ? 1 : -1;
    const std::vector<std::pair<std::string, Cell>> hops = {
        {noc == 0 ? "hop east" : "hop west", {wrap(x + step, gx), y}},
        {noc == 0 ? "hop south" : "hop north", {x, wrap(y + step, rows)}},
    };
    std::vector<std::pair<std::string, Cell>> out;
    for (const auto& hop : hops) {
        if (hop.second != Cell{x, y}) {
            out.push_back(hop);
        }
    }
    return out;
}

std::vector<Group> fanout_groups(int x, int y, int gx, int rows) {
    const std::vector<Cell> cs = corners(gx, rows);
    if (std::find(cs.begin(), cs.end(), Cell{x, y}) == cs.end()) {
        return {};
    }
    const int near_y = y + 1 < rows ? y + 1 : y - 1;
    const int near_x = x + 1 < gx ? x + 1 : x - 1;
    std::vector<Group> groups;
    Group grid{"grid", {}, std::nullopt};
    for (int i = 0; i < gx; i++) {
        for (int j = 0; j < rows; j++) {
            grid.cores.insert({i, j});
        }
    }
    groups.push_back(std::move(grid));
    Group row{"row", {}, rows > 1 ? std::optional<Cell>(Cell{x, near_y}) : std::nullopt};
    for (int i = 0; i < gx; i++) {
        row.cores.insert({i, y});
    }
    groups.push_back(std::move(row));
    Group column{"column", {}, gx > 1 ? std::optional<Cell>(Cell{near_x, y}) : std::nullopt};
    for (int j = 0; j < rows; j++) {
        column.cores.insert({x, j});
    }
    groups.push_back(std::move(column));
    if (rows - 1 - y != y) {
        Group opposite{"opposite row", {}, std::nullopt};
        for (int i = 0; i < gx; i++) {
            opposite.cores.insert({i, rows - 1 - y});
        }
        groups.push_back(std::move(opposite));
    }
    if (gx - 1 - x != x) {
        Group opposite{"opposite column", {}, std::nullopt};
        for (int j = 0; j < rows; j++) {
            opposite.cores.insert({gx - 1 - x, j});
        }
        groups.push_back(std::move(opposite));
    }
    const std::set<Cell> alone = {{x, y}};
    std::erase_if(groups, [&](const Group& g) { return g.cores == alone; });
    return groups;
}

std::set<Cell> hop_routers(int x, int y, int gx, int rows, int noc) {
    std::set<Cell> routers = {{x, y}};
    for (const auto& [shape, c] : hop_targets(x, y, gx, rows, noc)) {
        routers.insert(c);
    }
    return routers;
}

std::vector<std::vector<Cell>> hop_launches(int gx, int rows, int noc) {
    std::vector<Cell> cores;
    for (int y = 0; y < rows; y++) {
        for (int x = 0; x < gx; x++) {
            cores.emplace_back(x, y);
        }
    }
    std::map<Cell, std::set<Cell>> routers;
    for (const Cell& c : cores) {
        routers[c] = hop_routers(c.first, c.second, gx, rows, noc);
    }
    std::map<Cell, std::vector<Cell>> clash;
    for (const Cell& a : cores) {
        std::vector<Cell>& with = clash[a];
        for (const Cell& b : cores) {
            if (b != a && intersect(routers[a], routers[b])) {
                with.push_back(b);
            }
        }
    }
    const auto used_by = [&](const std::map<Cell, int>& colour, const Cell& c) {
        std::set<int> used;
        for (const Cell& o : clash[c]) {
            if (const auto it = colour.find(o); it != colour.end()) {
                used.insert(it->second);
            }
        }
        return used;
    };
    std::map<Cell, int> greedy;
    for (const Cell& c : cores) {
        greedy[c] = lowest(used_by(greedy, c));
    }
    // DSATUR: the uncoloured core with the most distinct colours around it, then the most clashes, then the first by
    // row and column (Python's max over the key (saturation, degree, -y, -x))
    std::map<Cell, int> dsatur;
    while (dsatur.size() < cores.size()) {
        std::optional<Cell> best;
        std::tuple<size_t, size_t, int, int> best_key{};
        for (const Cell& v : cores) {
            if (dsatur.contains(v)) {
                continue;
            }
            const std::tuple<size_t, size_t, int, int> key{
                used_by(dsatur, v).size(), clash[v].size(), -v.second, -v.first};
            if (!best || key > best_key) {
                best = v;
                best_key = key;
            }
        }
        dsatur[*best] = lowest(used_by(dsatur, *best));
    }
    const auto max_colour = [](const std::map<Cell, int>& colour) {
        int m = 0;
        for (const auto& [c, n] : colour) {
            m = std::max(m, n);
        }
        return m;
    };
    const std::map<Cell, int>& colour = max_colour(greedy) <= max_colour(dsatur) ? greedy : dsatur;
    std::map<int, std::vector<Cell>> by_colour;
    for (const Cell& c : cores) {
        by_colour[colour.at(c)].push_back(c);
    }
    std::vector<std::vector<Cell>> launches;
    launches.reserve(by_colour.size());
    for (auto& [n, launch] : by_colour) {
        launches.push_back(std::move(launch));
    }
    std::stable_sort(launches.begin(), launches.end(), [](const auto& a, const auto& b) {
        return std::make_tuple(-static_cast<int64_t>(a.size()), a.front().second, a.front().first) <
               std::make_tuple(-static_cast<int64_t>(b.size()), b.front().second, b.front().first);
    });
    return launches;
}

const std::pair<std::string, std::set<Cell>>* SweepLaunch::find(const Cell& sender) const {
    for (const auto& [s, group] : groups) {
        if (s == sender) {
            return &group;
        }
    }
    return nullptr;
}

std::vector<SweepLaunch> sweep_launches(int gx, int rows, int noc) {
    const std::vector<Cell> cs = corners(gx, rows);
    std::set<Cell> used(cs.begin(), cs.end());
    // The first core of row y from column start on, wrapping, that sends nothing else
    const auto pick = [&](int y, int start) -> std::optional<Cell> {
        for (int k = 0; k < gx; k++) {
            const Cell c{(start + k) % gx, y};
            if (!used.contains(c)) {
                used.insert(c);
                return c;
            }
        }
        return std::nullopt;
    };
    std::vector<SweepLaunch> launches;
    SweepLaunch rows_launch{"rows", {}};
    for (int y = 0; y < rows; y++) {
        const auto s = pick(y, (5 * y + 2) % gx);
        if (s && gx > 1) {
            std::set<Cell> row;
            for (int i = 0; i < gx; i++) {
                row.insert({i, y});
            }
            rows_launch.groups.push_back({*s, {"sweep row", row}});
        }
    }
    launches.push_back(std::move(rows_launch));
    SweepLaunch columns_launch{"columns", {}};
    for (int x = 0; x < gx; x++) {
        std::optional<Cell> sender;
        for (int k = 0; k < rows && !sender; k++) {
            const Cell c{x, (3 * x + 1 + k) % rows};
            if (!used.contains(c)) {
                sender = c;
            }
        }
        if (sender && rows > 1) {
            used.insert(*sender);
            std::set<Cell> column;
            for (int j = 0; j < rows; j++) {
                column.insert({x, j});
            }
            columns_launch.groups.push_back({*sender, {"sweep column", column}});
        }
    }
    launches.push_back(std::move(columns_launch));
    for (int half = 0; half < 2; half++) {
        SweepLaunch bands{fmt::format("bands {} of 2", half + 1), {}};
        for (int top = half; top < rows - 1; top += 2) {
            const auto s = pick(noc == 0 ? top : top + 1, (4 * top + 7) % gx);
            if (s) {
                std::set<Cell> band;
                for (int i = 0; i < gx; i++) {
                    band.insert({i, top});
                    band.insert({i, top + 1});
                }
                bands.groups.push_back({*s, {"sweep band", band}});
            }
        }
        launches.push_back(std::move(bands));
    }
    std::erase_if(launches, [](const SweepLaunch& l) { return l.groups.empty(); });
    return launches;
}

std::vector<McastWindow> mcast_windows(
    int gx, int rows, int noc, const std::map<Cell, uint32_t>& fanout_entries, uint32_t max_entries) {
    const auto hops = static_cast<uint32_t>(hop_targets(0, 0, gx, rows, noc).size());
    const std::vector<std::vector<Cell>> launches =
        hops > 0 ? hop_launches(gx, rows, noc) : std::vector<std::vector<Cell>>{};
    std::vector<McastWindow> windows;
    windows.reserve(launches.size());
    for (size_t i = 0; i < launches.size(); i++) {
        windows.push_back(
            {0,
             hops,
             std::set<Cell>(launches[i].begin(), launches[i].end()),
             fmt::format("hops {} of {}", i + 1, launches.size())});
    }
    for (const SweepLaunch& launch : sweep_launches(gx, rows, noc)) {
        size_t size = 0;
        std::set<Cell> senders;
        for (const auto& [sender, group] : launch.groups) {
            size = std::max(size, group.second.size());
            senders.insert(sender);
        }
        windows.push_back({hops, static_cast<uint32_t>(size), std::move(senders), launch.label});
    }
    for (const Cell& c : corners(gx, rows)) {
        const auto it = fanout_entries.find(c);
        const uint32_t n = it == fanout_entries.end() ? 0 : it->second;
        const uint32_t batches = (n + max_entries - 1) / max_entries;
        for (uint32_t b = 0; b < batches; b++) {
            windows.push_back(
                {hops + b * max_entries,
                 std::min(max_entries, n - b * max_entries),
                 {c},
                 fmt::format("corner {}-{}, {} of {}", c.first, c.second, b + 1, batches)});
        }
    }
    return windows;
}

}  // namespace tt::tt_metal::noc_integrity::schedule
