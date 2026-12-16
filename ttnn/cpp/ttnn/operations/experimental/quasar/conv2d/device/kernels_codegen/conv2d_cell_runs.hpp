// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// conv2d, the base design with its window in one block (in place, or gathered), dealing cells: how a cluster's output
// tiles are dealt to its NEOs, a NEO's tiles to its passes, and in which order a pass takes its tiles. One definition
// for the host (the plan rule, conv2d_codegen_plan.cpp, and the program factory, conv2d_codegen_program_factory.cpp)
// and for the cluster's kernels that take a rule from here (conv2d_compute.cpp, conv2d_reader.cpp), which must agree
// on every tile. The writer hart (conv2d_writer.cpp) only returns the credits of the NEOs' blocks, which it counts
// from the block's tiles (neo_run_tiles, or a NEO's channel tiles of one tile-row).
//
// A cell is one output tile: (tile-row, channel tile) of the cluster, cell e = tile-row * n_b + channel tile, which is
// also the tile's place in the cluster's shard of the output.
// - A cluster's cells are dealt to its NEOs in runs of `run_cells` consecutive cells (neo_run): NEO t takes cells
//   [t * run_cells, (t + 1) * run_cells). A full cluster's cells are neos * run_cells; the call's last cluster may
//   hold fewer tile-rows, so its last NEO with work may have a shorter run and the NEOs after it none.
// - A run is cut into passes (run_cut), each a set of at most DEST's accumulators of the run's cells, not
//   necessarily consecutive ones, all on one strip of kStripColumns channel tiles: a pass's accumulators start from
//   their channel tiles' bias, one load of it a channel tile. At every K tile a pass takes its cells in the order of
//   its walk.
// - A product reloads one source register where it shares a tile-row (the window tile stays, the weight tile is fresh)
//   or a channel tile (the weight tile stays, the window tile is fresh) with the product before it. The two unpackers
//   keep pace with the products where neither loads for three products in a row, the K tile's first product, which
//   takes both operands fresh, included. A pass's walk therefore takes a fresh weight tile and a fresh window tile in
//   turn, and its cells are one of two kinds (piece_kind):
//   - a trail: an odd number of cells whose walk starts on a fresh weight tile and ends on a fresh window tile, so
//     that around a K tile's first product each unpacker loads twice;
//   - a circuit: an even number of cells whose walk closes, its last product sharing an operand with its first. The
//     walk as it is ends on the side it started on; started one product later it starts and ends on the other side.
//     The kernel takes the two starts at alternate K tiles.
//   With the tile-rows and the channel tiles as the two sides of a graph and the cells as its edges, a walk is a path
//   that takes every edge once: the cells must be connected, and a trail has one tile-row and one channel tile with
//   an odd number of the pass's cells, a circuit none.
// - A gathered block's cells are dealt by channel tiles instead (group_rows below): a NEO takes whole strips on every
//   tile-row, and the cells of a strip on a group of the block's tile-rows are cut as a run of their own.
// - run_cut finds a cut of the run's cells on each strip into such passes, as few as DEST allows or one more. Where
//   it finds none the run is not dealt this way (the plan rule's check, the kernel's static_assert).
//   A largest pass is the run's first.
// - A shorter run (the last cluster's) keeps the full run's cut and leaves out the cells it lacks: the kernel walks
//   what is left of a pass in the walk's order, with a load of both operands where the walk is broken.

#include <cstdint>

namespace conv2d_cells {

// The most cells of a pass: a product a bit of the kernel's eight-bit masks.
constexpr uint32_t kMaxPassCells = 8;
// The most passes of a run: the kernel's table of them is on a thread's stack.
constexpr uint32_t kMaxRunPasses = 8;
// The most cells of a run: a cell a bit of the search's 64-bit sets.
constexpr uint32_t kMaxRunCells = kMaxRunPasses * kMaxPassCells;
// The most channel tiles of a cluster whose cells are dealt in row-major runs, and those of a strip, which a pass's
// cells lie on.
constexpr uint32_t kMaxColumns = 4;
constexpr uint32_t kStripColumns = 2;
// The fewest cells of a pass: a trail's (a circuit has four or more).
constexpr uint32_t kMinTrailCells = 3;
// A pass takes its cells from the cells that start at the run's first cell not yet in a pass: two tile-rows of them
// and one cell, or as many as a pass holds if those are more.
constexpr uint32_t pass_reach(uint32_t n_b, uint32_t dest_cells) {
    return 2 * n_b + 1 > dest_cells ? 2 * n_b + 1 : dest_cells;
}
constexpr uint32_t kPassReach = pass_reach(kStripColumns, kMaxPassCells);
// The most partial cuts the search tries before it gives up: a bound on its work, at the kernel's compile time too.
constexpr uint32_t kMaxSearchSteps = 96;
// The most sets the search keeps as the pass of one cell.
constexpr uint32_t kMaxPassSets = 256;

// A gathered block of a cluster's tile-rows (the host's Plan::window_gathered) lies in groups, in the ring's order:
// up to kMaxGroups groups of kGroupRows tile-rows, the last one with what is left. The gather has a thread a group
// (block_groups threads), each filling its group's slots of the ring, as many as the largest group's tile-rows
// (group_depth). A NEO takes a C-th of the cluster's strips of channel tiles on every group, and a strip's cells on
// a group are cut into passes as a run of a cluster of one strip is.
constexpr uint32_t kGroupRows = 4;
constexpr uint32_t kMaxGroups = 4;
constexpr uint32_t block_groups(uint32_t block_rows) {
    const uint32_t groups = block_rows / kGroupRows;
    return groups < 1 ? 1 : groups > kMaxGroups ? kMaxGroups : groups;
}
constexpr uint32_t group_first(uint32_t group) { return group * kGroupRows; }
constexpr uint32_t group_rows(uint32_t group, uint32_t block_rows) {
    const uint32_t groups = block_groups(block_rows);
    return group >= groups ? 0 : group + 1 < groups ? kGroupRows : block_rows - group_first(group);
}
// The entries of a group's slots of the block's ring: the largest group's tile-rows.
constexpr uint32_t group_depth(uint32_t block_rows) { return group_rows(block_groups(block_rows) - 1, block_rows); }

// A run of consecutive cells: its first cell within what it is a part of, and its length.
struct CellRun {
    uint32_t first;
    uint32_t count;
};

// NEO `neo`'s run of a cluster of `cluster_cells` cells.
constexpr CellRun neo_run(uint32_t neo, uint32_t run_cells, uint32_t cluster_cells) {
    const uint32_t first = neo * run_cells;
    const uint32_t left = cluster_cells > first ? cluster_cells - first : 0;
    return {first, left < run_cells ? left : run_cells};
}

// The channel tile of the first cell of NEO `neo`'s run.
constexpr uint32_t run_first_col(uint32_t neo, uint32_t run_cells, uint32_t n_b) { return neo * run_cells % n_b; }

enum class PieceKind : uint8_t { None, Trail, Circuit };

// A pass: its cells in the order of its walk, each as its place in the run.
struct PassCells {
    uint8_t count = 0;
    PieceKind kind = PieceKind::None;
    uint8_t cell[kMaxPassCells] = {};
};

// A run's cut. `found` is false where the search found none; `most` is the cells of the largest pass and `rows` the
// most tile-rows a pass's cells lie on.
struct RunCut {
    bool found = false;
    uint32_t passes = 0;
    uint32_t most = 0;
    uint32_t rows = 0;
    PassCells pass[kMaxRunPasses] = {};
};

// A set of consecutive cells' cells, bit i cell i, on n_b channel tiles; the first of the consecutive cells is on
// channel tile first_col.
struct CellSet {
    uint64_t cells;
    uint32_t first_col;
    uint32_t n_b;

    constexpr uint32_t row(uint32_t cell) const { return (first_col + cell) / n_b; }
    constexpr uint32_t col(uint32_t cell) const { return (first_col + cell) % n_b; }
    constexpr uint32_t count() const { return static_cast<uint32_t>(__builtin_popcountll(cells)); }
    constexpr uint32_t lowest() const { return static_cast<uint32_t>(__builtin_ctzll(cells)); }
};

// Whether a set's cells can be one pass, and of which kind (see the head comment). The set's cells are within
// kPassReach cells of its lowest one.
constexpr PieceKind piece_kind(const CellSet& set) {
    const uint32_t count = set.count();
    if (count < kMinTrailCells || count > kMaxPassCells) {
        return PieceKind::None;
    }
    constexpr uint32_t kRows = kPassReach + 1;  // the tile-rows the set can lie on, whatever n_b
    const uint32_t low = set.lowest();
    const uint32_t row0 = set.row(low);
    uint32_t row_cols[kRows] = {};  // by tile-row, its channel tiles in the set
    uint32_t col_cells[kMaxColumns] = {};
    uint32_t cell = low;
    for (uint64_t left = set.cells >> low; left; left >>= 1, ++cell) {
        if (left & 1) {
            row_cols[set.row(cell) - row0] |= 1u << set.col(cell);
            ++col_cells[set.col(cell)];
        }
    }
    uint32_t odd_rows = 0, odd_cols = 0;
    for (uint32_t r = 0; r < kRows; ++r) {
        odd_rows += static_cast<uint32_t>(__builtin_popcount(row_cols[r])) & 1u;
    }
    for (uint32_t c = 0; c < kMaxColumns; ++c) {
        odd_cols += col_cells[c] & 1u;
    }
    if (!((odd_rows == 0 && odd_cols == 0) || (odd_rows == 1 && odd_cols == 1))) {
        return PieceKind::None;
    }
    // Connected: every tile-row of the set is reached from the first through shared channel tiles.
    uint32_t reached_cols = row_cols[0];
    uint32_t reached_rows = 1;
    for (bool grew = true; grew;) {
        grew = false;
        for (uint32_t r = 1; r < kRows; ++r) {
            if (!((reached_rows >> r) & 1) && (row_cols[r] & reached_cols)) {
                reached_rows |= 1u << r;
                reached_cols |= row_cols[r];
                grew = true;
            }
        }
    }
    for (uint32_t r = 1; r < kRows; ++r) {
        if (row_cols[r] && !((reached_rows >> r) & 1)) {
            return PieceKind::None;
        }
    }
    return odd_rows ? PieceKind::Trail : PieceKind::Circuit;
}

// The walk of a pass: its cells in an order in which every product shares exactly one operand with the product before
// it and the shared side alternates.
struct WalkSearch {
    CellSet set;
    uint32_t count = 0;
    uint8_t cells[kMaxPassCells] = {};
    uint8_t order[kMaxPassCells] = {};

    // What product `to` reloads after product `from`: 1 the weight tile (they share a tile-row), 2 the window tile
    // (they share a channel tile), 0 both.
    constexpr uint32_t fresh(uint32_t from, uint32_t to) const {
        return set.row(cells[from]) == set.row(cells[to]) ? 1u : set.col(cells[from]) == set.col(cells[to]) ? 2u : 0u;
    }

    constexpr bool visit(uint32_t placed, uint32_t taken, uint32_t last_fresh) {
        if (placed == count) {
            return true;
        }
        for (uint32_t i = 0; i < count; ++i) {
            if ((taken >> i) & 1) {
                continue;
            }
            uint32_t step = 0;
            if (placed != 0) {
                step = fresh(order[placed - 1], i);
                if (step == 0 || step == last_fresh) {
                    continue;
                }
            }
            order[placed] = static_cast<uint8_t>(i);
            if (visit(placed + 1, taken | (1u << i), step)) {
                return true;
            }
        }
        return false;
    }
};

// The pass of a set of that kind: its walk, the second product taking a fresh weight tile.
constexpr PassCells pass_walk(const CellSet& set, PieceKind kind) {
    WalkSearch search{set};
    uint32_t cell = 0;
    for (uint64_t left = set.cells; left; left >>= 1, ++cell) {
        if (left & 1) {
            search.cells[search.count++] = static_cast<uint8_t>(cell);
        }
    }
    PassCells pass;
    if (kind == PieceKind::None || !search.visit(0, 0, 0)) {
        return pass;
    }
    const uint32_t n = search.count;
    // A walk whose second product takes a fresh window tile: a trail is taken backwards, a circuit one product on.
    const bool window_first = search.fresh(search.order[0], search.order[1]) == 2u;
    for (uint32_t j = 0; j < n; ++j) {
        const uint32_t from = !window_first ? j : kind == PieceKind::Trail ? n - 1 - j : (j + 1) % n;
        pass.cell[j] = search.cells[search.order[from]];
    }
    pass.count = static_cast<uint8_t>(n);
    pass.kind = kind;
    return pass;
}

// The search for the cut of consecutive cells into `passes` passes: the pass of the first cell not yet in one is
// tried as every set of the cells within its reach that can be a pass.
struct CutSearch {
    uint32_t first_col;
    uint32_t n_b;
    uint32_t dest_cells;
    uint32_t steps = 0;
    uint64_t piece[kMaxRunPasses] = {};
    PieceKind kind[kMaxRunPasses] = {};

    constexpr bool visit(uint64_t left, uint32_t at, uint32_t passes) {
        if (left == 0) {
            return true;
        }
        const uint32_t left_cells = static_cast<uint32_t>(__builtin_popcountll(left));
        if (at == passes || left_cells > (passes - at) * dest_cells || ++steps > kMaxSearchSteps) {
            return false;
        }
        const uint32_t low = static_cast<uint32_t>(__builtin_ctzll(left));
        const uint64_t first = uint64_t{1} << low;
        const uint64_t reach =
            (left >> low) & ((uint64_t{1} << pass_reach(n_b, dest_cells)) - 2);  // without the first cell itself
        // The pass's fewest cells for the passes after it to hold the rest.
        const uint32_t after = (passes - at - 1) * dest_cells;
        const uint32_t fewest = left_cells > after ? left_cells - after : 0;
        // The sets that can be the pass, in the order of their cells (the nearest cells first), then tried the
        // largest first.
        uint64_t sets[kMaxPassSets] = {};
        uint8_t counts[kMaxPassSets] = {};
        PieceKind kinds[kMaxPassSets] = {};
        uint32_t found = 0;
        for (uint64_t others = 0; found < kMaxPassSets;) {
            const uint32_t count = 1 + static_cast<uint32_t>(__builtin_popcountll(others));
            const uint32_t rest = left_cells - count;
            if (count <= dest_cells && count >= fewest && (rest == 0 || rest >= kMinTrailCells)) {
                const CellSet set{first | (others << low), first_col, n_b};
                const PieceKind is = piece_kind(set);
                if (is != PieceKind::None) {
                    sets[found] = set.cells;
                    counts[found] = static_cast<uint8_t>(count);
                    kinds[found] = is;
                    ++found;
                }
            }
            others = (others - reach) & reach;  // the next subset of the reach
            if (others == 0) {
                break;
            }
        }
        for (uint32_t count = dest_cells; count >= kMinTrailCells; --count) {
            for (uint32_t i = 0; i < found; ++i) {
                if (counts[i] != count) {
                    continue;
                }
                piece[at] = sets[i];
                kind[at] = kinds[i];
                if (visit(left & ~sets[i], at + 1, passes)) {
                    return true;
                }
            }
        }
        return false;
    }
};

// The cut of a run of `run_cells` cells whose first cell is on channel tile `first_col` of n_b, where DEST holds
// `dest_cells` accumulators: the cuts of its strips' cells, which are consecutive cells of the strip's channel tiles.
constexpr RunCut run_cut(uint32_t first_col, uint32_t run_cells, uint32_t n_b, uint32_t dest_cells) {
    RunCut cut;
    if (run_cells == 0 || run_cells > kMaxRunCells || n_b == 0 || n_b > kMaxColumns || n_b % kStripColumns != 0 ||
        first_col >= n_b || dest_cells == 0) {
        return cut;
    }
    const uint32_t cap = dest_cells < kMaxPassCells ? dest_cells : kMaxPassCells;
    for (uint32_t strip = 0; strip < n_b / kStripColumns; ++strip) {
        uint8_t place[kMaxRunCells] = {};  // the strip's cells as their places in the run
        uint32_t count = 0;
        for (uint32_t cell = 0; cell < run_cells; ++cell) {
            if ((first_col + cell) % n_b / kStripColumns == strip) {
                place[count++] = static_cast<uint8_t>(cell);
            }
        }
        if (count == 0) {
            continue;
        }
        const uint32_t strip_col = (first_col + place[0]) % n_b - strip * kStripColumns;
        const uint32_t fewest = (count + cap - 1) / cap;
        const uint64_t all = count == kMaxRunCells ? ~uint64_t{0} : (uint64_t{1} << count) - 1;
        bool found = false;
        for (uint32_t passes = fewest; !found && passes <= fewest + 1 && passes <= kMaxRunPasses; ++passes) {
            CutSearch search{strip_col, kStripColumns, cap};
            if (!search.visit(all, 0, passes)) {
                continue;
            }
            for (uint32_t u = 0; u < passes && search.piece[u]; ++u) {
                const CellSet set{search.piece[u], strip_col, kStripColumns};
                PassCells pass = pass_walk(set, search.kind[u]);
                if (pass.count == 0 || cut.passes == kMaxRunPasses) {
                    return RunCut{};
                }
                uint64_t rows = 0;
                for (uint32_t j = 0; j < pass.count; ++j) {
                    rows |= uint64_t{1} << set.row(pass.cell[j]);
                    pass.cell[j] = place[pass.cell[j]];
                }
                const uint32_t on = static_cast<uint32_t>(__builtin_popcountll(rows));
                cut.rows = on > cut.rows ? on : cut.rows;
                cut.most = pass.count > cut.most ? pass.count : cut.most;
                cut.pass[cut.passes++] = pass;
            }
            found = true;
        }
        if (!found) {
            return RunCut{};
        }
    }
    // A largest pass first: a NEO's first pass takes its K tiles as the wave's shares land, and what it holds is
    // done by the time the last share has.
    uint32_t largest = 0;
    for (uint32_t u = 1; u < cut.passes; ++u) {
        largest = cut.pass[u].count > cut.pass[largest].count ? u : largest;
    }
    const PassCells first = cut.pass[largest];
    for (uint32_t u = largest; u > 0; --u) {
        cut.pass[u] = cut.pass[u - 1];
    }
    cut.pass[0] = first;
    cut.found = true;
    return cut;
}

}  // namespace conv2d_cells
