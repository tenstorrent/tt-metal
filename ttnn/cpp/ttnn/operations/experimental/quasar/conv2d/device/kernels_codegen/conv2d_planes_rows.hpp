// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

// conv2d, regime PLANES: how the output's tile-rows are dealt to the clusters of an N group, a cluster's tile-rows to
// its NEOs, and a NEO's tile-rows to its passes. One definition for the host (the plan rule, conv2d_codegen_plan.cpp,
// and the program factory, conv2d_codegen_planes.cpp) and for the cluster's kernels (conv2d_planes_compute.cpp,
// conv2d_planes_writer.cpp), which must agree on every row.
//
// The tile-rows are dealt by an even cut: a run of consecutive tile-rows cut into consecutive parts that differ by at
// most one tile-row, the longer parts last (EvenCut).
// - A cluster's `rows` tile-rows are cut into one part a NEO, in NEO order (neo_cut): the last NEOs take the longer
//   runs, and a cluster of fewer tile-rows than NEOs leaves its first NEOs without rows.
// - Every NEO of a cluster cuts its run into the same number of passes (cluster_passes): what the cluster's longest
//   run needs for passes of `pass_rows` tile-rows, a tile-row left over joining the last pass as long as that pass
//   stays within `block_rows` (the tile-rows of a block of the output ring: what DEST holds, and what the plan lets a
//   pass take), and making one more pass otherwise.
// - A NEO's run is cut into those passes full passes first (PassCut): each pass but the last takes pass_rows
//   tile-rows (block_rows where that is fewer) while the run has them, and the last pass what is left. A NEO of a
//   shorter run has a shorter last pass, or passes without rows at the end. The full passes come first because a
//   NEO's first pass follows the weights' wave: a first pass of fewer tile-rows would wait for the wave where a full
//   one keeps up with it.
// The cluster's writer takes the NEOs' blocks of a pass in NEO order. With the longer runs last, a NEO never ends a
// pass before a NEO the writer takes first, so no block waits in the ring behind one that is not there yet.

#include <cstdint>

namespace conv2d_planes {

// A run of consecutive tile-rows: its first row within the run it is a part of, and its length.
struct RowRun {
    uint32_t first;
    uint32_t count;
};

// The cut of `rows` tile-rows into `parts` parts. With no parts (`parts` is 0, or a default-constructed cut) there
// is nothing to index: a caller's loop over the parts does not run. The quotients are taken once, here.
// A kernel's loop over the parts in order takes each part's count() and adds them up for the next part's first row:
// neither a quotient nor a product a part.
struct EvenCut {
    uint32_t each = 0;     // the tile-rows of a shorter part
    uint32_t shorter = 0;  // the shorter parts; the parts from this index on are one tile-row longer

    constexpr EvenCut() = default;
    constexpr EvenCut(uint32_t rows, uint32_t parts) :
        each(parts ? rows / parts : 0), shorter(parts ? parts - rows % parts : 0) {}

    constexpr uint32_t count(uint32_t index) const { return each + (index >= shorter ? 1u : 0u); }

    constexpr RowRun part(uint32_t index) const {
        return {index * each + (index > shorter ? index - shorter : 0), count(index)};
    }
};

// The cut of a cluster's `rows` tile-rows into its NEOs' runs.
constexpr EvenCut neo_cut(uint32_t rows, uint32_t neos) { return EvenCut(rows, neos); }

// The passes of a run of `rows` tile-rows (none for no rows).
constexpr uint32_t run_passes(uint32_t rows, uint32_t pass_rows, uint32_t block_rows) {
    const uint32_t fewest = (rows + block_rows - 1) / block_rows;  // what the block's size asks for
    const uint32_t whole = rows / pass_rows;
    return fewest > whole ? fewest : whole;
}

// The passes of every NEO of a cluster of `rows` tile-rows: those of its longest run.
constexpr uint32_t cluster_passes(uint32_t rows, uint32_t neos, uint32_t pass_rows, uint32_t block_rows) {
    return run_passes((rows + neos - 1) / neos, pass_rows, block_rows);
}

// The cut of a NEO's run of `rows` tile-rows into its cluster's `passes` passes (cluster_passes of the same pass_rows
// and block_rows, which keeps every pass within block_rows). With no passes (a default-constructed cut) there is
// nothing to index.
struct PassCut {
    uint32_t rows = 0;    // the run's tile-rows
    uint32_t passes = 0;  // the cluster's passes
    uint32_t full = 1;    // the tile-rows of a pass that is not the last

    constexpr PassCut() = default;
    constexpr PassCut(uint32_t rows, uint32_t passes, uint32_t pass_rows, uint32_t block_rows) :
        rows(rows), passes(passes), full(pass_rows < block_rows ? pass_rows : block_rows) {}

    // The run's tile-rows before pass `index`.
    constexpr uint32_t first(uint32_t index) const {
        const uint32_t before = index * full;
        return before < rows ? before : rows;
    }

    constexpr uint32_t count(uint32_t index) const {
        const uint32_t left = rows - first(index);
        return index + 1 < passes && left > full ? full : left;
    }
};

}  // namespace conv2d_planes
