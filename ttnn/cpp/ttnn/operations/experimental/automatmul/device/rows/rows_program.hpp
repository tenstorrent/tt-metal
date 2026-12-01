// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The ROWS program (port of _rowsmode.shape / program).

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#if __has_include(<tt-metalium/workload/legacy/program_descriptors.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#else
#include <tt-metalium/program_descriptors.hpp>
#endif

#include "../automatmul_program_config.hpp"
#include "../automatmul_weight_layout.hpp"
#include "../bands/bands_program.hpp"  // IoSlot

namespace ttnn::experimental::prim::automatmul::rows {

using bands::IoSlot;

struct RowsShape {
    uint32_t Mt = 0, q = 0, r = 0, mr = 0, C = 0, kb = 0, NB = 0, Da = 0, KCB = 1, l1 = 0, S = 0;
    bool spill = false;
};

// nullopt when ROWS does not apply (Mt < cores, or no resident activation in the CB budget)
std::optional<RowsShape> shape(const WeightLayout& w, const Epilogue& epi, uint32_t M, std::optional<uint32_t> cb_room);

// The whole worker grid as NoC0 rectangles of consecutive NoC columns (_rowsmode._grid_rects)
struct GridRect {
    uint32_t x0, y0, x1, y1;
    std::vector<Core> cores;
};
std::vector<GridRect> grid_rects(const WeightLayout& w);

struct RowsProgram {
    tt::tt_metal::ProgramDescriptor program;
    std::vector<IoSlot> io_slots;
};

RowsProgram build_rows_program(
    const WeightLayout& w, const Epilogue& epi, const CallIo& io, const AutomatmulRowsProgramConfig& cfg);

}  // namespace ttnn::experimental::prim::automatmul::rows
