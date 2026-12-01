// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The 1D program (port of _mode1d.layout's placement and program_1d) and the die geometry it places on (port of
// _cost_bands.phys_columns / Geometry's physical map).

#pragma once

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

namespace ttnn::experimental::prim::automatmul::mode1d {

// physical NoC column of each logical column (_cost_bands.phys_columns, standard translated map)
std::vector<int> phys_columns(int east_anchor, uint32_t gx);

struct Placement {
    std::vector<Core> holder;  // core of each N slice
    Core sender;
    uint32_t bx = 0, by = 0;  // bounding box
};
// nullopt when the placement does not fit (rows: a bank with more slices than its row segment has cores)
std::optional<Placement> place_slices(const WeightLayout& w, const Automatmul1DProgramConfig& cfg);

struct Mode1DProgram {
    tt::tt_metal::ProgramDescriptor program;
    std::vector<bands::IoSlot> io_slots;
};

Mode1DProgram build_1d_program(
    const WeightLayout& w,
    const Epilogue& epi,
    const CallIo& io,
    const std::vector<uint32_t>& w_accessor_ct,
    const Automatmul1DProgramConfig& cfg);

}  // namespace ttnn::experimental::prim::automatmul::mode1d
