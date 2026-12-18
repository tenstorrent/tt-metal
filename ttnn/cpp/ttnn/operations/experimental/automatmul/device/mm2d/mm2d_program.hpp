// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The 2D multicast program (port of _mm2d.program_2d): one chunk config + weight + call -> ProgramDescriptor.

#pragma once

#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#if __has_include(<tt-metalium/workload/legacy/program_descriptors.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#else
#include <tt-metalium/program_descriptors.hpp>
#endif

#include "../automatmul_program_config.hpp"
#include "../automatmul_weight_layout.hpp"
#include "../bands/bands_program.hpp"  // IoSlot

namespace ttnn::experimental::prim::automatmul::mm2d {

using bands::IoSlot;

struct Mm2dProgram {
    tt::tt_metal::ProgramDescriptor program;
    std::vector<IoSlot> io_slots;  // activation, output and every weight-address arg (io 1, offset from W)
    uint32_t cb_bytes = 0;
    uint32_t nbx = 0, nby = 0;  // grid blocks (N, M)
};

// The fused collectives' variants (_ccl's program_2d calls): the output's first column tile and row width when they
// differ from the weight's (out_nt0 / out_Nt_full), and the weight columns the program computes as runs
// [(first weight column tile, width)] in output order (w_runs; empty: [(nt0, Nt)]).
struct Mm2dExtra {
    std::optional<uint32_t> out_nt0, out_Nt_full;
    std::vector<std::pair<uint32_t, uint32_t>> w_runs;
    bool posted = true;  // KRN: a DRAM output written posted (the collectives build with false: XRS needs the acks)
    bool collective = false;  // GCL6: a fused collective's 2D program (no R2D6 in1 VC map: its other streams' VCs)
};

// w_accessor_ct: TensorAccessorArgs of the weight tensor (the in1 sender's compile-time args).
Mm2dProgram build_mm2d_program(
    const WeightLayout& w,
    const Epilogue& epi,
    const CallIo& io,
    const std::vector<uint32_t>& w_accessor_ct,
    const Automatmul2DChunk& chunk,
    const Mm2dExtra& extra = {});

}  // namespace ttnn::experimental::prim::automatmul::mm2d
