// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
//
// The fused decode MLP program (port of _mlp._run_fused / _merge / _remap_ct): two BANDS P1 programs merged into one,
// kernels mlp_wstream.cpp / mlp_astream.cpp / mlp_compute.cpp (each phase's kernel included at a phase base).

#pragma once

#if __has_include(<tt-metalium/workload/legacy/program_descriptors.hpp>)  // tt-metal main (the old path warns there)
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#else
#include <tt-metalium/program_descriptors.hpp>
#endif

#include "../automatmul_program_config.hpp"
#include "../automatmul_weight_layout.hpp"
#include "../bands/bands_program.hpp"

namespace ttnn::experimental::prim::automatmul::mlp {

struct MlpProgram {
    tt::tt_metal::ProgramDescriptor program;
    std::vector<Core> cores;  // the union the program runs on
    // io-address args, io index into [x, W_gu, W_down, hidden, y] (_mlp's slots: phase A's activation kernel a -> x,
    // out -> hidden; phase B's a -> hidden, out -> y at phase A's arg count; each phase's strip readers -> its weight)
    std::vector<bands::IoSlot> io_slots;
};

// io_a: x -> hidden (w_addr = gate | up), io_b: hidden -> y (w_addr = down). The epilogues are fixed: SwiGLU (bf16) for
// phase A, none for phase B.
MlpProgram build_fused_mlp_program(
    const WeightLayout& gu,
    const WeightLayout& dn,
    const CallIo& io_a,
    const CallIo& io_b,
    const AutomatmulMlpProgramConfig& cfg);

}  // namespace ttnn::experimental::prim::automatmul::mlp
