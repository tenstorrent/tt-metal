// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// Stand-alone harness of the out-projection + reduce-scatter P3 phases, compute (phase_outrs_compute.h), `iterations`
// x (outproj, sum).  Compile-time args: 0 iterations.  Runtime args: 0 role (1 worker, 2 sum core), 1 K tiles.

#include "phase_outrs_compute.h"

void kernel_main() {
    constexpr uint32_t iterations = get_compile_time_arg_val(0);
    const uint32_t role = get_arg_val<uint32_t>(0);
    const uint32_t k_tiles = get_arg_val<uint32_t>(1);
    if (role == 1) {
        compute_kernel_hw_startup<SrcOrder::Reverse>(outrs_phase::W_IN0, outrs_phase::W_W, outrs_phase::W_OUT);
    } else if (role == 2) {
        compute_kernel_hw_startup(outrs_phase::S_PIECES, outrs_phase::S_ZERO, outrs_phase::S_OUT);
    }
    for (uint32_t it = 0; it < iterations; ++it) {
        if (role == 1) {
            outrs_phase_compute::worker(k_tiles);
        } else if (role == 2) {
            outrs_phase_compute::sum();
        }
    }
}
