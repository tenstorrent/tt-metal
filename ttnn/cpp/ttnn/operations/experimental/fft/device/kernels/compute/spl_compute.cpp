// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// spl_compute.cpp — TRISC compute kernel for single-pass-large Stockham FFT.
//
// PHASE 3c: NO-OP compute (identity passthrough).
//   Reader pushes input tiles to state_r/state_i, writer drains them to
//   output. Compute does nothing — this proves plumbing works end-to-end.
//
// Phase 5 will implement:
//   init:  load full twiddle table (log2_N × tiles_per_stage) into L1
//   main:  for each batch row, run log2_N butterfly stages in-place on
//          the multi-tile state (in-vector butterflies for stages 0..4,
//          cross-vector stages for the rest)

#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "experimental/kernel_args.h"

constexpr uint32_t LOG2_N = get_arg(args::log2_N);

void kernel_main() {
    const uint32_t batch_per_core = get_arg(args::batch_per_core);
    (void)batch_per_core;
    (void)LOG2_N;
    // Phase 3c: no-op.  Reader → state → writer flows through without us.
}
