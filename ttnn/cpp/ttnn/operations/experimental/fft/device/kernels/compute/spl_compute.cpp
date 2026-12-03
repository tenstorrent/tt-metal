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

#include "compute_kernel_api/common.h"

namespace NAMESPACE {
void MAIN {
    // Phase 3c: no-op.  Reader → state → writer flows through without us.
}
}  // namespace NAMESPACE
