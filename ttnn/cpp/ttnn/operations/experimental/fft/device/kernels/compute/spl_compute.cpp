// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// spl_compute.cpp — TRISC compute kernel for the single-pass-large
// Stockham FFT.
//
// PHASE 1 STUB.  Will be implemented in Phase 5:
//
//   init:
//     load full twiddle table into cb_tw_re / cb_tw_im  (ONCE per core)
//
//   per batch-row b in [work_start, work_end):
//     cb_wait_front(cb_row_re, N/1024)
//     cb_wait_front(cb_row_im, N/1024)
//
//     // In-vector stages: dist = 1, 2, 4, 8, 16   (SFPU-lane-local)
//     for s in [0, 5):
//         butterfly_in_vector(state, tw[s])
//
//     // In-tile cross-vector stages: dist = 32..(1024/2)
//     for s in [5, 10):
//         butterfly_in_tile(state, tw[s])
//
//     // Cross-tile stages: dist >= 1024  (only for N > 1024)
//     for s in [10, log2N):
//         butterfly_cross_tile(state, tw[s])
//
//     cb_push_back(cb_out_re, N/1024)
//     cb_push_back(cb_out_im, N/1024)

#include "compute_kernel_api/common.h"

namespace NAMESPACE {
void MAIN {
    // Phase 1: no-op stub.
}
}  // namespace NAMESPACE
