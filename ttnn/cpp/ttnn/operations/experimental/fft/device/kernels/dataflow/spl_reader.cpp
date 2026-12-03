// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// spl_reader.cpp — BRISC0 reader for the single-pass-large Stockham FFT.
//
// PHASE 1 STUB.  Will be implemented in Phase 4:
//   for b in [work_start, work_end):
//       for t in [0, N/1024):
//           noc_async_read_tile(src_re[b*N + t*1024] → cb_row_re slot t)
//           noc_async_read_tile(src_im[b*N + t*1024] → cb_row_im slot t)
//       noc_async_read_barrier()
//       cb_push_back(cb_row_re, N/1024)
//       cb_push_back(cb_row_im, N/1024)
//
// The twiddle table is loaded ONCE per core (in the compute kernel's
// init block), not here — amortising the 90 KB-900 KB upload across all
// rows handled by this core.

#include "dataflow_api.h"

void kernel_main() {
    // Phase 1: no-op stub.  Kernel must exist for compile; runtime dispatch
    // is blocked at the host factory (see single_pass_large_stockham_factory.cpp).
}
