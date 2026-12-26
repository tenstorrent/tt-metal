// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// gdn_core's reduce-scatter sum on a sum core (rs_sum_dm.cpp): p3_outrs' sum() once (5 tiles x 4 devices, fp32, rank
// order, BF16 out).

#include "../../p3_outrs/kernels/phase_outrs_compute.h"

void kernel_main() {
    compute_kernel_hw_startup(outrs_phase::S_PIECES, outrs_phase::S_ZERO, outrs_phase::S_OUT);
    outrs_phase_compute::sum();
}
