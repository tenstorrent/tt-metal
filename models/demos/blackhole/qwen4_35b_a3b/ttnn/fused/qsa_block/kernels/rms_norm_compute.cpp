// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
// PROVENANCE: verbatim copy of
// models/demos/blackhole/qwen38_flash_next/ttnn/fused/qsa_block/kernels/rms_norm_compute.cpp at main 4ce3c493b43
// (B2-QSA, Qwen4 bring-up); only this line was added. Qwen4 changes live in ../qsa_q4.
//
// The rms_norm mirror alone: CBs as rms_norm_mirror.h with in 0, scaler 1, eps 2, gamma 3, x^2 4, var 5, rsqrt 6,
// unit 7, out 16.  Compile-time args: 0 width_tiles, 1 width.  Runtime arg 0: rows.

#include "rms_norm_mirror.h"

void kernel_main() {
    constexpr uint32_t width_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t width = get_compile_time_arg_val(1);
    const uint32_t rows = get_arg_val<uint32_t>(0);
    compute_kernel_hw_startup(0, 0, 4);
    rms_norm_rows<width_tiles, width, 0, 1, 2, 3, 4, 5, 6, 7, 16>(rows);
    DataflowBuffer scaler(1);
    scaler.pop_front(1);
}
