// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// GR read stage 3b, one hidden column tile per core: the low-rank row (k_tiles tiles) times the branch weight columns
// (one per branch) in the 32-bit dest in K order, packed bf16; the bf16-dest sigmoid of each tile; the SFPU product
// with the branch's normalized tile; the branches' products summed with the zero tile in branch order as reduce_nc.cpp
// does; packed bf16.  CBs: 0 low rank (bf16, k_tiles), 1 weight (bf16, branches x k_tiles, K-minor), 2 normalized
// (bf16, branches), 3 zero (bf16, 1), 4 up (bf16, branches), 5 gate (bf16, branches), 6 gated (bf16, branches), 16
// block (bf16, 1).  Compile-time args: 0 k_tiles, 1 branches (even), 2-9 the cbs (low rank, weight, normalized, zero,
// up, gate, gated, block), 10 spill, 11 the intermediate cb.

#include "gate_phase.h"

void kernel_main() {
    constexpr uint32_t k_tiles = get_compile_time_arg_val(0);
    constexpr uint32_t branches = get_compile_time_arg_val(1);
    constexpr uint32_t c_lr = get_compile_time_arg_val(2);
    constexpr uint32_t c_w = get_compile_time_arg_val(3);
    constexpr uint32_t c_nws = get_compile_time_arg_val(4);
    constexpr uint32_t c_zero = get_compile_time_arg_val(5);
    constexpr uint32_t c_up = get_compile_time_arg_val(6);
    constexpr uint32_t c_gate = get_compile_time_arg_val(7);
    constexpr uint32_t c_gated = get_compile_time_arg_val(8);
    constexpr uint32_t c_out = get_compile_time_arg_val(9);
    constexpr uint32_t spill = get_compile_time_arg_val(10);
    constexpr uint32_t c_interm = get_compile_time_arg_val(11);
    compute_kernel_hw_startup<SrcOrder::Reverse>(c_lr, c_w, c_interm);
    gr_gate_phase<k_tiles, branches, c_lr, c_w, c_nws, c_zero, c_up, c_gate, c_gated, c_out, spill, c_interm>();
}
