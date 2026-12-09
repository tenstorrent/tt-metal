// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The row assembly of ttnn/fused/qsa_q4/kernels/kv_quant.h as two plain functions, compiled for the Blackhole RISC-V
// cores by tests/test_kv_quant_budget_no_device.py (sfpi riscv-tt-elf-g++ -mcpu=tt-bh at the kernel's opt level) and
// executed by tests/rv32_count.py to count the instructions the real compiler output executes.
// ``volatile`` pointers: the kernel reads / writes L1 through volatile ``CoreLocalMem``, so the compiler may not fuse
// or drop an access here either.
#include "kv_quant.h"

extern "C" uint32_t row_plain(const volatile uint32_t* pack, volatile uint32_t* row, uint32_t lane) {
    uint32_t nan = 0;
    kv_quant::write_row<false>(lane, pack, row, nan);
    return nan;
}

extern "C" uint32_t row_ks(const volatile uint32_t* pack, volatile uint32_t* row, uint32_t lane) {
    uint32_t nan = 0;
    kv_quant::write_row<true>(lane, pack, row, nan);
    return nan;
}
