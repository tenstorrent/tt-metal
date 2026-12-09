// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The row assemblies of ttnn/fused/qsa_q4/kernels/kv_quant.h (decode write_row, prefill write_row_rm) as plain
// functions, compiled for the Blackhole RISC-V cores by tests/test_kv_quant_budget_no_device.py (sfpi riscv-tt-elf-g++
// -mcpu=tt-bh at the kernel's opt level) and executed by tests/rv32_count.py to count the instructions the real
// compiler output executes.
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

// the prefill (row-major) assembly: ``src`` = 512 bf16 [V 256 | K 256]
extern "C" uint32_t row_rm_plain(const volatile uint32_t* src, volatile uint32_t* row) {
    uint32_t nan = 0;
    kv_quant::write_row_rm<false>(src, row, nan);
    return nan;
}

extern "C" uint32_t row_rm_ks(const volatile uint32_t* src, volatile uint32_t* row) {
    uint32_t nan = 0;
    kv_quant::write_row_rm<true>(src, row, nan);
    return nan;
}
