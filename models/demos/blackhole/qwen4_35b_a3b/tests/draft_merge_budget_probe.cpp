// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// The compute of ttnn/fused/draft_merge/kernels/merge.cpp (merge_compute.h: THE SAME code the kernel includes) as plain
// functions, compiled for the Blackhole RISC-V cores by tests/test_draft_merge_budget_no_device.py (sfpi
// riscv-tt-elf-g++ -mcpu=tt-bh, the kernel's flags) and executed by tests/rv32_count.py: the dynamic instruction count
// of the real compiler output per call, and the same run is a functional check of the compiled code against the
// production merge.
#include "merge_compute.h"

constexpr uint32_t PER = 62080, TP = 4;

extern "C" void probe_merge_28(
    const volatile uint32_t* in,
    const volatile uint32_t* anc,
    uint32_t lo,
    volatile uint32_t* cand,
    volatile uint32_t* pidx,
    volatile uint32_t* sidx,
    volatile uint16_t* vals) {
    draft_merge::compute<28, 4, 7, TP, PER>(in, anc, lo, cand, pidx, sidx, vals);  // B = 4 lanes x K = 7
}

extern "C" void probe_merge_32(
    const volatile uint32_t* in,
    const volatile uint32_t* anc,
    uint32_t lo,
    volatile uint32_t* cand,
    volatile uint32_t* pidx,
    volatile uint32_t* sidx,
    volatile uint16_t* vals) {
    draft_merge::compute<32, 4, 8, TP, PER>(in, anc, lo, cand, pidx, sidx, vals);  // the full tile
}
