// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// llk-lib code size (opt.codesize). Every TRISC binary of a program is written into the Tensix kernel-config ring
// (70688 B on Blackhole) before the program can launch; while one program's binaries fill most of the ring the
// dispatcher cannot stage the next program until the running one completes, so launch latency stops overlapping
// compute (evidence/opt.codesize: a layer of back-to-back programs, 1.03x wall from binary size alone).
//
// Compute API calls are templates inlined at every call site, so a kernel that instantiates the same op at several
// compile-time shapes (e.g. a block width dispatched at compile time) carried one copy of each op's configure body
// per call site, although configure runs only when the configuration changes. llk-lib therefore keeps the hot,
// per-tile execute path inline and calls the cold parts out of line:
//   - <op>_configure bodies (run on a configuration-cache miss) are LLK2_OUTLINE functions templated on the op's
//     configuration with every execute-only field normalised, so call sites that differ only in execute's counts or
//     address steps share one body. The cache key (which configuration the unit holds) is unchanged.
//   - an SFPU function body (vec_*) is one LLK2_OUTLINE function per parameter set, with the Dest addresses as
//     run-time arguments.
// Outlining changes only the RISC-V control flow around the Tensix instruction stream: the same sequence of Tensix
// instructions is issued, in the same order, except that SFPU register allocation may differ: the compiler allocates
// an outlined SFPU body's LRegs on its own, so its LReg operands can be a renaming of the inlined body's (e.g. LReg1
// and LReg2 swapped in vec_binary_run). The renamed LRegs are dead outside the body, so the results are the same
// (evidence/opt.codesize/verify, section 1).
//
// LLK2_NO_OUTLINE (a kernel define) puts every one of them back inline: the A/B switch for size and cycle comparisons.

#pragma once

#ifdef LLK2_NO_OUTLINE
#define LLK2_OUTLINE inline __attribute__((always_inline))
#else
#define LLK2_OUTLINE __attribute__((noinline))
#endif
