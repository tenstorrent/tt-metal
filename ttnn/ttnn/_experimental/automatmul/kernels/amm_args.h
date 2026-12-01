// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul arg tables (_dispatch.py): a kernel's per-core runtime args live in a persistent L1 table row (same L1
// address on every core, each core its own row), not in per-core runtime args, so ttnn.generic_op launches the program
// without per-(core, kernel) work on the host. Included by the generated wrapper after the real kernel (its API headers
// declare rta_l1_base / crta_l1_base); the wrapper's kernel_main calls amm_args_init() first.
//   common args: [... (AMM_CRTA_BASE of the kernel's own), row address, io0 address, io1 address, ...]
//   row:         [n, (arg index | io << 16, offset) x n, args ...]
// Each fixup writes args[index] = io address + offset (a tensor address that changes between calls); then
// rta_l1_base points at args, so get_arg_val / get_arg_addr read the row (local L1, like normal runtime args).
// Cost: (1 + 3n) L1 reads and n L1 writes, n <= 3 (on TRISC, each of the three threads does the same).
#pragma once

#ifndef AMM_CRTA_BASE
#define AMM_CRTA_BASE 0
#endif

static inline __attribute__((always_inline)) void amm_args_init() {
    volatile tt_l1_ptr uint32_t* row = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(crta_l1_base[AMM_CRTA_BASE]);
    const uint32_t n = row[0];
    volatile tt_l1_ptr uint32_t* args = row + 1 + 2 * n;
    for (uint32_t j = 0; j < n; ++j) {
        const uint32_t s = row[1 + 2 * j];
        args[s & 0xFFFF] = crta_l1_base[AMM_CRTA_BASE + 1 + (s >> 16)] + row[2 + 2 * j];
    }
    rta_l1_base = const_cast<uint32_t tt_l1_ptr*>(args);
}
