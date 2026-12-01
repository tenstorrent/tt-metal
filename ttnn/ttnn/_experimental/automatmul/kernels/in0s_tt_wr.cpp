// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul 1D (CLK, 2026-11-26): the in0 sender (kind tt, tt-metal copy, unchanged), then this core's output writes on its NoC (RISCV_1 = NoC1) from
// runtime arg 8 on (amm_out_r1.h). The included kernel's body is not edited; its kernel_main is renamed.
// N14: push / pop the arg-table wrapper's kernel_main macro (_dispatch._wrappable): per-core args from the table.
#pragma push_macro("kernel_main")
#undef kernel_main
#define kernel_main amm_in0_main
#include "tt_mm2d_in0_sender.cpp"
#undef kernel_main
#pragma pop_macro("kernel_main")
#include "amm_out_r1.h"

void kernel_main() {
    amm_in0_main();
    amm_out_r1(8);
}
