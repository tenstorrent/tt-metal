// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0
// automatmul 1D (CLK, 2026-11-26): the in0 receiver (tt-metal copy, unchanged), then this core's output writes on its NoC (RISCV_1 = NoC1) from
// runtime arg 2 on (amm_out_r1.h). The included kernel's body is not edited; its kernel_main is renamed.
// N14: push / pop the arg-table wrapper's own kernel_main macro (_dispatch._wrappable), so this kernel reads its
// per-core args from the table like the rest of the program instead of per-core runtime args (p04t03: -0.2..-1.5 %).
#pragma push_macro("kernel_main")
#undef kernel_main
#define kernel_main amm_in0_main
#include "tt_mm2d_in0_receiver.cpp"
#undef kernel_main
#pragma pop_macro("kernel_main")
#include "amm_out_r1.h"

void kernel_main() {
    amm_in0_main();
    amm_out_r1(2);
}
