// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"

// The compute-kernel twin of riscv_pmc_count_dm.cpp, run by every TRISC.
void kernel_main() { asm volatile(".rept " NOP_COUNT "\n nop\n .endr"); }
