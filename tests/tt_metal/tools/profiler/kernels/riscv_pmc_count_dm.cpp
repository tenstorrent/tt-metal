// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

// A straight run of NOP_COUNT instructions (a kernel define): the RISC-V monitor deltas of this launch are
// NOP_COUNT plus the capture's own few instructions (test_device_profiler.py::test_riscv_pmc).
void kernel_main() { asm volatile(".rept " NOP_COUNT "\n nop\n .endr"); }
