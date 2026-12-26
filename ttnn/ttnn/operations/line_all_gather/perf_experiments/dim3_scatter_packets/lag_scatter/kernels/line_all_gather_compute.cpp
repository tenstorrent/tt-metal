// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0
//
// line_all_gather has NO compute stage and this kernel is never dispatched: an all-gather moves whole pages
// (bfloat8_b tiles with their shared exponents included) and the task forbids any compute kernel on the data path
// (no unpack / repack / re-quantization). The file exists only because the op layout names three kernels; the data
// path is reader (NCRISC) -> CB -> fabric sender / copy writer (BRISC).
#include "api/compute/compute_kernel_hw_startup.h"

void kernel_main() {}
