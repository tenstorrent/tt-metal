// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#include "readout.hpp"

void kernel_main() { normalize_residual<get_compile_time_arg_val(0), false>(); }
