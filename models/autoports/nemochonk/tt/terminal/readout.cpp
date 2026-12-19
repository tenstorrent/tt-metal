// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#ifdef NEMO_B1_ROUTE
#include "../kernels/b1_mix.hpp"

void kernel_main() {
    static_assert(get_compile_time_arg_val(0) == 1);
    mix_b1_input<false>();
}
#else
#include "readout.hpp"

void kernel_main() { normalize_residual<get_compile_time_arg_val(0), false>(); }
#endif
