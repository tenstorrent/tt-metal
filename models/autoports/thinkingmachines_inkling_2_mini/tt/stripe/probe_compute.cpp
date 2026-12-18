// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "compute.hpp"
void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(13, 15, 16);
#ifdef INK_LOCAL_CTRL_PROBE
    ink::stripe::compute(get_arg_val<uint32_t>(0) % 24, get_arg_val<uint32_t>(1), true, 16, false, true);
#else
    ink::stripe::compute(
        get_arg_val<uint32_t>(0) % 24, get_arg_val<uint32_t>(1), get_arg_val<uint32_t>(2), get_arg_val<uint32_t>(3));
#endif
}
