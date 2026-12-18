// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "gemm.hpp"
#ifdef INK_FRONT
#include "front.hpp"
#endif

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
#ifdef INK_FRONT
    const uint32_t worker = get_arg_val<uint32_t>(0);
    ink::channel_input(worker, get_arg_val<uint32_t>(1), get_arg_val<uint32_t>(2), get_arg_val<uint32_t>(3));
    if (worker >= 70) {
        DataflowBuffer x(0);
        x.wait_front(72);
        x.pop_front(72);
        return;
    }
    reconfig_data_format<SrcOrder::Reverse>(0, 1);
    pack_reconfig_data_format(16);
#endif
    ink::project<0, 1, 16, 72, 8>();
}
