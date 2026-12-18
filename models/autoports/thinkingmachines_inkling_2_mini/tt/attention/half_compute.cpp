// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/dataflow_buffer.h"
#include "half.hpp"
#ifdef INK_HALF_PLANES
#include "high_product.hpp"
#endif

void kernel_main() {
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    DataflowBuffer a(0), b(1), out(16);
    a.wait_front(1);
    b.wait_front(1);
    out.reserve_back(2);
    for (unsigned t = 0; t < 2; t++) {
        matmul_block_init(0, 1, t, 1, 1, 1);
        ink::attn::half_inputs();
        pack_reconfig_data_format(16);
        tile_regs_acquire();
#ifdef INK_HALF_PLANES
        if (t) {
            ink::attn::high_product<0, 1, true, 1>(0, 0);
        } else {
            ink::attn::high_product<0, 1, false, 1>(0, 0);
        }
#else
        matmul_block(0, 1, 0, 0, 0, t, 1, 1, 1);
#endif
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, 16);
        tile_regs_release();
    }
    a.pop_front(1);
    b.pop_front(1);
    out.push_back(2);
}
