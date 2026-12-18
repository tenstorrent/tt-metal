// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "../tt/kernels/gemm.hpp"
#include "../tt/attention/half.hpp"

void kernel_main() {
    using namespace ckernel;
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 16);
    DataflowBuffer x(0), w(1), y(16);
    matmul_block_init(0, 1, 0, 1, 1, 1);
    ink::attn::half_inputs();
    pack_reconfig_data_format(16);
    tile_regs_acquire();
    for (uint32_t k = 0; k < 72; k += 8) {
        x.wait_front(k + 8);
        w.wait_front(8);
        for (uint32_t j = 0; j < 8; ++j) {
            matmul_block(0, 1, k + j, j, 0, 0, 1, 1, 1);
        }
        w.pop_front(8);
    }
    tile_regs_commit();
    x.pop_front(72);
    y.reserve_back(1);
    tile_regs_wait();
    pack_tile(0, 16);
    tile_regs_release();
    y.push_back(1);
}
