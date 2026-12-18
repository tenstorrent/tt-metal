// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/reg_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "../wide/planes.hpp"
#include "consumer.hpp"

void kernel_main() {
    using namespace ckernel;
    const ink::distributed::Consumer p;
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 17);
    DataflowBuffer x(0), w(1), out(17), pair(18);
    w.wait_front(144);
    pack_reconfig_data_format(18);
    matmul_block_init<true>(0, 1, 0, 1, 2, 1);
    for (unsigned row = 0; row < 4 * p.slots; ++row) {
        x.wait_front(144);
        tile_regs_acquire();
        for (unsigned column = 0; column < 2; ++column) {
            for (unsigned j = 0; j < 72; ++j) {
                matmul_block<true>(0, 1, 2 * j, 72 * column + j, 2 * column, 0, 1, 2, 1);
            }
        }
        tile_regs_commit();
        x.pop_front(144);
        tile_regs_wait();
        pair.reserve_back(4);
        // Gather the two high tiles then the two corrections. Each
        // column uses the same accumulation order as decoder QKV.
        pack_tile(0, 18);
        pack_tile(2, 18);
        pack_tile(1, 18);
        pack_tile(3, 18);
        tile_regs_release();
        out.reserve_back(2);
        ink::wide::combine(pair, out, 2);
        out.push_back(2);
    }
    w.pop_front(144);
}
