// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "../stripe/compute.hpp"
#include "api/compute/tilize.h"
#include "shape.hpp"
void kernel_main() {
    const ink::wide::Job p;
    if (p.first >= p.tasks()) {
        return;
    }
    compute_kernel_hw_startup<SrcOrder::Reverse>(0, 1, 17);
    DataflowBuffer x(0), w(1), raw(2), out(17);
    if (!p.mlp) {
        w.wait_front(216);
    }
    for (unsigned task = p.first; task < p.tasks(); task += p.stride) {
        for (unsigned half = 0; half < 2; ++half) {
            ink::stripe::compute(p.local, p.blocks, p.controlled, 16);
        }
        if (p.mlp) {
            continue;
        }
        raw.wait_front(72);
        x.reserve_back(72);
        reconfig_data_format_srca(2);
        pack_reconfig_data_format(0);
        fast_tilize_init(2, 72, 0);
        fast_tilize_block(2, 72, 0);
        fast_tilize_uninit(2, 0, 72);
        x.push_back(72);
        raw.pop_front(72);
        x.wait_front(72);
        reconfig_data_format<SrcOrder::Reverse>(0, 1);
        pack_reconfig_data_format(17);
        matmul_block_init(0, 1);
        for (unsigned slot = 0; slot < 3; ++slot) {
            if (!p.owns(task, p.local + slot * 24)) {
                continue;
            }
            out.reserve_back(1);
            tile_regs_acquire();
            for (unsigned j = 0; j < 72; ++j) {
                matmul_block(0, 1, j, slot * 72 + j, 0, 0, 1, 1, 1);
            }
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, 17);
            tile_regs_release();
            out.push_back(1);
        }
        x.pop_front(72);
    }
    if (!p.mlp) {
        w.pop_front(216);
    }
}
