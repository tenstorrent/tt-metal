// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Narrow-N matmul (, tt/mm_nn.py), compute. Per owned tile row: one DST accumulation of 1 x nc tiles over all
// of K: for each K-block j, the x chunk (1 x kb tiles, c_0 ring) times the resident weight block j (kb x nc tiles,
// row-major, c_1), then pack the nc tiles. CTAs: kb, nk.  RTAs: nr, nc
#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/pack.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t kb = get_compile_time_arg_val(0);
    constexpr uint32_t nk = get_compile_time_arg_val(1);
    constexpr uint32_t RT = get_compile_time_arg_val(2);  // tile rows per DST block (2: x chunks come in row pairs)
    const uint32_t nr = get_arg_val<uint32_t>(0);
    const uint32_t nc = get_arg_val<uint32_t>(1);
    if (nr == 0 || nc == 0) {
        return;
    }
    constexpr uint32_t in0 = tt::CBIndex::c_0, in1 = tt::CBIndex::c_1, out = tt::CBIndex::c_16;
    CircularBuffer cb_x(in0);
    CircularBuffer cb_w(in1);
    CircularBuffer cb_y(out);
    compute_kernel_hw_startup<SrcOrder::Reverse>(in0, in1, out);
    uint32_t hcur = (RT == 2 && nr >= 2) ? 2 : 1;
    matmul_block_init<true>(in0, in1, false, nc, hcur, kb);
    for (uint32_t r = 0; r < nr;) {
        const uint32_t h = (RT == 2 && nr - r >= 2) ? 2 : 1;
        if (h != hcur) {
            hcur = h;
            matmul_block_init<true>(in0, in1, false, nc, h, kb);
        }
        tile_regs_acquire();
        for (uint32_t j = 0; j < nk; ++j) {
            if (r == 0) {
                cb_w.wait_front((j + 1) * kb * nc);
            }
            cb_x.wait_front(h * kb);
            matmul_block_k<true>(in0, in1, 0, j * kb * nc, 0, false, nc, h, kb, kb, nc);
            cb_x.pop_front(h * kb);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t c = 0; c < h * nc; ++c) {
            cb_y.reserve_back(1);
            pack_tile(c, out);
            cb_y.push_back(1);
        }
        tile_regs_release();
        r += h;
    }
    cb_w.pop_front(nk * kb * nc);
}
