// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// LLK 1.0 block matmul test kernel for the compare harness (pattern "matmul_block"), shaped as minimal_matmul's
// matmul_blocks: per core one Mb x Nb output block; per K block, in0 [Mb, Kb] (c_0) and in1 [Kb, Nb] (c_1)
// arrive, every sub_h x sub_w subblock runs matmul_block once per K tile into Dest and packs out of order into
// the Mb x Nb output block (c_16), the packer accumulating in L1 from the second K block on.
// Named args: Knb, Mb, Kb, Nb, sub_h, sub_w. Defines: TRANSPOSE_IN1. Fidelity and Dest mode from the config.
// Twin: matmul_block_llk2.cpp.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/dataflow_buffer.h"

namespace {
constexpr uint32_t Knb = get_named_compile_time_arg_val("Knb");
constexpr uint32_t Mb = get_named_compile_time_arg_val("Mb");
constexpr uint32_t Kb = get_named_compile_time_arg_val("Kb");
constexpr uint32_t Nb = get_named_compile_time_arg_val("Nb");
constexpr uint32_t sub_h = get_named_compile_time_arg_val("sub_h");
constexpr uint32_t sub_w = get_named_compile_time_arg_val("sub_w");
#ifdef TRANSPOSE_IN1
constexpr uint32_t transpose = 1;
#else
constexpr uint32_t transpose = 0;
#endif
}  // namespace

void kernel_main() {
    constexpr uint32_t cb_in0 = 0;
    constexpr uint32_t cb_in1 = 1;
    constexpr uint32_t cb_out = 16;
    DataflowBuffer in0(cb_in0);
    DataflowBuffer in1(cb_in1);
    DataflowBuffer out(cb_out);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_in1, cb_out);
    matmul_init(cb_in0, cb_in1);
    matmul_block_init(cb_in0, cb_in1, transpose, sub_w, sub_h, Kb);

    out.reserve_back(Mb * Nb);
    for (uint32_t kb = 0; kb < Knb; ++kb) {
        in0.wait_front(Mb * Kb);
        in1.wait_front(Kb * Nb);
        for (uint32_t m0 = 0; m0 < Mb; m0 += sub_h) {
            for (uint32_t n0 = 0; n0 < Nb; n0 += sub_w) {
                tile_regs_acquire();
                uint32_t in0_index = m0 * Kb;
                uint32_t in1_index = n0;
                for (uint32_t k = 0; k < Kb; ++k) {
                    matmul_block(cb_in0, cb_in1, in0_index, in1_index, 0, transpose, sub_w, sub_h, Kb);
                    in0_index++;
                    in1_index += Nb;
                }
                tile_regs_commit();
                tile_regs_wait();
                uint32_t i = 0;
                for (uint32_t h = 0; h < sub_h; ++h) {
                    for (uint32_t w = 0; w < sub_w; ++w) {
                        pack_tile<true>(i++, cb_out, (m0 + h) * Nb + n0 + w);
                    }
                }
                tile_regs_release();
            }
        }
        if (kb == 0) {
            pack_reconfig_l1_acc(1);
        }
        in0.pop_front(Mb * Kb);
        in1.pop_front(Kb * Nb);
    }
    pack_reconfig_l1_acc(0);
    out.push_back(Mb * Nb);
}
