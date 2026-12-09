// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Drafter markov step as one program (DSV41_DRAFT_MCHAIN), compute. Per column tile n of this core:
//   bias_n = sum over k = 0..7 of matmul_tiles(in0 tile k, head tile (k, n)) in one fp32 DST tile, HiFi4, packed
//            fp32. The stock bias matmul (1D multicast, in0_block_w 2, no packer L1 accumulation) reloads its fp32
//            partial with UnpackToDestFp32 between K blocks, so its DST sees the same accumulation sequence.
//   sum_n  = logits_n + bias_n with ttnn.add's fp32 LLK sequence (both unpacked to fp32 DST, add_binary_tile, round
//            to nearest even), the sequence of madd_compute.cpp, on whole tiles (rows >= U are never read).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t cb_in0 = get_compile_time_arg_val(0);
    constexpr uint32_t cb_w = get_compile_time_arg_val(1);
    constexpr uint32_t cb_lg = get_compile_time_arg_val(2);
    constexpr uint32_t cb_mm = get_compile_time_arg_val(3);
    constexpr uint32_t cb_sum = get_compile_time_arg_val(4);
    constexpr uint32_t KT = get_compile_time_arg_val(5);
    const uint32_t nt = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_in0, cb_w, cb_mm);  // matmul: in0 -> SrcB, in1 -> SrcA
    CircularBuffer in0(cb_in0), w(cb_w), lg(cb_lg), mm(cb_mm), sum(cb_sum);
    in0.wait_front(KT);
    for (uint32_t n = 0; n < nt; ++n) {
        reconfig_data_format(cb_w, cb_in0);  // (srca, srcb) = (in1, in0)
        pack_reconfig_data_format(cb_mm);
        matmul_init(cb_in0, cb_w);
        w.wait_front(KT);
        mm.reserve_back(1);
        tile_regs_acquire();
        for (uint32_t k = 0; k < KT; ++k) {
            matmul_tiles(cb_in0, cb_w, k, k, 0);
        }
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_mm);
        tile_regs_release();
        mm.push_back(1);
        w.pop_front(KT);

        if (n == 0) {
            lg.wait_front(nt);
        }
        mm.wait_front(1);
        sum.reserve_back(1);
        reconfig_data_format_srca(cb_lg);
        pack_reconfig_data_format(cb_sum);
        tile_regs_acquire();
        copy_init(cb_lg);
        copy_tile(cb_lg, n, 0);
        reconfig_data_format_srca(cb_lg, cb_mm);
        copy_init(cb_mm);
        copy_tile(cb_mm, 0, 1);
        add_binary_tile_init();
        add_binary_tile<ckernel::DstRoundingMode::NearestEven>(0, 1, 0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sum);
        tile_regs_release();
        sum.push_back(1);
        mm.pop_front(1);
    }
    lg.pop_front(nt);
}
