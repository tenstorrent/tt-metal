// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// gate_mul compute (attn role, -PPLX): out = attn * sigmoid(gate), per block of up to BLK tiles:
// gate -> DST (copy), sigmoid on the SFPU, then DST (-> SrcA) * attn (SrcB) on the FPU, pack.
// Compile-time args: BLK, APPROX (sigmoid fast_and_approx)
// Runtime args: count

#include <cstdint>

#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/tile_move_copy.h"
#include "api/dataflow/circular_buffer.h"
#include "ttnn/operations/experimental/minimal_matmul/device/kernels/swiglu_sfpu.hpp"

// MODE 1 (bf16 DST, block-float output): gate and attn copied into DST (slots i / BLK + i), then the SFPU
// computes attn * sigmoid(gate) with the block-float sigmoid of gated_proj (tt/kernels/gated_proj/compute.cpp
// calculate_gate_mul<false>: Schraudolph exp(-gate) + approximate reciprocal; the B16 fused path's sigmoid), on the
// MATH thread. Replaces the accurate SFPU sigmoid (+ FPU multiply), which made the B8 multiply SFPU bound.
#if defined(TRISC_PACK) || defined(TRISC_MATH)
namespace ckernel::sfpu {
template <int ITERATIONS = 8>
inline void calculate_gate_mul_bf(const uint gate_tile_idx, const uint attn_tile_idx, const uint out_tile_idx) {
    constexpr uint dst_tile_size = 32;
#pragma GCC unroll 8
    for (int d = 0; d < ITERATIONS; d++) {
        sfpi::vFloat gate = sfpi::dst_reg[gate_tile_idx * dst_tile_size];
        sfpi::vFloat attn = sfpi::dst_reg[attn_tile_idx * dst_tile_size];
        sfpi::vFloat xlog2 = sfpi::clamp(gate * -1.4426950216293334961f + 126.9570f, 0.0f, 255.0f);
        sfpi::vFloat exp_neg_gate = sfpi::as<sfpi::vFloat>(_float_to_int32_for_exp_21f_(xlog2));
        sfpi::dst_reg[out_tile_idx * dst_tile_size] = attn * swiglu_recip(1.0f + exp_neg_gate);
        sfpi::dst_reg++;
    }
}
}  // namespace ckernel::sfpu
namespace ckernel {
inline void gate_mul_bf_tile(uint32_t gate_tile, uint32_t attn_tile, uint32_t out_tile) {
    SFPU_BINARY_CALL(DST_SYNC_MODE, DST_ACCUM_MODE, calculate_gate_mul_bf, (8), gate_tile, attn_tile, out_tile,
                     VectorMode::RC);
}
}  // namespace ckernel
#endif

void kernel_main() {
    constexpr uint32_t BLK = get_compile_time_arg_val(0);
    constexpr bool APPROX = get_compile_time_arg_val(1) != 0;
    constexpr uint32_t MODE = get_compile_time_arg_val(2);  // 0: sigmoid_tile + FPU multiply, 1: block-float SFPU
    const uint32_t count = get_arg_val<uint32_t>(0);
    constexpr uint32_t a_cb = tt::CBIndex::c_0;
    constexpr uint32_t g_cb = tt::CBIndex::c_1;
    constexpr uint32_t o_cb = tt::CBIndex::c_16;
    CircularBuffer cb_a(a_cb);
    CircularBuffer cb_g(g_cb);
    CircularBuffer cb_o(o_cb);
    compute_kernel_hw_startup(g_cb, a_cb, o_cb);
    for (uint32_t done = 0; done < count; done += BLK) {
        const uint32_t nb = (count - done) < BLK ? (count - done) : BLK;
        cb_g.wait_front(nb);
        cb_a.wait_front(nb);
        cb_o.reserve_back(nb);
        tile_regs_acquire();
        if constexpr (MODE == 1) {
            reconfig_data_format_srca(g_cb);
            copy_init(g_cb);
            for (uint32_t i = 0; i < nb; ++i) {
                copy_tile(g_cb, i, i);
            }
            reconfig_data_format_srca(g_cb, a_cb);
            copy_init(a_cb);
            for (uint32_t i = 0; i < nb; ++i) {
                copy_tile(a_cb, i, BLK + i);
            }
            MATH((minimal_matmul_swiglu_tile_init()));
            for (uint32_t i = 0; i < nb; ++i) {
                MATH((gate_mul_bf_tile(i, BLK + i, i)));
            }
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t i = 0; i < nb; ++i) {
                pack_tile(i, o_cb);
            }
            tile_regs_release();
            cb_g.pop_front(nb);
            cb_a.pop_front(nb);
            cb_o.push_back(nb);
            continue;
        }
        copy_init(g_cb);
        for (uint32_t i = 0; i < nb; ++i) {
            copy_tile(g_cb, i, i);
        }
        sigmoid_tile_init<APPROX>();
        for (uint32_t i = 0; i < nb; ++i) {
            sigmoid_tile<VectorMode::RC, APPROX>(i);
        }
        mul_reuse_dest_init<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(a_cb);
        for (uint32_t i = 0; i < nb; ++i) {
            mul_reuse_dest_tiles<EltwiseBinaryReuseDestType::DEST_TO_SRCA>(a_cb, i, i);
        }
        tile_regs_commit();
        tile_regs_wait();
        for (uint32_t i = 0; i < nb; ++i) {
            pack_tile(i, o_cb);
        }
        tile_regs_release();
        cb_g.pop_front(nb);
        cb_a.pop_front(nb);
        cb_o.push_back(nb);
    }
}
