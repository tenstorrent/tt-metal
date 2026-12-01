// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
//
// Compute for gdn_rms_norm_gated. One work unit is one output tile: head j's V-column tile vt (u = j * Vt + vt). x
// holds the head's whole o with user b in row b (Vt tiles of 32 channels); z, the weight and the output are the
// unit's tile, the same rows and columns as x[vt]:
//
//   rinv  = 1 / sqrt(sum_c x[b, c]^2 / V + eps)        one value per row, in every column (over the whole head)
//   out   = x[vt] * rinv * weight * sigmoid(z)          the weight comes in every row
//
// Every unit of a head computes the same rinv: no core waits on another.
//
// z arrives bf16 as read, first: sigmoid(z) is unpacked (exact in fp32 DST) and stored fp32 in cb_sz while the
// reader still reads o.
//
// The row sums are x^2 @ ones on the FPU: every column of the product holds its row's sum, summed over the Vt tiles
// in DST. Everything else runs on the SFPU in fp32 DST from plain copies: every tile copied into DST for the output
// (x, rinv, weight, sigmoid(z)) is fp32 unpacked to DST under one copy init. On the Galaxy a row broadcast of the
// weight between those copies made the next copy of x read the wrong tile, and a short copy init right after the
// matmul lost x.
//
// Runtime args: 0  num_units   1  start_unit
// Compile-time args: 0  Vt   1  1 / V (fp32 bits)   2  eps (fp32 bits)

#include <cstdint>
#include "api/compute/compute_kernel_api.h"
#include "api/compute/common.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/matmul.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/binop_with_scalar.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/reconfig_data_format.h"
#include "api/dataflow/circular_buffer.h"

constexpr uint32_t cb_x = tt::CBIndex::c_0;      // o of the head, user b in row b
constexpr uint32_t cb_z = tt::CBIndex::c_1;      // the unit's z tile, bf16 as read
constexpr uint32_t cb_w = tt::CBIndex::c_2;      // the unit's weight tile, in every row, fp32
constexpr uint32_t cb_ones = tt::CBIndex::c_3;   // fp32 ones
constexpr uint32_t cb_xsq = tt::CBIndex::c_4;    // x^2
constexpr uint32_t cb_sz = tt::CBIndex::c_5;     // sigmoid(z), fp32
constexpr uint32_t cb_out = tt::CBIndex::c_16;   // output
constexpr uint32_t cb_rinv = tt::CBIndex::c_24;  // 1 / rms of each row

// Matmul maps in0 -> SrcB and in1 -> SrcA, so the source reconfig uses SrcOrder::Reverse.
inline void matmul_reconfig_and_init(uint32_t in0_cb, uint32_t in1_cb) {
    reconfig_data_format<SrcOrder::Reverse>(in0_cb, in1_cb);
    matmul_init(in0_cb, in1_cb);
}

inline void copy_init(uint32_t cb) {
    reconfig_data_format_srca(cb);
    copy_tile_to_dst_init_short(cb);
}

void kernel_main() {
    constexpr uint32_t Vt = get_compile_time_arg_val(0);
    constexpr uint32_t inv_v_bits = get_compile_time_arg_val(1);
    constexpr uint32_t eps_bits = get_compile_time_arg_val(2);
    const uint32_t num_units = get_arg_val<uint32_t>(0);
    const uint32_t start_unit = get_arg_val<uint32_t>(1);

    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_xsq, cb_ones, cb_out);

    for (uint32_t u = 0; u < num_units; u++) {
        const uint32_t vt = (start_unit + u) % Vt;

        CircularBuffer(cb_z).wait_front(1);

        // sigmoid(z) first: the reader sends z before the rest. The bf16 z is unpacked into fp32 DST, stored fp32.
        CircularBuffer(cb_sz).reserve_back(1);
        tile_regs_acquire();
        copy_init(cb_z);
        copy_tile(cb_z, 0, 0);
        sigmoid_tile_init();
        sigmoid_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_sz);
        tile_regs_release();
        CircularBuffer(cb_sz).push_back(1);
        CircularBuffer(cb_z).pop_front(1);

        CircularBuffer(cb_x).wait_front(Vt);
        CircularBuffer(cb_ones).wait_front(1);  // the reader's ones stay for every unit
        CircularBuffer(cb_w).wait_front(1);

        // x^2 of the whole head, one tile at a time
        CircularBuffer(cb_xsq).reserve_back(Vt);
        for (uint32_t t = 0; t < Vt; t++) {
            tile_regs_acquire();
            copy_init(cb_x);
            copy_tile(cb_x, t, 0);
            copy_tile(cb_x, t, 1);
            mul_binary_tile_init();
            mul_binary_tile(0, 1, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_tile(0, cb_xsq, t);
            tile_regs_release();
        }
        CircularBuffer(cb_xsq).push_back(Vt);

        // rinv = rsqrt(sum(x^2) / V + eps): the sum is sum over t of x^2[t] @ ones, accumulated in DST
        CircularBuffer(cb_xsq).wait_front(Vt);
        CircularBuffer(cb_rinv).reserve_back(1);
        tile_regs_acquire();
        matmul_reconfig_and_init(cb_xsq, cb_ones);
        for (uint32_t t = 0; t < Vt; t++) {
            matmul_tiles(cb_xsq, cb_ones, t, 0, 0);
        }
        binop_with_scalar_tile_init();
        mul_unary_tile(0, inv_v_bits);
        add_unary_tile(0, eps_bits);
        rsqrt_tile_init();
        rsqrt_tile(0);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_rinv);
        tile_regs_release();
        CircularBuffer(cb_rinv).push_back(1);
        CircularBuffer(cb_xsq).pop_front(Vt);

        // out = x[vt] * rinv * weight * sigmoid(z). The matmul above leaves the unpacker in its matmul setup, so the
        // copies after it start from a full unary re-init (a short copy init after it lost x on the Galaxy).
        CircularBuffer(cb_rinv).wait_front(1);
        CircularBuffer(cb_sz).wait_front(1);
        unary_op_init_common(cb_x, cb_out);
        CircularBuffer(cb_out).reserve_back(1);
        tile_regs_acquire();
        copy_init(cb_x);  // x, rinv, weight, sigmoid(z): all fp32, unpacked to DST, one init
        copy_tile(cb_x, vt, 0);
        copy_tile(cb_rinv, 0, 1);
        copy_tile(cb_w, 0, 2);
        copy_tile(cb_sz, 0, 3);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);  // dst0 = x * rinv
        mul_binary_tile(0, 2, 0);  // dst0 *= weight
        mul_binary_tile(0, 3, 0);  // dst0 *= sigmoid(z)
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_out);
        tile_regs_release();
        CircularBuffer(cb_out).push_back(1);
        CircularBuffer(cb_rinv).pop_front(1);
        CircularBuffer(cb_x).pop_front(Vt);
        CircularBuffer(cb_w).pop_front(1);
        CircularBuffer(cb_sz).pop_front(1);
    }
}
