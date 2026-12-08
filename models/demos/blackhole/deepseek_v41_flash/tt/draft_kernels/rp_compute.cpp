// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Drafter router front (DSV41_DRAFT_ROUTER_PRE), compute: score = sqrt(softplus(logits)) + 0 and rank = score + bias with the LLK calls of the
// two stock ttnn.add programs (binary_ng SFPU path on fp32 operands: the LHS activations softplus(beta 1, threshold 20) and sqrt in fp32 DST,
// add_binary_tile with RNE). Built with INP_FLOAT32 like binary_ng, which selects the fp32 softplus. score stays in DST between the adds: the
// stock round trip through an fp32 tile is exact.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/softplus.h"
#include "api/compute/eltwise_unary/sqrt.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t cb_l = get_compile_time_arg_val(0);
    constexpr uint32_t cb_z = get_compile_time_arg_val(1);
    constexpr uint32_t cb_b = get_compile_time_arg_val(2);
    constexpr uint32_t cb_s = get_compile_time_arg_val(3);
    constexpr uint32_t cb_r = get_compile_time_arg_val(4);
    constexpr uint32_t BETA = get_compile_time_arg_val(5);
    constexpr uint32_t RBETA = get_compile_time_arg_val(6);
    constexpr uint32_t THR = get_compile_time_arg_val(7);
    compute_kernel_hw_startup(cb_l, cb_s);
    copy_init(cb_l);
    CircularBuffer l(cb_l), z(cb_z), b(cb_b), s(cb_s), r(cb_r);
    l.wait_front(1);
    z.wait_front(1);
    b.wait_front(1);
    s.reserve_back(1);
    r.reserve_back(1);
    tile_regs_acquire();
    copy_init(cb_l);
    copy_tile(cb_l, 0, 0);
    softplus_tile_init();
    softplus_tile(0, BETA, RBETA, THR);
    sqrt_tile_init();
    sqrt_tile(0);
    reconfig_data_format_srca(cb_l, cb_z);
    copy_init(cb_z);
    copy_tile(cb_z, 0, 1);
    reconfig_data_format_srca(cb_z, cb_b);
    copy_init(cb_b);
    copy_tile(cb_b, 0, 2);
    add_binary_tile_init();
    add_binary_tile<ckernel::DstRoundingMode::NearestEven>(0, 1, 0);
    add_binary_tile<ckernel::DstRoundingMode::NearestEven>(0, 2, 2);
    reconfig_data_format_srca(cb_b, cb_l);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_s);
    pack_tile(2, cb_r);
    tile_regs_release();
    s.push_back(1);
    r.push_back(1);
    l.pop_front(1);
    z.pop_front(1);
    b.pop_front(1);
}
