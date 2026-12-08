// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Drafter confidence quantization (DSV41_DRAFT_CONFQ), compute: typecast<uint32>(sigmoid(logit) * 65535) with the LLK calls of the stock
// programs (ttnn.sigmoid accurate mode, binary_ng's SFPU multiply by a scalar tile, ttnn.typecast fp32 -> uint32), every operand unpacked
// to fp32 DST like theirs. The values stay in DST between the steps: the stock round trips through fp32 tensors are exact.
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/compute_kernel_api.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t cb_in = get_compile_time_arg_val(0);
    constexpr uint32_t cb_sc = get_compile_time_arg_val(1);
    constexpr uint32_t cb_out = get_compile_time_arg_val(2);
    constexpr uint32_t DF_IN = get_compile_time_arg_val(3);
    constexpr uint32_t DF_OUT = get_compile_time_arg_val(4);
    compute_kernel_hw_startup(cb_in, cb_out);
    copy_init(cb_in);
    CircularBuffer ci(cb_in), cs(cb_sc), co(cb_out);
    ci.wait_front(1);
    cs.wait_front(1);
    co.reserve_back(1);
    tile_regs_acquire();
    copy_init(cb_in);
    copy_tile(cb_in, 0, 0);
    sigmoid_tile_init<false>();
    sigmoid_tile<VectorMode::RC, false>(0);
    reconfig_data_format_srca(cb_in, cb_sc);
    copy_init(cb_sc);
    copy_tile(cb_sc, 0, 1);
    mul_binary_tile_init();
    mul_binary_tile(0, 1, 0);
    typecast_tile_init<DF_IN, DF_OUT>();
    typecast_tile<DF_IN, DF_OUT>(0);
    reconfig_data_format_srca(cb_sc, cb_in);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_out);
    tile_regs_release();
    co.push_back(1);
    ci.pop_front(1);
    cs.pop_front(1);
}
