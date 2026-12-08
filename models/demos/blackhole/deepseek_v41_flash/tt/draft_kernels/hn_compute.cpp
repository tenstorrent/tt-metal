// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Verify head norm apply (DSV41_HEAD_NORMAPPLY), compute: r = rsqrt(ms + eps) (binary_ng scalar add with RNE, unary rsqrt Default mode),
// then per column tile out = bf16((x * r) * w) (binary_ng SFPU mul_binary_tile twice, unary typecast fp32 -> bf16): the LLK calls of the
// add / rsqrt / multiply / multiply / typecast programs of DSV41DeviceHead.forward, every intermediate kept in fp32 DST (the stock fp32
// round trips through DRAM are exact).
#include <cstdint>
#include "api/compute/common.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/eltwise_unary/eltwise_unary.h"
#include "api/compute/eltwise_unary/rsqrt.h"
#include "api/compute/eltwise_unary/typecast.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/dataflow/circular_buffer.h"

void kernel_main() {
    constexpr uint32_t cb_ms = get_compile_time_arg_val(0);
    constexpr uint32_t cb_eps = get_compile_time_arg_val(1);
    constexpr uint32_t cb_r = get_compile_time_arg_val(2);
    constexpr uint32_t cb_rb = get_compile_time_arg_val(3);
    constexpr uint32_t cb_x = get_compile_time_arg_val(4);
    constexpr uint32_t cb_w = get_compile_time_arg_val(5);
    constexpr uint32_t cb_o = get_compile_time_arg_val(6);
    constexpr uint32_t DF_IN = get_compile_time_arg_val(7);
    constexpr uint32_t DF_OUT = get_compile_time_arg_val(8);
    const uint32_t nt = get_arg_val<uint32_t>(0);

    compute_kernel_hw_startup(cb_ms, cb_r);
    CircularBuffer ms(cb_ms), eps(cb_eps), r(cb_r), rb(cb_rb), x(cb_x), w(cb_w), o(cb_o);

    ms.wait_front(1);
    eps.wait_front(1);
    r.reserve_back(1);
    tile_regs_acquire();
    copy_init(cb_ms);
    copy_tile(cb_ms, 0, 0);
    reconfig_data_format_srca(cb_ms, cb_eps);
    copy_init(cb_eps);
    copy_tile(cb_eps, 0, 1);
    add_binary_tile_init();
    add_binary_tile<ckernel::DstRoundingMode::NearestEven>(0, 1, 0);
    rsqrt_tile_init();
    rsqrt_tile<RsqrtMode::Default>(0);
    reconfig_data_format_srca(cb_eps, cb_x);
    tile_regs_commit();
    tile_regs_wait();
    pack_tile(0, cb_r);
    tile_regs_release();
    r.push_back(1);
    ms.pop_front(1);
    eps.pop_front(1);

    rb.wait_front(1);
    x.wait_front(nt);
    w.wait_front(nt);
    pack_reconfig_data_format(cb_r, cb_o);
    for (uint32_t t = 0; t < nt; ++t) {
        o.reserve_back(1);
        tile_regs_acquire();
        copy_init(cb_x);
        copy_tile(cb_x, t, 0);
        reconfig_data_format_srca(cb_x, cb_rb);
        copy_init(cb_rb);
        copy_tile(cb_rb, 0, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        reconfig_data_format_srca(cb_rb, cb_w);
        copy_init(cb_w);
        copy_tile(cb_w, t, 1);
        mul_binary_tile_init();
        mul_binary_tile(0, 1, 0);
        typecast_tile_init<DF_IN, DF_OUT>();
        typecast_tile<DF_IN, DF_OUT>(0);
        reconfig_data_format_srca(cb_w, cb_x);
        tile_regs_commit();
        tile_regs_wait();
        pack_tile(0, cb_o);
        tile_regs_release();
        o.push_back(1);
    }
    rb.pop_front(1);
    x.pop_front(nt);
    w.pop_front(nt);
}
