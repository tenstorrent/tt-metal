// SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
// SPDX-License-Identifier: Apache-2.0
//
// hc_prefill gate, compute: per row tile and hidden tile j of the core's run, in ONE dest section (the decode gr_read
// worker gate): up_b = lr x Wup[b] for the 4 branches (dest tiles 0..3, fp32 accumulate over the 8 rank tiles),
// sigmoid in place, nws_b copied to dest tiles 4..7, SFPU product, branch sum, one pack.  sigmoid_mode 0 exact fp32 /
// 1 approximate / 2 exact bf16-precision.  Named compile-time args: cb_lr, cb_nws, cb_wu, cb_out, cols, sigmoid_mode.
// Runtime args: 0 row-tile count.  Needs fp32 dest + full sync (8 dest tiles).

#include <cstdint>

#include "api/compute/matmul.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/eltwise_binary.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/tile_move_copy.h"
#include "api/compute/compute_kernel_api.h"
#include "api/dataflow/dataflow_buffer.h"

void kernel_main() {
    const uint32_t rt_count = get_arg_val<uint32_t>(0);
    constexpr uint32_t c_lr = get_named_compile_time_arg_val("cb_lr");
    constexpr uint32_t c_nws = get_named_compile_time_arg_val("cb_nws");
    constexpr uint32_t c_wu = get_named_compile_time_arg_val("cb_wu");
    constexpr uint32_t c_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t cols = get_named_compile_time_arg_val("cols");
    constexpr uint32_t sigmoid_mode = get_named_compile_time_arg_val("sigmoid_mode");
    constexpr bool fast_sigmoid = sigmoid_mode == 1;
    constexpr bool sigmoid_fp32 = sigmoid_mode == 0;
    constexpr uint32_t k_tiles = 8;
    constexpr uint32_t branches = 4;

    compute_kernel_hw_startup(c_lr, c_wu, c_out);
    DataflowBuffer lr(c_lr);
    DataflowBuffer nws(c_nws);
    DataflowBuffer wu(c_wu);
    DataflowBuffer out(c_out);

    wu.wait_front(cols * branches * k_tiles);
    for (uint32_t k = 0; k < rt_count; ++k) {
        lr.wait_front(k_tiles);
        nws.wait_front(cols * branches);
        out.reserve_back(cols);
        for (uint32_t j = 0; j < cols; ++j) {
            tile_regs_acquire();
            reconfig_data_format(c_wu, c_lr);
            matmul_block_init(c_lr, c_wu, 0, 1, 1, 1);
            for (uint32_t b = 0; b < branches; ++b) {
                for (uint32_t kt = 0; kt < k_tiles; ++kt) {
                    matmul_block(c_lr, c_wu, kt, (j * branches + b) * k_tiles + kt, b, 0, 1, 1, 1);
                }
            }
            sigmoid_tile_init<fast_sigmoid>();
            for (uint32_t b = 0; b < branches; ++b) {
                sigmoid_tile<VectorMode::RC, fast_sigmoid, sigmoid_fp32>(b);
            }
            reconfig_data_format_srca(c_wu, c_nws);
            copy_init(c_nws);
            for (uint32_t b = 0; b < branches; ++b) {
                copy_tile(c_nws, j * branches + b, branches + b);
            }
            mul_binary_tile_init();
            for (uint32_t b = 0; b < branches; ++b) {
                mul_binary_tile<true>(b, branches + b, b);
            }
            add_binary_tile_init();
            add_binary_tile<ckernel::DstRoundingMode::Default, true>(0, 1, 0);
            add_binary_tile<ckernel::DstRoundingMode::Default, true>(2, 3, 2);
            add_binary_tile<ckernel::DstRoundingMode::Default, true>(0, 2, 0);
            tile_regs_commit();
            tile_regs_wait();
            pack_reconfig_data_format(c_out);
            pack_tile(0, c_out);
            tile_regs_release();
        }
        out.push_back(cols);
        lr.pop_front(k_tiles);
        nws.pop_front(cols * branches);
    }
}
