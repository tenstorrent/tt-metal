// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// gen_conv2d block2d regime (Perf 1, tournament 3) — compute. One whole-K block per core:
// out[mr x nbc] = A[mr x kt] * W[kt x nbc], one output tile-row (nbc tiles) pushed at a time so the reader
// drains it while the next row computes.
//
// Raw-LLK bypass of compute_kernel_lib::matmul_block (capability, measured): the helper reads in0 at consecutive
// tile indices (in0_index++ per K step) from a row-major [m][k] block. Here A is staged per peer shard
// ([c'][i][kl], mr x sk tiles per peer, so the gather is one NoC transfer per peer instead of one per
// (row, peer)), and K step k of row i is tile (k / sk) * mr * sk + i * sk + k % sk. With the helper's
// row-major layout the gather measured 15.8-19.3 us on conv2d-017 vs 11.6 us staged + this loop.
// Wanted: an in0 index functor on the helper. Do not "fix" this back to the helper without that.

#include <cstdint>

#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/matmul.h"
#include "api/compute/pack.h"
#include "ttnn/ttnn/operations/gen_conv2d/perf_experiments/shard_local/kernels/gen_conv2d_zones.hpp"
#include "ttnn/ttnn/operations/gen_conv2d/perf_experiments/shard_local/kernels/gen_conv2d_activation.hpp"

void kernel_main() {
    constexpr uint32_t cb_a = get_named_compile_time_arg_val("cb_a");
    constexpr uint32_t cb_w = get_named_compile_time_arg_val("cb_w");
    constexpr uint32_t cb_out = get_named_compile_time_arg_val("cb_out");
    constexpr uint32_t kt = get_named_compile_time_arg_val("kt");
    constexpr uint32_t sk = get_named_compile_time_arg_val("sk");
    constexpr uint32_t nx = get_named_compile_time_arg_val("nx");
    constexpr uint32_t fuse_relu = get_named_compile_time_arg_val("fuse_relu");
    constexpr uint32_t sfpu_act = get_named_compile_time_arg_val("sfpu_act");

    const uint32_t mr = get_arg_val<uint32_t>(0);
    const uint32_t nbc = get_arg_val<uint32_t>(1);
    const uint32_t sb_w = get_arg_val<uint32_t>(2);  // output subblock width (1 x sb_w), divides nbc
    if (mr == 0 || nbc == 0) {
        return;
    }
    compute_kernel_hw_startup<SrcOrder::Reverse>(cb_a, cb_w, cb_out);
    {
        MaybeDeviceZoneScope("b2d_wait_inputs");
        cb_wait_front(cb_a, mr * sk * nx);
        cb_wait_front(cb_w, kt * nbc);
    }
    MaybeDeviceZoneScope("b2d_matmul");
    reconfig_data_format(cb_w, cb_a);
    ckernel::matmul_block_init(cb_a, cb_w, false, sb_w, 1, kt);
    pack_reconfig_data_format(cb_out);
    if constexpr (fuse_relu) {
        pack_relu_config(ReluConfig::zero());
    }
    const uint32_t nsb_count = nbc / sb_w;
    for (uint32_t i = 0; i < mr; ++i) {
        cb_reserve_back(cb_out, nbc);
        for (uint32_t nsb = 0; nsb < nsb_count; ++nsb) {
            const uint32_t n0 = nsb * sb_w;
            tile_regs_acquire();
            uint32_t w_idx = n0;
            for (uint32_t k = 0; k < kt; ++k) {
                const uint32_t blk = k / sk;
                const uint32_t a_idx = blk * mr * sk + i * sk + (k - blk * sk);
                ckernel::matmul_block(cb_a, cb_w, a_idx, w_idx, 0, false, sb_w, 1, kt);
                w_idx += nbc;
            }
            gen_conv2d::apply_sfpu_activation<sfpu_act>(sb_w);
            tile_regs_commit();
            tile_regs_wait();
            for (uint32_t d = 0; d < sb_w; ++d) {
                pack_tile<true>(d, cb_out, n0 + d);
            }
            tile_regs_release();
        }
        cb_push_back(cb_out, nbc);
    }
    if constexpr (fuse_relu) {
        pack_relu_config(ReluConfig::none());
    }
    cb_pop_front(cb_a, mr * sk * nx);
    cb_pop_front(cb_w, kt * nbc);
}
